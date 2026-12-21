"""ブラック・ショールズ実装の答え合わせ。

- 自動微分によるグリークスが解析解と一致するか
- プット・コール・パリティが成り立つか
- scipy で独立に計算した価格と一致するか
- vmap / jit をかけても結果が変わらないか
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.stats import norm as sp_norm

from qfn.pricing import (
    bs_call,
    bs_call_delta,
    bs_call_rho,
    bs_call_theta,
    bs_gamma,
    bs_put,
    bs_put_delta,
    bs_vega,
)

# (S, K, T, r, sigma): ATM、ITM、OTM、短期、高ボラなどを含める
CASES = [
    (100.0, 100.0, 1.0, 0.05, 0.2),
    (120.0, 100.0, 0.5, 0.01, 0.3),
    (80.0, 100.0, 2.0, 0.03, 0.15),
    (100.0, 90.0, 0.05, 0.0, 0.5),
    (50.0, 55.0, 3.0, 0.08, 0.8),
]

S_IDX, K_IDX, T_IDX, R_IDX, SIGMA_IDX = range(5)


def approx_equal(actual, expected, **tol):
    """JAX のスカラー配列を float に直してから pytest.approx で比べる。"""
    return float(actual) == pytest.approx(float(expected), **tol)


def scipy_call(S, K, T, r, sigma):
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return S * sp_norm.cdf(d1) - K * np.exp(-r * T) * sp_norm.cdf(d2)


def test_textbook_value():
    # Hull の教科書などで使われる代表的な値: S=K=100, T=1, r=5%, σ=20% → 10.4506
    assert approx_equal(bs_call(100.0, 100.0, 1.0, 0.05, 0.2), 10.450583572185565, rel=1e-12)


@pytest.mark.parametrize("args", CASES)
def test_matches_scipy(args):
    assert approx_equal(bs_call(*args), scipy_call(*args), rel=1e-10)


@pytest.mark.parametrize("args", CASES)
def test_put_call_parity(args):
    S, K, T, r, _ = args
    lhs = bs_call(*args) - bs_put(*args)
    rhs = S - K * jnp.exp(-r * T)
    assert approx_equal(lhs, rhs, abs=1e-10)


@pytest.mark.parametrize("args", CASES)
@pytest.mark.parametrize(
    ("price_fn", "argnum", "analytic_fn"),
    [
        (bs_call, S_IDX, bs_call_delta),
        (bs_put, S_IDX, bs_put_delta),
        (bs_call, SIGMA_IDX, bs_vega),
        (bs_put, SIGMA_IDX, bs_vega),
        (bs_call, R_IDX, bs_call_rho),
    ],
    ids=["call_delta", "put_delta", "call_vega", "put_vega", "call_rho"],
)
def test_autodiff_first_order_greeks(args, price_fn, argnum, analytic_fn):
    autodiff = jax.grad(price_fn, argnums=argnum)(*args)
    assert approx_equal(autodiff, analytic_fn(*args), rel=1e-8, abs=1e-12)


@pytest.mark.parametrize("args", CASES)
def test_autodiff_gamma(args):
    # 2階微分は grad を2回重ねるだけで求まる
    gamma = jax.grad(jax.grad(bs_call, argnums=S_IDX), argnums=S_IDX)(*args)
    assert approx_equal(gamma, bs_gamma(*args), rel=1e-8)


@pytest.mark.parametrize("args", CASES)
def test_autodiff_theta(args):
    # セータは時間の経過に対する変化なので、残存期間 T での微分の符号を反転する
    theta = -jax.grad(bs_call, argnums=T_IDX)(*args)
    assert approx_equal(theta, bs_call_theta(*args), rel=1e-8)


def test_vmap_jit_matches_loop():
    spots = jnp.linspace(80.0, 120.0, 50)
    vols = jnp.linspace(0.1, 0.4, 50)
    batched = jax.jit(jax.vmap(bs_call, in_axes=(0, None, None, None, 0)))
    result = batched(spots, 100.0, 1.0, 0.05, vols)

    expected = jnp.array(
        [bs_call(s, 100.0, 1.0, 0.05, v) for s, v in zip(spots, vols, strict=True)]
    )
    np.testing.assert_allclose(result, expected, rtol=1e-12)


def test_price_increases_with_vol():
    # コール価格はボラティリティについて単調増加（ベガ > 0）
    vols = jnp.linspace(0.05, 1.0, 100)
    prices = jax.vmap(bs_call, in_axes=(None, None, None, None, 0))(100.0, 100.0, 1.0, 0.05, vols)
    assert jnp.all(jnp.diff(prices) > 0)
