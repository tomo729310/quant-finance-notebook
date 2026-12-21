"""ニュートン法の IV とスマイル関数のテスト。"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from qfn.pricing import bs_call
from qfn.vol import (
    SmileParams,
    forward_log_moneyness,
    implied_vol_newton,
    log_quadratic_smile,
    make_quotes,
)

batched_iv = jax.jit(jax.vmap(implied_vol_newton, in_axes=(0, None, 0, None, None)))


@pytest.mark.parametrize("true_sigma", [0.05, 0.2, 0.6, 1.5])
@pytest.mark.parametrize("T", [0.05, 1.0, 5.0])
def test_roundtrip_across_strikes(true_sigma, T):
    # 価格 → IV → 元の σ に戻るか（ITM から OTM まで）
    S, r = 100.0, 0.03
    strikes = jnp.linspace(60.0, 160.0, 21)
    prices = bs_call(S, strikes, T, r, true_sigma)

    # 時間価値が数値的にほぼ0の点（解が一意に決まらない）は除く
    intrinsic = jnp.maximum(S - strikes * jnp.exp(-r * T), 0.0)
    ok = prices - intrinsic > 1e-6

    result = batched_iv(prices, S, strikes, T, r)
    assert bool(jnp.all(result.converged[ok]))
    np.testing.assert_allclose(result.sigma[ok], true_sigma, rtol=1e-6)


def test_price_outside_no_arbitrage_bounds_is_not_converged():
    # 原資産価格より高いコール価格には解がない
    result = implied_vol_newton(120.0, 100.0, 100.0, 1.0, 0.05)
    assert not bool(result.converged)


def test_newton_jit_matches_eager():
    # jit したものと、していないものが一致する
    price = bs_call(100.0, 110.0, 0.5, 0.01, 0.25)
    eager = implied_vol_newton(price, 100.0, 110.0, 0.5, 0.01)
    jitted = jax.jit(implied_vol_newton)(price, 100.0, 110.0, 0.5, 0.01)
    assert float(eager.sigma) == pytest.approx(float(jitted.sigma), rel=1e-12)
    assert float(eager.sigma) == pytest.approx(0.25, rel=1e-8)


def test_forward_log_moneyness_is_zero_at_forward():
    S, T, r = 100.0, 2.0, 0.04
    F = S * jnp.exp(r * T)
    assert float(forward_log_moneyness(S, F, T, r)) == pytest.approx(0.0, abs=1e-12)


def test_log_quadratic_smile_at_atm():
    assert float(log_quadratic_smile(0.0, jnp.log(0.2), -0.5, 1.0)) == pytest.approx(0.2)


def test_make_quotes_is_reproducible_and_noise_free_when_sd_zero():
    params = SmileParams(jnp.log(0.2), -0.5, 1.5)
    strikes = jnp.linspace(80.0, 120.0, 5)
    key = jax.random.PRNGKey(0)

    obs, sigma, price = make_quotes(key, 100.0, strikes, 0.5, 0.02, params, noise_sd=0.0)
    assert obs.shape == (1, 5)
    np.testing.assert_allclose(obs[0], price)
    np.testing.assert_allclose(bs_call(100.0, strikes, 0.5, 0.02, sigma), price)
    # deviation_sd = 0 なら σ はスマイルの式どおり
    m = forward_log_moneyness(100.0, strikes, 0.5, 0.02)
    np.testing.assert_allclose(sigma, log_quadratic_smile(m, *params))

    a, _, _ = make_quotes(key, 100.0, strikes, 0.5, 0.02, params, noise_sd=0.1, n_quotes=3)
    b, _, _ = make_quotes(key, 100.0, strikes, 0.5, 0.02, params, noise_sd=0.1, n_quotes=3)
    assert a.shape == (3, 5)
    np.testing.assert_array_equal(a, b)  # 同じ key なら同じ乱数


def test_make_quotes_deviation_moves_sigma_off_the_smile():
    params = SmileParams(jnp.log(0.2), -0.5, 1.5)
    strikes = jnp.linspace(80.0, 120.0, 5)
    _, sigma, _ = make_quotes(
        jax.random.PRNGKey(0), 100.0, strikes, 0.5, 0.02, params, noise_sd=0.0, deviation_sd=0.05
    )
    m = forward_log_moneyness(100.0, strikes, 0.5, 0.02)
    assert not np.allclose(sigma, log_quadratic_smile(m, *params))
