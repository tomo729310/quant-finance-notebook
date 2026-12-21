"""イールドカーブ（Nelson–Siegel）と債券のテスト。"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from qfn.rates import (
    NSParams,
    bond_price,
    bond_schedule,
    discount_factor,
    fit_ns_bfgs,
    fit_ns_profile,
    make_bond_quotes,
    ns_forward,
    ns_yield,
)

TRUE = NSParams(beta0=0.04, beta1=-0.02, beta2=0.015, lam=0.6)
TAU = jnp.array([0.25, 0.5, 1, 2, 3, 5, 7, 10, 15, 20, 30], dtype=float)


def test_limits_short_and_long_end():
    assert float(ns_yield(1e-10, *TRUE)) == pytest.approx(TRUE.beta0 + TRUE.beta1, abs=1e-9)
    assert float(ns_yield(1e4, *TRUE)) == pytest.approx(TRUE.beta0, abs=1e-5)


def test_yield_and_gradient_are_finite_at_zero_maturity():
    # double-where の技法で、τ = 0 でも値と勾配が NaN にならない
    assert float(ns_yield(0.0, *TRUE)) == pytest.approx(TRUE.beta0 + TRUE.beta1)
    grads = jax.grad(ns_yield, argnums=(0, 4))(0.0, *TRUE)
    assert all(np.isfinite(float(g)) for g in grads)


def test_forward_by_autodiff_matches_formula():
    # f(τ) = d/dτ [τ y(τ)]
    fwd_ad = jax.vmap(jax.grad(lambda t: t * ns_yield(t, *TRUE)))(TAU)
    np.testing.assert_allclose(fwd_ad, ns_forward(TAU, *TRUE), rtol=1e-10)


def test_discount_factor_decreasing():
    df = discount_factor(TAU, *TRUE)
    assert bool(jnp.all(jnp.diff(df) < 0)) and float(df[0]) < 1.0


def test_bond_schedule_and_zero_coupon_price():
    sched = bond_schedule([0.0, 0.05], [2.0, 1.0], freq=2)
    assert sched.amounts.shape == (2, 4)
    # 割引債は額面 × 割引係数
    assert float(bond_price(sched, *TRUE)[0]) == pytest.approx(
        100 * float(discount_factor(2.0, *TRUE)), rel=1e-12
    )
    # 1年債（年2回クーポン5%）: 2.5 + 102.5 のキャッシュフロー
    np.testing.assert_allclose(sched.amounts[1], [102.5, 2.5, 0.0, 0.0])
    np.testing.assert_allclose(sched.times[1, :2], [1.0, 0.5])


def test_par_bond_prices_at_par_on_flat_curve():
    # フラットな曲線（連続複利 r）では、半年複利でクーポン = 2(e^{r/2} - 1) の債券がパー
    r = 0.03
    coupon = 2 * (np.exp(r / 2) - 1)
    sched = bond_schedule([coupon], [10.0])
    assert float(bond_price(sched, r, 0.0, 0.0, 1.0)[0]) == pytest.approx(100.0, rel=1e-12)


def test_duration_by_autodiff_matches_formula():
    sched = bond_schedule([0.04], [10.0])
    price = bond_price(sched, *TRUE)[0]
    dP = jax.grad(lambda s: bond_price(sched, *TRUE, shift=s)[0])(0.0)
    y = ns_yield(sched.times, *TRUE)
    pv = sched.amounts * jnp.exp(-y * sched.times)
    duration = jnp.sum(sched.times * pv) / jnp.sum(pv)
    assert float(-dP / price) == pytest.approx(float(duration), rel=1e-12)


def test_profile_fit_recovers_parameters():
    y = ns_yield(TAU, *TRUE)
    res = fit_ns_profile(TAU, y, jnp.linspace(0.05, 3.0, 400))
    assert float(res.params.lam) == pytest.approx(TRUE.lam, abs=0.01)
    assert float(res.params.beta0) == pytest.approx(TRUE.beta0, abs=1e-3)


def test_bfgs_multistart_recovers_parameters():
    y = ns_yield(TAU, *TRUE)
    lam0 = jnp.array([0.1, 0.5, 1.5, 3.0])
    init = NSParams(jnp.full(4, 0.03), jnp.zeros(4), jnp.zeros(4), lam0)
    best, sse = fit_ns_bfgs(TAU, y, init)
    assert sse.shape == (4,)
    np.testing.assert_allclose(jnp.array(best), jnp.array(TRUE), atol=1e-5)


def test_make_bond_quotes_shapes():
    obs, true_price, sched = make_bond_quotes(
        jax.random.PRNGKey(0), [0.02, 0.03], [2.0, 10.0], TRUE, noise_sd=0.0
    )
    assert obs.shape == true_price.shape == (2,)
    np.testing.assert_allclose(obs, bond_price(sched, *TRUE))
