"""NumPyro モデルのテスト（形の確認と、合成データでの小さな推定）。"""

import jax
import jax.numpy as jnp
import pytest
from numpyro.infer import MCMC, NUTS, Predictive

from qfn.bayes import iv_noise_model, smile_model
from qfn.pricing import bs_call
from qfn.vol import SmileParams, make_quotes

S, T, R = 100.0, 0.5, 0.02
STRIKES = jnp.linspace(80.0, 120.0, 9)


def test_iv_noise_model_prior_predictive_shapes():
    pred = Predictive(iv_noise_model, num_samples=50)
    out = pred(jax.random.PRNGKey(0), S, 100.0, T, R, n_obs=7)
    assert out["sigma"].shape == (50,)
    assert out["obs"].shape == (50, 7)
    assert bool(jnp.all(out["sigma"] > 0))


def test_smile_model_prior_predictive_shapes():
    pred = Predictive(smile_model, num_samples=30, exclude_deterministic=False)
    out = pred(jax.random.PRNGKey(1), S, STRIKES, T, R, n_quotes=3)
    assert out["sigma"].shape == (30, STRIKES.shape[0])
    assert out["obs"].shape == (30, 3, STRIKES.shape[0])


def test_iv_noise_model_recovers_sigma():
    true_sigma, noise_sd = 0.3, 0.05
    true_price = bs_call(S, 100.0, T, R, true_sigma)
    quotes = true_price + noise_sd * jax.random.normal(jax.random.PRNGKey(2), (20,))

    mcmc = MCMC(NUTS(iv_noise_model), num_warmup=300, num_samples=300, progress_bar=False)
    mcmc.run(jax.random.PRNGKey(3), S, 100.0, T, R, market_price=quotes)
    sigma = mcmc.get_samples()["sigma"]
    assert float(sigma.mean()) == pytest.approx(true_sigma, abs=0.01)


def test_smile_model_recovers_sigma_per_strike():
    params = SmileParams(jnp.log(0.2), -0.5, 1.5)
    quotes, true_sigma, _ = make_quotes(
        jax.random.PRNGKey(4), S, STRIKES, T, R, params, noise_sd=0.02, n_quotes=3
    )

    mcmc = MCMC(NUTS(smile_model), num_warmup=300, num_samples=300, progress_bar=False)
    mcmc.run(jax.random.PRNGKey(5), S, STRIKES, T, R, market_price=quotes)
    sigma_mean = mcmc.get_samples()["sigma"].mean(axis=0)
    # 各行使価格の σ が真値から 1%ポイント以内
    assert float(jnp.max(jnp.abs(sigma_mean - true_sigma))) < 0.01


def test_ns_bond_model_recovers_curve():
    from qfn.bayes import ns_bond_model
    from qfn.rates import NSParams, make_bond_quotes, ns_yield

    true = NSParams(0.04, -0.02, 0.015, 0.6)
    maturities = jnp.array([1, 2, 3, 5, 7, 10, 15, 20], dtype=float)
    coupons = jnp.full(maturities.shape, 0.03)
    quotes, _, sched = make_bond_quotes(jax.random.PRNGKey(6), coupons, maturities, true, 0.05)
    tau_grid = jnp.array([2.0, 5.0, 10.0])

    mcmc = MCMC(NUTS(ns_bond_model), num_warmup=300, num_samples=300, progress_bar=False)
    mcmc.run(jax.random.PRNGKey(7), sched, market_price=quotes, tau_grid=tau_grid)
    curve = mcmc.get_samples()["curve"].mean(axis=0)
    # 観測のある満期では、ゼロ金利を 5bp 以内で再現する
    assert float(jnp.max(jnp.abs(curve - ns_yield(tau_grid, *true)))) < 5e-4
