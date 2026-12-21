"""モンテカルロ法のテスト。

乱数の鍵を固定しているので、結果は毎回同じになる。
真値との比較は「標準誤差の4倍以内」を基準にする（偶然外れる確率は約0.006%）。
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from qfn.mc import gbm_paths, gbm_terminal, mc_asian_call, mc_estimate, mc_european_call
from qfn.pricing import bs_call, bs_call_delta, bs_vega, geometric_asian_call

S, K, T, R, SIGMA = 100.0, 105.0, 1.0, 0.03, 0.25
KEY = jax.random.PRNGKey(0)


def within(result, truth, n_se=4.0):
    return abs(float(result.price) - float(truth)) < n_se * float(result.stderr)


def test_mc_estimate_matches_numpy():
    x = jax.random.normal(KEY, (1000,))
    res = mc_estimate(x)
    assert float(res.price) == pytest.approx(np.mean(np.asarray(x)))
    assert float(res.stderr) == pytest.approx(np.std(np.asarray(x), ddof=1) / np.sqrt(1000))


def test_gbm_terminal_is_martingale_after_discount():
    s_t = gbm_terminal(KEY, S, T, R, SIGMA, 200_000)
    assert within(mc_estimate(jnp.exp(-R * T) * s_t), S)


def test_gbm_terminal_antithetic_pairs():
    s_t = gbm_terminal(KEY, S, T, R, SIGMA, 10, antithetic=True)
    log_ret = jnp.log(s_t / S) - (R - 0.5 * SIGMA**2) * T
    np.testing.assert_allclose(log_ret[:5], -log_ret[5:], atol=1e-12)


def test_gbm_terminal_antithetic_requires_even_paths():
    with pytest.raises(ValueError):
        gbm_terminal(KEY, S, T, R, SIGMA, 11, antithetic=True)


def test_gbm_paths_shape_and_log_return_moments():
    n_steps, n_paths = 50, 20_000
    paths = gbm_paths(KEY, S, T, R, SIGMA, n_steps, n_paths)
    assert paths.shape == (n_steps + 1, n_paths)
    np.testing.assert_allclose(paths[0], S)

    dt = T / n_steps
    log_ret = jnp.diff(jnp.log(paths), axis=0).ravel()
    assert float(log_ret.mean()) == pytest.approx((R - 0.5 * SIGMA**2) * dt, abs=2e-4)
    assert float(log_ret.std()) == pytest.approx(SIGMA * np.sqrt(dt), rel=5e-3)


@pytest.mark.parametrize("method", ["plain", "antithetic", "control"])
def test_european_call_matches_black_scholes(method):
    res = mc_european_call(KEY, S, K, T, R, SIGMA, 200_000, method=method)
    assert within(res, bs_call(S, K, T, R, SIGMA))


def test_variance_reduction_lowers_stderr():
    n = 200_000
    plain = mc_european_call(KEY, S, K, T, R, SIGMA, n, method="plain")
    anti = mc_european_call(KEY, S, K, T, R, SIGMA, n, method="antithetic")
    ctrl = mc_european_call(KEY, S, K, T, R, SIGMA, n, method="control")
    assert float(anti.stderr) < float(plain.stderr)
    assert float(ctrl.stderr) < float(plain.stderr)


def test_unknown_method_raises():
    with pytest.raises(ValueError):
        mc_european_call(KEY, S, K, T, R, SIGMA, 100, method="quasi")


@pytest.mark.parametrize(
    ("argnum", "analytic"), [(1, bs_call_delta), (5, bs_vega)], ids=["delta", "vega"]
)
def test_pathwise_greeks(argnum, analytic):
    # 鍵を固定した MC 価格を微分すると、パスごとの微分（pathwise）のグリークスになる
    def price(*args):
        return mc_european_call(*args, 400_000, method="antithetic").price

    greek = jax.grad(price, argnums=argnum)(KEY, S, K, T, R, SIGMA)
    assert float(greek) == pytest.approx(float(analytic(S, K, T, R, SIGMA)), rel=0.01)


def test_geometric_asian_with_one_observation_is_black_scholes():
    assert float(geometric_asian_call(S, K, T, R, SIGMA, 1)) == pytest.approx(
        float(bs_call(S, K, T, R, SIGMA)), rel=1e-12
    )


def test_geometric_asian_matches_monte_carlo():
    n_obs = 12
    paths = gbm_paths(KEY, S, T, R, SIGMA, n_obs, 200_000)[1:]
    geo = jnp.exp(jnp.mean(jnp.log(paths), axis=0))
    res = mc_estimate(jnp.exp(-R * T) * jnp.maximum(geo - K, 0.0))
    assert within(res, geometric_asian_call(S, K, T, R, SIGMA, n_obs))


def test_asian_control_variate_agrees_and_reduces_stderr():
    plain = mc_asian_call(KEY, S, K, T, R, SIGMA, 12, 100_000, control_variate=False)
    cv = mc_asian_call(KEY, S, K, T, R, SIGMA, 12, 100_000, control_variate=True)
    # 制御変量つきの方が10倍以上精度が高い
    assert float(cv.stderr) * 10 < float(plain.stderr)
    assert within(plain, cv.price)
    # 算術平均 ≥ 幾何平均 なので、算術平均アジアンの方が高い
    assert float(cv.price) > float(geometric_asian_call(S, K, T, R, SIGMA, 12))
