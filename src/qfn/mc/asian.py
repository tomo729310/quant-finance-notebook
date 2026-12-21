"""算術平均アジアン・コールのモンテカルロ法（幾何平均を制御変量に使う）。

算術平均 A = (S_{t_1} + ... + S_{t_n}) / n のアジアン・コールには解析解がない。
一方、幾何平均 G のアジアン・コールには解析解がある（qfn.pricing.asian）。
A と G は強く相関するので、G の価格を制御変量にすると分散を大きく減らせる。
"""

from functools import partial

import jax
import jax.numpy as jnp

from qfn.mc.estimator import MCResult, mc_estimate
from qfn.mc.gbm import gbm_paths
from qfn.pricing.asian import geometric_asian_call


@partial(jax.jit, static_argnames=("n_obs", "n_paths", "control_variate"))
def mc_asian_call(key, S, K, T, r, sigma, n_obs, n_paths, control_variate=True) -> MCResult:
    """算術平均アジアン・コール（観測は t_1..t_n、t_0 は含めない）。"""
    paths = gbm_paths(key, S, T, r, sigma, n_obs, n_paths)[1:]  # t_0 を除く
    discount = jnp.exp(-r * T)

    arith = jnp.mean(paths, axis=0)
    payoff = discount * jnp.maximum(arith - K, 0.0)
    if not control_variate:
        return mc_estimate(payoff)

    geo = jnp.exp(jnp.mean(jnp.log(paths), axis=0))
    x = discount * jnp.maximum(geo - K, 0.0)
    x_mean = geometric_asian_call(S, K, T, r, sigma, n_obs)  # x の期待値（解析解）

    x_c = x - jnp.mean(x)
    beta = jax.lax.stop_gradient(jnp.sum((payoff - jnp.mean(payoff)) * x_c) / jnp.sum(x_c**2))
    return mc_estimate(payoff - beta * (x - x_mean))
