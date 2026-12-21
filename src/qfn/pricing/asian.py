"""幾何平均アジアン・コールの解析解（離散観測）。

観測時点 t_i = i Δt（i = 1..n、Δt = T/n）での価格の幾何平均
    G = (S_{t_1} S_{t_2} ... S_{t_n})^{1/n}
は、GBM の下で対数正規分布に従うので、BS式と同じ形で価格が求まる。

    ln G ~ Normal(μ_G, σ_G²)
    μ_G  = ln S + (r - σ²/2) Δt (n + 1) / 2
    σ_G² = σ² Δt (n + 1)(2n + 1) / (6n)

算術平均アジアンには解析解がないが、幾何平均とは強く相関するので、
モンテカルロ法の制御変量として使える（qfn.mc.asian を参照）。
n = 1 のときは G = S_T となり、通常の BS式に一致する。
"""

import jax.numpy as jnp
from jax.scipy.stats import norm


def geometric_asian_call(S, K, T, r, sigma, n_obs):
    """幾何平均アジアン・コールの価格。n_obs は観測回数。"""
    dt = T / n_obs
    mu = jnp.log(S) + (r - 0.5 * sigma**2) * dt * (n_obs + 1) / 2.0
    var = sigma**2 * dt * (n_obs + 1) * (2 * n_obs + 1) / (6.0 * n_obs)
    sd = jnp.sqrt(var)

    d1 = (mu - jnp.log(K) + var) / sd
    d2 = d1 - sd
    forward_g = jnp.exp(mu + 0.5 * var)  # E[G]
    return jnp.exp(-r * T) * (forward_g * norm.cdf(d1) - K * norm.cdf(d2))
