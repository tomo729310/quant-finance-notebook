"""ヨーロピアン・コールのモンテカルロ法と、分散を減らす手法。

method
- "plain"     : そのまま平均する
- "antithetic": 対称変量法。Z と -Z の対で揺らぎを打ち消す
- "control"   : 制御変量法。期待値がわかっている量（割引した S_T、期待値は S）との
                相関を使って揺らぎを取り除く

どの方法も、鍵 key を固定すれば S や σ について微分できる（パスごとの微分、pathwise）。
"""

from functools import partial

import jax
import jax.numpy as jnp

from qfn.mc.estimator import MCResult, mc_estimate
from qfn.mc.gbm import gbm_terminal

METHODS = ("plain", "antithetic", "control")


@partial(jax.jit, static_argnames=("n_paths", "method"))
def mc_european_call(key, S, K, T, r, sigma, n_paths, method="plain") -> MCResult:
    """ヨーロピアン・コールの価格をモンテカルロ法で求める。"""
    if method not in METHODS:
        raise ValueError(f"method は {METHODS} のいずれか: {method!r}")

    s_t = gbm_terminal(key, S, T, r, sigma, n_paths, antithetic=(method == "antithetic"))
    discount = jnp.exp(-r * T)
    payoff = discount * jnp.maximum(s_t - K, 0.0)

    if method == "antithetic":
        # Z と -Z の結果は独立ではないので、対ごとに平均してから標準誤差を求める
        half = n_paths // 2
        return mc_estimate(0.5 * (payoff[:half] + payoff[half:]))

    if method == "control":
        # 制御変量 X = e^{-rT} S_T、E[X] = S（割引した価格はマルチンゲール）
        x = discount * s_t
        x_c = x - jnp.mean(x)
        beta = jnp.sum((payoff - jnp.mean(payoff)) * x_c) / jnp.sum(x_c**2)
        # beta は同じ標本から推定するので、微分は beta を定数とみなして流さない
        beta = jax.lax.stop_gradient(beta)
        return mc_estimate(payoff - beta * (x - S))

    return mc_estimate(payoff)
