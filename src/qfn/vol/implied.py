"""ニュートン法によるインプライド・ボラティリティ（IV）。

JAX で学ぶ点
- ベガ（∂C/∂σ）は `jax.grad` で求めるので、解析式を書かなくてよい
- 反復は Python の for ではなく `jax.lax.while_loop` で書く
  → `jit` でコンパイルでき、`vmap` で多数の行使価格をまとめて解ける
- 収束したかどうかも配列として返し、失敗を呼び出し側で扱えるようにする
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from qfn.pricing.black_scholes import bs_call

# σ がこの範囲の外に出ないようにクリップする（発散の防止）
SIGMA_MIN = 1e-6
SIGMA_MAX = 5.0


class NewtonResult(NamedTuple):
    """ニュートン法の結果。NamedTuple は pytree なので vmap / jit でそのまま返せる。"""

    sigma: jax.Array  # 推定した IV
    n_iter: jax.Array  # 反復回数
    converged: jax.Array  # 価格の誤差が許容範囲に入ったか


def manaster_koehler_guess(S, K, T, r):
    """Manaster–Koehler の初期値 σ0 = sqrt(2 |ln(S/K) + rT| / T)。

    コール価格を σ の関数として見たときの変曲点で、ここから始めると
    ニュートン法が単調に収束することが知られている。
    フォワードで ATM のときは 0 になるので、小さな下限を設ける。
    """
    return jnp.maximum(jnp.sqrt(2.0 * jnp.abs(jnp.log(S / K) + r * T) / T), 0.05)


def _default_tol():
    # 倍精度なら厳しく、単精度なら緩める
    return 1e-10 if jax.config.read("jax_enable_x64") else 1e-4


def implied_vol_newton(price, S, K, T, r, sigma0=None, tol=None, max_iter=50) -> NewtonResult:
    """コールの市場価格 `price` から IV をニュートン法で求める。

    σ_{n+1} = σ_n - (C(σ_n) - price) / vega(σ_n)

    `jax.vmap` で複数の価格・行使価格をまとめて解ける。
    価格が無裁定の範囲（S - K e^{-rT} < price < S）の外にあると解がないので、
    `converged` が False になる。
    """
    tol = _default_tol() if tol is None else tol
    sigma0 = manaster_koehler_guess(S, K, T, r) if sigma0 is None else sigma0

    vega_fn = jax.grad(bs_call, argnums=4)

    def residual(sigma):
        return bs_call(S, K, T, r, sigma) - price

    def cond(state):
        sigma, n_iter = state
        return (jnp.abs(residual(sigma)) > tol) & (n_iter < max_iter)

    def body(state):
        sigma, n_iter = state
        vega = jnp.maximum(vega_fn(S, K, T, r, sigma), 1e-12)
        sigma = jnp.clip(sigma - residual(sigma) / vega, SIGMA_MIN, SIGMA_MAX)
        return sigma, n_iter + 1

    init = (jnp.asarray(sigma0, dtype=jnp.result_type(float)), jnp.asarray(0))
    sigma, n_iter = jax.lax.while_loop(cond, body, init)
    converged = jnp.abs(residual(sigma)) <= tol
    return NewtonResult(sigma=sigma, n_iter=n_iter, converged=converged)
