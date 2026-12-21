"""ブラック・ショールズ（配当なし・ヨーロピアン）の価格とグリークス。

すべて副作用のない純粋関数として書いているので、
`jax.grad` / `jax.vmap` / `jax.jit` を自由に組み合わせられる。

引数の並びは全関数で共通: (S, K, T, r, sigma)
    S     : 原資産価格
    K     : 行使価格
    T     : 残存期間（年）
    r     : 無リスク金利（連続複利）
    sigma : ボラティリティ（年率）

解析的なグリークス（bs_call_delta など）は、自動微分の結果を
答え合わせするためのもの（tests/test_black_scholes.py を参照）。
"""

import jax.numpy as jnp
from jax.scipy.stats import norm


def bs_d1_d2(S, K, T, r, sigma):
    """d1, d2 を返す。"""
    sqrt_t = jnp.sqrt(T)
    d1 = (jnp.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t
    return d1, d2


def bs_call(S, K, T, r, sigma):
    """コールの価格。"""
    d1, d2 = bs_d1_d2(S, K, T, r, sigma)
    return S * norm.cdf(d1) - K * jnp.exp(-r * T) * norm.cdf(d2)


def bs_put(S, K, T, r, sigma):
    """プットの価格。"""
    d1, d2 = bs_d1_d2(S, K, T, r, sigma)
    return K * jnp.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)


# --- 解析的なグリークス（自動微分の答え合わせ用） ---


def bs_call_delta(S, K, T, r, sigma):
    """コールのデルタ ∂C/∂S = N(d1)。"""
    d1, _ = bs_d1_d2(S, K, T, r, sigma)
    return norm.cdf(d1)


def bs_put_delta(S, K, T, r, sigma):
    """プットのデルタ ∂P/∂S = N(d1) - 1。"""
    d1, _ = bs_d1_d2(S, K, T, r, sigma)
    return norm.cdf(d1) - 1.0


def bs_gamma(S, K, T, r, sigma):
    """ガンマ ∂²C/∂S²（コール・プット共通）。"""
    d1, _ = bs_d1_d2(S, K, T, r, sigma)
    return norm.pdf(d1) / (S * sigma * jnp.sqrt(T))


def bs_vega(S, K, T, r, sigma):
    """ベガ ∂C/∂σ（コール・プット共通）。"""
    d1, _ = bs_d1_d2(S, K, T, r, sigma)
    return S * norm.pdf(d1) * jnp.sqrt(T)


def bs_call_theta(S, K, T, r, sigma):
    """コールのセータ ∂C/∂t（時間の経過による変化。∂C/∂T の符号を反転したもの）。"""
    d1, d2 = bs_d1_d2(S, K, T, r, sigma)
    return -S * norm.pdf(d1) * sigma / (2.0 * jnp.sqrt(T)) - r * K * jnp.exp(-r * T) * norm.cdf(d2)


def bs_call_rho(S, K, T, r, sigma):
    """コールのロー ∂C/∂r。"""
    _, d2 = bs_d1_d2(S, K, T, r, sigma)
    return K * T * jnp.exp(-r * T) * norm.cdf(d2)
