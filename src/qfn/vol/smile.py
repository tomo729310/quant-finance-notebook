"""ボラティリティ・スマイルと、学習用の合成データ。

実際の市場では、行使価格ごとに IV が異なる（スマイル / スキュー）。
ここでは log σ をフォワード・ログ・マネーネス m = ln(K / F) の2次式で表す。

    log σ(m) = atm_log_vol + skew * m + curvature * m^2

- atm_log_vol: ATM（m = 0）での log σ
- skew       : 傾き。株式では負（OTM プットの IV が高い）が典型
- curvature  : 曲率。正ならスマイル（両端が高い）
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from qfn.pricing.black_scholes import bs_call


class SmileParams(NamedTuple):
    atm_log_vol: float
    skew: float
    curvature: float


def forward_log_moneyness(S, K, T, r):
    """フォワード・ログ・マネーネス m = ln(K / F)、F = S e^{rT}。"""
    return jnp.log(K / S) - r * T


def log_quadratic_smile(m, atm_log_vol, skew, curvature):
    """log σ を m の2次式とするスマイル。σ を返す。"""
    return jnp.exp(atm_log_vol + skew * m + curvature * m**2)


def make_quotes(
    key,
    S,
    strikes,
    T,
    r,
    params: SmileParams,
    noise_sd,
    n_quotes: int = 1,
    deviation_sd: float = 0.0,
):
    """合成データ: 真のスマイルから気配値（コール価格）を作る。

    1. 真の σ_i = スマイル(m_i) × exp(deviation_sd × ε_i)
       （deviation_sd > 0 なら、行使価格ごとにスマイルの式から少しずれる）
    2. 真の価格 = BS(σ_i)
    3. 気配値 = 真の価格 + noise_sd × ε  を、行使価格ごとに n_quotes 個作る

    戻り値: (気配値 [n_quotes, n_strikes], 真の σ [n_strikes], 真の価格 [n_strikes])
    """
    strikes = jnp.asarray(strikes, dtype=jnp.result_type(float))
    dev_key, noise_key = jax.random.split(key)

    m = forward_log_moneyness(S, strikes, T, r)
    deviation = deviation_sd * jax.random.normal(dev_key, strikes.shape)
    true_sigma = log_quadratic_smile(m, *params) * jnp.exp(deviation)
    true_price = bs_call(S, strikes, T, r, true_sigma)

    noise = noise_sd * jax.random.normal(noise_key, (n_quotes, *strikes.shape))
    return true_price + noise, true_sigma, true_price
