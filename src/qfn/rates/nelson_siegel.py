"""Nelson–Siegel のイールドカーブ（連続複利のゼロ金利）。

    y(τ) = β0 + β1 L1(λτ) + β2 L2(λτ)
    L1(x) = (1 - e^{-x}) / x
    L2(x) = L1(x) - e^{-x}

- β0: 水準（level）。τ → ∞ で y → β0
- β1: 傾き（slope）。τ → 0 で y → β0 + β1（短期金利）
- β2: 曲率（curvature）。中期にこぶを作る
- λ : こぶの位置を決める。L2 は τ = 1.79/λ 付近で最大になる

瞬間フォワードレート f(τ) は d/dτ [τ y(τ)] で、自動微分でも求まる。
"""

from typing import NamedTuple

import jax.numpy as jnp


class NSParams(NamedTuple):
    beta0: float
    beta1: float
    beta2: float
    lam: float


def _l1(x):
    """(1 - e^{-x}) / x。x = 0 では極限値 1。

    `jnp.where` は選ばれなかった側の値も計算するので、x = 0 で 0/0 = NaN が出ると
    微分（勾配）が NaN に汚染される。分母を先に安全な値に置き換える（double-where の技法）。
    """
    small = jnp.abs(x) < 1e-8
    x_safe = jnp.where(small, 1.0, x)
    return jnp.where(small, 1.0 - 0.5 * x, -jnp.expm1(-x_safe) / x_safe)


def ns_loadings(tau, lam):
    """3つのファクターの負荷 (1, L1, L2) を返す。形は [..., 3]。"""
    x = lam * tau
    l1 = _l1(x)
    l2 = l1 - jnp.exp(-x)
    return jnp.stack([jnp.ones_like(l1), l1, l2], axis=-1)


def ns_yield(tau, beta0, beta1, beta2, lam):
    """満期 τ（年）のゼロ金利（連続複利）。"""
    betas = jnp.stack([jnp.asarray(beta0), jnp.asarray(beta1), jnp.asarray(beta2)], axis=-1)
    return jnp.sum(ns_loadings(tau, lam) * betas, axis=-1)


def ns_forward(tau, beta0, beta1, beta2, lam):
    """瞬間フォワードレートの解析式 f(τ) = β0 + β1 e^{-λτ} + β2 λτ e^{-λτ}。"""
    x = lam * tau
    return beta0 + beta1 * jnp.exp(-x) + beta2 * x * jnp.exp(-x)


def discount_factor(tau, beta0, beta1, beta2, lam):
    """割引係数 P(τ) = exp(-y(τ) τ)。"""
    return jnp.exp(-ns_yield(tau, beta0, beta1, beta2, lam) * tau)
