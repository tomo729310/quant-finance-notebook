"""利付債の価格。

簡単のため、評価日は利払日で経過利子はなく、満期は利払間隔の整数倍とする。

満期の異なる債券はキャッシュフローの本数が違うので、そのままでは1つの配列に並べられない。
最大本数に合わせてゼロで埋め（パディング）、マスクで無効な分を消す。
こうすると全債券の価格を `vmap` や配列演算で一度に計算できる。
"""

from typing import NamedTuple

import jax.numpy as jnp

from qfn.rates.nelson_siegel import ns_yield


class BondSchedule(NamedTuple):
    """債券のキャッシュフロー表（パディング済み）。形はどちらも [n_bonds, n_max]。"""

    times: jnp.ndarray  # 支払時点（年）。無効な行は 1.0 で埋める（計算を安全にするため）
    amounts: jnp.ndarray  # 支払額（額面 100）。無効な行は 0


def bond_schedule(coupons, maturities, freq=2, face=100.0) -> BondSchedule:
    """年率クーポン `coupons` と満期 `maturities`（年）から、キャッシュフロー表を作る。

    numpy の配列か Python のリストを想定（形が値で決まるため、jit の外で作る）。
    """
    coupons = jnp.atleast_1d(jnp.asarray(coupons, dtype=jnp.result_type(float)))
    maturities = jnp.atleast_1d(jnp.asarray(maturities, dtype=jnp.result_type(float)))
    n_pay = jnp.round(maturities * freq).astype(int)
    n_max = int(n_pay.max())

    k = jnp.arange(n_max)  # 満期から k 回前の支払
    times = maturities[:, None] - k[None, :] / freq
    valid = k[None, :] < n_pay[:, None]

    amounts = jnp.where(valid, face * coupons[:, None] / freq, 0.0)
    amounts = amounts.at[:, 0].add(face)  # 満期に元本
    return BondSchedule(times=jnp.where(valid, times, 1.0), amounts=amounts)


def bond_price(schedule: BondSchedule, beta0, beta1, beta2, lam, shift=0.0):
    """NS 曲線で割り引いた債券価格。`shift` は全期間の金利に足す平行移動（デュレーション用）。"""
    y = ns_yield(schedule.times, beta0, beta1, beta2, lam) + shift
    return jnp.sum(schedule.amounts * jnp.exp(-y * schedule.times), axis=-1)
