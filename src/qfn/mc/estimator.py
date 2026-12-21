"""モンテカルロ推定量と標準誤差。"""

from typing import NamedTuple

import jax
import jax.numpy as jnp


class MCResult(NamedTuple):
    """モンテカルロ法の結果。

    price  : 推定値（標本平均）
    stderr : 標準誤差（標本標準偏差 / √n）。真値は約95%の確率で price ± 1.96 stderr に入る
    """

    price: jax.Array
    stderr: jax.Array


def mc_estimate(samples) -> MCResult:
    """独立な標本から、平均と標準誤差を求める。

    標本は互いに独立である必要がある。対称変量法のように対になった標本は、
    先に対ごとの平均をとってから渡す（qfn.mc.european を参照）。
    """
    n = samples.shape[0]
    return MCResult(price=jnp.mean(samples), stderr=jnp.std(samples, ddof=1) / jnp.sqrt(n))
