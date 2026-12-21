"""Nelson–Siegel 曲線の最小二乗フィット。

NS は λ を固定すると β について線形なので、β は最小二乗法で閉じた形で求まる。
λ についてだけ非線形なので、次の2通りの解き方がある。

1. プロファイル法: λ の格子ごとに β を最小二乗で解き、誤差最小の λ を選ぶ（`vmap` で一括）
2. 勾配法: 4つのパラメータ全部を BFGS で最適化する。λ > 0 を保つため log λ で最適化し、
   局所解を避けるため初期値を複数用意して `vmap` で並列に解く（マルチスタート）

勾配法では、パラメータと損失のスケールをそろえることが大切。
金利の単位（0.04 など）のまま最適化すると、損失が 1e-6 程度と小さすぎて
BFGS の収束判定（勾配の大きさ < 1e-5）を最初から満たして止まってしまう。
損失だけを大きくしても、β（0.01 程度）と log λ（1 程度）の大きさが違いすぎると、
直線探索が失敗しやすい。そこで β も残差も % 単位にして、どちらも 1 程度の大きさにする。
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.scipy.optimize import minimize

from qfn.rates.nelson_siegel import NSParams, ns_loadings, ns_yield


class ProfileResult(NamedTuple):
    params: NSParams  # 最良の λ でのパラメータ
    lam_grid: jax.Array  # 調べた λ
    sse: jax.Array  # λ ごとの残差平方和


def ols_betas(tau, y, lam):
    """λ を固定して β = (β0, β1, β2) を最小二乗で求める。"""
    X = ns_loadings(tau, lam)
    betas, *_ = jnp.linalg.lstsq(X, y)
    return betas


def _sse_for_lam(tau, y, lam):
    resid = y - ns_loadings(tau, lam) @ ols_betas(tau, y, lam)
    return jnp.sum(resid**2)


def fit_ns_profile(tau, y, lam_grid) -> ProfileResult:
    """プロファイル法。λ の格子ごとの残差平方和も返す（図にして形を見るため）。"""
    sse = jax.vmap(_sse_for_lam, in_axes=(None, None, 0))(tau, y, lam_grid)
    best_lam = lam_grid[jnp.argmin(sse)]
    b0, b1, b2 = ols_betas(tau, y, best_lam)
    return ProfileResult(NSParams(b0, b1, b2, best_lam), lam_grid, sse)


PCT = 100.0  # 金利 0.04 = 4%


def _to_unconstrained(params: NSParams):
    """最適化に使う変数: β は % 単位、λ は log をとる。"""
    return jnp.array(
        [params.beta0 * PCT, params.beta1 * PCT, params.beta2 * PCT, jnp.log(params.lam)]
    )


def _to_params(x) -> NSParams:
    return NSParams(x[0] / PCT, x[1] / PCT, x[2] / PCT, jnp.exp(x[3]))


def fit_ns_bfgs(tau, y, initial_params: NSParams):
    """勾配法（BFGS）のマルチスタート。

    `initial_params` の各要素は同じ長さの配列で、初期値の候補を並べたもの。
    戻り値: (最良のパラメータ, 各初期値からの最終的な残差平方和 [bp²])
    """

    def loss(x):
        resid_pct = (y - ns_yield(tau, *_to_params(x))) * PCT
        return jnp.sum(resid_pct**2)

    x0 = jax.vmap(_to_unconstrained)(initial_params)
    results = jax.vmap(lambda x: minimize(loss, x, method="BFGS"))(x0)
    best = jnp.argmin(results.fun)
    sse_bp = results.fun * (1e4 / PCT) ** 2
    return _to_params(results.x[best]), sse_bp
