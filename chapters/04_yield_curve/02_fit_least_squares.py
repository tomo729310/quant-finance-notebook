# %% [markdown]
# # 04-02 Nelson–Siegel 曲線を最小二乗法で当てはめる
#
# 観測された（ノイズを含む）ゼロ金利に、NS 曲線を当てはめる。
#
# 学ぶこと
# - λ を固定すると β は線形回帰で解ける → λ を格子で探す「プロファイル法」（`vmap`）
# - `jax.scipy.optimize.minimize`（BFGS）で全パラメータを勾配法で最適化する
#   - λ > 0 を保つため log λ を最適化する（変数変換）
#   - パラメータと損失のスケールをそろえないと、BFGS がうまく進まない
#   - 初期値を複数用意して `vmap` で並列に解く（マルチスタート）。局所解を避けるため
#
# 実装は `src/qfn/rates/fit.py`。
#
# 実行（リポジトリのルートで）: `uv run chapters/04_yield_curve/02_fit_least_squares.py`

# %%
import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import matplotlib.pyplot as plt
from jax.scipy.optimize import minimize

from qfn.rates import NSParams, fit_ns_bfgs, fit_ns_profile, ns_yield
from qfn.utils import save_and_show

# %% [markdown]
# ## 合成データ
# 真の曲線（こぶのある右上がり）のゼロ金利に、標準偏差 3bp のノイズを加える。

# %%
TRUE = NSParams(beta0=0.04, beta1=-0.025, beta2=0.02, lam=0.6)
TAU = jnp.array([0.25, 0.5, 1, 2, 3, 4, 5, 7, 10, 15, 20, 30], dtype=float)
NOISE_BP = 3.0

key = jax.random.PRNGKey(0)
y_obs = ns_yield(TAU, *TRUE) + NOISE_BP * 1e-4 * jax.random.normal(key, TAU.shape)

# %% [markdown]
# ## 方法1: プロファイル法
# λ の格子（300点）それぞれで β を最小二乗で解き、残差平方和が最小の λ を選ぶ。

# %%
lam_grid = jnp.linspace(0.05, 3.0, 300)
profile = fit_ns_profile(TAU, y_obs, lam_grid)
print("プロファイル法:", {k: round(float(v), 4) for k, v in profile.params._asdict().items()})

# %% [markdown]
# ## 方法2: BFGS（勾配法）
# ### まず、よくある失敗: スケールがそろっていない
# 金利の単位のまま残差平方和を最小化すると、損失が 1e-6 程度と小さいため、
# 勾配も小さく、BFGS は「もう収束した」と判断してすぐ止まってしまう。


# %%
def to_params(x):
    return NSParams(x[0], x[1], x[2], jnp.exp(x[3]))


def loss_raw(x):
    return jnp.sum((y_obs - ns_yield(TAU, *to_params(x))) ** 2)


x0 = jnp.array([0.03, 0.0, 0.0, jnp.log(1.0)])
naive = minimize(loss_raw, x0, method="BFGS")
print(
    f"\n金利の単位のまま: 反復 {int(naive.nit)} 回で停止、λ = {jnp.exp(naive.x[3]):.3f}（真値 {TRUE.lam}）"
)

# %% [markdown]
# ### スケールをそろえて、マルチスタートで解く
# `fit_ns_bfgs` は β も残差も % 単位にして、どちらも 1 程度の大きさにしてから最適化する。
# （損失だけを大きくしても、β（0.01 程度）と log λ（1 程度）の大きさが違いすぎて、
# 直線探索が失敗しやすい。演習3で確かめる）
#
# 初期値の λ を 5通り用意し、`vmap` で並列に BFGS を走らせる。
# λ について損失は凸ではないので、初期値によっては別の局所解に止まる。

# %%
lam0 = jnp.array([0.05, 0.2, 0.6, 1.5, 5.0])
n_start = lam0.shape[0]
init = NSParams(jnp.full(n_start, 0.03), jnp.zeros(n_start), jnp.zeros(n_start), lam0)
best, sse_bp = fit_ns_bfgs(TAU, y_obs, init)
for l0, s in zip(lam0, sse_bp, strict=True):
    print(f"  初期値 λ = {l0:<5}→ 残差平方和 {s:8.2f} bp²")
print("BFGS（最良）:", {k: round(float(v), 4) for k, v in best._asdict().items()})
print("真値        :", TRUE._asdict())

rmse_bp = jnp.sqrt(jnp.mean((ns_yield(TAU, *best) - y_obs) ** 2)) * 1e4
print(f"当てはめの RMSE: {rmse_bp:.2f} bp（ノイズの標準偏差 {NOISE_BP} bp）")

# %% [markdown]
# ## 図: プロファイルと当てはめた曲線
# 残差平方和は λ について平らな谷になっていて、λ は β ほどはっきりとは決まらない。

# %%
tau_fine = jnp.linspace(0.1, 30, 300)
fig, (ax_prof, ax_fit) = plt.subplots(1, 2, figsize=(11, 4))
ax_prof.plot(lam_grid, profile.sse * 1e8)
ax_prof.axvline(TRUE.lam, color="k", ls="--", label="true λ")
ax_prof.axvline(float(profile.params.lam), color="C1", ls=":", label="best λ")
ax_prof.set_yscale("log")
ax_prof.set_xlabel("λ")
ax_prof.set_ylabel("SSE (bp²)")
ax_prof.set_title("Profile of SSE over λ")
ax_prof.legend()

ax_fit.plot(TAU, 100 * y_obs, "o", label="observed")
ax_fit.plot(tau_fine, 100 * ns_yield(tau_fine, *TRUE), "k--", label="true")
ax_fit.plot(tau_fine, 100 * ns_yield(tau_fine, *best), label="BFGS fit")
ax_fit.set_xlabel("Maturity τ (years)")
ax_fit.set_ylabel("Zero rate (%)")
ax_fit.set_title("Fitted Nelson–Siegel curve")
ax_fit.legend()
fig.tight_layout()
save_and_show(fig, "04-02_fit")

# %% [markdown]
# ## 演習
# 1. `NOISE_BP` を 10 に増やし、λ の推定値と、プロファイルの谷の形がどう変わるか見る。
# 2. 観測の満期から 15年・20年・30年を外すと、長期側の曲線がどう変わるか見る（外挿の不安定さ）。
#    04-04 のベイズ推定では、この不確実性を帯として見られる。
# 3. `fit_ns_bfgs` の β を % 単位にせず、残差だけを bp 単位にした版に書き換え、
#    初期値ごとの結果（`minimize` の戻り値の `status`）を比べる。
