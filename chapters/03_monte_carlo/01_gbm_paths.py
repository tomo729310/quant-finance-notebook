# %% [markdown]
# # 03-01 幾何ブラウン運動の価格パスを作る
#
# リスク中立測度の下で、株価は幾何ブラウン運動（GBM）に従うとする。
#
#     ln S_{t+Δt} = ln S_t + (r - σ²/2) Δt + σ √Δt Z,  Z ~ Normal(0, 1)
#
# 学ぶこと
# - JAX の乱数: 鍵（key）を `split` して使い回さない
# - `jax.lax.scan` で時間方向のループを書く
# - 生成したパスが理論どおりか確かめる（満期の分布、割引価格の期待値）
#
# 実装は `src/qfn/mc/gbm.py`。
#
# 実行（リポジトリのルートで）: `uv run chapters/03_monte_carlo/01_gbm_paths.py`

# %%
import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import lognorm

from qfn.mc import gbm_paths, mc_estimate
from qfn.utils import benchmark, save_and_show

S0, T, R, SIGMA = 100.0, 1.0, 0.03, 0.25
N_STEPS, N_PATHS = 252, 20_000  # 1年 = 252 営業日

# %% [markdown]
# ## JAX の乱数
# NumPy の乱数は内部に状態を持ち、呼ぶたびに違う値が出る。
# JAX の乱数は状態を持たず、同じ鍵からは必ず同じ値が出る。
# 新しい乱数が欲しいときは `split` で鍵を分ける。

# %%
key = jax.random.PRNGKey(0)
print("同じ鍵で2回:", jax.random.normal(key, (3,)), jax.random.normal(key, (3,)))
key, sub = jax.random.split(key)
print("split した鍵:", jax.random.normal(sub, (3,)))

# %% [markdown]
# ## lax.scan で価格パスを作る
# scan は「状態（各パスの ln S）を1時点ずつ進め、各時点の値を積み上げる」ループ。
#
# ```python
# def step(log_s, z_t):
#     log_s = log_s + drift + vol * z_t
#     return log_s, log_s       # (次の状態, この時点の出力)
#
# _, log_path = jax.lax.scan(step, log_s0, z)   # z の形: [n_steps, n_paths]
# ```

# %%
key, path_key = jax.random.split(key)
paths = gbm_paths(path_key, S0, T, R, SIGMA, N_STEPS, N_PATHS)
print(f"パスの形: {paths.shape}（時点数, パス数）")
print(f"生成時間: {benchmark(gbm_paths, path_key, S0, T, R, SIGMA, N_STEPS, N_PATHS)}")

# %% [markdown]
# ## 理論どおりか確かめる
# 1. 割引した価格 e^{-rt} S_t の期待値は、どの時点でも S0（マルチンゲール）
# 2. S_T は対数正規分布: ln S_T ~ Normal(ln S0 + (r - σ²/2)T, σ²T)

# %%
times = jnp.linspace(0.0, T, N_STEPS + 1)
discounted = jnp.exp(-R * times)[:, None] * paths
checks = [mc_estimate(discounted[i]) for i in (63, 126, 252)]
for t_idx, res in zip((63, 126, 252), checks, strict=True):
    print(
        f"t = {float(times[t_idx]):.2f}: E[e^(-rt) S_t] = {res.price:.3f} ± {1.96 * res.stderr:.3f}（理論値 {S0}）"
    )

# %%
fig, (ax_paths, ax_hist) = plt.subplots(1, 2, figsize=(11, 4))
ax_paths.plot(times, paths[:, :50], lw=0.7, alpha=0.7)
ax_paths.plot(times, S0 * jnp.exp(R * times), "k--", lw=2, label="E[S_t] = S0 e^{rt}")
ax_paths.set_xlabel("t (years)")
ax_paths.set_ylabel("S_t")
ax_paths.set_title("50 simulated GBM paths")
ax_paths.legend()

s_t = np.asarray(paths[-1])
grid = np.linspace(s_t.min(), np.percentile(s_t, 99.5), 300)
scale = S0 * np.exp((R - 0.5 * SIGMA**2) * T)
ax_hist.hist(s_t, bins=100, density=True, alpha=0.6, label="simulated S_T")
ax_hist.plot(
    grid, lognorm.pdf(grid, s=SIGMA * np.sqrt(T), scale=scale), "k", label="lognormal (theory)"
)
ax_hist.set_xlabel("S_T")
ax_hist.set_title("Terminal distribution")
ax_hist.legend()
fig.tight_layout()
save_and_show(fig, "03-01_gbm_paths")

# %% [markdown]
# ## 演習
# 1. GBM は増分が独立なので、scan を使わず `jnp.cumsum` でも書ける。
#    cumsum 版を書いて、結果が一致するか、どちらが速いかを比べる。
#    （scan は Heston モデルのように、次の時点が前の状態に複雑に依存するときに必要になる）
# 2. 同じ鍵で `N_PATHS` だけ変えると、最初のパスは同じになるか確かめる。
