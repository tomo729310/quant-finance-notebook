# %% [markdown]
# # 03-02 ヨーロピアン・コールのモンテカルロ法と、分散を減らす手法
#
# BS式という正解があるヨーロピアン・コールで、モンテカルロ法の性質を確かめる。
#
# 学ぶこと
# - モンテカルロ法の誤差は 1/√N でしか減らない（精度を10倍にするには100倍のパスが必要）
# - 標準誤差で「どれくらい信頼できるか」を示す
# - 分散を減らす手法
#   - 対称変量法（antithetic）: Z と -Z を対にして揺らぎを打ち消す
#   - 制御変量法（control variate）: 期待値がわかっている量（割引した S_T、期待値は S）
#     との相関を使って揺らぎを取り除く
#
# 実装は `src/qfn/mc/european.py`。
#
# 実行（リポジトリのルートで）: `uv run chapters/03_monte_carlo/02_european_variance_reduction.py`

# %%
import jax

jax.config.update("jax_enable_x64", True)

import matplotlib.pyplot as plt
import numpy as np

from qfn.mc import mc_european_call
from qfn.pricing import bs_call
from qfn.utils import benchmark, save_and_show

S, K, T, R, SIGMA = 100.0, 105.0, 1.0, 0.03, 0.25
exact = float(bs_call(S, K, T, R, SIGMA))
print(f"BS式の価格（正解）: {exact:.5f}")

METHODS = ["plain", "antithetic", "control"]

# %% [markdown]
# ## パス数と誤差の関係
# パス数ごとに鍵を変えて計算し、誤差と標準誤差を記録する。

# %%
path_counts = [10**k for k in range(2, 7)]
key = jax.random.PRNGKey(0)
results = {m: [] for m in METHODS}
for n in path_counts:
    key, sub = jax.random.split(key)
    for m in METHODS:
        results[m].append(mc_european_call(sub, S, K, T, R, SIGMA, n, method=m))

print(f"\n{'パス数':>10}" + "".join(f"{m:>24}" for m in METHODS))
for i, n in enumerate(path_counts):
    row = "".join(
        f"{float(results[m][i].price):>13.4f} ± {1.96 * float(results[m][i].stderr):<8.4f}"
        for m in METHODS
    )
    print(f"{n:>10,}{row}")

# %% [markdown]
# ## 分散がどれだけ減ったか
# 標準誤差の2乗（分散）の比は「同じ精度を出すのに何分の1のパスで済むか」を表す。

# %%
n = path_counts[-1]
se = {m: float(results[m][-1].stderr) for m in METHODS}
for m in METHODS[1:]:
    print(f"{m:<11}: 分散は plain の 1/{(se['plain'] / se[m]) ** 2:.1f}")

print()
for m in METHODS:
    t = benchmark(mc_european_call, key, S, K, T, R, SIGMA, n, method=m)
    print(f"{m:<11}: {n:,} パスで {t}")

# %% [markdown]
# ## 図: 誤差は 1/√N で減る

# %%
fig, ax = plt.subplots(figsize=(7, 5))
for m, marker in zip(METHODS, "osd", strict=True):
    err = [abs(float(r.price) - exact) for r in results[m]]
    se_m = [float(r.stderr) for r in results[m]]
    (line,) = ax.loglog(path_counts, se_m, marker=marker, label=f"{m}: stderr")
    ax.loglog(
        path_counts,
        err,
        marker=marker,
        ls=":",
        color=line.get_color(),
        alpha=0.6,
        label=f"{m}: |error|",
    )
ref = se["plain"] * np.sqrt(path_counts[-1] / np.array(path_counts))
ax.loglog(path_counts, ref, "k--", lw=1, label="1/sqrt(N)")
ax.set_xlabel("Number of paths N")
ax.set_ylabel("Error")
ax.set_title("Monte Carlo convergence (European call)")
ax.grid(True, which="both", alpha=0.3)
ax.legend(fontsize=8)
save_and_show(fig, "03-02_convergence")

# %% [markdown]
# ## 演習
# 1. 行使価格を 60（深い ITM）や 160（深い OTM）に変えると、制御変量法の効果がどう変わるか見る。
#    S_T とペイオフの相関の強さと関係づけて考える。
# 2. 対称変量法で、対ごとに平均せずに全パスをそのまま `mc_estimate` に渡すと、
#    標準誤差がどう計算されてしまうか確かめる（独立でない標本を独立とみなす誤り）。
# 3. 対称変量法と制御変量法を両方使う版を書く。
