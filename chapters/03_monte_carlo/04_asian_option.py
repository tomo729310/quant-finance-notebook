# %% [markdown]
# # 03-04 アジアン・オプションと制御変量法
#
# 算術平均アジアン・コールのペイオフは max(A - K, 0)、A は観測時点の価格の算術平均。
# 解析解がないので、モンテカルロ法が本領を発揮する例。
#
# 学ぶこと
# - 経路に依存するペイオフを、`gbm_paths`（lax.scan）で作ったパスから計算する
# - 幾何平均アジアン（解析解あり）を制御変量にして、分散を大きく減らす
# - 経路依存オプションのグリークスも `jax.grad` で求まる
#
# 実装は `src/qfn/mc/asian.py`（MC）と `src/qfn/pricing/asian.py`（幾何平均の解析解）。
#
# 実行（リポジトリのルートで）: `uv run chapters/03_monte_carlo/04_asian_option.py`

# %%
import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from qfn.mc import gbm_paths, mc_asian_call
from qfn.pricing import bs_call, geometric_asian_call
from qfn.utils import save_and_show

S, K, T, R, SIGMA = 100.0, 100.0, 1.0, 0.03, 0.25
N_OBS = 12  # 毎月観測
N_PATHS = 100_000
key = jax.random.PRNGKey(0)

# %% [markdown]
# ## 算術平均と幾何平均はどれくらい似ているか
# 同じパスから両方のペイオフを計算し、散布図にする。相関が強いほど制御変量の効果が大きい。

# %%
paths = gbm_paths(key, S, T, R, SIGMA, N_OBS, 5_000)[1:]
disc = jnp.exp(-R * T)
arith_payoff = disc * jnp.maximum(paths.mean(axis=0) - K, 0.0)
geo_payoff = disc * jnp.maximum(jnp.exp(jnp.log(paths).mean(axis=0)) - K, 0.0)
corr = np.corrcoef(np.asarray(arith_payoff), np.asarray(geo_payoff))[0, 1]
print(f"算術平均と幾何平均のペイオフの相関: {corr:.5f}")

# %% [markdown]
# ## 価格を比べる

# %%
plain = mc_asian_call(key, S, K, T, R, SIGMA, N_OBS, N_PATHS, control_variate=False)
cv = mc_asian_call(key, S, K, T, R, SIGMA, N_OBS, N_PATHS, control_variate=True)
geo_exact = geometric_asian_call(S, K, T, R, SIGMA, N_OBS)

print(f"\nヨーロピアン（BS式）   : {bs_call(S, K, T, R, SIGMA):.4f}")
print(f"幾何平均アジアン（解析解）: {geo_exact:.4f}")
print(f"算術平均アジアン（MC）     : {plain.price:.4f} ± {1.96 * plain.stderr:.4f}")
print(f"算術平均アジアン（MC + 制御変量）: {cv.price:.4f} ± {1.96 * cv.stderr:.4f}")
print(
    f"\n分散は 1/{(plain.stderr / cv.stderr) ** 2:.0f} に減った（同じ精度なら、それだけ少ないパスで済む）"
)

# %% [markdown]
# 平均をとると価格の揺らぎがならされるので、アジアンはヨーロピアンより安い。
# また算術平均 ≥ 幾何平均なので、算術平均アジアンは幾何平均アジアンより高い。

# %% [markdown]
# ## グリークスも自動微分で
# 鍵を固定すれば、経路依存のオプションでもそのまま微分できる。


# %%
def asian_price(S, sigma):
    return mc_asian_call(key, S, K, T, R, sigma, N_OBS, N_PATHS, control_variate=True).price


delta, vega = jax.grad(asian_price, argnums=(0, 1))(S, SIGMA)
print(f"\nアジアンのデルタ {delta:.4f}、ベガ {vega:.4f}")

# %% [markdown]
# ## 図

# %%
fig, ax = plt.subplots(figsize=(6, 5))
ax.scatter(geo_payoff, arith_payoff, s=3, alpha=0.3)
lim = float(jnp.max(arith_payoff))
ax.plot([0, lim], [0, lim], "k--", lw=1, label="y = x")
ax.set_xlabel("Geometric Asian payoff (control)")
ax.set_ylabel("Arithmetic Asian payoff (target)")
ax.set_title(f"Payoffs on the same paths (corr = {corr:.4f})")
ax.legend()
ax.grid(True, alpha=0.3)
save_and_show(fig, "03-04_asian_control_variate")

# %% [markdown]
# ## 演習
# 1. 観測回数 `N_OBS` を 1 / 12 / 252 に変えて、価格と制御変量の効果がどう変わるか見る。
#    N_OBS = 1 のとき、アジアンは何になるか。
# 2. 行使価格を 80 / 120 に変えて、相関と分散の減り方の関係を見る。
# 3. ルックバック・オプション（ペイオフ max(max_t S_t - K, 0)）の価格を求める。
#    観測回数を増やすと価格がどう変わるか（離散観測と連続観測の差）。
