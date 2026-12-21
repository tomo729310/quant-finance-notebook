# %% [markdown]
# # 01-03 ボラティリティを変えたときの価格とベガ
#
# 学ぶこと
# - `vmap` で、1つの引数（ここでは σ）だけを配列にして一括計算する
# - 価格のグラフと、`grad` で求めたベガ（グラフの傾き）を並べて見る
#
# 実行（リポジトリのルートで）: `uv run chapters/01_black_scholes_autodiff/03_vol_scan.py`
# 図は `figures/01-03_vol_scan.png` に保存される。

# %%
import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import matplotlib.pyplot as plt
from jax import grad, jit, vmap

from qfn.pricing import bs_call
from qfn.utils import save_and_show

# %% [markdown]
# ## σ だけを配列にして一括計算する
# `in_axes=(None, None, None, None, 0)` は「5番目の引数（σ）だけ配列、ほかは全件共通」という意味。

# %%
in_axes = (None, None, None, None, 0)
price_vs_vol = jit(vmap(bs_call, in_axes=in_axes))
vega_vs_vol = jit(vmap(grad(bs_call, argnums=4), in_axes=in_axes))

vols = jnp.linspace(0.05, 1.0, 100)
S, K, T, r = 100.0, 100.0, 1.0, 0.05

prices = price_vs_vol(S, K, T, r, vols)
vegas = vega_vs_vol(S, K, T, r, vols)
print(f"最初の5件の価格: {prices[:5]}")

# %% [markdown]
# ## グラフ化

# %%
fig, (ax_price, ax_vega) = plt.subplots(1, 2, figsize=(10, 4))

ax_price.plot(vols, prices)
ax_price.set_xlabel("Volatility (sigma)")
ax_price.set_ylabel("Call price")
ax_price.set_title("Price vs volatility")
ax_price.grid(True)

ax_vega.plot(vols, vegas, color="tab:orange")
ax_vega.set_xlabel("Volatility (sigma)")
ax_vega.set_ylabel("Vega (dC/dsigma)")
ax_vega.set_title("Vega vs volatility (autodiff)")
ax_vega.grid(True)

fig.suptitle(f"S={S}, K={K}, T={T}, r={r}")
fig.tight_layout()
save_and_show(fig, "01-03_vol_scan")

# %% [markdown]
# ## 演習
# 1. 行使価格 K を 80 / 120 に変えて（ITM / OTM）、グラフの形がどう変わるか見る。
# 2. `in_axes` を変えて、σ と K の両方を配列にした2次元のグリッド（価格の曲面）を作る
#    （ヒント: `vmap` を2回重ねる）。
