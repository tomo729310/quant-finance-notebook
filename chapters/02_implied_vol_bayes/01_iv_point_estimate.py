# %% [markdown]
# # 02-01 インプライド・ボラティリティのベイズ推定（最初の一歩）
#
# 学ぶこと
# - NumPyro のモデルの書き方（`numpyro.sample` で事前分布と観測を書く）
# - NUTS（MCMC）で事後分布からサンプリングする
# - ArviZ で結果を確認する
#
# 注意: このモデルは観測誤差を 0.01 に固定しているため、事後分布の幅はとても狭く、
# 実質的には点推定になる。誤差の推定や複数の行使価格を使ったモデルはフェーズ2で追加する。
#
# 実行（リポジトリのルートで）: `uv run chapters/02_implied_vol_bayes/01_iv_point_estimate.py`
# 図は `figures/02-01_trace.png` と `figures/02-01_posterior.png` に保存される。

# %%
import jax

jax.config.update("jax_enable_x64", True)

import arviz as az
import matplotlib.pyplot as plt
import numpyro
import numpyro.distributions as dist
from jax import random
from numpyro.infer import MCMC, NUTS

from qfn.pricing import bs_call
from qfn.utils import save_and_show

S, K, T, R = 100.0, 100.0, 1.0, 0.05

# %% [markdown]
# ## NumPyro モデル


# %%
def model(market_price):
    # 1. 事前分布: ボラティリティは 0%〜200% のどこか
    sigma = numpyro.sample("sigma", dist.Uniform(0.0, 2.0))

    # 2. BS式による理論価格
    theoretical_price = bs_call(S, K, T, R, sigma)

    # 3. 観測モデル: 市場価格は理論価格の周りに小さな誤差（標準偏差 0.01）で観測される
    numpyro.sample("obs", dist.Normal(theoretical_price, 0.01), obs=market_price)


# %% [markdown]
# ## MCMC の実行

# %%
target_market_price = 12.5

mcmc = MCMC(NUTS(model), num_warmup=500, num_samples=500)
mcmc.run(random.PRNGKey(0), market_price=target_market_price)
mcmc.print_summary()

# %% [markdown]
# ## ArviZ で結果を確認する
# NumPyro の結果は `az.from_numpyro` に渡すだけで ArviZ の形式に変換できる。

# %%
data = az.from_numpyro(mcmc)

# トレースプロット（左: 事後分布の密度、右: サンプリングの軌跡）
az.plot_trace(data)
fig = plt.gcf()
fig.tight_layout()
save_and_show(fig, "02-01_trace")

# 事後分布（平均値と HDI: 最高密度区間）
ax = az.plot_posterior(data)
ax.set_title(f"Posterior of implied volatility (market price={target_market_price})")
save_and_show(ax.get_figure(), "02-01_posterior")

# %% [markdown]
# ## 演習
# 1. 観測誤差の 0.01 を 0.5 に変えると、事後分布の幅がどう変わるか見る。
# 2. 事後分布の平均を `bs_call` に代入し、市場価格 12.5 が再現されるか確かめる。
