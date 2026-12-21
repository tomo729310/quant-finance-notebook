# %% [markdown]
# # 02-03 観測誤差も推定する
#
# 02-01 では観測誤差を 0.01 に固定したため、事後分布が極端に狭く、実質的に点推定だった。
# ここでは、同じオプションの気配値が複数あり、それぞれ未知の誤差でばらつくと考えて、
# σ と誤差の大きさ（noise）を同時に推定する。
#
# 学ぶこと
# - 事前分布の選び方（`LogNormal`、`HalfNormal`）
# - `numpyro.plate` で「同じ分布から独立に観測される」ことを書く
# - `Predictive` による事前予測チェック（prior predictive）と事後予測チェック（posterior predictive）
#
# モデルは `src/qfn/bayes/implied_vol.py` の `iv_noise_model`。
#
# 実行（リポジトリのルートで）: `uv run chapters/02_implied_vol_bayes/03_iv_noise_model.py`

# %%
import jax

jax.config.update("jax_enable_x64", True)

import arviz as az
import jax.numpy as jnp
import matplotlib.pyplot as plt
from numpyro.diagnostics import hpdi
from numpyro.infer import MCMC, NUTS, Predictive

from qfn.bayes import iv_noise_model
from qfn.pricing import bs_call
from qfn.utils import save_and_show
from qfn.vol import implied_vol_newton

S, K, T, R = 100.0, 100.0, 1.0, 0.05
key = jax.random.PRNGKey(0)

# %% [markdown]
# ## 合成データ
# 真の σ = 25%、気配値のばらつき（標準偏差）0.2 で、8個の気配値を作る。
#
# JAX の乱数は「鍵（key）」を明示的に渡す。同じ鍵からは同じ乱数が出るので、
# 使うたびに `split` で新しい鍵を作る。

# %%
TRUE_SIGMA, TRUE_NOISE, N_QUOTES = 0.25, 0.2, 8
key, data_key = jax.random.split(key)
true_price = bs_call(S, K, T, R, TRUE_SIGMA)
quotes = true_price + TRUE_NOISE * jax.random.normal(data_key, (N_QUOTES,))
print(f"真の価格 {true_price:.3f}")
print(f"気配値 {quotes}")

# %% [markdown]
# ## 1. 事前予測チェック
# データを見る前に「このモデルと事前分布は、どんな価格を生み出すと考えているか」を確かめる。
# 現実離れした価格（負の価格や極端に高い価格）ばかりなら、事前分布を見直す。

# %%
key, prior_key = jax.random.split(key)
prior = Predictive(iv_noise_model, num_samples=1000)(prior_key, S, K, T, R, n_obs=N_QUOTES)
prior_sigma_lo, prior_sigma_hi = hpdi(prior["sigma"], 0.9)
prior_obs_lo, prior_obs_hi = hpdi(prior["obs"].ravel(), 0.9)
print(f"事前分布の σ の 90%区間: [{prior_sigma_lo:.3f}, {prior_sigma_hi:.3f}]")
print(f"事前予測の価格の 90%区間: [{prior_obs_lo:.2f}, {prior_obs_hi:.2f}]")

# %% [markdown]
# ## 2. MCMC（NUTS）で事後分布を求める
# 収束の確認のため、チェーンを2本走らせて r_hat（1.0 に近いほど良い）を見る。

# %%
key, mcmc_key = jax.random.split(key)
mcmc = MCMC(
    NUTS(iv_noise_model),
    num_warmup=1000,
    num_samples=1000,
    num_chains=2,
    chain_method="sequential",
    progress_bar=False,
)
mcmc.run(mcmc_key, S, K, T, R, market_price=quotes)
mcmc.print_summary(exclude_deterministic=False)

samples = mcmc.get_samples()
sigma_lo, sigma_hi = hpdi(samples["sigma"], 0.9)
print(
    f"σ の事後平均 {samples['sigma'].mean():.4f}、90%区間 [{sigma_lo:.4f}, {sigma_hi:.4f}]（真値 {TRUE_SIGMA}）"
)
print(f"noise の事後平均 {samples['noise'].mean():.3f}（真値 {TRUE_NOISE}）")

# %% [markdown]
# ## ニュートン法との比較
# 気配値の平均にニュートン法を使うと、1つの σ が得られるだけで、不確実性はわからない。
# ベイズ推定では「σ はこの範囲にありそう」という幅も得られる。

# %%
newton = implied_vol_newton(quotes.mean(), S, K, T, R)
print(f"ニュートン法（気配値の平均から）: σ = {newton.sigma:.4f}")

# %% [markdown]
# ## 3. 事後予測チェック
# 事後分布から新しい気配値を生成し、実際の気配値と同じような範囲に収まるかを確かめる。

# %%
key, post_key = jax.random.split(key)
posterior_pred = Predictive(iv_noise_model, samples)(post_key, S, K, T, R, n_obs=N_QUOTES)

fig, (ax_prior, ax_post) = plt.subplots(1, 2, figsize=(11, 4))
ax_prior.hist(prior["obs"].ravel(), bins=80, range=(-5, 60), color="tab:gray", alpha=0.7)
ax_prior.axvline(true_price, color="tab:red", label="true price")
ax_prior.set_title("Prior predictive: quotes")
ax_prior.set_xlabel("Call price")
ax_prior.legend()

ax_post.hist(
    posterior_pred["obs"].ravel(), bins=60, density=True, alpha=0.6, label="posterior predictive"
)
ax_post.plot(quotes, jnp.zeros_like(quotes), "k|", markersize=25, label="observed quotes")
ax_post.axvline(true_price, color="tab:red", label="true price")
ax_post.set_title("Posterior predictive: quotes")
ax_post.set_xlabel("Call price")
ax_post.legend()
fig.tight_layout()
save_and_show(fig, "02-03_predictive_checks")

# %%
az.plot_pair(az.from_numpyro(mcmc), var_names=["sigma", "noise"], kind="kde", marginals=True)
fig = plt.gcf()
fig.suptitle("Joint posterior of sigma and noise")
save_and_show(fig, "02-03_joint_posterior")

# %% [markdown]
# ## 演習
# 1. `N_QUOTES` を 2 / 8 / 50 に変えて、σ の事後分布の幅がどう変わるか見る
#    （おおよそ 1/√n で狭くなるはず）。
# 2. `iv_noise_model` の noise の事前分布を `HalfNormal(5.0)` に広げると、
#    事前予測と事後分布がどう変わるか見る。
# 3. 気配値に外れ値を1つ混ぜ、観測分布を `dist.StudentT` に変えたモデルと比べる。
