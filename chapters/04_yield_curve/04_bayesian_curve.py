# %% [markdown]
# # 04-04 債券価格からイールドカーブをベイズ推定する
#
# 実際の市場で観測できるのはゼロ金利ではなく、利付債の価格。
# 債券価格から NS 曲線を推定し、曲線の不確実性を帯として求める。
#
# 学ぶこと
# - 価格計算（割引・パディングしたキャッシュフロー）をそのまま NumPyro のモデルに入れる
# - `numpyro.deterministic` で、満期の格子上の曲線を事後サンプルとして記録する
# - 曲線の不確実性が満期によってどう違うか、その理由（価格の誤差と、デュレーション）
# - データのない満期（外挿）での、モデルの形による「見かけの確からしさ」
# - 事後サンプルから、フォワードレートの不確実性も `vmap` で求める
#
# モデルは `src/qfn/bayes/yield_curve.py` の `ns_bond_model`。
#
# 実行（リポジトリのルートで）: `uv run chapters/04_yield_curve/04_bayesian_curve.py`

# %%
import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import matplotlib.pyplot as plt
from numpyro.diagnostics import hpdi
from numpyro.infer import MCMC, NUTS

from qfn.bayes import ns_bond_model
from qfn.rates import NSParams, make_bond_quotes, ns_forward, ns_yield
from qfn.utils import save_and_show

# %% [markdown]
# ## 合成データ
# 満期 0.5〜20年の利付債 12本。価格には額面 100 あたり標準偏差 0.05 のノイズを加える。
# 20年より先には債券がないので、そこは外挿になる。

# %%
TRUE = NSParams(beta0=0.04, beta1=-0.025, beta2=0.02, lam=0.6)
MATURITIES = jnp.array([0.5, 1, 2, 3, 4, 5, 6, 7, 8, 10, 15, 20], dtype=float)
COUPONS = jnp.array([0.5, 1, 1.5, 2, 2, 2.5, 2.5, 3, 3, 3, 3.5, 3.5]) / 100
NOISE_SD = 0.05

key = jax.random.PRNGKey(0)
key, data_key = jax.random.split(key)
quotes, true_price, sched = make_bond_quotes(data_key, COUPONS, MATURITIES, TRUE, NOISE_SD)

tau_grid = jnp.linspace(0.1, 40.0, 200)

# %% [markdown]
# ## NUTS で推定する

# %%
key, mcmc_key = jax.random.split(key)
mcmc = MCMC(
    NUTS(ns_bond_model, target_accept_prob=0.9),
    num_warmup=1000,
    num_samples=1000,
    num_chains=2,
    chain_method="sequential",
    progress_bar=False,
)
mcmc.run(mcmc_key, sched, market_price=quotes, tau_grid=tau_grid)
mcmc.print_summary()
samples = mcmc.get_samples()
print("真値:", TRUE._asdict(), f"noise: {NOISE_SD}")

# %% [markdown]
# ## 満期ごとの不確実性
# 90%区間の幅を満期ごとに見る。

# %%
curve_lo, curve_hi = hpdi(samples["curve"], 0.9)
width_bp = (curve_hi - curve_lo) * 1e4
for t in [0.5, 1.0, 5.0, 10.0, 20.0, 30.0, 40.0]:
    i = int(jnp.argmin(jnp.abs(tau_grid - t)))
    print(f"τ = {t:>4}年: 90%区間の幅 {width_bp[i]:5.1f} bp")

# %% [markdown]
# ### 短期側の不確実性が大きい理由
# 金利が 1bp 動いたときの価格変化は「価格 × デュレーション × 0.0001」。
# 短期債はデュレーションが小さいので、価格の誤差 0.05 が、金利では大きな誤差になる。

# %%
y_true = ns_yield(sched.times, *TRUE)
pv = sched.amounts * jnp.exp(-y_true * sched.times)
duration = jnp.sum(sched.times * pv, axis=1) / jnp.sum(pv, axis=1)
yield_noise_bp = NOISE_SD / (true_price * duration) * 1e4
for m, d, e in zip(MATURITIES, duration, yield_noise_bp, strict=True):
    print(f"満期 {m:>4}年: デュレーション {d:5.2f}、価格誤差 {NOISE_SD} は金利で約 {e:5.1f} bp")

# %% [markdown]
# ### 外挿の帯が狭い理由（見かけの確からしさ）
# 20年より先には債券がないのに、30〜40年の帯はあまり広がらない。
# これはデータからわかったのではなく、NS の式が「長期では β0 に向かって平らになる」形しか
# 許さないため。モデルの形が外挿を決めているので、帯の狭さをそのまま信じてはいけない。
# より柔軟な曲線（演習1）や、満期を外したときの変化（演習2）で確かめる。

# %% [markdown]
# ## フォワードレートの不確実性
# 事後サンプル1つ1つについて、フォワードレートの曲線を `vmap` で計算する。
# フォワードは曲線の「傾き」を含むので、ゼロ金利より不確実性が大きい。

# %%
fwd = jax.vmap(ns_forward, in_axes=(None, 0, 0, 0, 0))(
    tau_grid, samples["beta0"], samples["beta1"], samples["beta2"], samples["lam"]
)
fwd_lo, fwd_hi = hpdi(fwd, 0.9)

# %% [markdown]
# ## 図
# 曲線そのものを描くと、帯（数 bp）は %単位の目盛りでは見えないほど細い。
# そこで「事後分布 − 真の曲線」を bp 単位で描き、誤差と不確実性を見やすくする。

# %%
fig, (ax_zero, ax_fwd, ax_res) = plt.subplots(1, 3, figsize=(15, 4.2))
zero_true = ns_yield(tau_grid, *TRUE)
fwd_true = ns_forward(tau_grid, *TRUE)
panels = [
    (ax_zero, curve_lo, curve_hi, samples["curve"].mean(0), zero_true, "Zero rate"),
    (ax_fwd, fwd_lo, fwd_hi, fwd.mean(0), fwd_true, "Forward rate"),
]
for ax, lo, hi, mean, truth, title in panels:
    ax.fill_between(
        tau_grid, 1e4 * (lo - truth), 1e4 * (hi - truth), alpha=0.3, label="posterior 90%"
    )
    ax.plot(tau_grid, 1e4 * (mean - truth), label="posterior mean")
    ax.axhline(0, color="k", ls="--", lw=1, label="true")
    ax.axvspan(float(MATURITIES.max()), float(tau_grid.max()), color="gray", alpha=0.1)
    ax.plot(MATURITIES, jnp.zeros_like(MATURITIES), "k|", markersize=12, label="bond maturities")
    ax.set_ylim(-30, 30)
    ax.set_xlabel("Maturity τ (years)  [shaded: extrapolation]")
    ax.set_ylabel("Posterior - true (bp)")
    ax.set_title(f"{title}: error and 90% band")
    ax.legend(fontsize=8)

resid = quotes - samples["price"].mean(0)
ax_res.bar(MATURITIES, resid, width=0.6)
ax_res.axhline(0, color="k", lw=0.8)
ax_res.set_xlabel("Bond maturity (years)")
ax_res.set_ylabel("Observed - fitted price")
ax_res.set_title("Pricing residuals (per 100 face)")
fig.tight_layout()
save_and_show(fig, "04-04_bayesian_curve")

# %% [markdown]
# ## 演習
# 1. 曲線を Svensson モデル（04-01 の演習1）に変えて推定し、外挿の帯がどう変わるか見る。
# 2. 15年債と20年債を外して推定し、長期側の帯と、真の曲線からのずれを見る。
# 3. 事後分布から、04-03 の 30Y 債のデュレーションの不確実性を求める
#    （事後サンプルごとに `jax.grad` で計算し、`vmap` でまとめる）。
# 4. 価格ではなく利回りの誤差が満期によらず一定と考え、noise を
#    「価格 × デュレーション」に比例させたモデルにする。
