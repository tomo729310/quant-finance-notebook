# %% [markdown]
# # 02-04 ボラティリティ・スマイルの階層モデル
#
# 実際の市場では、行使価格ごとに IV が異なる（スマイル / スキュー）。
# 価格にノイズがあると、行使価格ごとに別々に IV を求めた結果はガタガタになり、
# 解が求まらない行使価格も出てくる。
#
# そこで、すべての行使価格を1つのモデルで同時に推定する。
# スマイル全体の形（ATM の水準・傾き・曲率）を共有しつつ、行使価格ごとのずれも許す。
#
#     log σ_i = atm_log_vol + skew * m_i + curvature * m_i^2 + tau * z_i,  z_i ~ Normal(0, 1)
#
# 学ぶこと
# - 階層モデル: 個別のパラメータ（σ_i）を、共通のパラメータで結びつける
# - 非中心化パラメータ化（z_i に tau を掛ける書き方）と、NUTS の発散
# - 識別可能性: 行使価格ごとのずれ（tau）と気配値の誤差（noise）を区別するには何が必要か
# - `numpyro.deterministic` で、計算途中の値（σ_i や価格）も事後サンプルとして残す
#
# モデルは `src/qfn/bayes/implied_vol.py` の `smile_model`。
#
# 実行（リポジトリのルートで）: `uv run chapters/02_implied_vol_bayes/04_smile_hierarchical.py`

# %%
import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import matplotlib.pyplot as plt
from numpyro.diagnostics import hpdi
from numpyro.infer import MCMC, NUTS

from qfn.bayes import smile_model
from qfn.utils import save_and_show
from qfn.vol import (
    SmileParams,
    forward_log_moneyness,
    implied_vol_newton,
    log_quadratic_smile,
    make_quotes,
)

# %% [markdown]
# ## 合成データ
# 株式オプションによくある「左下がり」（OTM プットの IV が高い）スマイルを真値とする。
# - 13 個の行使価格それぞれで、真の σ はスマイルの式から少し（log で標準偏差 0.02）ずれる
# - 各行使価格に気配値が 3 つあり、それぞれ標準偏差 0.1 のノイズを含む
#   （複数のマーケットメーカーが気配を出しているイメージ）

# %%
S, T, R = 100.0, 0.5, 0.02
STRIKES = jnp.arange(70.0, 131.0, 5.0)
TRUE = SmileParams(atm_log_vol=jnp.log(0.2), skew=-0.5, curvature=1.5)
NOISE_SD = 0.1
DEVIATION_SD = 0.02
N_QUOTES = 3

key = jax.random.PRNGKey(42)
key, data_key = jax.random.split(key)
quotes, true_sigma, true_price = make_quotes(
    data_key, S, STRIKES, T, R, TRUE, NOISE_SD, n_quotes=N_QUOTES, deviation_sd=DEVIATION_SD
)
m = forward_log_moneyness(S, STRIKES, T, R)
print(f"気配値の形: {quotes.shape}（気配値の数, 行使価格の数）")

# %% [markdown]
# ## 比較対象: 行使価格ごとにニュートン法で IV を求める
# 各行使価格の気配値の平均を、ニュートン法で IV に直す。

# %%
newton = jax.vmap(implied_vol_newton, in_axes=(0, None, 0, None, None))(
    quotes.mean(axis=0), S, STRIKES, T, R
)
print(f"{'K':>6}{'真の σ':>10}{'Newton':>10}{'収束':>6}")
for k, ts, ns, ok in zip(STRIKES, true_sigma, newton.sigma, newton.converged, strict=True):
    print(f"{k:>6.0f}{ts:>10.4f}{ns:>10.4f}{'○' if ok else '×':>6}")

# %% [markdown]
# ## 階層モデルを NUTS で推定する
# 出力の「Number of divergences」（発散の数）に注目する。発散が多いと、
# NUTS が事後分布のある部分をうまく探索できておらず、結果が偏っている可能性がある。

# %%
key, mcmc_key = jax.random.split(key)
mcmc = MCMC(
    NUTS(smile_model, target_accept_prob=0.9),
    num_warmup=1000,
    num_samples=1000,
    num_chains=2,
    chain_method="sequential",
    progress_bar=False,
)
mcmc.run(mcmc_key, S, STRIKES, T, R, market_price=quotes)
mcmc.print_summary()
samples = mcmc.get_samples()

truth = {k: round(float(v), 3) for k, v in TRUE._asdict().items()}
print("真のパラメータ:", {**truth, "tau": DEVIATION_SD, "noise": NOISE_SD})

# %% [markdown]
# ## 精度の比較
# 収束した行使価格だけで、真の σ からの誤差（RMSE）を比べる。

# %%
sigma_mean = samples["sigma"].mean(axis=0)
ok = newton.converged
rmse_newton = jnp.sqrt(jnp.mean((newton.sigma[ok] - true_sigma[ok]) ** 2))
rmse_bayes = jnp.sqrt(jnp.mean((sigma_mean[ok] - true_sigma[ok]) ** 2))
print(f"RMSE（{int(ok.sum())} 本）: Newton {rmse_newton:.4f}、階層ベイズ {rmse_bayes:.4f}")
print(f"Newton が収束しなかった行使価格: {STRIKES[~ok].tolist()}")

# %% [markdown]
# ## 図: 推定したスマイル
# 帯は「スマイルの形（2次式の部分）」の 90%区間、点と縦線は行使価格ごとの σ_i の事後平均と 90%区間。

# %%
m_grid = jnp.linspace(m.min() - 0.02, m.max() + 0.02, 200)
curves = jax.vmap(log_quadratic_smile, in_axes=(None, 0, 0, 0))(
    m_grid, samples["atm_log_vol"], samples["skew"], samples["curvature"]
)
curve_lo, curve_hi = hpdi(curves, 0.9)
sigma_lo, sigma_hi = hpdi(samples["sigma"], 0.9)
strike_grid = S * jnp.exp(m_grid + R * T)

fig, ax = plt.subplots(figsize=(8, 5))
ax.fill_between(strike_grid, curve_lo, curve_hi, alpha=0.25, label="posterior smile (90%)")
ax.plot(strike_grid, log_quadratic_smile(m_grid, *TRUE), "k--", label="true smile (formula)")
ax.plot(STRIKES, true_sigma, "k.", markersize=8, label="true sigma_i")
ax.errorbar(
    STRIKES,
    sigma_mean,
    yerr=[sigma_mean - sigma_lo, sigma_hi - sigma_mean],
    fmt="o",
    capsize=3,
    label="hierarchical sigma_i (mean, 90%)",
)
ax.plot(
    STRIKES[ok], newton.sigma[ok], "x", color="tab:red", markersize=9, label="Newton (per strike)"
)
ax.set_xlabel("Strike")
ax.set_ylabel("Implied volatility")
ax.set_title(f"Volatility smile from noisy prices (noise sd = {NOISE_SD})")
ax.grid(True, alpha=0.3)
ax.legend()
save_and_show(fig, "02-04_smile")

# %% [markdown]
# ## 演習
# 1. `N_QUOTES = 1` にして、tau と noise の事後分布の幅（sd）がどう変わるか見る。
#    気配値が1つだと、価格のずれが「σ のずれ（tau）」によるのか「気配値の誤差（noise）」に
#    よるのか区別しにくい。tau と noise の事後サンプルの散布図を描いて関係を見る。
#    乱数の鍵（PRNGKey）を何通りか変え、発散（divergences）の数も比べる。
# 2. `NOISE_SD` を 0.01 / 0.3 に変えて、Newton と階層ベイズの差がどう変わるか見る。
# 3. `smile_model` を中心化パラメータ化（`log_sigma = numpyro.sample("log_sigma", Normal(平均, tau))`）
#    に書き換え、発散の数を比べる。
# 4. 行使価格を 1つおきに抜いて推定し、抜いた行使価格の σ を事後分布から予測してみる。
