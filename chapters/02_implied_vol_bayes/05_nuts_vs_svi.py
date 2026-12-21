# %% [markdown]
# # 02-05 NUTS と SVI（変分推論）の比較
#
# 02-04 のスマイルモデルを、MCMC（NUTS）と変分推論（SVI）の2通りで推定して比べる。
#
# - NUTS: 事後分布から正確にサンプリングする。遅いが信頼できる
# - SVI : 事後分布を扱いやすい分布（ここでは独立な正規分布）で近似し、最適化で当てはめる。
#         速く大規模なデータにも向くが、近似の分だけ不確実性を小さく見積もりがち
#
# 学ぶこと
# - `AutoNormal` で、モデルから近似分布（guide）を自動で作る
# - `SVI` + `Adam` で ELBO を最大化する
# - `Predictive(model, guide=..., params=...)` で、近似した事後分布からサンプルを作る
#
# 実行（リポジトリのルートで）: `uv run chapters/02_implied_vol_bayes/05_nuts_vs_svi.py`

# %%
import time

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from numpyro.infer import MCMC, NUTS, SVI, Predictive, Trace_ELBO
from numpyro.infer.autoguide import AutoNormal
from numpyro.optim import Adam

from qfn.bayes import smile_model
from qfn.utils import save_and_show
from qfn.vol import SmileParams, make_quotes

# 02-04 と同じ合成データ（同じ乱数の鍵を使うので、値も同じ）
S, T, R = 100.0, 0.5, 0.02
STRIKES = jnp.arange(70.0, 131.0, 5.0)
TRUE = SmileParams(atm_log_vol=jnp.log(0.2), skew=-0.5, curvature=1.5)
NOISE_SD = 0.1
DEVIATION_SD = 0.02
N_QUOTES = 3

key = jax.random.PRNGKey(42)
key, data_key = jax.random.split(key)
quotes, true_sigma, _ = make_quotes(
    data_key, S, STRIKES, T, R, TRUE, NOISE_SD, n_quotes=N_QUOTES, deviation_sd=DEVIATION_SD
)
model_args = (S, STRIKES, T, R)

PARAMS = ["atm_log_vol", "skew", "curvature", "tau", "noise"]

# %% [markdown]
# ## NUTS

# %%
key, nuts_key = jax.random.split(key)
mcmc = MCMC(
    NUTS(smile_model, target_accept_prob=0.9),
    num_warmup=1000,
    num_samples=2000,
    progress_bar=False,
)
start = time.perf_counter()
mcmc.run(nuts_key, *model_args, market_price=quotes)
jax.block_until_ready(mcmc.get_samples())
nuts_time = time.perf_counter() - start
nuts = mcmc.get_samples()

# %% [markdown]
# ## SVI
# `AutoNormal` は、すべての潜在変数を（制約のない空間で）独立な正規分布で近似する。
# 最適化するのは各変数の平均と標準偏差。

# %%
guide = AutoNormal(smile_model)
svi = SVI(smile_model, guide, Adam(0.01), Trace_ELBO())

key, svi_key, pred_key = jax.random.split(key, 3)
start = time.perf_counter()
svi_result = svi.run(svi_key, 5000, *model_args, market_price=quotes, progress_bar=False)
jax.block_until_ready(svi_result.params)
svi_time = time.perf_counter() - start

# 近似した事後分布からサンプルを作る（deterministic の sigma も含める）
svi_samples = Predictive(
    smile_model,
    guide=guide,
    params=svi_result.params,
    num_samples=2000,
    return_sites=[*PARAMS, "sigma"],
)(pred_key, *model_args, n_quotes=N_QUOTES)

# %% [markdown]
# ## 比較

# %%
print(f"実行時間: NUTS {nuts_time:.1f} 秒、SVI {svi_time:.1f} 秒（どちらもコンパイル時間を含む）\n")
print(f"{'':<12}{'真値':>8}{'NUTS 平均':>12}{'NUTS sd':>10}{'SVI 平均':>12}{'SVI sd':>10}")
truth = {**TRUE._asdict(), "tau": DEVIATION_SD, "noise": NOISE_SD}
for name in PARAMS:
    print(
        f"{name:<12}{float(truth[name]):>8.3f}"
        f"{nuts[name].mean():>12.3f}{nuts[name].std():>10.3f}"
        f"{svi_samples[name].mean():>12.3f}{svi_samples[name].std():>10.3f}"
    )

# %% [markdown]
# ## 図: ELBO の推移と、行使価格ごとの σ の不確実性

# %%
fig, (ax_loss, ax_sd) = plt.subplots(1, 2, figsize=(11, 4))
losses = np.asarray(svi_result.losses)
window = 100
smoothed = np.convolve(losses, np.ones(window) / window, mode="valid")
ax_loss.plot(losses, alpha=0.3, label="loss")
ax_loss.plot(np.arange(window - 1, len(losses)), smoothed, label=f"moving average ({window})")
# 序盤の大きな値で縦軸がつぶれないよう、表示範囲を後半の値に合わせる
ax_loss.set_ylim(losses.min() - 5, np.percentile(losses[len(losses) // 10 :], 99) + 5)
ax_loss.set_xlabel("Step")
ax_loss.set_ylabel("Loss (-ELBO)")
ax_loss.set_title("SVI optimization")
ax_loss.legend()
ax_loss.grid(True, alpha=0.3)

width = 1.5
ax_sd.bar(STRIKES - width / 2, nuts["sigma"].std(axis=0), width, label="NUTS")
ax_sd.bar(STRIKES + width / 2, svi_samples["sigma"].std(axis=0), width, label="SVI (AutoNormal)")
ax_sd.set_xlabel("Strike")
ax_sd.set_ylabel("Posterior sd of sigma_i")
ax_sd.set_title("Uncertainty of implied vol per strike")
ax_sd.legend()
fig.tight_layout()
save_and_show(fig, "02-05_nuts_vs_svi")

# %% [markdown]
# ## 演習
# 1. guide を `AutoMultivariateNormal` に変え、パラメータ間の相関を表せるようにすると
#    標準偏差が NUTS に近づくか見る。
# 2. SVI のステップ数を 500 / 20000 に変え、ELBO と推定値がどう変わるか見る。
# 3. 行使価格を 200 本に増やし、NUTS と SVI の時間がどう伸びるか比べる。
