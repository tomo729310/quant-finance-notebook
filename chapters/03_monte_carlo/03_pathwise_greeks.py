# %% [markdown]
# # 03-03 モンテカルロ法のグリークス（自動微分）
#
# 解析解のないオプションでは、グリークスもモンテカルロ法で求める必要がある。
# 乱数の鍵を固定した MC 価格は、S や σ の普通の関数なので、`jax.grad` でそのまま微分できる。
# これは「パスごとの微分（pathwise 法）」と呼ばれる方法と同じになる。
#
# 学ぶこと
# - 鍵を固定した MC 価格を `jax.grad` で微分する
# - 差分（bump and revalue）との比較と、共通乱数の重要性
# - パスごとの微分がうまくいかない例（ガンマ）と、ペイオフを滑らかにする対処
#
# 実行（リポジトリのルートで）: `uv run chapters/03_monte_carlo/03_pathwise_greeks.py`

# %%
import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from qfn.mc import gbm_terminal, mc_estimate, mc_european_call
from qfn.pricing import bs_call_delta, bs_gamma, bs_vega
from qfn.utils import save_and_show

S, K, T, R, SIGMA = 100.0, 105.0, 1.0, 0.03, 0.25
N_PATHS = 200_000
key = jax.random.PRNGKey(0)


def mc_price(S, sigma, key=key, n_paths=N_PATHS):
    return mc_european_call(key, S, K, T, R, sigma, n_paths, method="antithetic").price


# %% [markdown]
# ## 自動微分でデルタとベガ

# %%
delta_ad = jax.grad(mc_price, argnums=0)(S, SIGMA)
vega_ad = jax.grad(mc_price, argnums=1)(S, SIGMA)
print(f"デルタ: 自動微分 {delta_ad:.5f}、解析解 {bs_call_delta(S, K, T, R, SIGMA):.5f}")
print(f"ベガ  : 自動微分 {vega_ad:.4f}、解析解 {bs_vega(S, K, T, R, SIGMA):.4f}")

# %% [markdown]
# ### なぜ微分できるのか
# パス i のペイオフは e^{-rT} max(S_T^i - K, 0)、S_T^i = S exp(...) なので、
#
#     ∂/∂S [ペイオフ] = e^{-rT} 1{S_T^i > K} S_T^i / S
#
# max の角（S_T = K）では微分できないが、そこに当たる確率は 0 なので問題にならない。
# JAX は `jnp.maximum` の微分を、この式どおりに自動で計算している。

# %% [markdown]
# ## 差分（bump and revalue）との比較
# S を h だけずらして価格を2回計算し、(C(S+h) - C(S-h)) / 2h でデルタを求める。
# このとき2回の計算で
# - 同じ鍵を使う（共通乱数）と、揺らぎが打ち消し合って安定する
# - 違う鍵を使うと、価格の揺らぎを h で割ることになり、h が小さいほど誤差が爆発する

# %%
bumps = [10.0, 1.0, 0.1, 0.01]
key_a, key_b = jax.random.split(jax.random.PRNGKey(1))
print(f"\n{'h':>6}{'共通乱数':>12}{'別々の乱数':>14}")
for h in bumps:
    crn = (mc_price(S + h, SIGMA, key_a) - mc_price(S - h, SIGMA, key_a)) / (2 * h)
    indep = (mc_price(S + h, SIGMA, key_a) - mc_price(S - h, SIGMA, key_b)) / (2 * h)
    print(f"{h:>6}{crn:>12.5f}{indep:>14.5f}")
print(f"（解析解 {bs_call_delta(S, K, T, R, SIGMA):.5f}）")

# %% [markdown]
# ## うまくいかない例: ガンマ
# デルタをもう一度 S で微分すると、各パスでは 1{S_T > K} の微分になり、ほとんどの点で 0 になる。
# 「角」での変化が抜け落ちるため、パスごとの微分ではガンマが求まらない。

# %%
gamma_ad = jax.grad(jax.grad(mc_price, argnums=0), argnums=0)(S, SIGMA)
print(
    f"\nガンマ: 自動微分 {gamma_ad:.6f}、解析解 {bs_gamma(S, K, T, R, SIGMA):.6f}  ← 0 になってしまう"
)

# %% [markdown]
# ## 対処: ペイオフを滑らかにする
# max(x, 0) を softplus(β x) / β で置き換えると、角が丸くなって2階微分できる。
# β が大きいほど元のペイオフに近いが、ガンマの揺らぎ（分散）は大きくなる。
# 偏り（バイアス）と分散のトレードオフになる。


# %%
def smooth_price(S, beta, key=key):
    s_t = gbm_terminal(key, S, T, R, SIGMA, N_PATHS, antithetic=True)
    payoff = jnp.exp(-R * T) * jax.nn.softplus(beta * (s_t - K)) / beta
    half = N_PATHS // 2
    return mc_estimate(0.5 * (payoff[:half] + payoff[half:])).price


smooth_gamma = jax.jit(jax.grad(jax.grad(smooth_price)))
gamma_exact = float(bs_gamma(S, K, T, R, SIGMA))
betas = [0.1, 0.3, 1.0, 3.0, 10.0]
print(f"\n{'β':>6}{'ガンマ（平均）':>16}{'ばらつき（sd）':>16}")
gamma_stats = []
for beta in betas:
    # 鍵を変えて20回計算し、平均とばらつきを見る
    keys = jax.random.split(jax.random.PRNGKey(2), 20)
    g = np.array([float(smooth_gamma(S, beta, k)) for k in keys])
    gamma_stats.append((g.mean(), g.std()))
    print(f"{beta:>6}{g.mean():>16.5f}{g.std():>16.5f}")
print(f"（解析解 {gamma_exact:.5f}）")

# %%
fig, ax = plt.subplots(figsize=(7, 4.5))
means = np.array([m for m, _ in gamma_stats])
sds = np.array([s for _, s in gamma_stats])
ax.errorbar(
    betas, means, yerr=sds, fmt="o-", capsize=4, label="smoothed pathwise gamma (mean ± sd)"
)
ax.axhline(gamma_exact, color="k", ls="--", label="analytic gamma")
ax.set_xscale("log")
ax.set_xlabel("Smoothing parameter beta (larger = closer to max(x, 0))")
ax.set_ylabel("Gamma")
ax.set_title("Bias-variance trade-off of smoothed payoff")
ax.legend()
ax.grid(True, alpha=0.3)
save_and_show(fig, "03-03_smoothed_gamma")

# %% [markdown]
# ## 演習
# 1. デジタル・オプション（ペイオフ 1{S_T > K}）のデルタを自動微分で求めると何が起こるか確かめる。
# 2. 尤度比法（likelihood ratio）でガンマを求め、滑らかにする方法と比べる。
#    （ヒント: ∂/∂S の重みを、ペイオフではなく S_T の確率密度の側に移す）
# 3. `jax.jacfwd` を使い、デルタとベガを1回の計算でまとめて求める。
