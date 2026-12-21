# %% [markdown]
# # 02-02 ニュートン法によるインプライド・ボラティリティ
#
# ベイズ推定と比べる前に、標準的な方法である「ニュートン法」で IV を求める。
#
# 学ぶこと
# - ベガ（ニュートン法の更新に必要な微分）を `jax.grad` で求める
# - 反復を `jax.lax.while_loop` で書くと、`jit` でコンパイルでき、`vmap` で一括処理できる
# - 収束しない入力（無裁定の範囲外の価格など）を `converged` で検出する
#
# 実装は `src/qfn/vol/implied.py` にある。
#
# 実行（リポジトリのルートで）: `uv run chapters/02_implied_vol_bayes/02_iv_newton.py`

# %%
import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm as sp_norm

from qfn.pricing import bs_call
from qfn.utils import benchmark
from qfn.vol import implied_vol_newton

# %% [markdown]
# ## 1件だけ解く
# 01-01 と同じ条件で、価格 12.5 に対応する σ を求める。

# %%
S, K, T, r = 100.0, 100.0, 1.0, 0.05
result = implied_vol_newton(12.5, S, K, T, r)
print(f"IV = {result.sigma:.6f}（反復 {result.n_iter} 回、収束: {bool(result.converged)}）")
print(f"検算: bs_call(σ=IV) = {bs_call(S, K, T, r, result.sigma):.10f}")

# %% [markdown]
# ## while_loop の中身
# Python の for で書くと次のようになる。`lax.while_loop` は
# 「条件 cond が真の間、状態 state に body を適用し続ける」を JAX の中で行う。
#
# ```python
# sigma = sigma0
# for n_iter in range(max_iter):
#     diff = bs_call(S, K, T, r, sigma) - price
#     if abs(diff) < tol:
#         break
#     sigma = sigma - diff / vega(sigma)
# ```
#
# Python の `if` / `break` は値が決まっていないとトレース（コンパイル）できないので、
# `jit` の中ではこの書き方ができない。

# %% [markdown]
# ## 多数の行使価格をまとめて解く（vmap + jit）

# %%
batched_iv = jax.jit(jax.vmap(implied_vol_newton, in_axes=(0, None, 0, None, None)))

N = 10_000
strikes = jnp.linspace(60.0, 160.0, N)
true_sigma = 0.3
prices = bs_call(S, strikes, T, r, true_sigma)

res = batched_iv(prices, S, strikes, T, r)
print(f"\n{N:,} 件: 全件収束 {bool(jnp.all(res.converged))}")
print(f"σ の最大誤差 {jnp.max(jnp.abs(res.sigma - true_sigma)):.1e}")
print(f"反復回数: 最小 {int(res.n_iter.min())}、最大 {int(res.n_iter.max())}")

# %% [markdown]
# ## SciPy（brentq）との比較
# brentq は区間を狭めていく方法で、確実だが1件ずつ Python で呼ぶことになる。
# 公平に比べるため、brentq の中の価格計算は JAX ではなく NumPy + SciPy で書く
# （JAX の関数を1件ずつ呼ぶと、呼び出しのオーバーヘッドが大きく、遅く見えてしまう）。

# %%
strikes_np = np.asarray(strikes)
prices_np = np.asarray(prices)


def bs_call_np(S, K, T, r, sigma):
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return S * sp_norm.cdf(d1) - K * np.exp(-r * T) * sp_norm.cdf(d2)


def iv_brentq_all(prices, strikes):
    return [
        brentq(lambda s, p=p, k=k: bs_call_np(S, k, T, r, s) - p, 1e-4, 5.0)
        for p, k in zip(prices, strikes, strict=True)
    ]


n_small = 1_000  # brentq は遅いので件数を減らして測る
t_brentq = benchmark(iv_brentq_all, prices_np[:n_small], strikes_np[:n_small], repeats=3, warmup=1)
t_newton = benchmark(batched_iv, prices, S, strikes, T, r)
print(f"\nbrentq（{n_small} 件、1件ずつ）: {t_brentq}")
print(f"Newton（{N:,} 件、vmap+jit）: {t_newton}")
per_brentq = t_brentq.median / n_small
per_newton = t_newton.median / N
print(f"1件あたり: brentq {per_brentq * 1e6:.1f} µs、Newton {per_newton * 1e6:.3f} µs")

# %% [markdown]
# ## 解がない入力
# コール価格は無裁定条件から max(S - K e^{-rT}, 0) < C < S を満たす。
# この範囲の外の価格には σ が存在しないので、`converged` が False になる。
# 次の 03 以降で使う「ノイズつきの価格」では、これが実際に起こりうる。

# %%
bad = implied_vol_newton(4.0, S, 50.0, T, r)  # 本質的価値 ≈ 52.4 より安い
print(f"\n本質的価値より安い価格: 収束 {bool(bad.converged)}、σ = {bad.sigma:.2e}")

# %% [markdown]
# ## 演習
# 1. `sigma0=1e-3`（小さすぎる初期値）を渡すと、反復回数や収束がどう変わるか見る。
#    既定の初期値（Manaster–Koehler）はなぜ安定しているのか、`manaster_koehler_guess` を読む。
# 2. プット価格から IV を求める関数を作る（ヒント: プット・コール・パリティでコール価格に直す）。
# 3. `jax.grad` で「IV を価格で微分したもの」（= 1 / ベガ）を求めてみる。
#    while_loop は逆モードの自動微分に対応していないのでエラーになる。
#    陰関数定理を使う `jax.custom_jvp` で解決する方法を調べる。
