# %% [markdown]
# # 01-02 JAX と NumPy の速度比較（正しい測り方）
#
# 学ぶこと
# - `vmap`: 1件用の関数を、配列をまとめて処理する関数に自動変換する
# - `jit`: 関数をコンパイルして高速化する
# - JAX の時間を正しく測る方法
#   - JAX は非同期で実行されるので `block_until_ready()` で完了を待つ
#   - 初回呼び出しのコンパイル時間はウォームアップで除外する
#   （`qfn.utils.benchmark` がこの2つを行う）
#
# 比較するのは、同じ計算を次の3通りで書いたもの。
# 1. 素の Python（`math` モジュールで1件ずつループ）
# 2. NumPy + SciPy（配列をまとめて計算）
# 3. JAX（`jit` + `vmap`）
#
# 実行（リポジトリのルートで）: `uv run chapters/01_black_scholes_autodiff/02_jax_vs_numpy.py`

# %%
import math

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
from jax import grad, jit, vmap
from scipy.stats import norm as sp_norm

from qfn.pricing import bs_call, bs_call_delta
from qfn.utils import benchmark

N = 100_000
K, T, R = 100.0, 1.0, 0.05

spots_np = np.linspace(80.0, 120.0, N)
vols_np = np.linspace(0.1, 0.4, N)
spots = jnp.asarray(spots_np)
vols = jnp.asarray(vols_np)

# %% [markdown]
# ## 1. 素の Python


# %%
def norm_cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def bs_call_python(S, K, T, r, sigma):
    d1 = (math.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    return S * norm_cdf(d1) - K * math.exp(-r * T) * norm_cdf(d2)


def price_python(spots, vols):
    return [bs_call_python(s, K, T, R, v) for s, v in zip(spots, vols, strict=True)]


spots_list, vols_list = spots_np.tolist(), vols_np.tolist()

# %% [markdown]
# ## 2. NumPy + SciPy


# %%
def price_numpy(S, sigma):
    d1 = (np.log(S / K) + (R + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return S * sp_norm.cdf(d1) - K * np.exp(-R * T) * sp_norm.cdf(d2)


# %% [markdown]
# ## 3. JAX（jit + vmap）
# `in_axes` で「どの引数を配列としてまとめて処理するか」を指定する。
# 0 は配列の0番目の軸に沿って処理する、None は全件で同じ値を使う、という意味。

# %%
price_jax = jit(vmap(bs_call, in_axes=(0, None, None, None, 0)))

# %% [markdown]
# ## 結果が一致するか確認してから、時間を測る

# %%
p_py = np.array(price_python(spots_list, vols_list))
p_np = price_numpy(spots_np, vols_np)
p_jax = np.asarray(price_jax(spots, K, T, R, vols))
print(f"最大誤差 Python vs NumPy: {np.max(np.abs(p_py - p_np)):.1e}")
print(f"最大誤差 NumPy  vs JAX  : {np.max(np.abs(p_np - p_jax)):.1e}")

print(f"\n【比較】{N:,} 件のコール価格")
t_py = benchmark(price_python, spots_list, vols_list, repeats=3, warmup=1)
t_np = benchmark(price_numpy, spots_np, vols_np)
t_jax = benchmark(price_jax, spots, K, T, R, vols)
print(f"素の Python : {t_py}")
print(f"NumPy+SciPy : {t_np}")
print(f"JAX jit+vmap: {t_jax}")
print(
    f"\nJAX は NumPy の約 {t_np.median / t_jax.median:.1f} 倍、素の Python の約 {t_py.median / t_jax.median:.0f} 倍速い"
)

# %% [markdown]
# ## よくある間違い: 完了を待たずに測る
# 呼び出し直後に時計を止めると、計算が終わる前に測り終えてしまう。

# %%
import time

start = time.perf_counter()
_ = price_jax(spots, K, T, R, vols)  # block_until_ready なし
wrong = time.perf_counter() - start
print(f"完了を待たない場合: {wrong * 1e3:.3f} ms（実際より速く見える）")
print(f"完了を待った場合  : {t_jax.median * 1e3:.3f} ms")

# %% [markdown]
# ## おまけ: デルタも vmap でまとめて求める
# `grad` で作ったデルタの関数にも、そのまま `vmap` をかけられる。

# %%
delta_jax = jit(vmap(grad(bs_call, argnums=0), in_axes=(0, None, None, None, 0)))
deltas = delta_jax(spots, K, T, R, vols)
exact = bs_call_delta(spots, K, T, R, vols)
print(f"\nデルタ {N:,} 件: 自動微分と解析解の最大誤差 {jnp.max(jnp.abs(deltas - exact)):.1e}")
print(f"自動微分のデルタ: {benchmark(delta_jax, spots, K, T, R, vols)}")

# %% [markdown]
# ## 演習
# 1. `N` を 1,000 / 10,000 / 1,000,000 に変えて、速度の差がどう変わるか見る
#    （件数が少ないと、呼び出しのオーバーヘッドの分 JAX の優位は小さくなる）。
# 2. `jax_enable_x64` を外して単精度にすると、速度と誤差がどう変わるか見る。
