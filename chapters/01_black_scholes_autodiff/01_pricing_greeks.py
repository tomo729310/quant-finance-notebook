# %% [markdown]
# # 01-01 ブラック・ショールズ価格と、自動微分によるグリークス
#
# 学ぶこと
# - `jax.grad(f, argnums=i)` で「i番目の引数での偏微分」を求める
# - `grad` を2回重ねると2階微分（ガンマ）になる
# - 自動微分の結果を、解析的なグリークスと答え合わせする
#
# 実行（リポジトリのルートで）: `uv run chapters/01_black_scholes_autodiff/01_pricing_greeks.py`

# %%
import jax

# 金融の計算では倍精度にしておくと、解析解との比較やIVの逆算で誤差が小さくなる
jax.config.update("jax_enable_x64", True)

from jax import grad

from qfn.pricing import (
    bs_call,
    bs_call_delta,
    bs_call_rho,
    bs_call_theta,
    bs_gamma,
    bs_vega,
)

# %% [markdown]
# ## パラメータ
# 引数の並びは (S, K, T, r, sigma) で、`argnums` はこの順番の番号を指す。

# %%
S, K, T, r, sigma = 100.0, 100.0, 1.0, 0.05, 0.2
args = (S, K, T, r, sigma)

price = bs_call(*args)
print(f"コール価格: {price:.4f}")

# %% [markdown]
# ## 自動微分でグリークスを求める
# | グリーク | 微分 | argnums |
# |---|---|---|
# | デルタ | ∂C/∂S | 0 |
# | ガンマ | ∂²C/∂S² | 0 を2回 |
# | セータ | -∂C/∂T | 2（符号反転） |
# | ロー | ∂C/∂r | 3 |
# | ベガ | ∂C/∂σ | 4 |

# %%
delta = grad(bs_call, argnums=0)(*args)
gamma = grad(grad(bs_call, argnums=0), argnums=0)(*args)
theta = -grad(bs_call, argnums=2)(*args)
rho = grad(bs_call, argnums=3)(*args)
vega = grad(bs_call, argnums=4)(*args)

# %% [markdown]
# ## 解析解と答え合わせ

# %%
rows = [
    ("デルタ", delta, bs_call_delta(*args), "原資産価格が1動いたときの価格変化"),
    ("ガンマ", gamma, bs_gamma(*args), "原資産価格が1動いたときのデルタの変化"),
    ("セータ", theta, bs_call_theta(*args), "1年経過したときの価格変化"),
    ("ロー", rho, bs_call_rho(*args), "金利が1（=100%）動いたときの価格変化"),
    ("ベガ", vega, bs_vega(*args), "ボラティリティが1（=100%）動いたときの価格変化"),
]

print(f"\n{'':<6}{'自動微分':>12}{'解析解':>12}{'差':>12}")
for name, ad, exact, _ in rows:
    print(f"{name:<6}{ad:>12.6f}{exact:>12.6f}{abs(ad - exact):>12.1e}")

print()
for name, _, _, meaning in rows:
    print(f"{name}: {meaning}")

# %% [markdown]
# ## 演習
# 1. プット（`qfn.pricing.bs_put`）でも同じようにグリークスを求め、
#    デルタが「コールのデルタ − 1」になることを確かめる。
# 2. `jax.grad` の代わりに `jax.jacfwd` / `jax.jacrev` を使い、
#    5つの引数での偏微分をまとめて求めてみる（ヒント: `argnums=(0, 1, 2, 3, 4)`）。
# 3. ガンマを `jax.hessian` で求めてみる。
