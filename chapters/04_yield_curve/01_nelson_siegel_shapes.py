# %% [markdown]
# # 04-01 Nelson–Siegel 曲線の形と、自動微分によるフォワードレート
#
#     y(τ) = β0 + β1 L1(λτ) + β2 L2(λτ)
#     L1(x) = (1 - e^{-x}) / x,  L2(x) = L1(x) - e^{-x}
#
# 4つのパラメータで、右上がり・右下がり・こぶのある曲線などを表せる。
# 中央銀行や市場参加者が広く使うモデル。
#
# 学ぶこと
# - 3つのファクター（水準・傾き・曲率）の意味
# - フォワードレート f(τ) = d/dτ [τ y(τ)] を `jax.grad` で求める
# - `jnp.where` と勾配の NaN（double-where の技法）
#
# 実装は `src/qfn/rates/nelson_siegel.py`。
#
# 実行（リポジトリのルートで）: `uv run chapters/04_yield_curve/01_nelson_siegel_shapes.py`

# %%
import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import matplotlib.pyplot as plt

from qfn.rates import NSParams, discount_factor, ns_forward, ns_loadings, ns_yield
from qfn.utils import save_and_show

tau = jnp.linspace(0.01, 30.0, 300)

# %% [markdown]
# ## 3つのファクターの負荷
# - 水準（1）: すべての満期に同じだけ効く。長期金利を決める
# - 傾き（L1）: 短期ほど大きく効く。短期金利と長期金利の差を決める
# - 曲率（L2）: 中期で最大になる。こぶを作る（λ が大きいほど、こぶは短期側に寄る）

# %%
fig, (ax_load, ax_shape) = plt.subplots(1, 2, figsize=(11, 4))
for lam, ls in [(0.3, "--"), (0.7, "-")]:
    load = ns_loadings(tau, lam)
    for i, name in enumerate(["level (1)", "slope (L1)", "curvature (L2)"]):
        ax_load.plot(tau, load[:, i], ls=ls, color=f"C{i}", label=f"{name}, λ={lam}")
ax_load.set_xlabel("Maturity τ (years)")
ax_load.set_title("Factor loadings")
ax_load.legend(fontsize=7)

# %% [markdown]
# ## パラメータを変えると曲線の形が変わる

# %%
shapes = {
    "normal (upward)": NSParams(0.04, -0.03, 0.0, 0.5),
    "inverted": NSParams(0.03, 0.02, 0.0, 0.5),
    "humped": NSParams(0.03, -0.01, 0.04, 0.5),
}
for name, p in shapes.items():
    ax_shape.plot(tau, 100 * ns_yield(tau, *p), label=name)
ax_shape.set_xlabel("Maturity τ (years)")
ax_shape.set_ylabel("Zero rate (%)")
ax_shape.set_title("Curve shapes")
ax_shape.legend()
fig.tight_layout()
save_and_show(fig, "04-01_loadings_and_shapes")

# %% [markdown]
# ## フォワードレートを自動微分で求める
# 満期 τ までの累積の利回りは τ y(τ)。その τ での変化率が瞬間フォワードレート
# （「τ 年後に始まるごく短い期間の金利」）になる。
#
#     f(τ) = d/dτ [τ y(τ)] = y(τ) + τ y'(τ)
#
# NS には解析式もあるが、自動微分なら曲線の式を変えても書き直さずに済む。

# %%
params = shapes["humped"]
fwd_ad = jax.vmap(jax.grad(lambda t: t * ns_yield(t, *params)))(tau)
fwd_exact = ns_forward(tau, *params)
print(f"フォワードレート: 自動微分と解析式の最大誤差 {jnp.max(jnp.abs(fwd_ad - fwd_exact)):.1e}")

fig, (ax_fwd, ax_df) = plt.subplots(1, 2, figsize=(11, 4))
ax_fwd.plot(tau, 100 * ns_yield(tau, *params), label="zero rate y(τ)")
ax_fwd.plot(tau, 100 * fwd_ad, label="forward f(τ) (autodiff)")
ax_fwd.set_xlabel("Maturity τ (years)")
ax_fwd.set_ylabel("Rate (%)")
ax_fwd.set_title("Zero vs forward (humped curve)")
ax_fwd.legend()

ax_df.plot(tau, discount_factor(tau, *params))
ax_df.set_xlabel("Maturity τ (years)")
ax_df.set_title("Discount factor P(τ) = exp(-y(τ) τ)")
fig.tight_layout()
save_and_show(fig, "04-01_forward_and_discount")

# %% [markdown]
# ## τ = 0 での注意（double-where の技法）
# L1(x) = (1 - e^{-x}) / x は x = 0 で 0/0 になる。`jnp.where(x == 0, 1, (1 - e^{-x}) / x)`
# と書くと値は正しいが、`jnp.where` は両方の分岐を計算するので、勾配に NaN が混ざる。
# 分母を先に安全な値に置き換えておくのが定番の対処（`_l1` を参照）。


# %%
def naive_l1(x):
    return jnp.where(x == 0.0, 1.0, (1.0 - jnp.exp(-x)) / x)


print(f"素朴な書き方の勾配 at x=0: {jax.grad(naive_l1)(0.0)}")
print(
    f"double-where の勾配 at τ=0: {jax.grad(ns_yield)(0.0, *params):.6f}（∂y/∂τ = -β1 λ/2 + β2 λ/2）"
)

# %% [markdown]
# ## 演習
# 1. Svensson モデル（曲率の項をもう1つ、別の λ2 で足したもの）を実装し、
#    こぶが2つある曲線を作る。フォワードレートは自動微分でそのまま求まることを確かめる。
# 2. 割引係数から、1年後に始まる1年物のフォワードレート ln(P(1) / P(2)) を計算し、
#    瞬間フォワード f(τ) を 1〜2年で平均した値と比べる。
