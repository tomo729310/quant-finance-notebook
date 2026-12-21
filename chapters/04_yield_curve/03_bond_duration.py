# %% [markdown]
# # 04-03 債券の価格・デュレーション・ファクター感応度
#
# 曲線が決まれば、利付債はキャッシュフローを割り引いて価格が求まる。
# 価格を金利で微分すると、金利リスクの指標が得られる。
#
# 学ぶこと
# - 満期の違う債券をパディングで1つの配列に並べ、まとめて計算する
# - デュレーション・コンベクシティを `jax.grad` で求める（金利の平行移動での微分）
# - NS の各ファクター（水準・傾き・曲率）への感応度を `jax.jacfwd` でまとめて求める
#
# 実装は `src/qfn/rates/bonds.py`。
#
# 実行（リポジトリのルートで）: `uv run chapters/04_yield_curve/03_bond_duration.py`

# %%
import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from qfn.rates import NSParams, bond_price, bond_schedule, ns_yield
from qfn.utils import save_and_show

CURVE = NSParams(beta0=0.04, beta1=-0.025, beta2=0.02, lam=0.6)

# %% [markdown]
# ## 債券を並べる
# 満期 2・5・10・30年、クーポン 3%（年2回払い）の債券。
# キャッシュフローの本数が違うので、最大本数（60本）に合わせてゼロで埋める。

# %%
maturities = [2.0, 5.0, 10.0, 30.0]
names = [f"{m:.0f}Y" for m in maturities]
sched = bond_schedule([0.03] * 4, maturities)
print(f"キャッシュフロー表の形: {sched.amounts.shape}（債券の数, 最大の支払回数）")

prices = bond_price(sched, *CURVE)

# %% [markdown]
# ## デュレーションとコンベクシティ
# 全満期の金利を s だけ平行移動したときの価格 P(s) を考える。
#
#     デュレーション   D = -P'(0) / P
#     コンベクシティ   C = P''(0) / P
#
# 連続複利では、D は「キャッシュフローの現在価値で重みづけした平均の支払時点」と一致する。


# %%
def price_with_shift(s):
    return bond_price(sched, *CURVE, shift=s)


dP = jax.jacfwd(price_with_shift)(0.0)  # 4本の債券の1階微分をまとめて
d2P = jax.jacfwd(jax.jacfwd(price_with_shift))(0.0)
duration = -dP / prices
convexity = d2P / prices

# 公式で検算: Σ t × PV / Σ PV
pv = sched.amounts * jnp.exp(-ns_yield(sched.times, *CURVE) * sched.times)
duration_formula = jnp.sum(sched.times * pv, axis=1) / jnp.sum(pv, axis=1)

print(f"\n{'':>5}{'価格':>10}{'D (AD)':>10}{'D (公式)':>10}{'C':>10}")
for i, n in enumerate(names):
    print(
        f"{n:>5}{prices[i]:>10.3f}{duration[i]:>10.3f}{duration_formula[i]:>10.3f}{convexity[i]:>10.2f}"
    )

# %% [markdown]
# ## 金利が大きく動いたときの近似の精度
# 価格の変化を、デュレーションだけ（1次）と、コンベクシティも入れたもの（2次）で近似する。
#
#     ΔP / P ≈ -D Δs + (1/2) C Δs²

# %%
shifts = jnp.linspace(-0.03, 0.03, 61)
actual = jax.vmap(price_with_shift)(shifts) / prices - 1.0  # [61, 4]
first = -duration * shifts[:, None]
second = first + 0.5 * convexity * shifts[:, None] ** 2

i30 = names.index("30Y")
print(f"\n30Y 債、金利 +200bp のとき: 実際 {actual[50, i30]:.2%}、", end="")
print(f"1次近似 {first[50, i30]:.2%}、2次近似 {second[50, i30]:.2%}")

# %% [markdown]
# ## ファクターごとの感応度
# 平行移動は「水準ファクター β0 が動く」ことに対応する。
# 実際の金利の動きには傾き（β1）や曲率（β2）の変化もあるので、
# 3つのファクターそれぞれについて価格の感応度を求める。
#
# `jax.jacfwd` は「出力4つ（債券）× 入力3つ（ファクター）」のヤコビ行列を一度に求める。

# %%
factor_jac = jax.jacfwd(lambda b: bond_price(sched, b[0], b[1], b[2], CURVE.lam), argnums=0)(
    jnp.array(CURVE[:3])
)
# 1bp 動いたときの価格変化（額面 100 あたり）
factor_bp = factor_jac * 1e-4
print(f"\n{'':>5}{'水準 β0':>12}{'傾き β1':>12}{'曲率 β2':>12}   （1bp あたりの価格変化）")
for i, n in enumerate(names):
    print(f"{n:>5}" + "".join(f"{v:>12.4f}" for v in factor_bp[i]))

# %% [markdown]
# 傾き β1 は短期ほど効くので、長期債ほど「水準」に比べて「傾き」への感応度が小さい。
# 曲率 β2 は中期で効くので、5Y・10Y 債で相対的に大きい。

# %% [markdown]
# ## 図

# %%
fig, (ax_conv, ax_fac) = plt.subplots(1, 2, figsize=(11, 4))
ax_conv.plot(1e4 * shifts, 100 * actual[:, i30], "k", label="actual")
ax_conv.plot(1e4 * shifts, 100 * first[:, i30], "--", label="duration only")
ax_conv.plot(1e4 * shifts, 100 * second[:, i30], ":", label="duration + convexity")
ax_conv.set_xlabel("Parallel shift (bp)")
ax_conv.set_ylabel("Price change (%)")
ax_conv.set_title("30Y bond: price change vs approximation")
ax_conv.legend()
ax_conv.grid(True, alpha=0.3)

x = np.arange(len(names))
width = 0.25
for j, label in enumerate(["level β0", "slope β1", "curvature β2"]):
    ax_fac.bar(x + (j - 1) * width, -factor_bp[:, j], width, label=label)
ax_fac.set_xticks(x, names)
ax_fac.set_ylabel("Price loss per +1bp factor move")
ax_fac.set_title("Factor sensitivities (autodiff)")
ax_fac.legend()
fig.tight_layout()
save_and_show(fig, "04-03_duration_factors")

# %% [markdown]
# ## 演習
# 1. キーレート・デュレーション: 2・5・10・30年のゼロ金利をそれぞれ 1bp 動かしたときの
#    感応度を求める（ヒント: 曲線を節点のゼロ金利の線形補間で表し、節点の値で `jacfwd` する）。
# 2. 2Y 債と 10Y 債を組み合わせ、30Y 債の水準と傾きの感応度を打ち消す（ヘッジする）比率を
#    連立方程式で求める。
