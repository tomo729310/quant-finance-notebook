# 01 ブラック・ショールズと自動微分

## 理論の要点
配当なしのヨーロピアン・コールの価格は次の式で表される。

$$
C = S N(d_1) - K e^{-rT} N(d_2), \quad
d_1 = \frac{\ln(S/K) + (r + \sigma^2/2)T}{\sigma\sqrt{T}}, \quad
d_2 = d_1 - \sigma\sqrt{T}
$$

グリークスは、この価格をパラメータで偏微分したもの。
解析解は `src/qfn/pricing/black_scholes.py` にまとめてある。

## JAX で注目する点
| スクリプト | 内容 | JAX の機能 |
|---|---|---|
| `01_pricing_greeks.py` | 価格と5つのグリークスを自動微分で求め、解析解と答え合わせする | `grad`、`grad` の2回重ね（ガンマ） |
| `02_jax_vs_numpy.py` | 素の Python / NumPy / JAX の速度を正しい方法で比較する | `jit`、`vmap`、`block_until_ready` |
| `03_vol_scan.py` | σ を変えたときの価格とベガをグラフにする | `vmap` の `in_axes` |

## 図
スクリプトを実行すると更新される（リポジトリのルートで実行し、`figures/` に保存）。

**03_vol_scan.py: σ を変えたときの価格とベガ**

![01-03_vol_scan](../../figures/01-03_vol_scan.png)

## 実行方法
リポジトリのルートで実行する。

```bash
uv run chapters/01_black_scholes_autodiff/01_pricing_greeks.py
```

各スクリプトは `# %%` でセルに区切ってあるので、VS Code などではセルごとに実行できる。

## 演習
各スクリプトの末尾に演習問題がある。
