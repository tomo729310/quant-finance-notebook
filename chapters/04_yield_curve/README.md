# 04 イールドカーブ（Nelson–Siegel）

## 理論の要点
イールドカーブは、満期ごとのゼロ金利（割引率）を表す曲線。
Nelson–Siegel モデルは、4つのパラメータでこれを表す。

$$
y(\tau) = \beta_0 + \beta_1 \frac{1 - e^{-\lambda\tau}}{\lambda\tau}
+ \beta_2 \left(\frac{1 - e^{-\lambda\tau}}{\lambda\tau} - e^{-\lambda\tau}\right)
$$

- β0: 水準（長期金利）、β1: 傾き（短期 − 長期）、β2: 曲率（中期のこぶ）、λ: こぶの位置
- 割引係数 P(τ) = exp(−y(τ)τ)、瞬間フォワードレート f(τ) = d/dτ [τ y(τ)]

ライブラリ側の実装は次のとおり。
- `src/qfn/rates/nelson_siegel.py`: 曲線、負荷、フォワード、割引係数
- `src/qfn/rates/bonds.py`: 利付債のキャッシュフロー表（パディング）と価格
- `src/qfn/rates/fit.py`: プロファイル法と BFGS のマルチスタート
- `src/qfn/rates/synthetic.py`: 合成データ
- `src/qfn/bayes/yield_curve.py`: 債券価格から曲線を推定する NumPyro モデル

## JAX / NumPyro で注目する点
| スクリプト | 内容 | 機能 |
|---|---|---|
| `01_nelson_siegel_shapes.py` | ファクターの意味と曲線の形。フォワードレートを自動微分で求める | `grad`、`vmap`、double-where の技法 |
| `02_fit_least_squares.py` | ノイズのあるゼロ金利に曲線を当てはめる | `vmap` したプロファイル法、`jax.scipy.optimize.minimize`、スケーリング、マルチスタート |
| `03_bond_duration.py` | 債券価格、デュレーション、コンベクシティ、ファクター感応度 | パディング、`jacfwd`（1階・2階）、ヤコビ行列 |
| `04_bayesian_curve.py` | 債券価格から曲線をベイズ推定し、不確実性を満期ごとに見る | 価格計算を含むモデル、`deterministic`、事後サンプルへの `vmap` |

## 結果の要点
- フォワードレートは、自動微分と解析式が機械精度（1e-17）で一致する
- BFGS は、パラメータと損失のスケールをそろえないと進まない。
  そろえても λ の初期値によっては別の局所解に止まるので、マルチスタートが要る
- 30年債では、金利 +200bp のとき、デュレーションだけの近似は −37.6%（実際は −29.7%）。
  コンベクシティを入れると −28.2% まで近づく
- ベイズ推定の不確実性は短期側で最も大きい。短期債はデュレーションが小さく、
  わずかな価格の誤差が大きな金利の誤差になるため
- 外挿（債券のない長期側）の帯が狭いのは、NS の式の形がそうさせているだけで、
  データからわかったことではない

## 図
スクリプトを実行すると更新される（リポジトリのルートで実行し、`figures/` に保存）。

**01_nelson_siegel_shapes.py: ファクターの負荷と曲線の形**

![04-01_loadings_and_shapes](../../figures/04-01_loadings_and_shapes.png)

**01_nelson_siegel_shapes.py: ゼロ金利・フォワードレート・割引係数**

![04-01_forward_and_discount](../../figures/04-01_forward_and_discount.png)

**02_fit_least_squares.py: λ のプロファイルと当てはめた曲線**

![04-02_fit](../../figures/04-02_fit.png)

**03_bond_duration.py: 近似の精度とファクター感応度**

![04-03_duration_factors](../../figures/04-03_duration_factors.png)

**04_bayesian_curve.py: 事後分布の誤差と帯（bp）**

![04-04_bayesian_curve](../../figures/04-04_bayesian_curve.png)

## 実行方法
リポジトリのルートで実行する。図は `figures/` に保存される。

```bash
uv run chapters/04_yield_curve/04_bayesian_curve.py
```
