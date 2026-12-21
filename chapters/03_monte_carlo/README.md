# 03 モンテカルロ法によるオプション価格

## 理論の要点
リスク中立測度の下では、オプション価格は「割引したペイオフの期待値」になる。

$$
V = e^{-rT}\,\mathbb{E}^{\mathbb{Q}}[\text{payoff}]
$$

モンテカルロ法では、株価のパスを多数生成し、ペイオフの平均で期待値を近似する。
誤差は 1/√N でしか減らないので、分散を減らす工夫が重要になる。

ライブラリ側の実装は次のとおり。
- `src/qfn/mc/gbm.py`: GBM の価格パス（`lax.scan`）
- `src/qfn/mc/estimator.py`: 平均と標準誤差
- `src/qfn/mc/european.py`: ヨーロピアン（対称変量法・制御変量法）
- `src/qfn/mc/asian.py`: 算術平均アジアン（幾何平均を制御変量に使う）
- `src/qfn/pricing/asian.py`: 幾何平均アジアンの解析解

## JAX で注目する点
| スクリプト | 内容 | JAX の機能 |
|---|---|---|
| `01_gbm_paths.py` | 価格パスを作り、満期の分布とマルチンゲール性を確かめる | `random.split`、`lax.scan`、静的引数つきの `jit` |
| `02_european_variance_reduction.py` | BS式と比べて収束を確かめ、分散を減らす手法を比べる | `jit`、鍵の使い分け |
| `03_pathwise_greeks.py` | MC 価格を自動微分してグリークスを求める。ガンマの失敗と対処 | 鍵を固定した `grad`、`jax.nn.softplus` |
| `04_asian_option.py` | 算術平均アジアンを制御変量法で求め、グリークスも出す | 経路依存ペイオフ、`grad(argnums=(0, 1))` |

## 結果の要点
- 誤差は 1/√N で減る。精度を10倍にするには100倍のパスが必要
- ヨーロピアンでは、分散が対称変量法で約1/1.5、制御変量法（割引した S_T）で約1/5 になる
- アジアンでは、幾何平均を制御変量にすると分散が約1/860 になる（ペイオフの相関 0.9995）
- 鍵を固定した MC 価格を `jax.grad` で微分すると、デルタ・ベガが解析解とよく一致する
- ただしガンマは 0 になってしまう。ペイオフを滑らかにすると求まるが、偏りと分散のトレードオフがある
- 差分でグリークスを求めるときは、共通乱数（同じ鍵）を使わないと誤差が爆発する

## 図
スクリプトを実行すると更新される（リポジトリのルートで実行し、`figures/` に保存）。

**01_gbm_paths.py: 価格パスと満期の分布**

![03-01_gbm_paths](../../figures/03-01_gbm_paths.png)

**02_european_variance_reduction.py: 誤差の収束**

![03-02_convergence](../../figures/03-02_convergence.png)

**03_pathwise_greeks.py: ペイオフを滑らかにしたガンマ**

![03-03_smoothed_gamma](../../figures/03-03_smoothed_gamma.png)

**04_asian_option.py: 算術平均と幾何平均のペイオフ**

![03-04_asian_control_variate](../../figures/03-04_asian_control_variate.png)

## 実行方法
リポジトリのルートで実行する。図は `figures/` に保存される。

```bash
uv run chapters/03_monte_carlo/02_european_variance_reduction.py
```
