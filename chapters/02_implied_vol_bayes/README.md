# 02 インプライド・ボラティリティのベイズ推定

## 理論の要点
インプライド・ボラティリティ（IV）は、市場で観測されたオプション価格を
BS式で再現する σ のこと。BS式の逆関数は閉じた形で書けないので、数値的に求める。

この章では、標準的なニュートン法から始めて、ベイズ推定へ段階的に進む。

1. 1つの価格から σ を求める（ニュートン法と、最も単純なベイズモデル）
2. 気配値の誤差も推定し、σ の不確実性を幅として得る
3. 複数の行使価格を1つのモデルで同時に推定し、スマイル全体を得る（階層モデル）
4. 同じモデルを MCMC と変分推論で解き比べる

ライブラリ側の実装は次のとおり。
- `src/qfn/vol/implied.py`: ニュートン法の IV
- `src/qfn/vol/smile.py`: スマイルの式と合成データ
- `src/qfn/bayes/implied_vol.py`: NumPyro のモデル

## JAX / NumPyro で注目する点
| スクリプト | 内容 | 機能 |
|---|---|---|
| `01_iv_point_estimate.py` | 1つの市場価格から σ を推定する（観測誤差は固定） | `numpyro.sample`、`NUTS`、`az.from_numpyro` |
| `02_iv_newton.py` | ニュートン法の IV を多数の行使価格でまとめて解き、brentq と比べる | `lax.while_loop`、`grad`、`vmap`、`NamedTuple`（pytree） |
| `03_iv_noise_model.py` | σ と気配値の誤差を同時に推定し、予測チェックを行う | `LogNormal` / `HalfNormal`、`plate`、`Predictive`、`hpdi` |
| `04_smile_hierarchical.py` | 13 本の行使価格からスマイル全体を推定し、ニュートン法と精度を比べる | 階層モデル、非中心化パラメータ化、入れ子の `plate`、発散の確認 |
| `05_nuts_vs_svi.py` | 04 のモデルを NUTS と SVI で解き比べる | `SVI`、`AutoNormal`、`Trace_ELBO`、`Predictive(guide=...)` |

## 結果の要点（合成データ）
- ニュートン法は vmap + jit で 1万件を数 ms で解ける。1件ずつ brentq で解くより大幅に速い
- ノイズを含む価格では、行使価格ごとにニュートン法で解くより、階層モデルの方が
  真の σ に近い（04 では RMSE がおよそ半分）
- 行使価格ごとの気配値が1つだけだと、行使価格ごとのずれ（tau）と気配値の誤差（noise）を
  区別しにくく、2つの事後分布が広がる。データによっては NUTS の発散も増える。
  気配値が複数あれば、そのばらつきから noise が決まる（04 の演習1）
- SVI（AutoNormal）は NUTS より速いが、パラメータの不確実性を小さく見積もる（05）

## 実行方法
リポジトリのルートで実行する。図は `figures/` に保存される。

```bash
uv run chapters/02_implied_vol_bayes/04_smile_hierarchical.py
```

## 今後の発展
- プットも含めた OTM オプションだけでスマイルを推定する
- 満期の異なるオプションを加え、ボラティリティ・サーフェスに広げる
- ニュートン法の IV を `jax.custom_jvp` で微分可能にする（02 の演習3）
