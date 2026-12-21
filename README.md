# Quant Finance Notebook

デリバティブ取引のための金融工学モデル・シミュレーションを、
JAX と NumPyro で実装しながら学んでいくための個人ノートブック集。

## 目的
- 金融工学・確率モデル・数値解析を、実装を通して理解する
- JAX（自動微分・`vmap`・`jit`）と NumPyro（確率的プログラミング）を金融の問題に適用する
- 将来的に、モデル間の比較・リスク分析・シミュレーションへ発展させる
- コードは0から自作せず、色々参考にしながら作成する

## 構成

```
.
├── src/qfn/        # 章をまたいで再利用する共通ライブラリ
│   ├── pricing/    # 価格とグリークス（ブラック・ショールズなど）
│   ├── vol/        # インプライド・ボラティリティ（ニュートン法）とスマイル
│   ├── bayes/      # NumPyro のモデル
│   ├── mc/         # モンテカルロ法（価格パス・分散を減らす手法）
│   ├── rates/      # イールドカーブ（Nelson–Siegel）と債券
│   └── utils/      # 時間測定・図の保存などのヘルパー
├── chapters/       # 学習ノート（章ごとのスクリプトと解説）
├── tests/          # 解析解や scipy との答え合わせ
└── figures/        # スクリプトが出力する図（各章の README から参照）
```

| 章 | 内容 | 状態 |
|---|---|---|
| [`01_black_scholes_autodiff/`](chapters/01_black_scholes_autodiff/) | BS式と、自動微分によるグリークス。`grad`・`vmap`・`jit` の基本 | あり |
| [`02_implied_vol_bayes/`](chapters/02_implied_vol_bayes/) | インプライド・ボラティリティ。ニュートン法から、スマイルの階層ベイズモデル、NUTS と SVI の比較まで | あり |
| [`03_monte_carlo/`](chapters/03_monte_carlo/) | モンテカルロ法。`lax.scan` による価格パス、分散を減らす手法、自動微分によるグリークス、アジアン | あり |
| [`04_yield_curve/`](chapters/04_yield_curve/) | イールドカーブ（Nelson–Siegel）。当てはめ、債券のデュレーション、債券価格からのベイズ推定 | あり |
| `05_heston/` | Heston モデルとキャリブレーション | 予定 |

章のスクリプトは `# %%` でセルに区切ってあり、VS Code などではセルごとに実行できる。
共通の計算は `qfn` から import し、章のファイルはその章で学ぶことに集中させる。

## 環境構築
パッケージ管理には [uv](https://docs.astral.sh/uv/) を使う。Python は 3.11 以上。

```bash
uv sync
```

### Apple Silicon の場合
JAX を動かすには arm64 版の Python が必要。
Conda が有効な場合（プロンプトに `(base)` と表示される場合）は、干渉を避けるため先に無効化する。

```bash
conda deactivate
```

```bash
uv python install 3.11-arm64
```

```bash
uv sync --python 3.11-arm64
```

## 実行方法
スクリプトはリポジトリのルートで実行する（図は `figures/` に保存される）。

```bash
uv run chapters/01_black_scholes_autodiff/01_pricing_greeks.py
```

## テストと静的チェック

```bash
uv run pytest
```

```bash
uv run ruff check .
```

```bash
uv run ruff format .
```
