"""qfn: quant-finance-notebook の章をまたいで再利用する共通ライブラリ。

各章 (chapters/) のスクリプトはここから関数を import し、
章のファイル自体は「その章で何を学ぶか」に集中させる。

- pricing: 価格とグリークス
- vol    : インプライド・ボラティリティとスマイル
- bayes  : NumPyro のモデル
- mc     : モンテカルロ法（価格パスの生成・分散を減らす手法）
- rates  : イールドカーブ（Nelson–Siegel）と債券
- utils  : 時間測定・図の保存
"""

__all__ = ["bayes", "mc", "pricing", "rates", "utils", "vol"]
