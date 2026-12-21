"""qfn: quant-finance-notebook の章をまたいで再利用する共通ライブラリ。

各章 (chapters/) のスクリプトはここから関数を import し、
章のファイル自体は「その章で何を学ぶか」に集中させる。
"""

__all__ = ["pricing", "utils"]
