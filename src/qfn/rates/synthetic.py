"""イールドカーブの学習用の合成データ。"""

import jax

from qfn.rates.bonds import bond_price, bond_schedule
from qfn.rates.nelson_siegel import NSParams


def make_bond_quotes(key, coupons, maturities, params: NSParams, noise_sd, freq=2):
    """真の NS 曲線で利付債の価格を計算し、正規ノイズを加える。

    戻り値: (観測価格, 真の価格, キャッシュフロー表)
    """
    schedule = bond_schedule(coupons, maturities, freq=freq)
    true_price = bond_price(schedule, *params)
    noise = noise_sd * jax.random.normal(key, true_price.shape)
    return true_price + noise, true_price, schedule
