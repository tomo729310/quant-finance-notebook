"""債券価格から Nelson–Siegel 曲線を推定する NumPyro モデル。"""

import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist

from qfn.rates.bonds import BondSchedule, bond_price
from qfn.rates.nelson_siegel import ns_yield


def ns_bond_model(schedule: BondSchedule, market_price=None, tau_grid=None):
    """観測された債券価格 = NS 曲線で割り引いた価格 + 誤差。

    - beta0（長期の水準）、beta1（短期 - 長期）、beta2（こぶ）は、金利として
      ありうる範囲（数%）を中心にした正規分布
    - lam は正なので LogNormal。中央値 0.5 はこぶが 3〜4年付近にくる値
    - noise は額面 100 あたりの価格誤差

    `tau_grid` を渡すと、その満期でのゼロ金利を "curve" として記録する
    （事後分布から曲線の帯を描くため）。
    """
    beta0 = numpyro.sample("beta0", dist.Normal(0.03, 0.02))
    beta1 = numpyro.sample("beta1", dist.Normal(0.0, 0.03))
    beta2 = numpyro.sample("beta2", dist.Normal(0.0, 0.05))
    lam = numpyro.sample("lam", dist.LogNormal(jnp.log(0.5), 0.5))
    noise = numpyro.sample("noise", dist.HalfNormal(0.5))

    price = numpyro.deterministic("price", bond_price(schedule, beta0, beta1, beta2, lam))
    if tau_grid is not None:
        numpyro.deterministic("curve", ns_yield(tau_grid, beta0, beta1, beta2, lam))

    with numpyro.plate("bonds", schedule.amounts.shape[0]):
        numpyro.sample("obs", dist.Normal(price, noise), obs=market_price)
