"""インプライド・ボラティリティの NumPyro モデル。

どのモデルも `market_price=None` で呼ぶと観測なしの生成モデルになるので、
`numpyro.infer.Predictive` で事前予測（prior predictive）を作れる。
"""

import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist

from qfn.pricing.black_scholes import bs_call
from qfn.vol.smile import forward_log_moneyness


def iv_noise_model(S, K, T, r, market_price=None, n_obs=None):
    """1つのオプションについて、σ と観測誤差の両方を推定するモデル。

    同じオプションの気配値が n_obs 個あり、それぞれ理論価格の周りに
    未知の標準偏差 noise でばらつくと考える。

    - sigma: LogNormal。σ > 0 を自然に保ち、ATM 付近（20%前後）を中心にする
    - noise: HalfNormal。誤差は正で、小さいほどもっともらしいと考える
    """
    if market_price is not None:
        n_obs = jnp.shape(market_price)[0]

    sigma = numpyro.sample("sigma", dist.LogNormal(jnp.log(0.2), 0.5))
    noise = numpyro.sample("noise", dist.HalfNormal(0.5))
    price = numpyro.deterministic("price", bs_call(S, K, T, r, sigma))

    with numpyro.plate("quotes", n_obs):
        numpyro.sample("obs", dist.Normal(price, noise), obs=market_price)


def smile_model(S, K, T, r, market_price=None, n_quotes=1):
    """複数の行使価格から、スマイル全体を同時に推定する階層モデル。

    log σ_i = atm_log_vol + skew * m_i + curvature * m_i^2 + tau * z_i
    気配値_ij ~ Normal(BS(σ_i), noise)   （j = 1..n_quotes）

    - 2次式の部分がスマイルの「形」を、tau * z_i が行使価格ごとのずれを表す
    - z_i ~ Normal(0, 1) とし tau を掛ける「非中心化パラメータ化」で書いている。
      log σ_i ~ Normal(平均, tau) と直接書く（中心化）と、tau が小さいとき
      事後分布が漏斗（funnel）状になり、NUTS が発散しやすい
    - 行使価格ごとの気配値が1つだけだと、「行使価格ごとのずれ（tau）」と
      「気配値の誤差（noise）」を区別しにくく（識別しにくく）、2つの事後分布が広がり、
      データによっては発散も増える。同じ行使価格に複数の気配値があれば、
      そのばらつきから noise が決まる
    - 行使価格ごとに別々に IV を求めるのに比べ、情報を共有するので
      ノイズに強く、なめらかなスマイルになる

    market_price の形は [n_quotes, n_strikes]。
    """
    K = jnp.asarray(K)
    m = forward_log_moneyness(S, K, T, r)
    if market_price is not None:
        n_quotes = jnp.shape(market_price)[0]

    atm_log_vol = numpyro.sample("atm_log_vol", dist.Normal(jnp.log(0.2), 0.5))
    skew = numpyro.sample("skew", dist.Normal(0.0, 1.0))
    curvature = numpyro.sample("curvature", dist.Normal(0.0, 2.0))
    tau = numpyro.sample("tau", dist.HalfNormal(0.1))
    noise = numpyro.sample("noise", dist.HalfNormal(0.2))

    with numpyro.plate("strikes", K.shape[0]):
        z = numpyro.sample("z", dist.Normal(0.0, 1.0))
        log_sigma = atm_log_vol + skew * m + curvature * m**2 + tau * z
        sigma = numpyro.deterministic("sigma", jnp.exp(log_sigma))
        price = numpyro.deterministic("price", bs_call(S, K, T, r, sigma))
        # 行使価格の plate（右端の次元）の内側に、気配値の plate（その左の次元）を重ねる
        with numpyro.plate("quotes", n_quotes, dim=-2):
            numpyro.sample("obs", dist.Normal(price, noise), obs=market_price)
