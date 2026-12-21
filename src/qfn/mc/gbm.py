"""幾何ブラウン運動（GBM）による価格パスの生成。

リスク中立測度の下で dS = r S dt + σ S dW。対数をとると厳密に解けて、
    ln S_{t+Δt} = ln S_t + (r - σ²/2) Δt + σ √Δt Z,  Z ~ Normal(0, 1)

JAX で学ぶ点
- 乱数は鍵（key）を明示的に渡す。同じ鍵からは同じ乱数が出るので、
  「同じ乱数で条件だけ変えて比べる」（共通乱数）が簡単にできる
- 時間方向の更新は `jax.lax.scan` で書く。scan は「状態を持ち回りながら、
  各時点の出力を積み上げる」ループで、jit でコンパイルできる
- パス数・時点数は配列の形を決めるので、jit では静的引数（static_argnames）にする
"""

from functools import partial

import jax
import jax.numpy as jnp


@partial(jax.jit, static_argnames=("n_paths", "antithetic"))
def gbm_terminal(key, S0, T, r, sigma, n_paths, antithetic=False):
    """満期 T の価格 S_T だけを n_paths 本生成する（ヨーロピアン用）。

    antithetic=True なら、Z と -Z を対にして使う（対称変量法）。
    戻り値の前半が Z、後半が -Z に対応する。
    """
    if antithetic:
        if n_paths % 2:
            raise ValueError("antithetic=True では n_paths を偶数にする")
        z_half = jax.random.normal(key, (n_paths // 2,))
        z = jnp.concatenate([z_half, -z_half])
    else:
        z = jax.random.normal(key, (n_paths,))
    return S0 * jnp.exp((r - 0.5 * sigma**2) * T + sigma * jnp.sqrt(T) * z)


@partial(jax.jit, static_argnames=("n_steps", "n_paths"))
def gbm_paths(key, S0, T, r, sigma, n_steps, n_paths):
    """時点 0, Δt, ..., T の価格パスを生成する。戻り値の形は [n_steps + 1, n_paths]。"""
    dt = T / n_steps
    drift = (r - 0.5 * sigma**2) * dt
    vol = sigma * jnp.sqrt(dt)
    z = jax.random.normal(key, (n_steps, n_paths))

    def step(log_s, z_t):
        # 状態（各パスの ln S）を1時点進め、その値を出力として積み上げる
        log_s = log_s + drift + vol * z_t
        return log_s, log_s

    log_s0 = jnp.full((n_paths,), jnp.log(S0))
    _, log_path = jax.lax.scan(step, log_s0, z)
    return jnp.exp(jnp.concatenate([log_s0[None, :], log_path], axis=0))
