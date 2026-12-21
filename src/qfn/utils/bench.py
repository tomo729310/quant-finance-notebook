"""JAX のコードを正しく時間測定するためのヘルパー。

JAX で気をつける点は2つある。

1. 非同期で実行される
   関数を呼ぶとすぐに制御が戻り、計算は裏で続いている。
   `block_until_ready()` で計算の完了を待たないと、実際より速く見えてしまう。
2. 初回呼び出しにはコンパイル時間が含まれる
   `jit` した関数は最初の1回でコンパイルされるので、ウォームアップで除外する。
"""

import statistics
import time
from collections.abc import Callable
from dataclasses import dataclass

import jax


@dataclass(frozen=True)
class BenchResult:
    """時間測定の結果（単位は秒）。"""

    median: float
    best: float
    repeats: int

    def __str__(self) -> str:
        return (
            f"median {self.median * 1e3:.3f} ms (best {self.best * 1e3:.3f} ms, n={self.repeats})"
        )


def benchmark(fn: Callable, *args, repeats: int = 20, warmup: int = 2, **kwargs) -> BenchResult:
    """`fn(*args, **kwargs)` の実行時間を測る。

    JAX の配列を返す関数でも、NumPy や素の Python の関数でも使える。
    戻り値に含まれる JAX 配列はすべて `block_until_ready` で完了を待つ。
    """
    for _ in range(warmup):
        jax.block_until_ready(fn(*args, **kwargs))

    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        jax.block_until_ready(fn(*args, **kwargs))
        times.append(time.perf_counter() - start)

    return BenchResult(median=statistics.median(times), best=min(times), repeats=repeats)
