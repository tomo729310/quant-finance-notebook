import jax.numpy as jnp
import matplotlib.pyplot as plt

from qfn.utils import benchmark, save_and_show


def test_benchmark_returns_positive_times():
    result = benchmark(lambda x: jnp.sin(x).sum(), jnp.ones(1000), repeats=3, warmup=1)
    assert result.repeats == 3
    assert 0 < result.best <= result.median


def test_save_and_show_writes_png(tmp_path):
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    path = save_and_show(fig, "sample", figures_dir=tmp_path)
    assert path == tmp_path / "sample.png"
    assert path.stat().st_size > 0
