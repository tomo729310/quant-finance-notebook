import jax
import matplotlib

# テストは倍精度で行い、解析解と厳しめの許容誤差で照合する
jax.config.update("jax_enable_x64", True)

# テスト中に図のウィンドウを開かない
matplotlib.use("Agg")
