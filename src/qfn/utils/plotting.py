"""図の保存と表示のヘルパー。"""

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt

FIGURES_DIR = Path("figures")


def save_and_show(fig, name: str, figures_dir: Path | str = FIGURES_DIR) -> Path:
    """図を `figures/<name>.png` に保存し、画面がある環境なら表示もする。

    画面のない環境（サーバーや CI、MPLBACKEND=Agg）では保存だけを行う。
    保存先はカレントディレクトリからの相対パスなので、リポジトリのルートで実行する前提。
    """
    out_dir = Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.png"
    # メタデータ（matplotlib のバージョンなど）を書き込まず、再実行しても同じファイルになるようにする
    fig.savefig(path, dpi=150, bbox_inches="tight", metadata={"Software": None})
    print(f"図を保存しました: {path}")

    if matplotlib.get_backend().lower() != "agg":
        plt.show()
    plt.close(fig)
    return path
