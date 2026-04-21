"""
plot_trajectory.py

把 deploy_runtime.py --log_dir 导出的 traj_*.npz 画成轨迹图.

用法:
    python plot_trajectory.py logs/traj_20261104_152310.npz
    python plot_trajectory.py logs/traj_20261104_152310.npz -o my_plot.png
    python plot_trajectory.py logs/traj_20261104_152310.npz --show        # 交互窗口
    python plot_trajectory.py logs/                                        # 目录下画最新一个

.npz 字段:
    action_ts  : (N,)   VLA 每条 action 相对起点的秒
    action_vec : (N, 7) [dx, dy, dz, droll, dpitch, dyaw, gripper]
    ee_ts      : (M,)   控制环每 tick 的时间
    ee_xyz     : (M, 3) 真实 EE 位置 (m)
    ee_rpy     : (M, 3) 真实 EE 欧拉角 (rad, xyz intrinsic)
"""

import argparse
from pathlib import Path

import numpy as np


def _resolve_npz(path_or_dir: str) -> Path:
    p = Path(path_or_dir)
    if p.is_file():
        return p
    if p.is_dir():
        files = sorted(p.glob("traj_*.npz"))
        if not files:
            raise FileNotFoundError(f"目录里没有 traj_*.npz: {p}")
        return files[-1]
    raise FileNotFoundError(f"路径不存在: {p}")


def plot(npz_path: Path, out_path: Path = None, show: bool = False) -> None:
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = np.load(npz_path)
    at = data["action_ts"]
    av = data["action_vec"]
    et = data["ee_ts"]
    ex = data["ee_xyz"]
    er = data["ee_rpy"]

    fig, axes = plt.subplots(3, 2, figsize=(12, 10))
    labels_xyz = ["x", "y", "z"]
    labels_rpy = ["roll", "pitch", "yaw"]

    # 第一行: VLA action delta xyz / rpy
    if len(at):
        for j, lab in enumerate(labels_xyz):
            axes[0, 0].plot(at, av[:, j], label=f"d{lab}")
        axes[0, 0].set_title(f"VLA action Δxyz (m)   N={len(at)}")
        axes[0, 0].set_xlabel("t (s)"); axes[0, 0].legend(); axes[0, 0].grid(True)

        for j, lab in enumerate(labels_rpy):
            axes[0, 1].plot(at, av[:, 3 + j], label=f"d{lab}")
        axes[0, 1].set_title("VLA action Δrpy (rad)")
        axes[0, 1].set_xlabel("t (s)"); axes[0, 1].legend(); axes[0, 1].grid(True)
    else:
        axes[0, 0].set_title("no action data"); axes[0, 1].set_title("no action data")

    # 第二行: 真实 EE xyz / rpy
    if len(et):
        for j, lab in enumerate(labels_xyz):
            axes[1, 0].plot(et, ex[:, j], label=lab)
        axes[1, 0].set_title(f"realized EE xyz (m)   M={len(et)}")
        axes[1, 0].set_xlabel("t (s)"); axes[1, 0].legend(); axes[1, 0].grid(True)

        for j, lab in enumerate(labels_rpy):
            axes[1, 1].plot(et, er[:, j], label=lab)
        axes[1, 1].set_title("realized EE rpy (rad)")
        axes[1, 1].set_xlabel("t (s)"); axes[1, 1].legend(); axes[1, 1].grid(True)
    else:
        axes[1, 0].set_title("no ee data"); axes[1, 1].set_title("no ee data")

    # 第三行: EE 空间轨迹 xy / xz
    if len(et):
        axes[2, 0].plot(ex[:, 0], ex[:, 1], "b-")
        axes[2, 0].scatter(ex[0, 0], ex[0, 1], c="g", s=40, label="start")
        axes[2, 0].scatter(ex[-1, 0], ex[-1, 1], c="r", s=40, label="end")
        axes[2, 0].set_title("EE trajectory XY")
        axes[2, 0].set_xlabel("x (m)"); axes[2, 0].set_ylabel("y (m)")
        axes[2, 0].axis("equal"); axes[2, 0].legend(); axes[2, 0].grid(True)

        axes[2, 1].plot(ex[:, 0], ex[:, 2], "b-")
        axes[2, 1].scatter(ex[0, 0], ex[0, 2], c="g", s=40, label="start")
        axes[2, 1].scatter(ex[-1, 0], ex[-1, 2], c="r", s=40, label="end")
        axes[2, 1].set_title("EE trajectory XZ")
        axes[2, 1].set_xlabel("x (m)"); axes[2, 1].set_ylabel("z (m)")
        axes[2, 1].axis("equal"); axes[2, 1].legend(); axes[2, 1].grid(True)
    else:
        axes[2, 0].set_title("no ee data"); axes[2, 1].set_title("no ee data")

    plt.tight_layout()

    if show:
        plt.show()
    else:
        if out_path is None:
            out_path = npz_path.with_suffix(".png")
        plt.savefig(out_path, dpi=120)
        print(f"saved plot → {out_path}")
    plt.close()


def main() -> None:
    p = argparse.ArgumentParser(description="plot trajectory dumped by deploy_runtime.py")
    p.add_argument("path", type=str, help="traj_*.npz 文件, 或含 traj_*.npz 的目录(取最新)")
    p.add_argument("-o", "--out", type=str, default=None, help="输出 png 路径, 默认和 npz 同名")
    p.add_argument("--show", action="store_true", help="弹交互窗口代替存 png")
    args = p.parse_args()

    npz_path = _resolve_npz(args.path)
    out_path = Path(args.out) if args.out else None
    plot(npz_path, out_path=out_path, show=args.show)


if __name__ == "__main__":
    main()
