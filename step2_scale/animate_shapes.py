"""
Rotating 3D animations of the synthetic graphs (for presentations):

  results/step2_scale/rotating_sphere.gif, rotating_torus.gif, rotating_cube.gif

Ground-truth trajectory (dark) and loop closures (blue), one full turn around the vertical axis.

Usage: python step2_scale/animate_shapes.py [--n 4000] [--frames 72] [--fps 15]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Line3DCollection  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "shared"))
from synthetic import make_synthetic  # noqa: E402

OUT = REPO / "results" / "step2_scale"
TRAJ, LOOP = "#1a1a1a", "#257de0"


def animate(kind: str, n: int, frames: int, fps: int) -> Path:
    ds, truth = make_synthetic(kind, n, seed=0)
    p = np.array([truth.atPose3(k).translation() for k in range(ds.n_poses)])
    p -= (p.max(axis=0) + p.min(axis=0)) / 2
    loops = [(i, j) for i, j in ds.edges if abs(j - i) != 1]

    fig = plt.figure(figsize=(6, 6.3))
    ax = fig.add_subplot(projection="3d")
    seg = np.stack([p[[i for i, _ in loops]], p[[j for _, j in loops]]], axis=1)
    ax.add_collection(Line3DCollection(seg, colors=LOOP, linewidths=0.35, alpha=0.5))
    ax.plot(p[:, 0], p[:, 1], p[:, 2], color=TRAJ, linewidth=0.45)
    half = (p.max(axis=0) - p.min(axis=0)).max() / 2
    for set_lim in (ax.set_xlim, ax.set_ylim, ax.set_zlim):
        set_lim(-half, half)
    ax.set_box_aspect((1, 1, 1))
    ax.set_axis_off()
    fig.suptitle(f"{kind}:  n = {ds.n_poses:,} poses,  m = {ds.n_edges:,} edges\n"
                 f"dark: trajectory · blue: {len(loops):,} loop closures", fontsize=12, y=0.95)
    fig.subplots_adjust(left=0, right=1, bottom=0, top=0.9)
    elev = 25 if kind != "torus" else 35

    def frame(k):
        ax.view_init(elev=elev, azim=360 * k / frames)
        return []

    out = OUT / f"rotating_{kind}.gif"
    FuncAnimation(fig, frame, frames=frames).save(out, writer=PillowWriter(fps=fps), dpi=90)
    plt.close(fig)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kinds", nargs="+", default=["sphere", "torus", "cube"])
    ap.add_argument("--n", type=int, default=4000, help="target number of poses")
    ap.add_argument("--frames", type=int, default=72)
    ap.add_argument("--fps", type=int, default=15)
    args = ap.parse_args()
    for kind in args.kinds:
        print("wrote", animate(kind, args.n, args.frames, args.fps))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
