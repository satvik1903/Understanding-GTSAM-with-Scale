"""
What the Step 2 datasets look like (before any optimization):

  results/step2_scale/approach1_datasets.png
      Approach 1 — synthetic sphere, torus and cube at target sizes 500 ... 64000 poses
      (shared/synthetic.py make_synthetic / TARGET_SIZES): same spacing, constraints per pose
      and noise, bigger shape. Each row is drawn at ONE common scale (the largest graph), so
      the growth in physical size is visible.
  results/step2_scale/approach2_datasets.png
      Approach 2 — benchmark datasets sphere-a, torus, cube with 0/15/25/50/75 % of the loop
      closures removed (seed 0, the same selection as the experiment). Drawn on the full-graph
      solution from Step 1: trajectory (dark), kept loop closures (blue), removed (red).

n = number of poses (nodes), m = number of edges = (n - 1) odometry + loop closures.

Usage: python step2_scale/plot_datasets.py [--approach 1|2|both]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import gtsam
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Line3DCollection  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "shared"))
sys.path.insert(0, str(REPO / "step2_scale"))
from preprocess import load_dataset  # noqa: E402
from run_one import drop_loop_closures  # noqa: E402
from synthetic import TARGET_SIZES, make_synthetic  # noqa: E402

OUT = REPO / "results" / "1_datasets"
PAPER_NAMES = {"sphere": "sphere-a", "torus": "torus", "grid": "cube"}
TRAJ, KEPT, REMOVED, TEXT = "#1a1a1a", "#257de0", "#e00000", "#191919"
PASS_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]


def positions(values: gtsam.Values, n: int) -> np.ndarray:
    return np.array([values.atPose3(k).translation() for k in range(n)])


def draw(ax, p, loops_kept, loops_removed=()):
    """Trajectory + loop-closure segments on a 3D axis, no axes (paper Fig. 1 style)."""
    if len(loops_kept):
        seg = np.stack([p[[i for i, _ in loops_kept]], p[[j for _, j in loops_kept]]], axis=1)
        ax.add_collection(Line3DCollection(seg, colors=KEPT, linewidths=0.25, alpha=0.45))
    if len(loops_removed):
        seg = np.stack([p[[i for i, _ in loops_removed]], p[[j for _, j in loops_removed]]], axis=1)
        ax.add_collection(Line3DCollection(seg, colors=REMOVED, linewidths=0.35, alpha=0.8))
    ax.plot(p[:, 0], p[:, 1], p[:, 2], color=TRAJ, linewidth=0.3)
    lo, hi = p.min(axis=0), p.max(axis=0)
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2])
    ax.set_box_aspect(np.maximum(hi - lo, 1e-9))
    ax.set_axis_off()


def approach1() -> Path:
    kinds = ["sphere", "torus", "cube"]
    ncols = len(TARGET_SIZES)
    fig = plt.figure(figsize=(2.6 * ncols + 1.2, 3.3 * len(kinds) + 0.9))
    gs = fig.add_gridspec(len(kinds), ncols, wspace=0.0, hspace=0.12, left=0.06, right=0.995,
                          top=0.87, bottom=0.01)
    for r_i, kind in enumerate(kinds):
        graphs = [make_synthetic(kind, t, seed=0) for t in TARGET_SIZES]
        allp = [positions(tr, ds.n_poses) for ds, tr in graphs]
        big = allp[-1]                                   # common scale for the whole row
        mid = (big.max(axis=0) + big.min(axis=0)) / 2
        half = (big.max(axis=0) - big.min(axis=0)) / 2
        for c_i, ((ds, _), p, t) in enumerate(zip(graphs, allp, TARGET_SIZES)):
            ax = fig.add_subplot(gs[r_i, c_i], projection="3d")
            q = p - (p.max(axis=0) + p.min(axis=0)) / 2 + mid   # centre each graph
            lw = 0.12
            ax.plot(q[:, 0], q[:, 1], q[:, 2], color=TRAJ, linewidth=lw, alpha=0.8)
            ax.set_xlim(mid[0] - half[0], mid[0] + half[0])
            ax.set_ylim(mid[1] - half[1], mid[1] + half[1])
            ax.set_zlim(mid[2] - half[2], mid[2] + half[2])
            ax.set_box_aspect(np.maximum(2 * half, 1e-9))
            ax.set_axis_off()
            ax.set_title(f"target {t:,}\nn = {ds.n_poses:,}   m = {ds.n_edges:,}\n"
                         f"{ds.n_loop_closures / ds.n_poses:.2f} loops / pose", fontsize=9)
            if c_i == 0:
                ax.text2D(-0.06, 0.5, kind, transform=ax.transAxes, ha="right", va="center",
                          fontsize=14, fontweight="bold")
    fig.suptitle("Step 2, approach 1 — same shape, more poses: neighbour spacing, constraints "
                 "per pose and noise kept constant, the shape grows\n"
                 "ground-truth trajectories · each row drawn at one common scale (the largest "
                 "graph) · n = poses, m = edges = (n − 1) odometry + loop closures",
                 fontsize=13, y=0.985)
    out = OUT / "approach1_datasets.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out


def approach2(drops=(0.0, 0.15, 0.25, 0.5, 0.75), seed: int = 0) -> Path:
    datasets = ["sphere", "torus", "grid"]
    fig = plt.figure(figsize=(3.3 * len(drops) + 1.2, 3.4 * len(datasets) + 0.8))
    gs = fig.add_gridspec(len(datasets), len(drops), wspace=0.0, hspace=0.18, left=0.08,
                          right=0.995, top=0.9, bottom=0.01)
    for r_i, name in enumerate(datasets):
        full = load_dataset(name)
        _, ref = gtsam.readG2o(str(REPO / "step1_reproduce" / "results" / f"best_{name}.g2o"),
                               True)
        p = positions(ref, full.n_poses)
        all_loops = [(i, j) for i, j in full.edges if abs(j - i) != 1]
        for c_i, drop in enumerate(drops):
            ds = drop_loop_closures(full, drop, seed)
            kept = [(i, j) for i, j in ds.edges if abs(j - i) != 1]
            kept_set = set(kept)
            removed = [e for e in all_loops if e not in kept_set]
            ax = fig.add_subplot(gs[r_i, c_i], projection="3d")
            draw(ax, p, kept, removed)
            ax.set_title(f"{100 * drop:.0f}% removed\nm = {ds.n_edges:,}  "
                         f"({len(kept):,} loops kept, {len(removed):,} removed)", fontsize=9.5)
            if c_i == 0:
                ax.text2D(-0.08, 0.5, f"{PAPER_NAMES[name]}\nn = {full.n_poses:,}",
                          transform=ax.transAxes, ha="right", va="center", fontsize=13,
                          fontweight="bold")
    fig.suptitle("Step 2, approach 2 — benchmark datasets with loop closures removed "
                 "(random, seed 0; drawn on the full-graph solution)\n"
                 "dark: trajectory · blue: loop closures kept · red: loop closures removed",
                 fontsize=13, y=0.985)
    out = REPO / "step2_scale" / "approach2" / "approach2_datasets.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--approach", choices=["1", "2", "both"], default="both")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.approach in ("1", "both"):
        print("wrote", approach1())
    if args.approach in ("2", "both"):
        print("wrote", approach2())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
