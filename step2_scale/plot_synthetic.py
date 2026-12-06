"""
Picture of the synthetic datasets (shared/synthetic.py) at every size:
results/step2_scale/synthetic_datasets.png

Rows: torus ground truth (green), torus odometry guess (red), cube ground truth, cube
odometry guess. Columns: sizes. Paper Fig. 1 style: one solid color, no axes.

Usage: python step2_scale/plot_synthetic.py [--seed 0]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "shared"))
from synthetic import DEFAULT_SIZES, make_synthetic  # noqa: E402


def positions(values, n):
    return np.array([values.atPose3(k).translation() for k in range(n)])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=REPO / "step2_scale" / "old_results")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    ncols = max(len(v) for v in DEFAULT_SIZES.values())
    fig = plt.figure(figsize=(3.2 * ncols + 1.5, 3.0 * 4))
    gs = fig.add_gridspec(4, ncols, wspace=0.0, hspace=0.12, left=0.1, right=0.99,
                          top=0.93, bottom=0.01)
    for k_i, kind in enumerate(["torus", "cube"]):
        for c_i, n in enumerate(DEFAULT_SIZES[kind]):
            ds, truth = make_synthetic(kind, n, seed=args.seed)
            for r_off, (vals, color, label) in enumerate(
                    [(truth, "#008000", "ground truth"), (ds.initial, "#ff0000", "odometry guess")]):
                ax = fig.add_subplot(gs[2 * k_i + r_off, c_i], projection="3d")
                p = positions(vals, ds.n_poses)
                ax.plot(p[:, 0], p[:, 1], p[:, 2], color=color, linewidth=0.3)
                ax.set_box_aspect(np.maximum(np.ptp(p, axis=0), 1e-9))
                ax.set_axis_off()
                if r_off == 0:
                    ax.set_title(f"{kind}  n = {ds.n_poses}\nm = {ds.n_edges} "
                                 f"({ds.n_loop_closures} loops)", fontsize=10)
                if c_i == 0:
                    ax.text2D(-0.1, 0.5, f"{kind}\n{label}", transform=ax.transAxes,
                              ha="right", va="center", fontsize=12)
    fig.suptitle("Step 2 — synthetic datasets at increasing size (green: ground truth, red: "
                 "odometry starting guess; σR = 0.05 rad, σt = 0.1)", fontsize=13, y=0.985)
    out = args.out / "synthetic_datasets.png"
    fig.savefig(out, dpi=120, bbox_inches="tight")
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
