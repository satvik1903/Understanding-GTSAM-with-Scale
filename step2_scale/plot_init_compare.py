"""
What the starting guesses look like (paper Fig. 1 style), Step 2 approach 1:

  results/step2_scale/init/init_compare.png        rows = sphere, torus, cube (one size);
                                                   columns = odometry guess, chordal start
                                                   (the SAVED start used by every optimizer),
                                                   ground truth
  results/step2_scale/init/init_compare_table.png  objective per residual, rotation error and
  (+ .csv)                                         position RMSE of each guess, for the same graphs

Usage: python step2_scale/plot_init_compare.py [--n 4000]
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "shared"))
sys.path.insert(0, str(REPO / "step2_scale"))
from init_one import init_path, load_init  # noqa: E402
from run_one import errors  # noqa: E402
from synthetic import make_synthetic  # noqa: E402

DIR = REPO / "results" / "step2_scale" / "init"
# same colours as the Step 1 figure (paper Fig. 1): odometry red, initialization blue, truth green
GUESSES = [("odometry guess", "#ff0000"), ("chordal start", "#0000ff"), ("ground truth", "#008000")]
SHAPE_COLORS = {"sphere": "#257de0", "torus": "#f47230", "cube": "#00b894"}


def pos(values, n):
    return np.array([values.atPose3(k).translation() for k in range(n)])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4000, help="target number of poses")
    args = ap.parse_args()
    kinds = ["sphere", "torus", "cube"]
    fig = plt.figure(figsize=(13, 12.5))
    gs = fig.add_gridspec(3, 3, wspace=0.02, hspace=0.12, left=0.08, right=0.99, top=0.9,
                          bottom=0.01)
    table = []
    for r_i, kind in enumerate(kinds):
        ds, truth = make_synthetic(kind, args.n, seed=0)
        chordal = load_init(init_path(kind, args.n))
        guesses = {"odometry guess": ds.initial, "chordal start": chordal, "ground truth": truth}
        nf = ds.graph.size()
        row = [kind, f"{ds.n_poses:,}"]
        for c_i, (name, color) in enumerate(GUESSES):
            v = guesses[name]
            p = pos(v, ds.n_poses)
            ax = fig.add_subplot(gs[r_i, c_i], projection="3d")
            ax.plot(p[:, 0], p[:, 1], p[:, 2], color=color, linewidth=0.35)
            lo, hi = p.min(axis=0), p.max(axis=0)
            ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2])
            ax.set_box_aspect(np.maximum(hi - lo, 1e-9))
            ax.set_axis_off()
            obj = ds.graph.error(v) / nf
            pe, re = errors(v, truth, ds.n_poses)
            sub = (f"objective / residual {obj:,.2f}" if name == "ground truth" else
                   f"objective / residual {obj:,.2f}\nrot. err {re:.1f}°   pos. RMSE {pe:,.2f}")
            ax.set_title(f"{name}\n{sub}" if r_i == 0 else sub, fontsize=10.5,
                         color=color if r_i == 0 else "#191919")
            if c_i == 0:
                ax.text2D(-0.06, 0.5, f"{kind}\nn = {ds.n_poses:,}", transform=ax.transAxes,
                          ha="right", va="center", fontsize=13, fontweight="bold",
                          color=SHAPE_COLORS[kind])
            row += [obj, re, pe] if name != "ground truth" else [obj]
        table.append(row)
    fig.suptitle("Step 2, approach 1 — what the starting guesses look like (same graph, "
                 f"target n = {args.n:,})\nred: odometry (chain the noisy odometry) · blue: "
                 "chordal initialization (gtsam.InitializePose3, the saved start) · green: "
                 "ground truth", fontsize=13, y=0.985)
    out = DIR / "init_compare.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)

    head = ["shape", "poses\nn", "odometry\nobj. / residual", "odometry\nrot. err (°)",
            "odometry\npos. RMSE", "chordal\nobj. / residual", "chordal\nrot. err (°)",
            "chordal\npos. RMSE", "truth\nobj. / residual"]
    body = [[r[0], r[1], f"{r[2]:,.1f}", f"{r[3]:.1f}", f"{r[4]:,.2f}", f"{r[5]:.2f}",
             f"{r[6]:.1f}", f"{r[7]:.2f}", f"{r[8]:.2f}"] for r in table]
    with (DIR / "init_compare_table.csv").open("w", newline="") as f:
        w = csv.writer(f); w.writerow([h.replace("\n", " ") for h in head]); w.writerows(body)
    fig, ax = plt.subplots(figsize=(14, 2.3))
    ax.axis("off")
    tab = ax.table(cellText=body, colLabels=head, loc="center", cellLoc="center")
    tab.auto_set_font_size(False); tab.set_fontsize(11); tab.scale(1, 1.6)
    for (i, j), cell in tab.get_celld().items():
        cell.set_edgecolor("#d0d0d0")
        if i == 0:
            cell.set_height(cell.get_height() * 1.7); cell.set_text_props(fontweight="bold")
            cell.set_facecolor({2: "#ffe5e5", 3: "#ffe5e5", 4: "#ffe5e5", 5: "#e5e5ff",
                                6: "#e5e5ff", 7: "#e5e5ff", 8: "#e5f2e5"}.get(j, "#f0f0f0"))
        elif j == 0:
            cell.set_text_props(color=SHAPE_COLORS[body[i - 1][0]], fontweight="bold")
    ax.set_title(f"Starting guesses vs ground truth (target n = {args.n:,}; objective / res. = "
                 "GTSAM error / (m + 1))", fontsize=12.5, pad=10)
    out2 = DIR / "init_compare_table.png"
    fig.savefig(out2, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out, "and", out2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
