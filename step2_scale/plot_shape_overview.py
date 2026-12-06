"""
One overview image per shape (Step 2, approach 1), for presentations:

  results/2_chordal_init/overview_<shape>.png
      row 1  dataset growing: ground truth at every target size (one common scale, so the
             growth in physical size is visible)
      row 2  odometry guess at every size, at one common scale for the row (the largest drift,
             far bigger than the true shapes, so this row has its own scale)
      row 3  chordal initialization (the SAVED start every optimizer uses), same common
             scale as row 1, so it grows from small to big like the dataset
      below  table for this shape: sizes, objective per residual / rotation error / position
             RMSE of both guesses, chordal initialization time and memory

Usage: python step2_scale/plot_shape_overview.py --kind sphere   (or torus, cube, all)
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
from synthetic import TARGET_SIZES, make_synthetic  # noqa: E402

DIR = REPO / "results" / "2_chordal_init"
TRUTH, ODOM, CHORDAL = "#008000", "#ff0000", "#0000ff"      # paper Fig. 1 colours
SHAPE_COLORS = {"sphere": "#257de0", "torus": "#f47230", "cube": "#00b894"}
BAD = "#d03030"


def pos(values, n):
    return np.array([values.atPose3(k).translation() for k in range(n)])


def draw(ax, p, color, lim=None):
    if lim is None:
        lo, hi = p.min(axis=0), p.max(axis=0)
        mid, half = (lo + hi) / 2, (hi - lo) / 2
    else:
        mid, half = lim
        p = p - (p.max(axis=0) + p.min(axis=0)) / 2 + mid
    ax.plot(p[:, 0], p[:, 1], p[:, 2], color=color, linewidth=0.15 if lim else 0.25, alpha=0.9)
    ax.set_xlim(mid[0] - half[0], mid[0] + half[0])
    ax.set_ylim(mid[1] - half[1], mid[1] + half[1])
    ax.set_zlim(mid[2] - half[2], mid[2] + half[2])
    ax.set_box_aspect(np.maximum(2 * half, 1e-9))
    ax.set_axis_off()


def init_rows() -> dict:
    path = DIR / "init.csv"
    if not path.exists():
        return {}
    with path.open() as f:
        return {(r["kind"], int(r["target_n"])): r for r in csv.DictReader(f)}


def overview(kind: str) -> Path:
    runs = init_rows()
    sizes = TARGET_SIZES
    ncol = len(sizes)
    fig = plt.figure(figsize=(2.55 * ncol + 1.6, 15.5))
    gs = fig.add_gridspec(4, ncol, height_ratios=[1, 1, 1, 1.25], wspace=0.0, hspace=0.16,
                          left=0.075, right=0.995, top=0.93, bottom=0.01)
    graphs = [make_synthetic(kind, t, seed=0) for t in sizes]
    big = pos(graphs[-1][1], graphs[-1][0].n_poses)
    common = ((big.max(axis=0) + big.min(axis=0)) / 2, (big.max(axis=0) - big.min(axis=0)) / 2)
    odo = [pos(ds.initial, ds.n_poses) for ds, _ in graphs]          # odometry row: one scale,
    ohalf = np.max([(o.max(axis=0) - o.min(axis=0)) / 2 for o in odo], axis=0)  # the largest drift
    ocommon = (np.zeros(3), np.full(3, ohalf.max()))
    table = []
    for c, (t, (ds, truth)) in enumerate(zip(sizes, graphs)):
        nf = ds.graph.size()
        ax = fig.add_subplot(gs[0, c], projection="3d")
        draw(ax, pos(truth, ds.n_poses), TRUTH, common)
        ax.set_title(f"n = {ds.n_poses:,}\nm = {ds.n_edges:,}", fontsize=10)

        ax = fig.add_subplot(gs[1, c], projection="3d")
        draw(ax, odo[c], ODOM, ocommon)
        o_obj = ds.graph.error(ds.initial) / nf
        o_pe, o_re = errors(ds.initial, truth, ds.n_poses)
        ax.set_title(f"obj./res. {o_obj:,.0f}\nrot. err {o_re:.0f}°", fontsize=9.5, color=ODOM)

        ax = fig.add_subplot(gs[2, c], projection="3d")
        run = runs.get((kind, t), {})
        f = init_path(kind, t)
        if run.get("status") == "ok" and f.exists():
            ch = load_init(f)
            draw(ax, pos(ch, ds.n_poses), CHORDAL, common)
            c_obj = ds.graph.error(ch) / nf
            c_pe, c_re = errors(ch, truth, ds.n_poses)
            ax.set_title(f"obj./res. {c_obj:.2f}\nrot. err {c_re:.1f}°", fontsize=9.5,
                         color=CHORDAL)
            table.append([f"{t:,}", f"{ds.n_poses:,}", f"{ds.n_edges:,}",
                          f"{ds.n_loop_closures / ds.n_poses:.2f}",
                          f"{o_obj:,.1f}", f"{o_re:.1f}", f"{o_pe:,.2f}",
                          f"{c_obj:.2f}", f"{c_re:.1f}", f"{c_pe:.2f}",
                          f"{float(run['t_init_s']):.2f}",
                          f"{float(run['mem_peak_mb']) / 1024:.2f}"])
        else:
            status = run.get("status", "not run yet")
            ax.set_axis_off()
            ax.text2D(0.5, 0.5, f"chordal init:\n{status}", transform=ax.transAxes,
                      ha="center", va="center", fontsize=9.5, color=BAD, fontweight="bold",
                      wrap=True)
            table.append([f"{t:,}", f"{ds.n_poses:,}", f"{ds.n_edges:,}",
                          f"{ds.n_loop_closures / ds.n_poses:.2f}",
                          f"{o_obj:,.1f}", f"{o_re:.1f}", f"{o_pe:,.2f}",
                          status, "", "", "", ""])
    for r, (label, color) in enumerate([("dataset\n(ground truth)", TRUTH),
                                        ("odometry\nguess", ODOM),
                                        ("chordal\ninitialization", CHORDAL)]):
        fig.text(0.07, 0.93 - (r + 0.5) * (0.92 / 4.25) * 1.0, label, ha="right", va="center",
                 fontsize=13, fontweight="bold", color=color)

    ax = fig.add_subplot(gs[3, :])
    ax.axis("off")
    head = ["target", "poses\nn", "edges\nm", "loops /\npose", "odometry\nobj. / res.",
            "odometry\nrot. err (°)", "odometry\npos. RMSE", "chordal\nobj. / res.",
            "chordal\nrot. err (°)", "chordal\npos. RMSE", "chordal\ntime (s)",
            "chordal peak\nmemory (GB)"]
    tab = ax.table(cellText=table, colLabels=head, loc="upper center", cellLoc="center")
    tab.auto_set_font_size(False); tab.set_fontsize(11.5); tab.scale(1, 1.75)
    for (i, j), cell in tab.get_celld().items():
        cell.set_edgecolor("#d0d0d0")
        if i == 0:
            cell.set_height(cell.get_height() * 1.6); cell.set_text_props(fontweight="bold")
            cell.set_facecolor("#ffe5e5" if 4 <= j <= 6 else "#e5e5ff" if j >= 7 else "#f0f0f0")
        elif j == 7 and not table[i - 1][7].replace(".", "").isdigit():
            cell.set_text_props(color=BAD, fontweight="bold")
    fig.suptitle(f"{kind}: the dataset growing, the odometry guess and the chordal "
                 "initialization at every size\n"
                 "dataset and chordal rows at one common scale (the largest graph), so the growth is "
                 "visible · odometry row at its own common scale (the largest drift, much bigger than the shapes) · obj./res. = GTSAM error / (m + 1); "
                 "errors vs ground truth", fontsize=14, y=0.995,
                 color="#191919")
    fig.text(0.005, 0.93, kind, fontsize=20, fontweight="bold", color=SHAPE_COLORS[kind],
             ha="left", va="top")
    out = DIR / f"overview_{kind}.png"
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="sphere", choices=["sphere", "torus", "cube", "all"])
    args = ap.parse_args()
    for kind in (["sphere", "torus", "cube"] if args.kind == "all" else [args.kind]):
        print("wrote", overview(kind))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
