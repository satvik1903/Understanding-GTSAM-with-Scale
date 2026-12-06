"""
Step 1 summary figures, written to results/step1_reproduce/:

  step1_shapes.png  : paper Fig. 1 style: columns = datasets, rows = odometry (red),
                      GTSAM from odometry GN/LM/DL (magenta, local minima as in paper Fig. 4),
                      chordal initialization (blue), optimum = GTSAM + chordal -> GN (green)
  step1_table.png   : paper Table I style: Iter. / Cost / Time per dataset and method,
                      cost in red = local minimum, blue = correct
  step1_metrics.png : row 1: cost vs iteration, for each dataset
                      row 2: bar charts of final cost, iterations and time,
                             bars grouped by starting guess (odometry | chordal)

Usage: python step1_reproduce/plot_summary.py [--results results/step1_reproduce]
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
PAPER_NAMES = {"sphere": "sphere-a", "torus": "torus", "grid": "cube"}
OPT_COLORS = {"GN": "#257de0", "LM": "#f47230", "DL": "#00b894"}   # palette slots 1-3
INIT_DASH = {"odometry": "--", "chordal": "-"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
GOOD, BAD = "#2e7d32", "#c62828"

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "text.color": TEXT,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.spines.top": False,
    "axes.spines.right": False, "grid.color": GRID, "grid.linewidth": 0.6,
})

PANELS = [  # (trajectory key, column title, csv init, csv optimizer or None for a start)
    ("init/odometry", "odometry start", "odometry", None),
    ("final/odometry/GN", "odometry → GN", "odometry", "GN"),
    ("final/odometry/LM", "odometry → LM", "odometry", "LM"),
    ("final/odometry/DL", "odometry → DL", "odometry", "DL"),
    ("init/chordal", "chordal start", "chordal", None),
    ("final/chordal/GN", "GTSAM + chordal → GN", "chordal", "GN"),
]
PIPELINES = [(init, opt, f"{'odometry' if init == 'odometry' else 'GTSAM + chordal'} → {opt}")
             for init in ["odometry", "chordal"] for opt in ["GN", "LM", "DL"]]


def find(rows, ds, init, opt):
    return next(r for r in rows if r["dataset"] == ds and r["init"] == init and r["optimizer"] == opt)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=REPO / "results" / "step1_reproduce")
    args = ap.parse_args()
    res = args.results
    with (res / "baseline.csv").open() as f:
        rows = list(csv.DictReader(f))
    hist = json.loads((res / "histories.json").read_text())
    datasets = list(dict.fromkeys(r["dataset"] for r in rows))

    fig_title = ("Step 1 — GTSAM from odometry vs. from chordal initialization "
             "(reproducing Carlone et al., ICRA 2015)")

    # ===== figure 1: shapes, in the style of the paper's Fig. 1 (and Fig. 4 for failures)
    # columns = datasets, rows = methods; one solid color per row, no axes or text in panels.
    SHAPE_ROWS = [  # (trajectory key, row label, color)  -- paper colors: red / blue / green
        ("init/odometry", "Odometry", "#ff0000"),
        ("final/odometry/GN", "odometry → GN", "#ff00ff"),
        ("final/odometry/LM", "odometry → LM", "#ff00ff"),
        ("final/odometry/DL", "odometry → DL", "#ff00ff"),
        ("init/chordal", "Initialization\n(chordal)", "#0000ff"),
        ("final/chordal/GN", "Optimum\n(GTSAM + chordal → GN)", "#008000"),
    ]
    trajs = {ds: np.load(res / f"traj_{ds}.npz") for ds in datasets}
    fig = plt.figure(figsize=(3.6 * len(datasets) + 2.2, 3.0 * len(SHAPE_ROWS)))
    gs = GridSpec(len(SHAPE_ROWS), len(datasets), figure=fig, wspace=0.0, hspace=0.02,
                  left=0.16, right=0.99, top=0.95, bottom=0.01)
    for c_i, ds in enumerate(datasets):
        for r_i, (key, label, color) in enumerate(SHAPE_ROWS):
            ax = fig.add_subplot(gs[r_i, c_i], projection="3d")
            p_ = trajs[ds][key]
            ax.plot(p_[:, 0], p_[:, 1], p_[:, 2], color=color, linewidth=0.35)
            lo, hi = p_.min(axis=0), p_.max(axis=0)
            ax.set_box_aspect(np.maximum(hi - lo, 1e-9))
            ax.set_axis_off()
            if r_i == 0:
                ax.set_title(PAPER_NAMES.get(ds, ds), fontsize=15, pad=0)
            if c_i == 0:
                ax.text2D(-0.12, 0.5, label, transform=ax.transAxes, ha="right", va="center",
                          fontsize=12, color=TEXT)
    # light separators: odometry results (local minima) vs the paper's three rows
    fig.suptitle("Step 1 — red: odometry · magenta: GTSAM from odometry (local minima, cf. paper Fig. 4) · "
                 "blue: chordal initialization · green: optimum", fontsize=12, y=0.985)
    out1 = res / "step1_shapes.png"
    fig.savefig(out1, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out1)

    # ===== figure 1b: table in the style of the paper's Table I
    # rows: dataset x (Iter., Cost, Time); cost in red = local minimum, blue = correct
    TABLE_COLS = [("odometry", None, "odometry"),
                  ("odometry", "GN", "gtsam GN"), ("odometry", "LM", "gtsam LM"),
                  ("odometry", "DL", "gtsam DL"),
                  ("chordal", "GN", "chord+gtsam\nGN"), ("chordal", "LM", "chord+gtsam\nLM"),
                  ("chordal", "DL", "chord+gtsam\nDL")]
    cell_text, cell_colors = [], []
    for ds in datasets:
        any_row = next(r for r in rows if r["dataset"] == ds)
        name = PAPER_NAMES.get(ds, ds)
        for k, what in enumerate(["Iter.", "Cost", "Time"]):
            left = [name if k == 0 else (f"n = {any_row['n_poses']}" if k == 1
                                         else f"m = {any_row['n_edges']}"), what]
            line, colors = [], []
            for init, opt, _ in TABLE_COLS:
                if opt is None:      # the odometric guess itself
                    r = next(r for r in rows if r["dataset"] == ds and r["init"] == "odometry")
                    val = {"Iter.": "−", "Cost": f"{float(r['initial_error']):.3g}",
                           "Time": "−"}[what]
                    line.append(val); colors.append(TEXT)
                    continue
                r = find(rows, ds, init, opt)
                t = float(r["t_init_s"]) + float(r["t_opt_s"])
                val = {"Iter.": r["iterations"], "Cost": f"{float(r['final_error']):.3g}",
                       "Time": f"{t:.2f}"}[what]
                line.append(val)
                colors.append(("#0000ff" if r["correct"] == "True" else "#e00000")
                              if what == "Cost" else TEXT)
            cell_text.append(left + line)
            cell_colors.append([TEXT, TEXT] + colors)
    col_labels = ["", ""] + [c[2] for c in TABLE_COLS]
    fig, ax = plt.subplots(figsize=(15, 0.42 * len(cell_text) + 0.9))
    ax.set_axis_off()
    tbl = ax.table(cellText=cell_text, colLabels=col_labels, loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10.5)
    tbl.scale(1, 1.55)
    for (r_i, c_i), cell in tbl.get_celld().items():
        cell.set_edgecolor("#bbbbbb")
        cell.set_linewidth(0.5)
        if r_i == 0:
            cell.set_text_props(fontweight="bold", fontsize=10)
            cell.set_height(cell.get_height() * 1.6)
            continue
        cell.get_text().set_color(cell_colors[r_i - 1][c_i])
        if c_i == 0 and (r_i - 1) % 3 == 0:
            cell.set_text_props(fontweight="bold")
        if (r_i - 1) // 3 % 2 == 1:
            cell.set_facecolor("#f5f5f5")
    ax.set_title("Step 1 — cost (GTSAM graph.error), CPU time [s] and number of iterations "
                 "(layout of Table I in Carlone et al., ICRA 2015)\n"
                 "cost in red = stuck in a local minimum, blue = correct; "
                 "time includes computing the starting guess", fontsize=11, pad=4)
    out1b = res / "step1_table.png"
    fig.savefig(out1b, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out1b)

    # ===== figure 2: metrics
    # One color per method (palette slots 1-6 in validated order), plus redundant encodings:
    # line style / bar group = starting guess, marker = optimizer.
    METHOD_COLORS = {("odometry", "GN"): "#257de0", ("odometry", "LM"): "#f47230",
                     ("odometry", "DL"): "#00b894", ("chordal", "GN"): "#f2a600",
                     ("chordal", "LM"): "#ee7fac", ("chordal", "DL"): "#008a17"}
    MARKERS = {"GN": "o", "LM": "s", "DL": "^"}
    START_NAME = {"odometry": "odometry", "chordal": "GTSAM + chordal"}

    fig = plt.figure(figsize=(18, 11))
    gs = GridSpec(2, 1, figure=fig, hspace=0.42, top=0.86, bottom=0.07)
    fig.suptitle(fig_title + ": cost, iterations and time", fontsize=15, y=0.985)

    # shared legend, one row per starting guess
    handles = []
    for init in ["odometry", "chordal"]:
        for opt in ["GN", "LM", "DL"]:
            handles.append(plt.Line2D([], [], color=METHOD_COLORS[(init, opt)], linewidth=2.5,
                                      linestyle=INIT_DASH[init], marker=MARKERS[opt],
                                      markersize=7, label=f"{START_NAME[init]} → {opt}"))
    fig.legend(handles=handles, loc="upper center", ncol=6, frameon=False, fontsize=10.5,
               bbox_to_anchor=(0.5, 0.955), handlelength=3.2)

    # ---- row A: gap to best cost vs iteration
    conv = gs[0].subgridspec(1, len(datasets), wspace=0.22)
    for i, ds in enumerate(datasets):
        ax = fig.add_subplot(conv[i])
        best = min(float(r["final_error"]) for r in rows if r["dataset"] == ds)
        for init in ["odometry", "chordal"]:
            for opt in ["GN", "LM", "DL"]:
                h = hist.get(f"{ds}/{init}/{opt}")
                if not h:
                    continue
                gap = np.array(h)          # raw cost (graph.error)
                # GN and LM from chordal give identical iterates: draw GN wide underneath
                wide = init == "chordal" and opt == "GN"
                ax.plot(range(len(gap)), gap, INIT_DASH[init], color=METHOD_COLORS[(init, opt)],
                        linewidth=6 if wide else 2, marker=MARKERS[opt],
                        markersize=10 if wide else 4.5, markevery=max(1, len(gap) // 12),
                        zorder=1 if wide else 2)
        ax.axhline(best, color=TEXT2, linewidth=0.8, linestyle=":")
        ax.text(1.0, best, f"best = {best:.3g} ", transform=ax.get_yaxis_transform(),
                ha="right", va="top", fontsize=8, color=TEXT2)
        ax.set_yscale("log")
        ax.set_xlabel("iteration")
        if i == 0:
            ax.set_ylabel("cost (graph.error, log)")
        ax.set_title(f"{PAPER_NAMES.get(ds, ds)}: cost vs iteration", fontsize=11)
        ax.grid(True, axis="y")

    # ---- row B: final cost / iterations / time, bars grouped by starting guess
    bars = gs[1].subgridspec(1, 3, wspace=0.22)
    best_cost = {ds: min(float(r["final_error"]) for r in rows if r["dataset"] == ds)
                 for ds in datasets}
    metrics = [
        ("final cost (graph.error, log)", True,
         lambda r: float(r["final_error"]),
         lambda v: f"{v:.3g}"),
        ("iterations", False, lambda r: int(r["iterations"]), lambda v: f"{v:d}"),
        ("time to solve, s (start + optimize, log)", True,
         lambda r: float(r["t_init_s"]) + float(r["t_opt_s"]),
         lambda v: f"{v:.0f}s" if v >= 10 else (f"{v:.1f}s" if v >= 1 else f"{v:.2f}s")),
    ]
    w = 0.12
    # 3 odometry bars, a gap, 3 chordal bars
    offsets = {("odometry", "GN"): -3.0, ("odometry", "LM"): -2.0, ("odometry", "DL"): -1.0,
               ("chordal", "GN"): 1.0, ("chordal", "LM"): 2.0, ("chordal", "DL"): 3.0}
    x = np.arange(len(datasets))
    for m_i, (title, logy, get, fmt) in enumerate(metrics):
        ax = fig.add_subplot(bars[m_i])
        for (init, opt), off in offsets.items():
            vals, oks = [], []
            for ds in datasets:
                r = find(rows, ds, init, opt)
                vals.append(get(r))
                oks.append(r["correct"] == "True")
            xs = x + off * w
            ax.bar(xs, vals, w * 0.9, color=METHOD_COLORS[(init, opt)])
            for xi, v, ok in zip(xs, vals, oks):
                ypos = v * 1.12 if logy else v + 1.5
                ax.text(xi, ypos, ("✓ " if ok else "✗ ") + fmt(v), ha="center", va="bottom",
                        fontsize=7.5, color=GOOD if ok else BAD, fontweight="bold", rotation=90)
        if logy:
            ax.set_yscale("log")
            ax.set_ylim(top=ax.get_ylim()[1] * 30)
        else:
            ax.set_ylim(0, ax.get_ylim()[1] * 1.45)
        # dataset names + which half of each group is which start
        ax.set_xticks(x, [PAPER_NAMES.get(d, d) for d in datasets], fontsize=10)
        ax.tick_params(axis="x", length=0, pad=22)
        for xi in x:
            ax.text(xi - 2 * w, -0.035, "odometry", transform=ax.get_xaxis_transform(),
                    ha="center", va="top", fontsize=7.5, color=TEXT2)
            ax.text(xi + 2 * w, -0.035, "chordal", transform=ax.get_xaxis_transform(),
                    ha="center", va="top", fontsize=7.5, color=TEXT2)
        ax.set_title(title, fontsize=11)
        ax.grid(True, axis="y")

    out2 = res / "step1_metrics.png"
    fig.savefig(out2, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
