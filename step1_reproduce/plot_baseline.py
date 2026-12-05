"""
Plots for the baseline run (run step1_reproduce/run_baseline.py first).

  trajectories.png : per dataset, 4 panels: odometry init, odometry -> LM,
                     chordal init, chordal -> LM  (3D trajectory, odometry chain order)
  convergence.png  : per dataset, cost vs iteration (log scale) for every init x optimizer

Usage: python step1_reproduce/plot_baseline.py [--results results/step1_reproduce] [--opt LM]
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

REPO = Path(__file__).resolve().parents[1]
PAPER_NAMES = {"sphere": "sphere-a", "torus": "torus", "grid": "cube"}

# categorical slots 1-3 of the team palette, fixed order: one hue per optimizer
OPT_COLORS = {"GN": "#257de0", "LM": "#f47230", "DL": "#00b894"}
INIT_STYLES = {"chordal": "-", "odometry": "--"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
TRAJ_COLOR = "#257de0"

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "text.color": TEXT,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
})


def load_rows(results: Path) -> list[dict]:
    with (results / "baseline.csv").open() as f:
        return list(csv.DictReader(f))


def plot_trajectories(results: Path, datasets: list[str], rows: list[dict], opt: str) -> Path:
    panels = [("init/odometry", "odometry init", "initial_error", "odometry", None),
              (f"final/odometry/{opt}", f"odometry → {opt}", "final_error", "odometry", opt),
              ("init/chordal", "chordal init", "initial_error", "chordal", None),
              (f"final/chordal/{opt}", f"chordal → {opt}", "final_error", "chordal", opt)]
    fig = plt.figure(figsize=(13, 3.3 * len(datasets)))
    for r_i, name in enumerate(datasets):
        traj = np.load(results / f"traj_{name}.npz")
        for c_i, (key, title, cost_col, init, o) in enumerate(panels):
            ax = fig.add_subplot(len(datasets), 4, r_i * 4 + c_i + 1, projection="3d")
            if key not in traj:
                ax.set_title(f"{title}\n(failed)", fontsize=9)
                continue
            p = traj[key]
            ax.plot(p[:, 0], p[:, 1], p[:, 2], color=TRAJ_COLOR, linewidth=0.4)
            row = next(r for r in rows if r["dataset"] == name and r["init"] == init
                       and r["optimizer"] == (o or opt))
            cost = float(row[cost_col])
            verdict = ""
            if o is not None:
                verdict = "  ✓ correct" if row["correct"] == "True" else "  ✗ stuck"
            ax.set_title(f"{PAPER_NAMES.get(name, name)}: {title}\ncost {cost:.3g}{verdict}",
                         fontsize=9)
            ax.set_box_aspect(np.ptp(p, axis=0) + 1e-9)
            ax.set_xticklabels([]); ax.set_yticklabels([]); ax.set_zticklabels([])
            ax.grid(False)
    fig.tight_layout()
    out = results / "trajectories.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_convergence(results: Path, datasets: list[str]) -> Path:
    hist = json.loads((results / "histories.json").read_text())
    fig, axes = plt.subplots(1, len(datasets), figsize=(4.3 * len(datasets), 3.4), squeeze=False)
    for ax, name in zip(axes[0], datasets):
        for key, h in hist.items():
            ds, init, opt = key.split("/")
            if ds != name or not h:
                continue
            ax.plot(range(len(h)), h, INIT_STYLES[init], color=OPT_COLORS[opt],
                    linewidth=2, marker="o", markersize=3, label=f"{init} + {opt}")
        ax.set_yscale("log")
        ax.set_title(PAPER_NAMES.get(name, name))
        ax.set_xlabel("iteration")
        ax.set_ylabel("cost (graph.error)")
    axes[0][-1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    out = results / "convergence.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=REPO / "results" / "step1_reproduce")
    ap.add_argument("--opt", default="LM", help="optimizer shown in trajectories.png")
    args = ap.parse_args()
    rows = load_rows(args.results)
    datasets = list(dict.fromkeys(r["dataset"] for r in rows))
    print("wrote", plot_trajectories(args.results, datasets, rows, args.opt))
    print("wrote", plot_convergence(args.results, datasets))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
