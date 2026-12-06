"""
Step 3: noise x size x starting guess (synthetic graphs, several random seeds).

Question: at which rotation noise does each starting guess stop reaching the right answer,
and does that breaking point move as the graph grows?

Grid:   kind {sphere, torus, cube} x size {1000, 4000, 16000}
        x rotation noise sigma_r {0.01, 0.03, 0.05, 0.1, 0.2, 0.3} rad  (translation noise:
          per-kind default) x seeds {0, 1, 2}
Runs:   odometry -> LM   (the best that odometry can do: GN from odometry always blows up)
        chordal  -> GN   (the paper's pipeline)
        chordal  -> LM
        truth    -> GN   (reference: the minimum near the ground truth)
Success = final cost within 1 % of the lowest final cost on that graph (any run,
including the reference).

Part B: the torus failure from Lorena's first Step 2 table (31,250 poses, old generator: chordal -> GN stopped
after 1 iteration, error 101). Re-run that size with 5 seeds to see whether it is bad luck
or a real limit.

Outputs in results/step3_noise/:
    runs.csv, torus31k.csv
    success_grid.png     success rate (over seeds) per noise x size, one panel per kind x run
    error_vs_noise.png   position error vs noise; chordal's own rotation error before GN

Usage (from the repo root):
    python experiments/step3_noise_size.py              # run (resumes) + plot
    python experiments/step3_noise_size.py --plot-only
"""
from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from runner import add_success, read_rows, run_jobs  # noqa: E402

OUT = HERE.parent / "results" / "step3_noise"
KINDS = ["sphere", "torus", "cube"]
SIZES = [1000, 4000, 16000]
SIGMAS = [0.01, 0.03, 0.05, 0.1, 0.2, 0.3]
SEEDS = [0, 1, 2]
RUNS = [("odometry", "LM"), ("chordal", "GN"), ("chordal", "LM"), ("truth", "GN")]
SHOWN = RUNS[:3]                     # the reference is not shown as a panel
GRAPH = ("kind", "n_target", "seed", "sigma_r")


def jobs() -> list[dict]:
    return [dict(kind=k, n=n, sigma_r=s, seed=sd, start=st, opt=o)
            for k in KINDS for n in SIZES for s in SIGMAS for sd in SEEDS for st, o in RUNS]


def torus_jobs() -> list[dict]:
    return [dict(kind="torus", n=32000, seed=sd, start=st, opt=o)
            for sd in range(5) for st, o in [("chordal", "GN"), ("chordal", "LM"),
                                             ("truth", "GN")]]


def load(path: Path) -> list[dict]:
    rows = read_rows(path)
    for r in rows:
        for k in ("n_poses", "iterations", "n_target", "seed"):
            r[k] = int(float(r[k] or -1))
        for k in ("pos_rmse", "rot_err_deg", "final_cost", "init_rot_err_deg", "t_total_s"):
            r[k] = float(r[k] or "nan")
        r["sigma_r"] = float(r["sigma_r"]) if r["sigma_r"] not in ("", "None") else None
    return add_success(rows, GRAPH)


def plot_grid(rows: list[dict]) -> None:
    fig, axes = plt.subplots(len(KINDS), len(SHOWN), figsize=(5 * len(SHOWN), 3.8 * len(KINDS)),
                             squeeze=False)
    for r_i, kind in enumerate(KINDS):
        for c_i, (start, opt) in enumerate(SHOWN):
            grid = np.full((len(SIGMAS), len(SIZES)), np.nan)
            for a, s in enumerate(SIGMAS):
                for b, n in enumerate(SIZES):
                    sel = [r["success"] for r in rows if r["kind"] == kind and r["n_target"] == n
                           and r["sigma_r"] == s and r["start"] == start and r["opt"] == opt]
                    if sel:
                        grid[a, b] = np.mean(sel)
            ax = axes[r_i, c_i]
            ax.imshow(grid, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto", origin="lower")
            for a in range(len(SIGMAS)):
                for b in range(len(SIZES)):
                    if not np.isnan(grid[a, b]):
                        ax.text(b, a, f"{grid[a, b]:.0%}", ha="center", va="center", fontsize=9)
            ax.set_xticks(range(len(SIZES)), [f"{n:,}" for n in SIZES])
            ax.set_yticks(range(len(SIGMAS)), [f"{s:g}" for s in SIGMAS])
            ax.set_xlabel("target number of poses")
            ax.set_ylabel("rotation noise sigma_r [rad]")
            ax.set_title(f"{kind}: {start} -> {opt}")
    fig.suptitle(f"Step 3: share of seeds ({len(SEEDS)}) that reach the right answer "
                 "(green = always, red = never)")
    fig.tight_layout()
    fig.savefig(OUT / "success_grid.png", dpi=120)
    plt.close(fig)


def plot_errors(rows: list[dict]) -> None:
    fig, axes = plt.subplots(2, len(KINDS), figsize=(6 * len(KINDS), 9), squeeze=False)
    colors = dict(zip(SIZES, ["tab:blue", "tab:orange", "tab:red"]))
    styles = {("odometry", "LM"): "--", ("chordal", "GN"): "-", ("truth", "GN"): ":"}
    for c_i, kind in enumerate(KINDS):
        for n in SIZES:
            for (start, opt), ls in styles.items():
                med = []
                for s in SIGMAS:
                    v = [r["pos_rmse"] for r in rows if r["kind"] == kind and r["n_target"] == n
                         and r["sigma_r"] == s and r["start"] == start and r["opt"] == opt]
                    med.append(np.median(v) if v else np.nan)
                axes[0, c_i].plot(SIGMAS, med, ls=ls, marker="o", ms=3, color=colors[n],
                                  label=f"n~{n:,}: {start}->{opt}")
            init = [np.median([r["init_rot_err_deg"] for r in rows if r["kind"] == kind
                               and r["n_target"] == n and r["sigma_r"] == s
                               and r["start"] == "chordal" and r["opt"] == "GN"] or [np.nan])
                    for s in SIGMAS]
            axes[1, c_i].plot(SIGMAS, init, marker="o", color=colors[n], label=f"n~{n:,}")
        for ax in axes[:, c_i]:
            ax.set_xscale("log"); ax.set_yscale("log"); ax.grid(alpha=0.3, which="both")
            ax.set_xlabel("rotation noise sigma_r [rad]")
        axes[0, c_i].set_title(f"{kind}: final position error vs truth (median of seeds)")
        axes[0, c_i].set_ylabel("position RMSE")
        axes[1, c_i].set_title(f"{kind}: chordal start, mean rotation error BEFORE optimizing")
        axes[1, c_i].set_ylabel("rotation error [deg]")
        axes[1, c_i].legend(fontsize=8)
    axes[0, 0].legend(fontsize=6, ncol=1)
    fig.suptitle("dashed = odometry -> LM, solid = chordal -> GN, dotted = reference (truth -> GN)")
    fig.tight_layout()
    fig.savefig(OUT / "error_vs_noise.png", dpi=120)
    plt.close(fig)


def print_tables(rows: list[dict], trows: list[dict]) -> None:
    for start, opt in SHOWN:
        print(f"\n{start} -> {opt}: success rate over seeds   (rows = sigma_r, cols = size)")
        for kind in KINDS:
            print(f"  {kind:<7}" + "".join(f"{n:>8,}" for n in SIZES))
            for s in SIGMAS:
                cells = []
                for n in SIZES:
                    v = [r["success"] for r in rows if r["kind"] == kind and r["n_target"] == n
                         and r["sigma_r"] == s and r["start"] == start and r["opt"] == opt]
                    cells.append(f"{np.mean(v):>8.0%}" if v else f"{'-':>8}")
                print(f"  {s:<7g}" + "".join(cells))
    if trows:
        print("\ntorus ~32,000 poses (Lorena's old failure case, new generator):")
        by = defaultdict(list)
        for r in trows:
            by[(r["start"], r["opt"])].append(r)
        for (start, opt), rs in by.items():
            rs.sort(key=lambda r: r["seed"])
            print(f"  {start:>8} -> {opt}: " + "  ".join(
                f"s{r['seed']}: it {r['iterations']}, err {r['pos_rmse']:.3g}, "
                f"x{r['cost_over_best']:.2f}" for r in rs))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot-only", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if not args.plot_only:
        run_jobs(torus_jobs(), OUT / "torus31k.csv", workers=args.workers)
        run_jobs(jobs(), OUT / "runs.csv", workers=args.workers)
    rows, trows = load(OUT / "runs.csv"), load(OUT / "torus31k.csv")
    print_tables(rows, trows)
    plot_grid(rows)
    plot_errors(rows)
    print(f"\nsaved plots to {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
