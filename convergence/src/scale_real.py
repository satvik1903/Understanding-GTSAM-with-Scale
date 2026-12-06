"""
Step 3: does the starting guess matter more as the graph grows? (real dataset files)

Cuts a dataset to its first 10%, 25%, 50%, 100% of poses (shared preprocessor:
poses 0..N-1 + every edge with both ends < N) and re-runs the six
(start x optimizer) combinations from table1.py at each size.

Caveat: on a real file, a bigger prefix also means a longer odometry chain, so MORE
drift in the odometry start. Size and starting-guess quality change together here;
the synthetic graphs (later step) separate them.

Usage (from the repo root):
    python convergence/src/scale_real.py            # sphere
    python convergence/src/scale_real.py torus
"""

import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "shared"))
sys.path.insert(0, str(HERE))
from preprocess import load_dataset                    # noqa: E402
from table1 import run_table, MAIN_RUNS                # noqa: E402
from plot_initial import positions                     # noqa: E402

RESULTS = REPO / "results" / "step2_scale" / "real_prefix"
FRACTIONS = [0.10, 0.25, 0.50, 1.00]
COLORS = {"GN": "tab:blue", "LM": "tab:orange", "DL": "tab:green"}


def draw_path(ax, P, title):
    """Small oblique 3D view of a trajectory (path only, equal axes)."""
    ax.plot(P[:, 0], P[:, 1], P[:, 2], lw=0.4, color="tab:blue")
    lo, hi = P.min(axis=0), P.max(axis=0)
    mid, half = (lo + hi) / 2, max((hi - lo).max() / 2, 1e-6)
    for setlim, m in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim), mid):
        setlim(m - half, m + half)
    ax.set_title(title, fontsize=8)
    ax.tick_params(labelsize=5)
    ax.view_init(elev=25, azim=-60)


def main(name="sphere"):
    RESULTS.mkdir(parents=True, exist_ok=True)
    total = load_dataset(name).n_poses
    all_rows, snapshots = [], []

    for frac in FRACTIONS:
        n = max(2, round(frac * total))
        ds = load_dataset(name, n_poses=n)
        print(f"\n===== {int(frac * 100)}%: {ds.summary()}")
        rows, finals = run_table(ds, MAIN_RUNS)
        for r in rows:
            r["fraction"] = frac
        all_rows += rows
        snapshots.append((frac, ds, finals))

    # --- CSV --------------------------------------------------------------------
    out_csv = RESULTS / f"scale_real_{name}.csv"
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0]))
        w.writeheader()
        w.writerows(all_rows)

    # --- summary table: x best per run and size ---------------------------------
    labels = [f"{s} -> {m}" for s, m, _ in MAIN_RUNS]
    print(f"\n{'final cost / best':<26}" + "".join(f"{int(f*100):>9}%" for f in FRACTIONS))
    for lab in labels:
        vals = [r["cost_over_best"] for r in all_rows if r["run"] == lab]
        print(f"{lab:<26}" + "".join(f"{v:>10.2f}" for v in vals))
    print(f"\n{'total time [s]':<26}" + "".join(f"{int(f*100):>9}%" for f in FRACTIONS))
    for lab in labels:
        vals = [r["total_time_s"] for r in all_rows if r["run"] == lab]
        print(f"{lab:<26}" + "".join(f"{v:>10.2f}" for v in vals))
    print(f"\n{'iterations':<26}" + "".join(f"{int(f*100):>9}%" for f in FRACTIONS))
    for lab in labels:
        vals = [r["iterations"] for r in all_rows if r["run"] == lab]
        print(f"{lab:<26}" + "".join(f"{v:>10d}" for v in vals))

    # --- summary plots: cost/best, time, iterations vs number of poses -----------
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    for start, method, _ in MAIN_RUNS:
        lab = f"{start} -> {method}"
        sel = [r for r in all_rows if r["run"] == lab]
        x = [r["n_poses"] for r in sel]
        style = dict(color=COLORS[method], marker="o",
                     ls="-" if start.startswith("chordal") else "--",
                     label=f"{'chordal' if start.startswith('chordal') else 'odometry'} -> {method}")
        axes[0].plot(x, [r["cost_over_best"] for r in sel], **style)
        axes[1].plot(x, [r["total_time_s"] for r in sel], **style)
        axes[2].plot(x, [r["iterations"] for r in sel], **style)
    axes[0].set_yscale("log"); axes[0].axhline(1, color="gray", lw=0.8)
    axes[0].set_ylabel("final cost / best cost (1 = correct)")
    axes[1].set_ylabel("total time [s] (init + optimize)")
    axes[2].set_ylabel("iterations")
    for ax in axes:
        ax.set_xlabel("number of poses"); ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle(f"{name}: solid = chordal start, dashed = odometry start")
    fig.tight_layout()
    fig.savefig(RESULTS / f"scale_real_{name}.png", dpi=130)
    plt.close(fig)

    # --- shape gallery: rows = sizes, cols = start / odometry->LM / chordal->GN ---
    cols = [("odometry start", None), ("odometry -> LM", "odometry -> LM"),
            ("odometry -> DL", "odometry -> DL"), ("chordal -> GN", "chordal (ours) -> GN")]
    fig = plt.figure(figsize=(4 * len(cols), 3.6 * len(snapshots)))
    for r_i, (frac, ds, finals) in enumerate(snapshots):
        for c_i, (title, key) in enumerate(cols):
            ax = fig.add_subplot(len(snapshots), len(cols), r_i * len(cols) + c_i + 1,
                                 projection="3d")
            vals = ds.initial if key is None else finals.get(key)
            if vals is not None:
                cost = [r for r in all_rows if r["fraction"] == frac
                        and (key is None or r["run"] == key)][0]
                note = "" if key is None else f"  x{cost['cost_over_best']:.2f}"
                draw_path(ax, positions(vals, ds.n_poses),
                          f"{int(frac*100)}% ({ds.n_poses} poses): {title}{note}")
    fig.tight_layout()
    fig.savefig(RESULTS / f"scale_real_{name}_shapes.png", dpi=110)
    plt.close(fig)

    print(f"\nsaved: {out_csv}")
    print(f"saved: {RESULTS / f'scale_real_{name}.png'}")
    print(f"saved: {RESULTS / f'scale_real_{name}_shapes.png'}")


if __name__ == "__main__":
    main(*sys.argv[1:2])
