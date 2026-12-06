"""
Step 2 extension (Approach 1 + starting guess): does a good starting guess matter MORE as
the graph grows?

Synthetic sphere / torus / cube (shared/synthetic.py: same shape, same loops per pose, same
noise, only the size grows), sizes 500 ... 16,000 (doubling). At every size:
    {odometry, chordal} x {GN, LM}   (Dogleg dropped: it behaved like LM, only slower)
and we record success (final cost within 1 % of the best run on that graph), error vs the
ground truth, iterations and time.

Outputs in results/step2_scale/approach1_init/:
    runs.csv              one row per run
    summary.png           success / error / time / iterations vs size, per shape
    shapes_<kind>.png     ground truth vs odometry->LM vs chordal->GN at every size

Usage (from the repo root):
    python experiments/step2_init_vs_size.py              # run (resumes) + plot
    python experiments/step2_init_vs_size.py --plot-only
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from runner import add_success, read_rows, run_jobs  # noqa: E402

OUT = HERE.parent / "results" / "step2_scale" / "approach1_init"
KINDS = ["sphere", "torus", "cube"]
SIZES = [500, 1000, 2000, 4000, 8000, 16000]
STARTS, OPTS = ["odometry", "chordal"], ["GN", "LM"]
COLORS = {"GN": "tab:blue", "LM": "tab:orange", "DL": "tab:green"}


def jobs() -> list[dict]:
    out = []
    for kind in KINDS:
        for n in SIZES:
            for start in STARTS:
                for opt in OPTS:
                    out.append(dict(kind=kind, n=n, start=start, opt=opt,
                                    save=str(OUT / "traj" / f"{kind}_{n}_{start}_{opt}.npz")))
    return out


def load() -> list[dict]:
    rows = read_rows(OUT / "runs.csv")
    for r in rows:
        for k in ("n_poses", "iterations", "n_target"):
            r[k] = int(float(r[k] or -1))
        for k in ("t_total_s", "pos_rmse", "rot_err_deg", "final_cost", "init_pos_rmse"):
            r[k] = float(r[k] or "nan")
        r["mem_peak_mb"] = float(r.get("mem_peak_mb") or "nan")
    return add_success(rows, ("kind", "n_target", "seed", "sigma_r"))


def plot_summary(rows: list[dict]) -> None:
    fig, axes = plt.subplots(len(KINDS), 5, figsize=(25, 4.2 * len(KINDS)), squeeze=False)
    for r_i, kind in enumerate(KINDS):
        for start in STARTS:
            for opt in OPTS:
                sel = sorted([r for r in rows if r["kind"] == kind and r["start"] == start
                              and r["opt"] == opt], key=lambda r: r["n_poses"])
                if not sel:
                    continue
                x = [r["n_poses"] for r in sel]
                st = dict(color=COLORS[opt], marker="o", ms=4,
                          ls="-" if start == "chordal" else "--", label=f"{start} -> {opt}")
                axes[r_i, 0].plot(x, [r["cost_over_best"] for r in sel], **st)
                axes[r_i, 1].plot(x, [r["pos_rmse"] for r in sel], **st)
                axes[r_i, 2].plot(x, [r["t_total_s"] for r in sel], **st)
                axes[r_i, 3].plot(x, [r["mem_peak_mb"] for r in sel], **st)
                axes[r_i, 4].plot(x, [r["iterations"] for r in sel], **st)
        for c, (lab, logy) in enumerate([("final cost / best (1 = correct)", True),
                                         ("position error vs truth (RMSE)", True),
                                         ("total time [s]", True),
                                         ("peak memory [MB]", True), ("iterations", False)]):
            ax = axes[r_i, c]
            ax.set_xscale("log")
            if logy:
                ax.set_yscale("log")
            ax.set_ylabel(lab)
            ax.set_xlabel("number of poses")
            ax.grid(alpha=0.3, which="both")
            ax.set_title(kind)
        axes[r_i, 0].axhline(1.01, color="gray", lw=0.8)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Approach 1 + starting guess: solid = chordal start, dashed = odometry start "
                 "(same shape, loops/pose and noise at every size)")
    fig.tight_layout()
    fig.savefig(OUT / "summary.png", dpi=120)
    plt.close(fig)


def _draw(ax, P, title):
    ax.plot(P[:, 0], P[:, 1], P[:, 2], lw=0.3, color="tab:blue")
    lo, hi = P.min(0), P.max(0)
    mid, half = (lo + hi) / 2, max((hi - lo).max() / 2, 1e-6)
    ax.set_xlim(mid[0] - half, mid[0] + half)
    ax.set_ylim(mid[1] - half, mid[1] + half)
    ax.set_zlim(mid[2] - half, mid[2] + half)
    ax.set_title(title, fontsize=8)
    ax.set_axis_off()
    ax.view_init(elev=25, azim=-60)


def plot_shapes(rows: list[dict]) -> None:
    cols = [("truth", None, None), ("odometry start", "odometry", "start"),
            ("odometry -> LM", "odometry", "LM"), ("chordal -> GN", "chordal", "GN")]
    for kind in KINDS:
        fig = plt.figure(figsize=(4 * len(cols), 3.4 * len(SIZES)))
        for r_i, n in enumerate(SIZES):
            for c_i, (title, start, what) in enumerate(cols):
                opt = "GN" if what in (None, "start") else what
                f = OUT / "traj" / f"{kind}_{n}_{start or 'chordal'}_{opt}.npz"
                if not f.exists():
                    continue
                d = np.load(f)
                P = d["truth"] if what is None else d["start"] if what == "start" else d["final"]
                note = ""
                if what not in (None, "start"):
                    r = [r for r in rows if r["kind"] == kind and r["n_target"] == n
                         and r["start"] == start and r["opt"] == opt]
                    if r:
                        note = f"  x{r[0]['cost_over_best']:.2f}  err {r[0]['pos_rmse']:.2g}"
                ax = fig.add_subplot(len(SIZES), len(cols), r_i * len(cols) + c_i + 1,
                                     projection="3d")
                _draw(ax, P, f"n={len(P)}: {title}{note}")
        fig.suptitle(f"{kind}: x = final cost / best, err = position RMSE vs truth")
        fig.tight_layout()
        fig.savefig(OUT / f"shapes_{kind}.png", dpi=100)
        plt.close(fig)


def print_table(rows: list[dict]) -> None:
    for col, fmt in [("cost_over_best", ">9.2f"), ("pos_rmse", ">9.3g"),
                     ("t_total_s", ">9.2f"), ("mem_peak_mb", ">9.0f")]:
        print(f"\n{'run':<22}" + "".join(f"{n:>9}" for n in SIZES) + f"   ({col})")
        for kind in KINDS:
            for start in STARTS:
                for opt in OPTS:
                    vals = {r["n_target"]: r[col] for r in rows
                            if r["kind"] == kind and r["start"] == start and r["opt"] == opt}
                    print(f"{kind + ' ' + start[:4] + '->' + opt:<22}" + "".join(
                        format(vals[n], fmt) if n in vals else f"{'-':>9}" for n in SIZES))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot-only", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if not args.plot_only:
        run_jobs(jobs(), OUT / "runs.csv", workers=args.workers)
    rows = load()
    print_table(rows)
    plot_summary(rows)
    plot_shapes(rows)
    print(f"\nsaved plots to {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
