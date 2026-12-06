"""
Step 4 (Approach 2 extensions): what happens when loop closures are removed?

Lorena's Approach 2 removed 0-75 % of loop closures at random from the real files and ran
chordal -> GN. Here we add:
  A. the odometry start (odometry -> LM) next to chordal -> GN
  B. synthetic graphs (4,000 poses), so accuracy is measured against the TRUE trajectory
     (the real files have no truth: there we compare with the best full-graph solution)
  C. WHICH loop closures are removed matters?  patterns:
       random - any                        long  - the ones spanning the largest time gap
       short  - the smallest time gap      late  - the ones closed last in time
  D. a single number for "how well connected" the graph is: the algebraic connectivity
     (Fiedler value) lambda_2 of the graph Laplacian (unit weights). Carlone et al. (and
     later work, e.g. SE-Sync / Cartan-Sync) tie the accuracy of pose-graph estimates to it.

Success = final cost within 1 % of the best run on the same graph
(synthetic: the reference run truth -> GN is included in "best").

Outputs in results/step4_thin_graph/:
    real.csv, synthetic.csv, connectivity.csv
    error_vs_drop.png     error vs % removed, per pattern, odometry vs chordal
    error_vs_fiedler.png  error vs lambda_2 (all graphs)
    time_memory_vs_drop.png  time and peak memory vs % removed

Usage (from the repo root):
    python experiments/step4_thin_graph.py              # run (resumes) + plot
    python experiments/step4_thin_graph.py --plot-only
"""
from __future__ import annotations

import argparse
import csv
import sys
from argparse import Namespace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from runner import add_success, read_rows, run_jobs  # noqa: E402
import worker  # noqa: E402

OUT = HERE.parent / "results" / "step4_thin_graph"
REAL = ["sphere", "torus", "grid", "garage"]  # grid = the paper's "cube"; garage = real car data
SYN = ["sphere", "torus", "cube"]
SYN_N = 4000
DROPS = [0.0, 0.15, 0.25, 0.5, 0.75]
PATTERNS = ["random", "long", "short", "late"]
SEEDS = [0, 1, 2]
RUNS_REAL = [("odometry", "LM"), ("chordal", "GN")]
RUNS_SYN = RUNS_REAL + [("truth", "GN")]
PAT_COLORS = {"random": "tab:blue", "long": "tab:red", "short": "tab:green", "late": "tab:purple"}


def _graphs(real: bool):
    """(graph args) for every thinned graph: random uses 3 seeds, the others are fixed."""
    for name in (REAL if real else SYN):
        for drop in DROPS:
            for pat in (["random"] if drop == 0 else PATTERNS):
                for seed in (SEEDS if pat == "random" and drop > 0 else [0]):
                    g = dict(drop=drop, pattern=pat, seed=seed)
                    g.update(dataset=name) if real else g.update(kind=name, n=SYN_N)
                    yield g


def jobs(real: bool) -> list[dict]:
    runs = RUNS_REAL if real else RUNS_SYN
    return [dict(**g, start=s, opt=o) for g in _graphs(real) for s, o in runs]


def fiedler(n: int, edges: list[tuple[int, int]]) -> float:
    """Algebraic connectivity lambda_2 of the unit-weight graph Laplacian L = D - A."""
    i, j = np.array(edges).T
    A = sp.coo_matrix((np.ones(len(i)), (i, j)), shape=(n, n))
    A = ((A + A.T) > 0).astype(float)
    L = (sp.diags(np.asarray(A.sum(1)).ravel()) - A).tocsc()
    vals = spla.eigsh(L, k=2, sigma=-1e-3, which="LM", return_eigenvectors=False)
    return float(np.sort(vals)[1])


def connectivity() -> list[dict]:
    path = OUT / "connectivity.csv"
    if path.exists():
        return read_rows(path)
    rows = []
    for real in (True, False):
        for g in _graphs(real):
            a = Namespace(dataset=g.get("dataset"), kind=g.get("kind"), n=g.get("n"),
                          seed=g["seed"], sigma_r=None, drop=g["drop"], pattern=g["pattern"])
            ds, _, _ = worker.build(a)
            rows.append(dict(kind=g.get("dataset") or g["kind"], real=real, drop=g["drop"],
                             pattern=g["pattern"], seed=g["seed"], n_poses=ds.n_poses,
                             n_loops=ds.n_loop_closures, fiedler=fiedler(ds.n_poses, ds.edges)))
            print(f"  lambda_2 {rows[-1]['kind']:>6} drop {g['drop']:.2f} {g['pattern']:<6} "
                  f"s{g['seed']}: {rows[-1]['fiedler']:.3e}", flush=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return rows


def load(path: Path) -> list[dict]:
    rows = read_rows(path)
    for r in rows:
        r["drop"], r["seed"] = float(r["drop"]), int(float(r["seed"]))
        for k in ("pos_rmse", "rot_err_deg", "final_cost", "init_pos_rmse", "t_total_s",
                  "mem_peak_mb"):
            r[k] = float(r[k] or "nan")
    return add_success(rows, ("kind", "n_target", "seed", "drop", "pattern"))


def _median(rows, **cond):
    v = [r for r in rows if all(r[k] == x for k, x in cond.items())]
    return (np.median([r["pos_rmse"] for r in v]), np.mean([r["success"] for r in v])) if v \
        else (np.nan, np.nan)


def plot_drop(real_rows, syn_rows) -> None:
    sets = [("real", REAL, real_rows), ("synthetic", SYN, syn_rows)]
    fig, axes = plt.subplots(2, 4, figsize=(24, 9.5))
    for r_i, (tag, names, rows) in enumerate(sets):
        for c_i, name in enumerate(names):
            ax = axes[r_i, c_i]
            for pat in PATTERNS:
                for (start, opt), ls in [(("odometry", "LM"), "--"), (("chordal", "GN"), "-")]:
                    ys = [_median(rows, kind=name, drop=d, pattern="random" if d == 0 else pat,
                                  start=start, opt=opt)[0] for d in DROPS]
                    ax.plot([100 * d for d in DROPS], ys, ls=ls, marker="o", ms=3,
                            color=PAT_COLORS[pat], label=f"{pat}: {start}->{opt}")
            ax.set_yscale("log")
            ax.set_xlabel("% of loop closures removed")
            ax.set_ylabel("position error (RMSE)")
            ref = "best full-graph solution" if tag == "real" else "ground truth"
            ax.set_title(f"{tag} {name}: error vs {ref}")
            ax.grid(alpha=0.3, which="both")
    axes[0, 0].legend(fontsize=7, ncol=2)
    fig.suptitle("Step 4: removing loop closures. solid = chordal -> GN, dashed = odometry -> LM;"
                 " colour = which loop closures are removed")
    fig.tight_layout()
    fig.savefig(OUT / "error_vs_drop.png", dpi=120)
    plt.close(fig)


def plot_cost(real_rows, syn_rows) -> None:
    """Time and peak memory vs % removed (random pattern), odometry vs chordal."""
    sets = [("real", REAL, real_rows), ("synthetic", SYN, syn_rows)]
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5))
    colors = {**dict(zip(REAL, ["tab:blue", "tab:orange", "tab:green", "tab:red"])),
              **dict(zip(SYN, ["tab:blue", "tab:orange", "tab:green"]))}
    for r_i, (tag, names, rows) in enumerate(sets):
        for name in names:
            for (start, opt), ls in [(("odometry", "LM"), "--"), (("chordal", "GN"), "-")]:
                for c_i, col in enumerate(("t_total_s", "mem_peak_mb")):
                    ys = [np.median([r[col] for r in rows if r["kind"] == name and r["drop"] == d
                                     and r["pattern"] == "random" and r["start"] == start
                                     and r["opt"] == opt] or [np.nan]) for d in DROPS]
                    axes[r_i, c_i].plot([100 * d for d in DROPS], ys, ls=ls, marker="o", ms=3,
                                        color=colors[name], label=f"{name}: {start}->{opt}")
        for c_i, lab in enumerate(("total time [s]", "peak memory [MB]")):
            ax = axes[r_i, c_i]
            ax.set_yscale("log"); ax.grid(alpha=0.3, which="both")
            ax.set_xlabel("% of loop closures removed (random)"); ax.set_ylabel(lab)
            ax.set_title(f"{tag}: {lab}")
            ax.legend(fontsize=7)
    fig.suptitle("Step 4: cost of solving as loop closures are removed "
                 "(solid = chordal -> GN, dashed = odometry -> LM)")
    fig.tight_layout()
    fig.savefig(OUT / "time_memory_vs_drop.png", dpi=120)
    plt.close(fig)


def plot_fiedler(real_rows, syn_rows, conn) -> None:
    lam = {(c["kind"], str(c["real"]) == "True", float(c["drop"]), c["pattern"],
            int(float(c["seed"]))): float(c["fiedler"]) for c in conn}
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    for ax, (real, names, rows) in zip(axes, [(True, REAL, real_rows), (False, SYN, syn_rows)]):
        markers = dict(zip(names, ["o", "s", "^", "D"]))
        for r in rows:
            if (r["start"], r["opt"]) != ("chordal", "GN"):
                continue
            x = lam.get((r["kind"], real, r["drop"], r["pattern"], r["seed"]))
            if x is None:
                continue
            ax.scatter(x, max(r["pos_rmse"], 1e-6), marker=markers[r["kind"]],
                       color=PAT_COLORS[r["pattern"]], s=28, alpha=0.8,
                       edgecolor="k" if not r["success"] else "none")
        for name, m in markers.items():
            ax.scatter([], [], marker=m, color="gray", label=name)
        for pat, c in PAT_COLORS.items():
            ax.scatter([], [], marker="o", color=c, label=f"removed: {pat}")
        ax.set_xscale("log"); ax.set_yscale("log"); ax.grid(alpha=0.3, which="both")
        ax.set_xlabel("algebraic connectivity lambda_2 (higher = better connected)")
        ax.set_ylabel("position error, chordal -> GN")
        ax.set_title("real files (error vs best full solution)" if real
                     else f"synthetic, {SYN_N} poses (error vs truth)")
        ax.legend(fontsize=7)
    fig.suptitle("Step 4: does one connectivity number predict the error?")
    fig.tight_layout()
    fig.savefig(OUT / "error_vs_fiedler.png", dpi=120)
    plt.close(fig)


def print_tables(real_rows, syn_rows) -> None:
    for tag, names, rows in [("real", REAL, real_rows), ("synthetic", SYN, syn_rows)]:
        print(f"\n{tag}: median position error  [success rate]   rows = pattern, cols = % removed")
        for name in names:
            for start, opt in RUNS_REAL:
                print(f"  {name} {start}->{opt}")
                for pat in PATTERNS:
                    cells = []
                    for d in DROPS:
                        e, s = _median(rows, kind=name, drop=d,
                                       pattern="random" if d == 0 else pat, start=start, opt=opt)
                        cells.append(f"{e:>9.3g} [{s:>4.0%}]")
                    print(f"    {pat:<7}" + "".join(cells))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot-only", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if not args.plot_only:
        run_jobs(jobs(real=False), OUT / "synthetic.csv", workers=args.workers)
        run_jobs(jobs(real=True), OUT / "real.csv", workers=args.workers)
    conn = connectivity()
    real_rows, syn_rows = load(OUT / "real.csv"), load(OUT / "synthetic.csv")
    print_tables(real_rows, syn_rows)
    plot_drop(real_rows, syn_rows)
    plot_cost(real_rows, syn_rows)
    plot_fiedler(real_rows, syn_rows, conn)
    for tag, names, rows in [("real", REAL, real_rows), ("synthetic", SYN, syn_rows)]:
        print(f"\n{tag}: median time [s] / peak memory [MB], random removal, cols = % removed")
        for name in names:
            for start, opt in RUNS_REAL:
                cells = []
                for d in DROPS:
                    sel = [r for r in rows if r["kind"] == name and r["drop"] == d
                           and r["pattern"] == "random" and r["start"] == start and r["opt"] == opt]
                    cells.append(f"{np.median([r['t_total_s'] for r in sel]):>7.2f}s/"
                                 f"{np.median([r['mem_peak_mb'] for r in sel]):>5.0f}MB"
                                 if sel else f"{'-':>15}")
                print(f"  {name + ' ' + start + '->' + opt:<22}" + "".join(cells))
    print(f"\nsaved plots to {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
