"""
Step 3 — benchmark of the existing solver (Gauss-Newton + sparse multifrontal Cholesky, COLAMD),
i.e. the GN-direct configuration of the solver sweep, at every size.

Reads results/4_solver_comparison/runs.csv (latest attempt of every run) and
results/2_chordal_init/init.csv. Writes to results/3_baseline/:
  baseline_table.csv / .md / .png   per shape and size (medians over repeats/seeds): poses,
                                    edges, degree, construction / chordal init / optimization /
                                    total time, memory at phase boundaries and peak, iterations,
                                    initial and final objective per residual, termination,
                                    position RMSE vs ground truth
  baseline.png                      the same quantities vs pose count, one line per shape

Usage: python step2_scale/analyze_baseline.py
"""
from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import BASELINE, INIT, SOLVERS  # noqa: E402

KINDS = ["sphere", "torus", "cube"]
COLORS = {"sphere": "#257de0", "torus": "#f47230", "cube": "#00b894"}
MARKERS = {"sphere": "o", "torus": "s", "cube": "^"}


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return v


def load(path: Path):
    with path.open() as f:
        return [{k: num(v) for k, v in r.items()} for r in csv.DictReader(f)]


def rows():
    latest = {}
    for r in load(SOLVERS / "runs.csv"):
        latest[r["run_id"]] = r
    t_init = {(r["kind"], r["target_n"], r["seed"]): r["t_init_s"]
              for r in load(INIT / "init.csv") if r["status"] == "ok"}
    out = [r for r in latest.values() if r["config"] == "GN-direct"]
    for r in out:
        r["t_init_s"] = t_init.get((r["kind"], r["target_n"], r["seed"]), np.nan)
        if r["status"] == "ok":
            r["t_total_s"] = r["t_construction_s"] + r["t_init_s"] + r["t_opt_s"]
            r["construction_mb"] = r["rss_after_construction_mb"] - r["rss_start_mb"]
    return out


def summarize(rs):
    g = defaultdict(list)
    for r in rs:
        g[(r["kind"], r["target_n"])].append(r)
    out = []
    for (kind, tn), v in sorted(g.items(), key=lambda kv: (KINDS.index(kv[0][0]), kv[0][1])):
        ok = [r for r in v if r["status"] == "ok"]
        med = lambda k: float(np.median([r[k] for r in ok])) if ok else np.nan  # noqa: E731
        out.append({
            "shape": kind, "target_n": int(tn), "runs": len(v), "ok": len(ok),
            "n_poses": med("n_poses"), "n_edges": med("n_edges"), "deg_mean": med("deg_mean"),
            "deg_max": med("deg_max"), "t_construction_s": med("t_construction_s"),
            "construction_mb": med("construction_mb"), "t_init_s": med("t_init_s"),
            "t_opt_s": med("t_opt_s"), "t_total_s": med("t_total_s"),
            "rss_after_construction_mb": med("rss_after_construction_mb"),
            "rss_after_initialization_mb": med("rss_after_initialization_mb"),
            "rss_after_optimization_mb": med("rss_after_optimization_mb"),
            "peak_process_mb": med("peak_process_mb"), "iterations": med("iterations"),
            "init_objective_per_residual": med("init_objective_per_residual"),
            "final_objective_per_residual": med("final_objective_per_residual"),
            "expected_optimum_per_residual": med("expected_optimum_per_residual"),
            "pos_rmse_vs_truth": med("pos_rmse_vs_truth"),
            "termination": "; ".join(sorted({str(r["termination"]) if r["status"] == "ok"
                                             else str(r["status"]) for r in v})),
        })
    return out


def t(x):
    return "—" if not np.isfinite(x) else (f"{x:.3f}" if x < 10 else f"{x:.1f}")


def table(S):
    head = ["shape", "poses\nn", "edges\nm", "degree\nmean / max", "construction\ntime (s)",
            "chordal init\ntime (s)", "optimization\ntime (s)", "total\ntime (s)",
            "peak\nmemory (GB)", "nonlinear\niterations", "objective / res.\ninitial → final",
            "pos. RMSE\nvs truth", "termination", "runs"]
    body = [[s["shape"], f"{s['n_poses']:,.0f}", f"{s['n_edges']:,.0f}",
             f"{s['deg_mean']:.1f} / {s['deg_max']:.0f}", t(s["t_construction_s"]),
             t(s["t_init_s"]), t(s["t_opt_s"]), t(s["t_total_s"]),
             f"{s['peak_process_mb'] / 1024:.2f}", f"{s['iterations']:.0f}",
             f"{s['init_objective_per_residual']:.3f} → {s['final_objective_per_residual']:.3f}",
             f"{s['pos_rmse_vs_truth']:.2f}",
             s["termination"].replace("converged: relative decrease <= 1e-05", "converged (rel. decrease)"),
             f"{s['ok']}/{s['runs']}"] for s in S]
    with (BASELINE / "baseline_table.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(S[0])); w.writeheader(); w.writerows(S)
    md = ["| " + " | ".join(h.replace("\n", " ") for h in head) + " |", "|" + "---|" * len(head)]
    md += ["| " + " | ".join(r) + " |" for r in body]
    (BASELINE / "baseline_table.md").write_text("\n".join(md) + "\n")
    fig, ax = plt.subplots(figsize=(21, 0.32 * len(body) + 1.3))
    ax.axis("off")
    tab = ax.table(cellText=body, colLabels=head, loc="center", cellLoc="center")
    tab.auto_set_font_size(False); tab.set_fontsize(10); tab.scale(1, 1.35)
    for (i, j), cell in tab.get_celld().items():
        cell.set_edgecolor("#d0d0d0")
        if i == 0:
            cell.set_facecolor("#f0f0f0"); cell.set_text_props(fontweight="bold")
            cell.set_height(cell.get_height() * 1.8)
        elif j == 0:
            cell.set_text_props(color=COLORS[body[i - 1][0]], fontweight="bold")
    ax.set_title("Step 3 — baseline: existing solver (Gauss-Newton + sparse Cholesky), "
                 "medians over repeats and seeds", fontsize=13)
    fig.savefig(BASELINE / "baseline_table.png", dpi=140, bbox_inches="tight")
    plt.close(fig)


def figure(S):
    fig, axs = plt.subplots(2, 3, figsize=(19, 11))
    ax = dict(zip(["time", "total", "mem", "it", "obj", "rmse"], axs.ravel()))
    for kind in KINDS:
        ss = [s for s in S if s["shape"] == kind and s["ok"]]
        if not ss:
            continue
        n = [s["n_poses"] for s in ss]
        c, m = COLORS[kind], MARKERS[kind]
        for key, ls in [("t_construction_s", ":"), ("t_init_s", "--"), ("t_opt_s", "-")]:
            ax["time"].plot(n, [s[key] for s in ss], color=c, linestyle=ls, marker=m, lw=1.8)
        ax["total"].plot(n, [s["t_total_s"] for s in ss], color=c, marker=m, lw=2, label=kind)
        for key, ls in [("rss_after_construction_mb", ":"), ("rss_after_initialization_mb", "--"),
                        ("peak_process_mb", "-")]:
            ax["mem"].plot(n, [s[key] / 1024 for s in ss], color=c, linestyle=ls, marker=m, lw=1.8)
        ax["it"].plot(n, [s["iterations"] for s in ss], color=c, marker=m, lw=2, label=kind)
        ax["obj"].plot(n, [s["init_objective_per_residual"] for s in ss], color=c, marker=m,
                       linestyle="--", lw=1.6)
        ax["obj"].plot(n, [s["final_objective_per_residual"] for s in ss], color=c, marker=m, lw=2)
        ax["obj"].plot(n, [s["expected_optimum_per_residual"] for s in ss], color="#888888",
                       linestyle=":", lw=1.2)
        ax["rmse"].plot(n, [s["pos_rmse_vs_truth"] for s in ss], color=c, marker=m, lw=2,
                        label=kind)
    from matplotlib.lines import Line2D
    shapes = [Line2D([], [], color=COLORS[k], marker=MARKERS[k], label=k) for k in KINDS]
    style = lambda labels: [Line2D([], [], color="#444", linestyle=ls, label=l)  # noqa: E731
                            for ls, l in labels]
    ax["time"].legend(handles=shapes + style([(":", "graph construction"), ("--", "chordal init"),
                                              ("-", "GN optimization")]), frameon=False, fontsize=9)
    ax["mem"].legend(handles=shapes + style([(":", "after construction"),
                                             ("--", "after loading the start"),
                                             ("-", "peak (whole process)")]), frameon=False, fontsize=9)
    ax["obj"].legend(handles=shapes + style([("--", "initial (chordal start)"), ("-", "final"),
                                             (":", "expected optimum 3(m−n+1)/(m+1)")]),
                     frameon=False, fontsize=9)
    for k in ("total", "it", "rmse"):
        ax[k].legend(frameon=False, fontsize=9)
    titles = {"time": ("time per phase", "seconds"),
              "total": ("total time = construction + chordal init + optimization", "seconds"),
              "mem": ("memory at phase boundaries and peak", "GB"),
              "it": ("nonlinear (Gauss-Newton) iterations", "iterations"),
              "obj": ("objective per residual", "GTSAM error / (m + 1)"),
              "rmse": ("position RMSE vs ground truth (final)", "RMSE")}
    for k, a in ax.items():
        a.set_xscale("log")
        if k in ("time", "total", "mem", "rmse"):
            a.set_yscale("log")
        a.set_title(titles[k][0], fontsize=12)
        a.set(xlabel="number of poses n", ylabel=titles[k][1])
        a.grid(True, alpha=0.3)
    ax["it"].set_ylim(0, None)
    fig.suptitle("Step 3 — baseline: the existing solver (Gauss-Newton + sparse multifrontal "
                 "Cholesky, COLAMD) at every size · each run in its own process · same saved "
                 "chordal start as every other solver", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(BASELINE / "baseline.png", dpi=115)
    plt.close(fig)


def main() -> int:
    BASELINE.mkdir(parents=True, exist_ok=True)
    S = summarize(rows())
    table(S)
    figure(S)
    for f in ("baseline_table.png", "baseline_table.md", "baseline_table.csv", "baseline.png"):
        print("wrote", BASELINE / f)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
