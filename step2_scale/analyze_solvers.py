"""
Analysis of the solver comparison (results/4_solver_comparison/runs.csv).

Shared accuracy target (per instance = shape, size, seed):
    f_ref    = the lowest final objective reached by ANY configuration on that instance
    f_target = f_ref * (1 + tau)          (tau = 1e-4 by default, --tau)
A run CONVERGED only if its objective reached f_target. A run that stopped because GTSAM's
tolerance test fired while still above f_target is reported as "stopped early (above target)",
not as converged. Time to target = elapsed optimization time of the first nonlinear iterate at
or below f_target (from the per-iteration history).

Outputs, separately for sphere, torus and cube:
  solvers_<shape>.png        peak memory, initialization + optimization time, time to target,
                             nonlinear iterations, inner PCG iterations, final objective per
                             residual (all vs pose count), objective vs elapsed time at 3 sizes
  solvers_<shape>_table.png / .md
                             (incl. construction, chordal init, optimization and total time)
  summary.csv                one row per (shape, size, configuration), medians over repeats/seeds

Usage: python step2_scale/analyze_solvers.py [--tau 1e-4]
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
DIR = REPO / "results" / "4_solver_comparison"
INIT_CSV = REPO / "results" / "2_chordal_init" / "init.csv"
ANALYSIS = REPO / "results" / "5_analysis"     # figures; tables stay in DIR
KINDS = ["sphere", "torus", "cube"]
# colour = nonlinear optimizer, line style / marker = linear solver
STYLE = {"GN-direct": ("#257de0", "-", "o"), "LM-direct": ("#f47230", "-", "s"),
         "GN-pcg": ("#257de0", "--", "^"), "LM-pcg": ("#f47230", "--", "v"),
         "GN-pcg-dummy": ("#00b894", ":", "^"), "LM-pcg-dummy": ("#f2a600", ":", "v"),
         "GN-direct-METIS": ("#ee7fac", "-.", "o"), "LM-direct-METIS": ("#008a17", "-.", "s")}
LABEL = {"GN-direct": "GN + direct (Cholesky)", "LM-direct": "LM + direct (Cholesky)",
         "GN-pcg": "GN + PCG (block-Jacobi)", "LM-pcg": "LM + PCG (block-Jacobi)"}
BAD = "#d03030"


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return v


def load_csv(path):
    with path.open() as f:
        return [{k: num(v) for k, v in r.items()} for r in csv.DictReader(f)]


def history(r):
    return json.loads((REPO / r["history_file"]).read_text())["history"]


def init_by_instance():
    """(kind, target_n, seed) -> chordal initialization time of the saved start (init.csv)."""
    if not INIT_CSV.exists():
        return {}
    return {(r["kind"], r["target_n"], r["seed"]): r["t_init_s"] for r in load_csv(INIT_CSV)
            if r["status"] == "ok"}


def classify(rows, tau):
    t_init = init_by_instance()
    ref = defaultdict(lambda: np.inf)
    for r in rows:
        if r["status"] == "ok" and np.isfinite(r["final_objective"]):
            key = (r["kind"], r["target_n"], r["seed"])
            ref[key] = min(ref[key], r["final_objective"])
    for r in rows:
        key = (r["kind"], r["target_n"], r["seed"])
        r["f_ref"] = ref[key]
        r["time_to_target_s"] = np.nan
        r["reached_target"] = False
        r["rel_gap"] = np.nan
        r["t_init_s"] = t_init.get((r["kind"], r["target_n"], r["seed"]), np.nan)
        r["t_total_s"] = np.nan
        if r["status"] != "ok":
            r["outcome"] = r["status"]
            continue
        target = ref[key] * (1 + tau)
        r["rel_gap"] = (r["final_objective"] - ref[key]) / ref[key]
        r["t_total_s"] = r["t_construction_s"] + r["t_init_s"] + r["t_opt_s"]
        for p in history(r):
            if p["objective"] <= target:
                r["time_to_target_s"] = p["time_s"]
                r["reached_target"] = True
                break
        if r["reached_target"]:
            r["outcome"] = "converged (reached target)"
        elif str(r["termination"]).startswith("converged"):
            r["outcome"] = "stopped early (above target)"
        else:
            r["outcome"] = str(r["termination"])
    return rows


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[(r["kind"], r["target_n"], r["config"])].append(r)
    out = []
    for (kind, n, cfg), rs in sorted(groups.items(), key=lambda kv: (KINDS.index(kv[0][0]),
                                                                       kv[0][1], kv[0][2])):
        ok = [r for r in rs if r["status"] == "ok"]
        med = lambda key, src=ok: float(np.median([r[key] for r in src])) if src else np.nan  # noqa: E731,E501
        reached = [r for r in ok if r["reached_target"]]
        statuses = sorted({r["outcome"] for r in rs})
        out.append({
            "kind": kind, "target_n": n, "config": cfg, "runs": len(rs), "ok": len(ok),
            "reached_target": len(reached),
            "n_poses": med("n_poses"), "n_edges": med("n_edges"),
            "iterations": med("iterations"),
            "inner_pcg_total": med("inner_pcg_total") if ok and ok[0]["linear"] == "pcg" else np.nan,
            "inner_pcg_hit_max": med("inner_pcg_hit_max") if ok and ok[0]["linear"] == "pcg" else np.nan,
            "t_construction_s": med("t_construction_s"),
            "t_init_s": med("t_init_s"),
            "t_opt_s": med("t_opt_s"),
            "t_total_s": med("t_total_s"),
            "t_opt_min_s": min((r["t_opt_s"] for r in ok), default=np.nan),
            "t_opt_max_s": max((r["t_opt_s"] for r in ok), default=np.nan),
            "time_to_target_s": med("time_to_target_s", reached) if reached else np.nan,
            "peak_process_mb": med("peak_process_mb"),
            "final_objective_per_residual": med("final_objective_per_residual"),
            "expected_optimum_per_residual": med("expected_optimum_per_residual"),
            "rel_gap": med("rel_gap"),
            "outcome": "; ".join(statuses),
        })
    return out


def init_times():
    if not INIT_CSV.exists():
        return {}
    g = defaultdict(list)
    for r in load_csv(INIT_CSV):
        if r["status"] == "ok":
            g[(r["kind"], int(r["target_n"]))].append(r)
    return {k: (float(np.median([r["n_poses"] for r in v])),
                float(np.median([r["t_init_s"] for r in v]))) for k, v in g.items()}


def shape_figure(kind, rows, summary, tau, itimes) -> Path | None:
    S = [s for s in summary if s["kind"] == kind]
    if not S:
        return None
    configs = [c for c in STYLE if any(s["config"] == c for s in S)]
    fig = plt.figure(figsize=(19, 15))
    gs = fig.add_gridspec(3, 3, hspace=0.32, wspace=0.22, left=0.05, right=0.99, top=0.92,
                          bottom=0.05)
    ax = {k: fig.add_subplot(gs[i, j]) for k, (i, j) in
          {"mem": (0, 0), "time": (0, 1), "ttt": (0, 2), "it": (1, 0), "inner": (1, 1),
           "obj": (1, 2)}.items()}
    for cfg in configs:
        c, ls, mk = STYLE[cfg]
        kw = dict(color=c, linestyle=ls, marker=mk, linewidth=2, markersize=6,
                  label=LABEL.get(cfg, cfg))
        ss = [s for s in S if s["config"] == cfg and s["ok"] > 0]
        n = np.array([s["n_poses"] for s in ss])
        if len(ss) == 0:
            continue
        ax["mem"].plot(n, [s["peak_process_mb"] / 1024 for s in ss], **kw)
        ax["time"].plot(n, [s["t_opt_s"] for s in ss], **kw)
        ax["time"].fill_between(n, [s["t_opt_min_s"] for s in ss],
                                [s["t_opt_max_s"] for s in ss], color=c, alpha=0.12)
        sr = [s for s in ss if np.isfinite(s["time_to_target_s"])]
        ax["ttt"].plot([s["n_poses"] for s in sr], [max(s["time_to_target_s"], 1e-4) for s in sr],
                       **kw)
        ax["it"].plot(n, [s["iterations"] for s in ss], **kw)
        if "pcg" in cfg:
            ax["inner"].plot(n, [s["inner_pcg_total"] for s in ss], **kw)
        ax["obj"].plot(n, [s["final_objective_per_residual"] for s in ss], **kw)
        for s in S:                                    # killed / failed: mark at last ok size
            if s["config"] == cfg and s["ok"] == 0 and len(ss):
                for k, y in [("mem", ss[-1]["peak_process_mb"] / 1024), ("time", ss[-1]["t_opt_s"])]:
                    ax[k].annotate(f"✗ n≈{s['target_n']:,.0f}: {s['outcome'][:28]}",
                                   (n[-1], y), textcoords="offset points", xytext=(4, -10),
                                   fontsize=7.5, color=c)
    it = sorted((v for (k, _), v in itimes.items() if k == kind))
    if it:
        ax["time"].plot([p[0] for p in it], [p[1] for p in it], color="#1a1a1a", linewidth=2.5,
                        marker="D", markersize=5, label="chordal initialization")
    exp = sorted({(s["n_poses"], s["expected_optimum_per_residual"]) for s in S if s["ok"]})
    ax["obj"].plot([e[0] for e in exp], [e[1] for e in exp], color="#888888", linestyle=":",
                   linewidth=1.5, label="expected optimum 3(m−n+1)/(m+1)")
    titles = {"mem": ("peak process memory", "GB"),
              "time": ("initialization and optimization time (median, band = repeats/seeds)",
                       "seconds"),
              "ttt": (f"time to shared accuracy target (objective ≤ f_ref·(1+{tau:g}))",
                      "seconds"),
              "it": ("nonlinear iterations", "iterations"),
              "inner": ("inner PCG iterations (total over all linear solves)",
                        "PCG iterations"),
              "obj": ("final objective per residual", "GTSAM error / (m + 1)")}
    for k, a in ax.items():
        a.set_xscale("log")
        if k in ("mem", "time", "ttt", "inner"):
            a.set_yscale("log")
        a.set_title(titles[k][0], fontsize=11)
        a.set(xlabel="number of poses n", ylabel=titles[k][1])
        a.grid(True, alpha=0.3)
        a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        if a.has_data():
            a.legend(frameon=False, fontsize=8.5)
    ax["it"].set_ylim(0, None)

    # objective vs elapsed optimization time at three sizes (seed 0, repeat 0)
    sizes = sorted({r["target_n"] for r in rows if r["kind"] == kind and r["status"] == "ok"})
    picks = sorted({sizes[0], sizes[len(sizes) // 2], sizes[-1]}) if sizes else []
    for j, tn in enumerate(picks):
        a = fig.add_subplot(gs[2, j])
        curves = []
        for cfg in configs:
            rr = [r for r in rows if r["kind"] == kind and r["target_n"] == tn and r["seed"] == 0
                  and r["repeat"] == 0 and r["config"] == cfg and r["status"] == "ok"]
            if rr:
                h = history(rr[0])
                t = np.array([p["time_s"] for p in h])
                gap = np.maximum((np.array([p["objective"] for p in h]) - rr[0]["f_ref"])
                                 / rr[0]["f_ref"], 1e-12)
                curves.append((cfg, t, gap))
        firsts = [t[1] for _, t, _ in curves if len(t) > 1]
        t0 = 0.3 * min(firsts) if firsts else 1e-4     # common x for the shared chordal start
        for cfg, t, gap in curves:
            t = t.copy(); t[0] = t0
            c, ls, mk = STYLE[cfg]
            a.plot(t, gap, color=c, linestyle=ls, marker=mk, linewidth=1.8, markersize=5,
                   label=LABEL.get(cfg, cfg))
        a.axhline(tau, color=BAD, linewidth=1, linestyle="--", label=f"accuracy target τ = {tau:g}")
        a.set_xscale("log"); a.set_yscale("log")
        npos = next(r["n_poses"] for r in rows if r["kind"] == kind and r["target_n"] == tn
                    and r["status"] == "ok")
        a.set_title(f"objective vs elapsed optimization time, n = {npos:,.0f}", fontsize=11)
        a.set(xlabel="elapsed optimization time (s, log; first point = chordal start)",
              ylabel="relative gap (f − f_ref) / f_ref")
        a.grid(True, alpha=0.3)
        a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        a.legend(frameon=False, fontsize=8)
    nruns = sum(1 for r in rows if r["kind"] == kind)
    fig.suptitle(f"{kind}: same nonlinear optimizer with a sparse direct vs an iterative PCG "
                 "linear solve — identical objective and identical chordal start\n"
                 f"{nruns} runs, each in its own process · colour = nonlinear optimizer "
                 "(GN blue, LM orange) · solid = direct Cholesky (COLAMD), dashed = PCG "
                 "(block-Jacobi)", fontsize=13)
    ANALYSIS.mkdir(parents=True, exist_ok=True)
    out = ANALYSIS / f"solvers_{kind}.png"
    fig.savefig(out, dpi=115)
    plt.close(fig)
    return out


def fmt_t(x):
    return "—" if not np.isfinite(x) else (f"{x:.3f}" if x < 10 else f"{x:.1f}")


def shape_table(kind, summary) -> Path | None:
    S = [s for s in summary if s["kind"] == kind]
    if not S:
        return None
    head = ["poses\nn", "configuration", "nonlinear\niterations", "inner PCG\niterations",
            "construction\ntime (s)", "chordal init\ntime (s)", "optimization\ntime (s)",
            "total\ntime (s)", "time to\ntarget (s)", "peak\nmemory (GB)",
            "final obj. /\nresidual", "gap to\nf_ref", "reached target\n(runs)", "outcome"]
    body, colors = [], []
    for s in S:
        n = f"{s['n_poses']:,.0f}" if np.isfinite(s["n_poses"]) else f"≈{s['target_n']:,.0f}"
        body.append([n, LABEL.get(s["config"], s["config"]),
                     "—" if not np.isfinite(s["iterations"]) else f"{s['iterations']:.0f}",
                     "—" if not np.isfinite(s["inner_pcg_total"]) else f"{s['inner_pcg_total']:,.0f}",
                     fmt_t(s["t_construction_s"]), fmt_t(s["t_init_s"]), fmt_t(s["t_opt_s"]),
                     fmt_t(s["t_total_s"]), fmt_t(s["time_to_target_s"]),
                     "—" if not np.isfinite(s["peak_process_mb"]) else f"{s['peak_process_mb'] / 1024:.2f}",
                     "—" if not np.isfinite(s["final_objective_per_residual"]) else
                     f"{s['final_objective_per_residual']:.4f}",
                     "—" if not np.isfinite(s["rel_gap"]) else f"{s['rel_gap']:.1e}",
                     f"{s['reached_target']}/{s['runs']}",
                     s["outcome"].replace("converged (reached target)", "converged")[:44]])
        colors.append(BAD if s["reached_target"] < s["runs"] else None)
    md = ["| " + " | ".join(h.replace("\n", " ") for h in head) + " |",
          "|" + "---|" * len(head)] + ["| " + " | ".join(r) + " |" for r in body]
    (DIR / f"solvers_{kind}_table.md").write_text("\n".join(md) + "\n")
    fig, axx = plt.subplots(figsize=(22, 0.3 * len(body) + 1.2))
    axx.axis("off")
    tab = axx.table(cellText=body, colLabels=head, loc="center", cellLoc="center")
    tab.auto_set_font_size(False); tab.set_fontsize(9.5); tab.scale(1, 1.3)
    for (i, j), cell in tab.get_celld().items():
        cell.set_edgecolor("#d0d0d0")
        if i == 0:
            cell.set_facecolor("#f0f0f0"); cell.set_text_props(fontweight="bold")
            cell.set_height(cell.get_height() * 1.8)
        elif colors[i - 1] and j in (12, 13):
            cell.set_text_props(color=colors[i - 1], fontweight="bold")
    axx.set_title(f"{kind}: solver comparison (medians over repeats and seeds)", fontsize=13)
    out = DIR / f"solvers_{kind}_table.png"
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return out


SHAPE_COLORS = {"sphere": "#257de0", "torus": "#f47230", "cube": "#00b894"}


def fit_exponent(n, y):
    n, y = np.asarray(n, float), np.asarray(y, float)
    ok = np.isfinite(n) & np.isfinite(y) & (y > 0)
    return float(np.polyfit(np.log(n[ok]), np.log(y[ok]), 1)[0]) if ok.sum() >= 2 else np.nan


def overview(summary, itimes):
    """Cross-shape figure + growth-exponent table (5_analysis)."""
    ANALYSIS.mkdir(parents=True, exist_ok=True)
    fig, axs = plt.subplots(2, 3, figsize=(19, 11))
    ax = dict(zip(["time", "speed", "mem", "inner", "init", "gap"], axs.ravel()))
    rows = []
    for kind in KINDS:
        c = SHAPE_COLORS[kind]
        d = [s for s in summary if s["kind"] == kind and s["config"] == "GN-direct" and s["ok"]]
        p = [s for s in summary if s["kind"] == kind and s["config"] == "GN-pcg" and s["ok"]]
        if not d or not p:
            continue
        nd, np_ = [s["n_poses"] for s in d], [s["n_poses"] for s in p]
        ax["time"].plot(nd, [s["t_opt_s"] for s in d], color=c, marker="o", lw=2, label=f"{kind} direct")
        ax["time"].plot(np_, [s["t_opt_s"] for s in p], color=c, marker="^", lw=2, ls="--", label=f"{kind} PCG")
        common = [(a, b) for a in d for b in p if a["target_n"] == b["target_n"]]
        ax["speed"].plot([a["n_poses"] for a, _ in common], [a["t_opt_s"] / b["t_opt_s"] for a, b in common],
                         color=c, marker="o", lw=2, label=kind)
        ax["mem"].plot(nd, [s["peak_process_mb"] / 1024 for s in d], color=c, marker="o", lw=2, label=f"{kind} direct")
        ax["mem"].plot(np_, [s["peak_process_mb"] / 1024 for s in p], color=c, marker="^", lw=2, ls="--", label=f"{kind} PCG")
        ax["inner"].plot(np_, [s["inner_pcg_total"] for s in p], color=c, marker="^", lw=2, ls="--", label=kind)
        it = sorted(v for (k, _), v in itimes.items() if k == kind)
        ax["init"].plot([q[0] for q in it], [q[1] for q in it], color=c, marker="D", lw=2, label=kind)
        ax["gap"].plot(np_, [max(s["rel_gap"], 1e-16) for s in p], color=c, marker="^", lw=2, ls="--", label=f"{kind} PCG")
        ax["gap"].plot(nd, [max(s["rel_gap"], 1e-16) for s in d], color=c, marker="o", lw=2, label=f"{kind} direct")
        rows.append({"shape": kind, "largest n": f"{d[-1]['n_poses']:,.0f}",
                     "chordal init time": f"n^{fit_exponent([q[0] for q in it], [q[1] for q in it]):.2f}",
                     "GN-direct time": f"n^{fit_exponent(nd, [s['t_opt_s'] for s in d]):.2f}",
                     "GN-PCG time": f"n^{fit_exponent(np_, [s['t_opt_s'] for s in p]):.2f}",
                     "GN-direct peak memory": f"n^{fit_exponent(nd, [s['peak_process_mb'] for s in d]):.2f}",
                     "GN-PCG peak memory": f"n^{fit_exponent(np_, [s['peak_process_mb'] for s in p]):.2f}",
                     "inner PCG iterations": f"n^{fit_exponent(np_, [s['inner_pcg_total'] for s in p]):.2f}",
                     "nonlinear iterations": ", ".join(sorted({f"{s['iterations']:.0f}" for s in d + p})),
                     "speed-up at largest n": f"{common[-1][0]['t_opt_s'] / common[-1][1]['t_opt_s']:.1f}x"})
    ax["gap"].axhline(1e-4, color=BAD, ls="--", lw=1, label="target τ = 1e-4")
    titles = {"time": ("Gauss-Newton optimization time: direct (solid) vs PCG (dashed)", "seconds"),
              "speed": ("speed-up of PCG = direct time / PCG time (GN)", "×"),
              "mem": ("peak process memory: direct vs PCG (GN)", "GB"),
              "inner": ("inner PCG iterations (total over all linear solves)", "iterations"),
              "init": ("chordal initialization time", "seconds"),
              "gap": ("final relative gap to f_ref (≤ τ = reached the target)", "(f − f_ref) / f_ref")}
    for k, a in ax.items():
        a.set_xscale("log"); a.set_yscale("log")
        a.set_title(titles[k][0], fontsize=12)
        a.set(xlabel="number of poses n", ylabel=titles[k][1])
        a.grid(True, alpha=0.3)
        a.legend(frameon=False, fontsize=8.5, ncol=2 if k in ("time", "mem", "gap") else 1)
    ax["speed"].axhline(1, color="#888", lw=1)
    fig.suptitle("Step 5 — how cost grows with size, all shapes (Gauss-Newton; LM behaves the same)",
                 fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(ANALYSIS / "scaling_overview.png", dpi=115)
    plt.close(fig)
    head = list(rows[0])
    md = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + \
         ["| " + " | ".join(r[h] for h in head) + " |" for r in rows]
    (ANALYSIS / "growth_exponents.md").write_text(
        "Fitted power laws y ∝ n^k (least squares in log-log over all sizes)\n\n" + "\n".join(md) + "\n")
    with (ANALYSIS / "growth_exponents.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=head); w.writeheader(); w.writerows(rows)
    fig, a = plt.subplots(figsize=(19, 0.45 * len(rows) + 1.4))
    a.axis("off")
    tab = a.table(cellText=[[r[h] for h in head] for r in rows],
                  colLabels=[h.replace(" ", "\n", 1) for h in head], loc="center", cellLoc="center")
    tab.auto_set_font_size(False); tab.set_fontsize(11); tab.scale(1, 1.8)
    for (i, j), cell in tab.get_celld().items():
        cell.set_edgecolor("#d0d0d0")
        if i == 0:
            cell.set_facecolor("#f0f0f0"); cell.set_text_props(fontweight="bold"); cell.set_height(cell.get_height() * 1.5)
        elif j == 0:
            cell.set_text_props(color=SHAPE_COLORS[rows[i - 1]["shape"]], fontweight="bold")
    a.set_title("Step 5 — growth with pose count n: fitted exponents y ∝ n^k", fontsize=13)
    fig.savefig(ANALYSIS / "growth_exponents.png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    return ANALYSIS / "scaling_overview.png"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tau", type=float, default=1e-4, help="relative accuracy target")
    a = ap.parse_args()
    latest = {}                       # a re-run (e.g. with a longer time limit) supersedes
    for r in load_csv(DIR / "runs.csv"):   # an earlier attempt of the same run_id
        latest[r["run_id"]] = r
    rows = classify(list(latest.values()), a.tau)
    summary = summarize(rows)
    with (DIR / "summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader(); w.writerows(summary)
    itimes = init_times()
    for kind in KINDS:
        for out in (shape_figure(kind, rows, summary, a.tau, itimes), shape_table(kind, summary)):
            if out:
                print("wrote", out)
    print("wrote", overview(summary, itimes))
    print("wrote", DIR / "summary.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
