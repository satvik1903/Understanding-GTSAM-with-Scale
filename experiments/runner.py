"""
Run many experiments/worker.py jobs in parallel and collect them in one CSV.

  run_jobs(jobs, csv_path, workers=6, timeout=1800)

`jobs` is a list of dicts of worker arguments, e.g. {"kind": "torus", "n": 2000,
"start": "odometry", "opt": "LM"}. A job already in the CSV (same arguments) is skipped,
so an interrupted sweep can be resumed by running the same script again.

Note: jobs run side by side, so absolute times are a bit slower than on an idle machine;
comparisons between runs of the same sweep are fair (same load).
"""
from __future__ import annotations

import csv
import json
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

WORKER = Path(__file__).resolve().parent / "worker.py"
KEYS = ["kind", "n_target", "seed", "sigma_r", "drop", "pattern", "start", "opt"]
_lock = threading.Lock()


def _key_from_job(job: dict) -> tuple:
    j = {"kind": job.get("kind") or job.get("dataset"), "n_target": job.get("n"),
         "seed": job.get("seed", 0), "sigma_r": job.get("sigma_r"),
         "drop": float(job.get("drop", 0.0)), "pattern": job.get("pattern", "random"),
         "start": job["start"], "opt": job["opt"]}
    return tuple(str(j[k]) for k in KEYS)


def _key_from_row(r: dict) -> tuple:
    r = dict(r)
    r["drop"] = float(r["drop"])
    for k in ("n_target", "sigma_r"):
        if r[k] in ("", "None"):
            r[k] = None
        elif k == "n_target":
            r[k] = int(float(r[k]))
        else:
            r[k] = float(r[k])
    r["seed"] = int(float(r["seed"]))
    return tuple(str(r[k]) for k in KEYS)


def _args(job: dict) -> list[str]:
    out = []
    for k, v in job.items():
        if v is not None:
            out += [f"--{k.replace('_', '-')}", str(v)]
    return out


def timeout_row(job: dict, timeout: int) -> dict:
    """A run that did not finish within `timeout` s: recorded (counts as a failure, is not
    retried on resume). Unknown numbers are left empty."""
    k = dict(zip(KEYS, _key_from_job(job)))
    return {"kind": k["kind"], "n_target": job.get("n"), "seed": job.get("seed", 0),
            "sigma_r": job.get("sigma_r"), "drop": float(job.get("drop", 0.0)),
            "pattern": job.get("pattern", "random"), "start": job["start"], "opt": job["opt"],
            "n_poses": "", "n_edges": "", "n_loops": "", "t_init_s": "", "t_opt_s": "",
            "t_total_s": timeout, "iterations": -1, "status": f"timeout {timeout}s",
            "mem_graph_mb": "", "mem_peak_mb": "", "mem_init_extra_mb": "",
            "mem_solve_extra_mb": "", "init_cost": "", "final_cost": "nan",
            "init_pos_rmse": "", "init_rot_err_deg": "", "pos_rmse": "nan",
            "rot_err_deg": "nan", "accuracy_ref": ""}


def read_rows(csv_path: Path) -> list[dict]:
    if not csv_path.exists():
        return []
    with csv_path.open() as f:
        return list(csv.DictReader(f))


def run_jobs(jobs: list[dict], csv_path: Path, workers: int = 6, timeout: int = 1800) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    done = {_key_from_row(r) for r in read_rows(csv_path)}
    todo = [j for j in jobs if _key_from_job(j) not in done]
    print(f"{len(jobs)} jobs, {len(jobs) - len(todo)} already done, running {len(todo)} "
          f"with {workers} in parallel -> {csv_path}", flush=True)

    def one(job):
        try:
            p = subprocess.run([sys.executable, str(WORKER), *_args(job)],
                               capture_output=True, text=True, timeout=timeout)
            if p.returncode != 0:
                print(f"  FAILED {job}: {p.stderr.strip().splitlines()[-1:]}", flush=True)
                return
            row = json.loads(p.stdout.strip().splitlines()[-1])
        except subprocess.TimeoutExpired:
            print(f"  TIMEOUT ({timeout}s) {job}", flush=True)
            row = timeout_row(job, timeout)
        with _lock:
            new = not csv_path.exists()
            with csv_path.open("a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(row))
                if new:
                    w.writeheader()
                w.writerow(row)
        if row["status"].startswith("timeout"):
            return
        print(f"  {row['kind']:>6} n={row['n_poses']:>6} sr={row['sigma_r']} "
              f"drop={row['drop']:.2f}/{row['pattern']:<6} {row['start']:>8}->{row['opt']} "
              f"it={row['iterations']:>3} t={row['t_total_s']:7.2f}s "
              f"pos err={row['pos_rmse']:.3g} {row['status'] if row['status'] != 'ok' else ''}",
              flush=True)

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, todo))


def add_success(rows: list[dict], group_keys: tuple, tol: float = 1.01) -> list[dict]:
    """Add cost_over_best (final cost / best final cost on the same graph) and success
    (cost within `tol` of the best). `group_keys` = the columns that identify one graph."""
    best = {}
    for r in rows:
        g = tuple(r[k] for k in group_keys)
        c = float(r["final_cost"])
        best[g] = min(best.get(g, float("inf")), c)
    for r in rows:
        r["cost_over_best"] = float(r["final_cost"]) / best[tuple(r[k] for k in group_keys)]
        r["success"] = r["cost_over_best"] <= tol
    return rows
