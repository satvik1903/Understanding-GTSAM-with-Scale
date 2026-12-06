"""
Run a worker script in its own process under a memory / time watchdog (Step 2).

run_watched(worker, args, mem_limit_mb, timeout_s) -> (row, status)
  row    : the worker's last stdout line parsed as JSON (when it finished), plus
           status, wall_s and watchdog_max_rss_mb (resident memory sampled every 0.25 s)
  status : "ok" | "out of memory (> X GB)" | "timeout (> X min)" | "error: <last stderr line>"
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import psutil


def run_watched(worker: Path, args: list[str], mem_limit_mb: float,
                timeout_s: float) -> tuple[dict, str]:
    t0 = time.perf_counter()
    proc = subprocess.Popen([sys.executable, str(worker), *args], stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True)
    ps, max_rss, status = psutil.Process(proc.pid), 0.0, "ok"
    while proc.poll() is None:
        try:
            max_rss = max(max_rss, ps.memory_info().rss / 2**20)
        except psutil.NoSuchProcess:
            break
        if max_rss > mem_limit_mb:
            status = f"out of memory (> {mem_limit_mb / 1024:.0f} GB)"
        elif time.perf_counter() - t0 > timeout_s:
            status = f"timeout (> {timeout_s / 60:.0f} min)"
        if status != "ok":
            proc.kill()
            proc.wait()
            break
        time.sleep(0.25)
    out, err = proc.communicate()
    wall = time.perf_counter() - t0
    if status == "ok" and proc.returncode != 0:
        last = err.strip().splitlines()[-1] if err.strip() else f"exit code {proc.returncode}"
        status = f"error: {last}"
    row = json.loads(out.strip().splitlines()[-1]) if status == "ok" else {}
    row.update(status=status, wall_s=wall, watchdog_max_rss_mb=max_rss)
    return row, status
