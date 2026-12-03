"""
Team preprocessor for AFR Project 1 (GTSAM at scale).

Everyone on the team loads data through this file, so all four sub-projects use
the SAME bytes, loaded the SAME way, with the SAME conventions.

Library use (from Python):
    from preprocess import load_dataset
    ds = load_dataset("sphere")             # full dataset, prior on pose 0 included
    ds = load_dataset("sphere", n_poses=500) # only poses 0..499 and edges among them
    ds.graph, ds.initial                     # gtsam.NonlinearFactorGraph, gtsam.Values

Command line:
    python preprocess.py list
    python preprocess.py download [names...]     # all datasets if no names given
    python preprocess.py verify
    python preprocess.py info sphere [--n 500]
    python preprocess.py export sphere --n 500 --out sphere_500.g2o

Conventions fixed here (do NOT change locally; change here and tell the team):
    * Pose ids are 0..N-1 in the file; GTSAM keys are those same integers.
    * "First N poses" = poses 0..N-1 + every edge whose BOTH ends are < N.
    * An edge (i, j) is "odometry" if |j - i| == 1, otherwise a "loop closure".
    * One prior on pose 0, at its initial value, with sigma = PRIOR_SIGMA on every axis.
    * Edges are kept in file order (matters for incremental / iSAM2 work).
    * Noise models come from the file's information matrices (read by gtsam.readG2o,
      which also reorders g2o's [translation, rotation] into GTSAM's [rotation, translation]).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import gtsam
import numpy as np

# ----------------------------------------------------------------------------
# Team-wide constants
# ----------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
REGISTRY_PATH = HERE / "datasets.json"
DEFAULT_DATA_DIR = HERE.parent / "data"   # <repo>/data
PRIOR_SIGMA = 1e-3                        # std-dev of the pose-0 prior (rad and m)


# ----------------------------------------------------------------------------
# Registry and file handling
# ----------------------------------------------------------------------------
def load_registry() -> dict:
    """Return {name: entry} from datasets.json, without the _comment key."""
    with open(REGISTRY_PATH) as f:
        reg = json.load(f)
    return {k: v for k, v in reg.items() if not k.startswith("_")}


def data_dir(override: str | Path | None = None) -> Path:
    """Where .g2o files live: argument > $AFR_DATA_DIR > <repo>/data."""
    if override is not None:
        return Path(override)
    env = os.environ.get("AFR_DATA_DIR")
    return Path(env) if env else DEFAULT_DATA_DIR


def sha256_of(path: Path) -> str:
    """Fingerprint of a file's bytes. Same hash = identical file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dataset_path(name: str, ddir: str | Path | None = None, check: bool = True) -> Path:
    """Path to a dataset file; raises if it is missing or (check=True) its hash is wrong."""
    reg = load_registry()
    if name not in reg:
        raise KeyError(f"Unknown dataset '{name}'. Known: {', '.join(reg)}")
    path = data_dir(ddir) / reg[name]["file"]
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run:  python {Path(__file__).name} download {name}")
    if check and sha256_of(path) != reg[name]["sha256"]:
        raise ValueError(
            f"{path} does not match the team checksum. Re-download it "
            f"(delete the file, then: python {Path(__file__).name} download {name}).")
    return path


def download(names: list[str] | None = None, ddir: str | Path | None = None) -> None:
    """Download datasets (all if names is None); skip files that already verify."""
    reg = load_registry()
    out = data_dir(ddir)
    out.mkdir(parents=True, exist_ok=True)
    for name in names or list(reg):
        entry = reg[name]
        path = out / entry["file"]
        if path.exists() and sha256_of(path) == entry["sha256"]:
            print(f"[ok]       {name:8s} already present: {path.name}")
            continue
        print(f"[download] {name:8s} -> {path}")
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(entry["url"], tmp)
        got = sha256_of(tmp)
        if got != entry["sha256"]:
            tmp.unlink()
            raise ValueError(f"Checksum mismatch for {name}: got {got}. "
                             "The online file changed; ask the team before using it.")
        tmp.rename(path)
        print(f"[ok]       {name:8s} verified")


def verify(ddir: str | Path | None = None) -> bool:
    """Check every registered file. Returns True only if all are present and correct."""
    all_ok = True
    for name, entry in load_registry().items():
        path = data_dir(ddir) / entry["file"]
        if not path.exists():
            status, all_ok = "MISSING", False
        elif sha256_of(path) != entry["sha256"]:
            status, all_ok = "WRONG CHECKSUM", False
        else:
            status = "ok"
        print(f"{name:8s} {entry['file']:30s} {status}")
    return all_ok


# ----------------------------------------------------------------------------
# Loading into GTSAM
# ----------------------------------------------------------------------------
@dataclass
class Dataset:
    name: str
    dim: int                          # 2 or 3
    path: Path
    graph: gtsam.NonlinearFactorGraph # between factors (+ prior if requested)
    initial: gtsam.Values             # starting guess from the file's vertices
    n_poses: int
    edges: list[tuple[int, int]] = field(default_factory=list)  # file order, excl. prior
    has_prior: bool = True

    @property
    def n_edges(self) -> int:
        return len(self.edges)

    @property
    def n_odometry(self) -> int:
        return sum(1 for i, j in self.edges if abs(j - i) == 1)

    @property
    def n_loop_closures(self) -> int:
        return self.n_edges - self.n_odometry

    def summary(self) -> str:
        return (f"{self.name}: {self.dim}D, {self.n_poses} poses, {self.n_edges} edges "
                f"({self.n_odometry} odometry, {self.n_loop_closures} loop closures), "
                f"prior on pose 0: {self.has_prior}")


def _prior_factor(dim: int, pose):
    """The team's standard prior on pose 0."""
    sigmas = np.full(6 if dim == 3 else 3, PRIOR_SIGMA)
    noise = gtsam.noiseModel.Diagonal.Sigmas(sigmas)
    if dim == 3:
        return gtsam.PriorFactorPose3(0, pose, noise)
    return gtsam.PriorFactorPose2(0, pose, noise)


def load_dataset(name: str,
                 n_poses: int | None = None,
                 add_prior: bool = True,
                 ddir: str | Path | None = None,
                 check: bool = True) -> Dataset:
    """
    Load a registered dataset into GTSAM using the team conventions.

    name      : registry key, e.g. "sphere", "garage", "intel" (see `python preprocess.py list`)
    n_poses   : keep only poses 0..n_poses-1 and edges among them (None = all)
    add_prior : add the standard prior on pose 0 (needed for a unique solution)
    """
    path = dataset_path(name, ddir, check)    # raises on unknown name / bad file
    dim = load_registry()[name]["dim"]

    full_graph, full_initial = gtsam.readG2o(str(path), dim == 3)

    # Pose ids must be exactly 0..N-1 for "first N poses" to mean anything.
    keys = sorted(full_initial.keys())
    if keys != list(range(len(keys))):
        raise ValueError(f"{name}: pose ids are not contiguous 0..N-1")

    total = len(keys)
    n = total if n_poses is None else int(n_poses)
    if not 1 <= n <= total:
        raise ValueError(f"n_poses must be in 1..{total}, got {n_poses}")

    graph = gtsam.NonlinearFactorGraph()
    edges: list[tuple[int, int]] = []
    for idx in range(full_graph.size()):
        factor = full_graph.at(idx)
        fkeys = list(factor.keys())
        if all(k < n for k in fkeys):          # both ends inside the subset
            graph.add(factor)
            edges.append((int(fkeys[0]), int(fkeys[1])))

    initial = gtsam.Values()
    for k in range(n):
        if dim == 3:
            initial.insert(k, full_initial.atPose3(k))
        else:
            initial.insert(k, full_initial.atPose2(k))

    if add_prior:
        pose0 = initial.atPose3(0) if dim == 3 else initial.atPose2(0)
        graph.add(_prior_factor(dim, pose0))

    return Dataset(name=name, dim=dim, path=path, graph=graph, initial=initial,
                   n_poses=n, edges=edges, has_prior=add_prior)


def export_g2o(ds: Dataset, out_path: str | Path) -> None:
    """Write a (possibly subset) dataset back to .g2o, e.g. for non-Python tools."""
    no_prior = load_dataset(ds.name, n_poses=ds.n_poses, add_prior=False, check=False,
                            ddir=ds.path.parent)
    gtsam.writeG2o(no_prior.graph, no_prior.initial, str(out_path))


# ----------------------------------------------------------------------------
# Command line
# ----------------------------------------------------------------------------
def _main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="AFR Project 1 team preprocessor")
    p.add_argument("--data-dir", default=None, help="folder with .g2o files")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list", help="show registered datasets")
    d = sub.add_parser("download", help="download + verify datasets")
    d.add_argument("names", nargs="*")
    sub.add_parser("verify", help="check checksums of all files")
    i = sub.add_parser("info", help="load a dataset and print its summary")
    i.add_argument("name")
    i.add_argument("--n", type=int, default=None, help="first N poses only")
    e = sub.add_parser("export", help="write a (subset) dataset to .g2o")
    e.add_argument("name")
    e.add_argument("--n", type=int, default=None)
    e.add_argument("--out", required=True)

    a = p.parse_args(argv)
    if a.cmd == "list":
        for name, entry in load_registry().items():
            print(f"{name:8s} {entry['dim']}D  {entry['file']:30s} {entry['description']}")
    elif a.cmd == "download":
        download(a.names or None, a.data_dir)
    elif a.cmd == "verify":
        return 0 if verify(a.data_dir) else 1
    elif a.cmd == "info":
        print(load_dataset(a.name, a.n, ddir=a.data_dir).summary())
    elif a.cmd == "export":
        ds = load_dataset(a.name, a.n, ddir=a.data_dir)
        export_g2o(ds, a.out)
        print(f"wrote {a.out}: {ds.summary()}")
    return 0


if __name__ == "__main__":
    sys.exit(_main())
