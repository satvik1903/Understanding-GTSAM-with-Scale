"""
Starting guesses for 3D pose graph optimization (team code; GTSAM is used only for the
data types, not for the initialization itself).

  odometry(ds)  : the file's vertices (= chaining the odometry edges)
  chordal(ds)   : our implementation of chordal initialization
                  (Martinec & Pajdla 2007; Carlone, Tron, Daniilidis, Dellaert, ICRA 2015,
                  Sec. III-B and IV-B)

Chordal initialization, in two linear least-squares solves:

1) Rotations. Each edge (i, j) with measured rotation R_ij says R_j = R_i R_ij.
   Drop the constraint that R must be a rotation and treat each R_i as 9 free numbers.
   Row k of the constraint is   R_j[k,:] - R_i[k,:] R_ij = 0,  i.e. in column form
        I_3 * r_j^k  -  R_ij^T * r_i^k = 0,       r^k = (row k of R)^T
   which is linear in x = [vec_rows(R_1), ..., vec_rows(R_{n-1})]. Pose 0 is fixed to its
   anchor rotation (the same pose the team prior pins), which removes the gauge freedom.
   Each edge is weighted by sqrt(kappa_ij), kappa_ij = mean of the diagonal of its rotation
   information block (the relaxation needs one scalar weight per edge).
   Solve min ||A x - b||^2 with a sparse solver, then project each 3x3 block onto SO(3)
   with an SVD:  R = U diag(1, 1, det(U V^T)) V^T.

2) Translations. With rotations fixed, GTSAM's between-factor translation residual
        R_i^T (t_j - t_i) - t_ij
   is linear in t, so we solve one more sparse least-squares problem, whitened with the
   full 3x3 translation information block of each edge. Pose 0 is fixed to its anchor.

The result is a gtsam.Values that any GTSAM optimizer can start from.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import gtsam
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


@dataclass
class Edge3D:
    i: int
    j: int
    R: np.ndarray        # measured relative rotation R_ij (3x3)
    t: np.ndarray        # measured relative translation t_ij (3,)
    info_rot: np.ndarray    # 3x3 rotation information block
    info_trans: np.ndarray  # 3x3 translation information block


def extract_edges(graph: gtsam.NonlinearFactorGraph) -> tuple[list[Edge3D], gtsam.Pose3 | None]:
    """Between factors as Edge3D (GTSAM tangent order: [rotation, translation]) + prior pose 0."""
    edges, anchor = [], None
    for idx in range(graph.size()):
        f = graph.at(idx)
        if isinstance(f, gtsam.BetweenFactorPose3):
            k = f.keys()
            m = f.measured()
            info = f.noiseModel().information()
            edges.append(Edge3D(int(k[0]), int(k[1]), m.rotation().matrix(), m.translation(),
                                info[:3, :3], info[3:, 3:]))
        elif isinstance(f, gtsam.PriorFactorPose3) and f.keys()[0] == 0:
            anchor = f.prior()
    return edges, anchor


def _solve_ls(A: sp.csr_matrix, b: np.ndarray) -> np.ndarray:
    """Sparse linear least squares via the normal equations (A has full column rank)."""
    AtA = (A.T @ A).tocsc()
    return spla.spsolve(AtA, A.T @ b)


def project_to_so3(M: np.ndarray) -> np.ndarray:
    """Nearest rotation (Frobenius norm) to each 3x3 matrix in M (shape (..., 3, 3))."""
    U, _, Vt = np.linalg.svd(M)
    d = np.sign(np.linalg.det(U @ Vt))
    D = np.ones(M.shape[:-1])
    D[..., 2] = d
    return (U * D[..., None, :]) @ Vt


def chordal_rotations(n: int, edges: list[Edge3D], R0: np.ndarray) -> np.ndarray:
    """Step 1: relaxed linear solve for all rotations, then SVD projection. Returns (n,3,3)."""
    m = len(edges)
    I = np.array([e.i for e in edges])
    J = np.array([e.j for e in edges])
    Rij = np.stack([e.R for e in edges])                              # (m,3,3)
    w = np.sqrt(np.array([np.trace(e.info_rot) / 3.0 for e in edges]))  # (m,)

    # Each edge gives 9 rows: row 9e + 3k + a, for k (row of R) and a (component).
    #   +w * x_j[3k + a]                         (identity block)
    #   -w * sum_b R_ij[b, a] * x_i[3k + b]      (block diag of R_ij^T)
    e_idx, k_idx, a_idx = np.meshgrid(np.arange(m), np.arange(3), np.arange(3), indexing="ij")
    row_base = 9 * e_idx + 3 * k_idx + a_idx                          # (m,3,3)

    rows_j = row_base.ravel()
    cols_j = (9 * J[:, None, None] + 3 * k_idx + a_idx).ravel()
    vals_j = np.broadcast_to(w[:, None, None], row_base.shape).ravel()

    b_idx = np.arange(3)
    rows_i = np.broadcast_to(row_base[..., None], (m, 3, 3, 3)).ravel()
    cols_i = (9 * I[:, None, None, None] + 3 * k_idx[..., None] + b_idx).ravel()
    # value for (e, k, a, b) = -w_e * R_ij[e, b, a]
    vals_i = (-w[:, None, None, None]
              * np.broadcast_to(np.transpose(Rij, (0, 2, 1))[:, None, :, :], (m, 3, 3, 3))).ravel()

    rows = np.concatenate([rows_j, rows_i])
    cols = np.concatenate([cols_j, cols_i])
    vals = np.concatenate([vals_j, vals_i])
    A_full = sp.csr_matrix((vals, (rows, cols)), shape=(9 * m, 9 * n))

    # Fix pose 0: move its columns to the right-hand side.
    x0 = R0.reshape(9)                                                # row-major = vec_rows
    b = -A_full[:, :9] @ x0
    A = A_full[:, 9:]
    x = _solve_ls(A, b)

    M = np.concatenate([x0, x]).reshape(n, 3, 3)
    R = project_to_so3(M)
    R[0] = R0
    return R


def chordal_translations(n: int, edges: list[Edge3D], R: np.ndarray, t0: np.ndarray) -> np.ndarray:
    """Step 2: with rotations fixed, linear weighted least squares for translations. (n,3)."""
    m = len(edges)
    I = np.array([e.i for e in edges])
    J = np.array([e.j for e in edges])
    # whitening L with L^T L = info  (upper Cholesky factor)
    L = np.stack([np.linalg.cholesky(e.info_trans).T for e in edges])  # (m,3,3)
    B = L @ np.transpose(R[I], (0, 2, 1))                              # L R_i^T  (m,3,3)
    rhs = np.einsum("eab,eb->ea", L, np.stack([e.t for e in edges]))   # L t_ij

    e_idx, a_idx, c_idx = np.meshgrid(np.arange(m), np.arange(3), np.arange(3), indexing="ij")
    rows = (3 * e_idx + a_idx).ravel()
    rows = np.concatenate([rows, rows])
    cols = np.concatenate([(3 * J[:, None, None] + c_idx).ravel(),
                           (3 * I[:, None, None] + c_idx).ravel()])
    vals = np.concatenate([B.ravel(), -B.ravel()])
    A_full = sp.csr_matrix((vals, (rows, cols)), shape=(3 * m, 3 * n))

    b = rhs.ravel() - A_full[:, :3] @ t0
    t = _solve_ls(A_full[:, 3:], b)
    return np.vstack([t0, t.reshape(n - 1, 3)])


def chordal(ds, return_timing: bool = False):
    """
    Chordal initialization for a 3D Dataset from shared/preprocess.py.
    Returns gtsam.Values (and a dict of timings in seconds if return_timing).
    """
    if ds.dim != 3:
        raise NotImplementedError("chordal() is implemented for 3D (Pose3) graphs")
    t_start = time.perf_counter()
    edges, anchor = extract_edges(ds.graph)
    if anchor is None:
        anchor = ds.initial.atPose3(0)
    n = ds.n_poses
    t_extract = time.perf_counter()

    R = chordal_rotations(n, edges, anchor.rotation().matrix())
    t_rot = time.perf_counter()
    t = chordal_translations(n, edges, R, anchor.translation())
    t_trans = time.perf_counter()

    values = gtsam.Values()
    for k in range(n):
        values.insert(k, gtsam.Pose3(gtsam.Rot3(R[k]), t[k]))
    if not return_timing:
        return values
    return values, {"extract_s": t_extract - t_start, "rotations_s": t_rot - t_extract,
                    "translations_s": t_trans - t_rot, "total_s": t_trans - t_start}


def odometry(ds):
    """The file's vertices: the odometry chain (shared preprocessor default)."""
    return ds.initial
