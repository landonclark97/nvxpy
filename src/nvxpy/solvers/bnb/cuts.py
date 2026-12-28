"""
Outer Approximation (OA) Cut Generation and MILP Master Solver

This module handles outer approximation (OA) cuts for convex MINLP problems.

Sign & convexity convention (SciPy inequality convention g(x) >= 0):
- A convex feasible region {x : g(x) >= 0} corresponds to a CONCAVE g(x)
  (equivalently h(x) = -g(x) <= 0 with h convex).
- For concave g(x), the first-order Taylor expansion at x* is a global
  overestimator of g(x):
      g(x*) + ∇g(x*)ᵀ(x - x*) >= g(x) >= 0
      => ∇g(x*)ᵀ x >= ∇g(x*)ᵀ x* - g(x*)
- For a convex objective f(x), the epigraph cut at x* is a global underestimator:
      eta >= f(x*) + ∇f(x*)ᵀ(x - x*)
      => ∇f(x*)ᵀ x - eta <= ∇f(x*)ᵀ x* - f(x*)

Note: Adding OA constraint cuts alongside the exact nonlinear constraint g(x) >= 0
in an NLP subproblem is mathematically redundant (every x satisfying g(x) >= 0
already satisfies its linear outer approximation). OA cuts belong in a MILP
master relaxation that replaces the nonlinear functions with supporting hyperplanes.

WARNING: For non-convex problems, OA cuts can cut off the global optimum!
Only enable OA with bb_assume_convex=True if you are certain the problem is convex.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple

import autograd.numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

logger = logging.getLogger(__name__)


@dataclass
class OACut:
    """
    An outer approximation cut (linear constraint).

    For constraint cuts: a^T x >= b (linearization of g(x) >= 0)
        g(x*) + ∇g(x*)ᵀ(x - x*) >= 0
        => ∇g(x*)ᵀ x >= ∇g(x*)ᵀ x* - g(x*)
    """

    coefficients: np.ndarray  # a (gradient coefficients for x)
    rhs: float  # b (right-hand side)
    is_equality: bool = False
    age: int = 0  # Number of nodes since cut was added
    times_active: int = 0  # Number of times cut was binding


@dataclass
class ObjectiveOACut:
    """Epigraph outer approximation cut for a convex objective: eta >= f(x*) + grad^T (x - x*)."""

    coefficients: np.ndarray  # grad f(x*)
    rhs: float  # grad f(x*)^T x* - f(x*), for grad^T x - eta <= rhs


def generate_oa_cuts(x: np.ndarray, cons: List[Dict]) -> List[OACut]:
    """
    Generate outer approximation cuts at point x for constraints g(x) >= 0 (or == 0).

    Args:
        x: Linearization point
        cons: List of scipy constraint dictionaries

    Returns:
        List of OACut objects
    """
    cuts: List[OACut] = []

    for con in cons:
        try:
            con_val = np.asarray(con["fun"](x), dtype=float)
            con_jac = np.asarray(con["jac"](x), dtype=float)

            if con_val.ndim == 0:
                con_val = np.array([float(con_val)])
            if con_jac.ndim == 1:
                con_jac = con_jac.reshape(1, -1)

            for i in range(len(con_val)):
                if np.all(np.isfinite(con_jac[i])) and np.isfinite(con_val[i]):
                    grad_dot_x = float(np.dot(con_jac[i], x))
                    rhs = grad_dot_x - float(con_val[i])
                    cuts.append(
                        OACut(
                            coefficients=con_jac[i].copy(),
                            rhs=rhs,
                            is_equality=(con["type"] == "eq"),
                        )
                    )
        except Exception as e:
            logger.debug(f"Constraint cut generation failed: {e}")

    return cuts


def generate_objective_cut(
    x: np.ndarray,
    obj_func: Callable,
    obj_grad: Callable,
) -> ObjectiveOACut | None:
    """Generate a convex objective epigraph cut: grad^T x - eta <= grad^T x* - f(x*)."""
    try:
        val = obj_func(x)
        f_val = float(val.item()) if hasattr(val, "item") else float(np.ravel(val)[0])
        g_val = np.asarray(obj_grad(x), dtype=float).ravel()
        if not (np.isfinite(f_val) and np.all(np.isfinite(g_val))):
            return None
        rhs = float(np.dot(g_val, x)) - f_val
        return ObjectiveOACut(coefficients=g_val.copy(), rhs=rhs)
    except Exception as e:
        logger.debug(f"Objective OA cut generation failed: {e}")
        return None


def prune_cut_pool(
    cuts: List[OACut],
    max_cuts: int,
    max_age: int,
) -> List[OACut]:
    """
    Prune cut pool to remove old/inactive cuts.

    Args:
        cuts: List of OA cuts
        max_cuts: Maximum number of cuts to keep
        max_age: Maximum age before considering removal

    Returns:
        Filtered list of cuts
    """
    if len(cuts) <= max_cuts:
        return [c for c in cuts if c.age < max_age or c.times_active > 0]

    def cut_score(cut: OACut) -> float:
        recency = max(0, max_age - cut.age) / max_age
        activity = min(cut.times_active, 10) / 10
        return recency * 0.4 + activity * 0.6

    scored = [(cut_score(c), i, c) for i, c in enumerate(cuts)]
    scored.sort(reverse=True)

    return [c for _, _, c in scored[:max_cuts]]


def solve_oa_master_milp(
    n_vars: int,
    int_indices: List[int],
    var_bounds: Dict[int, Tuple[float, float]],
    obj_cuts: List[ObjectiveOACut],
    con_cuts: List[OACut],
    affine_cons: List[Dict],
    no_good_cuts: List[Tuple[np.ndarray, float]] | None = None,
    eta_lb: float = -1e12,
    eta_ub: float = 1e12,
    time_limit: float = 5.0,
) -> Tuple[np.ndarray, float] | None:
    """
    Solve the Outer Approximation MILP master problem via HiGHS (scipy.optimize.milp):

        minimize    eta
        subject to  grad_f(x^k)^T x - eta <= grad_f(x^k)^T x^k - f(x^k)   (objective cuts)
                    a_j^T x >= b_j                                        (ineq OA cuts)
                    A_aff x == / >= b_aff                                 (exact affine cons)
                    lb <= x <= ub, x_i integer for i in int_indices

    Returns:
        (x_master, eta_master) if optimal/feasible, or None if infeasible/failed.
    """
    if not obj_cuts:
        return None

    # Decision vector is [x_0, ..., x_{n-1}, eta]
    n_total = n_vars + 1
    c = np.zeros(n_total, dtype=float)
    c[-1] = 1.0

    # Keep default box moderate for unbounded continuous vars so HiGHS never hits 1e16 cut cancellation
    lb = np.full(n_total, -1e4, dtype=float)
    ub = np.full(n_total, 1e4, dtype=float)
    for idx, (lo, hi) in var_bounds.items():
        if lo is not None and np.isfinite(lo):
            lb[idx] = float(lo)
        if hi is not None and np.isfinite(hi):
            ub[idx] = float(hi)
    lb[-1] = float(eta_lb) if np.isfinite(eta_lb) else -1e12
    ub[-1] = float(eta_ub) if np.isfinite(eta_ub) else 1e12

    integrality = np.zeros(n_total, dtype=int)
    for idx in int_indices:
        integrality[idx] = 1

    A_rows: List[np.ndarray] = []
    b_lo: List[float] = []
    b_hi: List[float] = []

    # Objective epigraph cuts: grad^T x - eta <= rhs
    for ocut in obj_cuts:
        row = np.zeros(n_total, dtype=float)
        row[:n_vars] = ocut.coefficients
        row[-1] = -1.0
        A_rows.append(row)
        b_lo.append(-np.inf)
        b_hi.append(ocut.rhs)

    # Exact affine constraints (both eq and ineq)
    for con in affine_cons:
        A_mat = con.get("_affine_A")
        b_vec = con.get("_affine_b")
        if A_mat is None or b_vec is None:
            continue
        is_eq = con["type"] == "eq"
        for i in range(A_mat.shape[0]):
            row = np.zeros(n_total, dtype=float)
            row[:n_vars] = A_mat[i]
            A_rows.append(row)
            # Residual is A x + b >= 0 (or == 0)  =>  A x >= -b (or == -b)
            rhs = -float(b_vec[i])
            b_lo.append(rhs)
            b_hi.append(rhs if is_eq else np.inf)

    # Nonlinear inequality OA cuts: a^T x >= rhs
    for ccut in con_cuts:
        if ccut.is_equality or len(ccut.coefficients) != n_vars:
            continue
        row = np.zeros(n_total, dtype=float)
        row[:n_vars] = ccut.coefficients
        A_rows.append(row)
        b_lo.append(ccut.rhs)
        b_hi.append(np.inf)

    # Optional no-good integer cuts (for binary variables: a^T x <= rhs)
    if no_good_cuts:
        for coeffs, rhs in no_good_cuts:
            row = np.zeros(n_total, dtype=float)
            row[:n_vars] = coeffs
            A_rows.append(row)
            b_lo.append(-np.inf)
            b_hi.append(rhs)

    constraints = (
        LinearConstraint(np.asarray(A_rows, dtype=float), b_lo, b_hi)
        if A_rows
        else None
    )

    try:
        res = milp(
            c=c,
            constraints=constraints,
            integrality=integrality,
            bounds=Bounds(lb, ub),
            options={"time_limit": time_limit, "disp": False},
        )
        if res.success and res.x is not None:
            return res.x[:n_vars].copy(), float(res.x[-1])
        return None
    except Exception as e:
        logger.debug(f"OA master MILP failed: {e}")
        return None
