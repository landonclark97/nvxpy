"""
Utility Functions for Branch-and-Bound

This module contains utility functions shared across the B&B implementation,
including bound extraction, constraint handling, affine fast-paths, and node management.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Tuple

import autograd.numpy as np
from autograd import jacobian

from ...constants import Curvature, DEFAULT_NEAR_ZERO
from ..base import (
    ProblemData,
    is_simple_bound_constraint,
    wrap_projection_constraint,
)
from .node import BBNode

logger = logging.getLogger(__name__)

# SciPy methods that accept the `ftol` option in minimize(..., options=...)
_FTOL_METHODS = {"SLSQP", "L-BFGS-B", "TNC", "Powell"}


def build_scipy_minimize_options(
    method: str,
    maxiter: int,
    ftol: float,
    extra_options: Dict[str, object] | None = None,
) -> Dict[str, object]:
    """Build method-compatible options dict for scipy.optimize.minimize (no Unknown option warnings)."""
    opts: Dict[str, object] = {}
    if extra_options:
        opts.update(extra_options)
    opts.setdefault("maxiter", maxiter)
    if method in _FTOL_METHODS:
        opts.setdefault("ftol", ftol)
    elif method == "trust-constr":
        opts.setdefault("gtol", ftol)
        opts.setdefault("xtol", ftol)
    elif method in {"COBYLA", "COBYQA"}:
        # COBYLA / COBYQA accept `tol` as a top-level arg or `catol`, not `ftol`
        opts.pop("ftol", None)
    return opts


def get_initial_bounds(
    simple_bounds: Dict[int, Tuple[float, float]] | None = None,
) -> Dict[int, Tuple[float, float]]:
    """
    Initialize variable bounds from simple variable bounds.

    Note: Discrete set constraints (x ^ [values]) are now reformulated to
    indicator variables during Problem construction, so no special discrete
    bound handling is needed here.
    """
    var_bounds: Dict[int, Tuple[float, float]] = {}

    if simple_bounds:
        var_bounds.update(simple_bounds)

    return var_bounds


def get_integer_indices(problem_data: ProblemData) -> List[int]:
    """Get flat indices for all integer variable elements."""
    indices = []
    for var_name in problem_data.integer_vars:
        start, end = problem_data.var_slices[var_name]
        indices.extend(range(start, end))
    return indices


def get_warm_start(node: BBNode, problem_data: ProblemData) -> np.ndarray:
    """Get warm start, projected to node bounds."""
    if node.parent_solution is not None:
        x0 = node.parent_solution.copy()
    else:
        x0 = problem_data.x0.copy()

    # Project to node bounds
    for idx, (lb, ub) in node.var_bounds.items():
        if lb <= ub:
            x0[idx] = np.clip(x0[idx], lb, ub)

    return x0


def get_scipy_bounds(
    node: BBNode,
    n_vars: int,
) -> List[Tuple[float | None, float | None]]:
    """Get bounds for scipy.optimize.minimize."""
    bounds: List[Tuple[float | None, float | None]] = [(None, None)] * n_vars

    for idx, (lb, ub) in node.var_bounds.items():
        lo = None if (lb is None or not np.isfinite(lb)) else float(lb)
        hi = None if (ub is None or not np.isfinite(ub)) else float(ub)
        bounds[idx] = (lo, hi)

    return bounds


def bounds_are_feasible(var_bounds: Dict[int, Tuple[float, float]], tol: float = 1e-9) -> bool:
    """Check that no variable has lb > ub."""
    for lb, ub in var_bounds.values():
        if lb is not None and ub is not None and lb > ub + tol:
            return False
    return True


def get_integer_violations(
    x: np.ndarray,
    int_indices: List[int],
    tol: float,
) -> List[Tuple[int, float]]:
    """Get list of (index, value) for variables violating integrality."""
    violations = []

    for idx in int_indices:
        val = float(x[idx])
        frac = abs(val - round(val))
        if frac > tol:
            violations.append((idx, val))

    return violations


def round_to_integers(
    x: np.ndarray,
    int_indices: List[int],
) -> np.ndarray:
    """Round integer variables to nearest integers."""
    x_rounded = x.copy()

    for idx in int_indices:
        x_rounded[idx] = round(x[idx])

    return x_rounded


def create_child_nodes(
    parent: BBNode,
    branch_idx: int,
    branch_val: float,
    parent_obj: float,
    parent_x: np.ndarray,
    node_counter: int,
) -> Tuple[BBNode, BBNode]:
    """Create child nodes using standard integer branching and record branch metadata."""
    current_lb, current_ub = parent.var_bounds.get(branch_idx, (float("-inf"), float("inf")))

    fl = float(np.floor(branch_val))
    ce = float(np.ceil(branch_val))

    # Standard integer branching: left <= floor(val), right >= ceil(val)
    left_bounds = dict(parent.var_bounds)
    left_bounds[branch_idx] = (current_lb, min(current_ub, fl))

    right_bounds = dict(parent.var_bounds)
    right_bounds[branch_idx] = (max(current_lb, ce), current_ub)

    left_node = BBNode(
        priority=parent_obj,
        node_id=node_counter,
        depth=parent.depth + 1,
        var_bounds=left_bounds,
        parent_solution=parent_x.copy(),
        lower_bound=parent_obj,
        branch_var=branch_idx,
        branch_dir=-1,
        branch_dist=max(0.0, float(branch_val) - fl),
        parent_obj=parent_obj,
    )

    right_node = BBNode(
        priority=parent_obj,
        node_id=node_counter + 1,
        depth=parent.depth + 1,
        var_bounds=right_bounds,
        parent_solution=parent_x.copy(),
        lower_bound=parent_obj,
        branch_var=branch_idx,
        branch_dir=+1,
        branch_dist=max(0.0, ce - float(branch_val)),
        parent_obj=parent_obj,
    )

    return left_node, right_node


def _make_affine_constraint_dict(
    cfn_type: str,
    A: np.ndarray,
    b: np.ndarray,
    curvature: Curvature | None,
) -> Dict:
    """Create a fast pure-NumPy scipy constraint dict for an affine residual A @ x + b."""
    A_np = np.asarray(A, dtype=float)
    b_np = np.asarray(b, dtype=float).ravel()
    if A_np.ndim == 1:
        A_np = A_np.reshape(1, -1)

    def affine_fun(x, _A=A_np, _b=b_np):
        return _A @ np.asarray(x, dtype=float) + _b

    def affine_jac(_x, _A=A_np):
        return _A

    return {
        "type": cfn_type,
        "fun": affine_fun,
        "jac": affine_jac,
        "curvature": curvature,
        "_affine_A": A_np,
        "_affine_b": b_np,
    }


def build_scipy_constraints(
    problem_data: ProblemData,
    strip_simple_bounds: bool = True,
) -> List[Dict]:
    """Build scipy constraint dictionaries from problem data.

    Optimizations applied:
    - Strips whole-variable simple bound constraints (already enforced via `bounds`),
      preventing duplicate active-set constraints and redundant Jacobian calls in SLSQP.
    - Reuses precomputed `cfn.jac` when present instead of re-wrapping with autograd.
    - Converts CONSTANT / AFFINE constraints into direct NumPy `A @ x + b` callables
      with cached constant Jacobians (eliminating Autograd tracing on linear constraints).
    - Wraps projection constraints (`<-`) with `problem_data.projection_tolerance`.
    """
    cons: List[Dict] = []
    if problem_data.constraints is None:
        return cons

    x0 = np.asarray(problem_data.x0, dtype=float)

    for i, constraint in enumerate(problem_data.constraints):
        if constraint.op == "in":
            raise RuntimeError(
                f"Unexpected 'in' constraint found: {constraint}. "
                "DiscreteSet and DiscreteRanges constraints should be "
                "reformulated to indicator variables during Problem construction."
            )

        if strip_simple_bounds and is_simple_bound_constraint(constraint, problem_data):
            continue

        if i < len(problem_data.constraint_fns):
            cfn = problem_data.constraint_fns[i]
            curvature = cfn.curvature if cfn.curvature is not None else getattr(constraint, "curvature", None)

            if cfn.op == "<-":
                wrapped_fun = wrap_projection_constraint(
                    cfn, problem_data.projection_tolerance
                )
                cons.append(
                    {
                        "type": "ineq",
                        "fun": wrapped_fun,
                        "jac": jacobian(wrapped_fun),
                        "curvature": curvature,
                    }
                )
                continue

            con_jac = cfn.jac if cfn.jac is not None else jacobian(cfn.fun)

            # Fast path for affine / constant constraints: precompute A and b once
            if curvature in (Curvature.CONSTANT, Curvature.AFFINE):
                try:
                    J = np.asarray(con_jac(x0), dtype=float)
                    r0 = np.asarray(cfn.fun(x0), dtype=float).ravel()
                    if J.ndim == 1:
                        J = J.reshape(1, -1)
                    if J.shape == (len(r0), len(x0)) and np.all(np.isfinite(J)) and np.all(np.isfinite(r0)):
                        b = r0 - J @ x0
                        cons.append(_make_affine_constraint_dict(cfn.type, J, b, curvature))
                        continue
                except Exception as e:
                    logger.debug(f"Affine fast-path fallback for constraint {i}: {e}")

            cons.append(
                {
                    "type": cfn.type,
                    "fun": cfn.fun,
                    "jac": con_jac,
                    "curvature": curvature,
                }
            )

    return cons


def remove_redundant_equality_constraints(
    cons: List[Dict],
    x0: np.ndarray,
    verbose: bool = False,
    tol: float = DEFAULT_NEAR_ZERO,
) -> Tuple[List[Dict], int]:
    """
    Remove linearly dependent AFFINE equality constraints using QR pivoting.

    Only processes constraints that are affine (constant Jacobian).
    Nonlinear equality constraints are never removed since their Jacobian varies with x.
    """
    affine_eq_cons = []
    other_cons = []

    for i, c in enumerate(cons):
        curvature = c.get("curvature")
        is_affine = curvature in (Curvature.CONSTANT, Curvature.AFFINE)

        if c["type"] == "eq" and is_affine:
            affine_eq_cons.append((i, c))
        else:
            other_cons.append(c)

    if len(affine_eq_cons) <= 1:
        return cons, 0

    try:
        jac_rows = []
        eq_indices = []
        for orig_idx, c in affine_eq_cons:
            jac = np.asarray(c["jac"](x0), dtype=float)
            if jac.ndim == 1:
                jac = jac.reshape(1, -1)
            for row in jac:
                jac_rows.append(row)
                eq_indices.append(orig_idx)

        if not jac_rows:
            return cons, 0

        from scipy.linalg import qr as scipy_qr

        J = np.vstack(jac_rows)
        n_rows = J.shape[0]

        _, R, P = scipy_qr(J.T, pivoting=True)

        diag_R = np.abs(np.diag(R))
        max_diag = np.max(diag_R) if len(diag_R) > 0 else 0
        if max_diag > 0:
            rank = int(np.sum(diag_R > tol * max_diag))
        else:
            rank = 0

        if rank == n_rows:
            return cons, 0

        keep_row_indices = set(P[:rank])
        keep_constraint_indices = {eq_indices[row_idx] for row_idx in keep_row_indices}

        filtered_affine_eq = [
            c for orig_idx, c in affine_eq_cons if orig_idx in keep_constraint_indices
        ]

        n_removed = len(affine_eq_cons) - len(filtered_affine_eq)
        if n_removed > 0 and verbose:
            logger.info(f"Removed {n_removed} redundant affine equality constraint(s)")

        return filtered_affine_eq + other_cons, n_removed

    except Exception as e:
        logger.debug(f"Constraint redundancy check failed: {e}")
        return cons, 0
