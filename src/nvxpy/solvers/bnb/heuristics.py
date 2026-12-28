"""
Primal Heuristics for Finding Feasible Solutions

This module implements heuristics for finding feasible integer solutions
during branch-and-bound search:

- Simple rounding: Round continuous solution to nearest integers (SOS1-aware)
- Fix-and-optimize: Fix integers and solve NLP for continuous variables
  (with zero-cost direct evaluation when all variables are integer)
- Feasibility pump: Alternate between smooth L2-penalized NLP (with analytic
  gradient) and MILP projection (with exact affine + SOS1 + optional OA cuts)
"""

from __future__ import annotations

import logging
from typing import Callable, Dict, List, Set, Tuple

import autograd.numpy as np
from autograd import grad
from scipy.optimize import Bounds, LinearConstraint, milp, minimize

from ...constants import Curvature, DEFAULT_CON_TOL, DEFAULT_NLP_FTOL
from ..base import ProblemData, extract_simple_bounds
from ..scipy_backend import ScipyBackend
from .cuts import OACut, generate_oa_cuts
from .utils import build_scipy_minimize_options

logger = logging.getLogger(__name__)


def round_integers_sos1_aware(
    x: np.ndarray,
    int_indices: List[int],
    sos1_groups: List[List[int]] | None,
    var_bounds: Dict[int, Tuple[float, float]] | None = None,
) -> np.ndarray:
    """Round integer variables with SOS1-aware handling and optional bound clipping.

    For SOS1 groups (from indicator variable reformulation), sets the
    indicator with highest value (respecting fixed bounds) to 1 and all others to 0.
    For other integer variables, rounds to nearest integer and clips to bounds.
    """
    x_rounded = np.asarray(x, dtype=float).copy()
    sos1_indices: Set[int] = set()

    if sos1_groups:
        for group in sos1_groups:
            sos1_indices.update(group)
            # Only consider candidates allowed to take value 1
            eligible = []
            for idx in group:
                if var_bounds and idx in var_bounds:
                    _, ub = var_bounds[idx]
                    if ub is not None and ub < 0.5:
                        continue
                eligible.append(idx)
            if not eligible:
                eligible = list(group)
            max_idx = max(eligible, key=lambda idx: x_rounded[idx])
            for idx in group:
                x_rounded[idx] = 1.0 if idx == max_idx else 0.0

    for idx in int_indices:
        if idx not in sos1_indices:
            val = float(round(x_rounded[idx]))
            if var_bounds and idx in var_bounds:
                lb, ub = var_bounds[idx]
                if lb is not None and np.isfinite(lb):
                    val = max(val, float(np.ceil(lb - 1e-9)))
                if ub is not None and np.isfinite(ub):
                    val = min(val, float(np.floor(ub + 1e-9)))
            x_rounded[idx] = val

    return x_rounded


def _check_feasibility(
    x: np.ndarray,
    cons: List[Dict],
    var_bounds: Dict[int, Tuple[float, float]] | None = None,
    tol: float = DEFAULT_CON_TOL,
) -> bool:
    """Check variable bounds and constraint feasibility at point x."""
    if var_bounds:
        for idx, (lb, ub) in var_bounds.items():
            if lb is not None and np.isfinite(lb) and x[idx] < lb - tol:
                return False
            if ub is not None and np.isfinite(ub) and x[idx] > ub + tol:
                return False

    for con in cons:
        try:
            val = np.asarray(con["fun"](x), dtype=float)
            if con["type"] == "eq":
                if np.any(np.abs(val) > tol):
                    return False
            else:
                if np.any(val < -tol):
                    return False
        except Exception:
            return False
    return True


def _eval_obj(obj_func: Callable, x: np.ndarray) -> float:
    val = obj_func(x)
    return float(val.item()) if hasattr(val, "item") else float(np.ravel(val)[0])


def run_initial_heuristics(
    problem_data: ProblemData,
    obj_func: Callable,
    cons: List[Dict],
    int_indices: List[int],
    nlp_method: str = "SLSQP",
    nlp_maxiter: int = 1000,
    nlp_ftol: float = DEFAULT_NLP_FTOL,
    fp_max_iterations: int = 0,
    fp_penalty_init: float = 0.1,
    fp_penalty_growth: float = 1.5,
    fp_use_oa: bool = False,
    fp_time_limit: float = 0.5,
    obj_grad: Callable | None = None,
    var_bounds: Dict[int, Tuple[float, float]] | None = None,
    nlp_options: Dict[str, object] | None = None,
) -> Tuple[np.ndarray | None, float]:
    """Run heuristics to find an initial feasible integer solution."""
    int_indices_set = set(int_indices)
    n_vars = len(problem_data.x0)
    if obj_grad is None:
        obj_grad = (
            problem_data.objective_grad
            if problem_data.objective_grad is not None
            else grad(obj_func)
        )
    if var_bounds is None:
        var_bounds = extract_simple_bounds(problem_data)

    scipy_bounds: List[Tuple[float | None, float | None]] = [(None, None)] * n_vars
    for idx, (lo, hi) in var_bounds.items():
        scipy_bounds[idx] = (
            None if not np.isfinite(lo) else float(lo),
            None if not np.isfinite(hi) else float(hi),
        )

    best_x: np.ndarray | None = None
    best_obj = float("inf")

    # 1. Simple rounding of initial point
    x0 = problem_data.x0.copy()
    x_rounded = round_and_fix(
        x0,
        int_indices,
        int_indices_set,
        problem_data,
        cons,
        nlp_method,
        nlp_maxiter,
        nlp_ftol,
        obj_grad=obj_grad,
        var_bounds=var_bounds,
        nlp_options=nlp_options,
    )
    if x_rounded is not None:
        obj = _eval_obj(obj_func, x_rounded)
        if obj < best_obj:
            best_x = x_rounded
            best_obj = obj

    # 2. Solve bounded NLP relaxation then round
    eff_method = (
        nlp_method if nlp_method in ScipyBackend.SUPPORTED_METHODS else "SLSQP"
    )
    min_opts = build_scipy_minimize_options(
        eff_method, min(nlp_maxiter, 250), nlp_ftol, nlp_options
    )
    try:
        minimize_kwargs = {
            "method": eff_method,
            "bounds": scipy_bounds,
            "constraints": cons,
            "options": min_opts,
        }
        if eff_method in ScipyBackend.GRADIENT_METHODS:
            minimize_kwargs["jac"] = obj_grad
        result = minimize(obj_func, x0, **minimize_kwargs)
        if result.success:
            x_rounded = round_and_fix(
                result.x,
                int_indices,
                int_indices_set,
                problem_data,
                cons,
                nlp_method,
                nlp_maxiter,
                nlp_ftol,
                obj_grad=obj_grad,
                var_bounds=var_bounds,
                nlp_options=nlp_options,
            )
            if x_rounded is not None:
                obj = _eval_obj(obj_func, x_rounded)
                if obj < best_obj:
                    best_x = x_rounded
                    best_obj = obj
    except (ValueError, RuntimeError, np.linalg.LinAlgError) as e:
        logger.warning(f"Initial heuristic failed: {e}")

    # 3. Feasibility pump using scipy MILP (if enabled)
    if fp_max_iterations > 0:
        try:
            fp_x, fp_obj = feasibility_pump(
                problem_data,
                obj_func,
                cons,
                int_indices,
                int_indices_set,
                nlp_method,
                nlp_maxiter,
                nlp_ftol,
                max_iterations=fp_max_iterations,
                penalty_init=fp_penalty_init,
                penalty_growth=fp_penalty_growth,
                use_oa=fp_use_oa,
                time_limit=fp_time_limit,
                obj_grad=obj_grad,
                var_bounds=var_bounds,
                nlp_options=nlp_options,
            )
            if fp_x is not None and fp_obj < best_obj:
                best_x = fp_x
                best_obj = fp_obj
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as e:
            logger.debug(f"Feasibility pump failed: {e}")

    return best_x, best_obj


def rounding_heuristic(
    x: np.ndarray,
    int_indices: List[int],
    int_indices_set: Set[int],
    problem_data: ProblemData,
    obj_func: Callable,
    cons: List[Dict],
    nlp_method: str = "SLSQP",
    nlp_maxiter: int = 1000,
    nlp_ftol: float = DEFAULT_NLP_FTOL,
    obj_grad: Callable | None = None,
    var_bounds: Dict[int, Tuple[float, float]] | None = None,
    nlp_options: Dict[str, object] | None = None,
) -> Tuple[np.ndarray | None, float]:
    """Try to round current solution to integer feasibility."""
    x_rounded = round_and_fix(
        x,
        int_indices,
        int_indices_set,
        problem_data,
        cons,
        nlp_method,
        nlp_maxiter,
        nlp_ftol,
        obj_grad=obj_grad,
        var_bounds=var_bounds,
        nlp_options=nlp_options,
    )
    if x_rounded is not None:
        return x_rounded, _eval_obj(obj_func, x_rounded)
    return None, float("inf")


def feasibility_pump(
    problem_data: ProblemData,
    obj_func: Callable,
    cons: List[Dict],
    int_indices: List[int],
    int_indices_set: Set[int],
    nlp_method: str = "SLSQP",
    nlp_maxiter: int = 1000,
    nlp_ftol: float = DEFAULT_NLP_FTOL,
    max_iterations: int = 0,
    penalty_init: float = 0.1,
    penalty_growth: float = 1.5,
    use_oa: bool = False,
    time_limit: float = 0.5,
    obj_grad: Callable | None = None,
    var_bounds: Dict[int, Tuple[float, float]] | None = None,
    nlp_options: Dict[str, object] | None = None,
) -> Tuple[np.ndarray | None, float]:
    """
    Smooth L2-penalized Feasibility Pump heuristic using SciPy's HiGHS MILP solver.

    Alternates between:
    1. Solving a smooth L2-penalized bounded NLP (with exact analytic gradient):
           min f(x) + 0.5 * rho * sum_{i in I} (x_i - z_i)^2
    2. Rounding / fix-and-optimize to recover an exact MINLP-feasible incumbent
    3. Solving a MILP projection (including exact affine constraints, SOS1 constraints,
       and optional OA cuts) to find the closest integer-feasible point to x_nlp.
    """
    if max_iterations <= 0:
        return None, float("inf")

    n_vars = len(problem_data.x0)
    x = problem_data.x0.copy()
    if obj_grad is None:
        obj_grad = (
            problem_data.objective_grad
            if problem_data.objective_grad is not None
            else grad(obj_func)
        )
    if var_bounds is None:
        var_bounds = extract_simple_bounds(problem_data)

    lb = np.full(n_vars, -1e8, dtype=float)
    ub = np.full(n_vars, 1e8, dtype=float)
    scipy_bounds: List[Tuple[float | None, float | None]] = [(None, None)] * n_vars
    for idx, (lower, upper) in var_bounds.items():
        lo = None
        hi = None
        if lower is not None and np.isfinite(lower):
            lb[idx] = float(lower)
            lo = float(lower)
        if upper is not None and np.isfinite(upper):
            ub[idx] = float(upper)
            hi = float(upper)
        scipy_bounds[idx] = (lo, hi)

    integrality = np.zeros(n_vars, dtype=int)
    for idx in int_indices:
        integrality[idx] = 1
    int_idx_arr = np.asarray(int_indices, dtype=int)

    # Extract exact affine constraints once for the MILP projection
    affine_rows: List[Tuple[np.ndarray, float, float]] = []
    nonlinear_cons: List[Dict] = []
    for con in cons:
        if "_affine_A" in con and "_affine_b" in con:
            A_mat = con["_affine_A"]
            b_vec = con["_affine_b"]
            is_eq = con["type"] == "eq"
            for i in range(A_mat.shape[0]):
                rhs = -float(b_vec[i])
                affine_rows.append((A_mat[i], rhs, rhs if is_eq else np.inf))
        elif con.get("curvature") in (Curvature.CONSTANT, Curvature.AFFINE):
            try:
                J = np.asarray(con["jac"](x), dtype=float)
                r0 = np.asarray(con["fun"](x), dtype=float).ravel()
                if J.ndim == 1:
                    J = J.reshape(1, -1)
                b_vec = r0 - J @ x
                is_eq = con["type"] == "eq"
                for i in range(J.shape[0]):
                    rhs = -float(b_vec[i])
                    affine_rows.append((J[i], rhs, rhs if is_eq else np.inf))
            except Exception:
                nonlinear_cons.append(con)
        else:
            nonlinear_cons.append(con)

    eff_method = (
        nlp_method if nlp_method in ScipyBackend.SUPPORTED_METHODS else "SLSQP"
    )
    fp_nlp_maxiter = min(nlp_maxiter, 150)
    min_opts = build_scipy_minimize_options(
        eff_method, fp_nlp_maxiter, max(nlp_ftol, 1e-7), nlp_options
    )

    best_x: np.ndarray | None = None
    best_obj = float("inf")
    z_int: np.ndarray | None = None

    max_visited_patterns = 1000
    visited_patterns: Set[tuple] = set()
    fp_oa_cuts: List[OACut] = []

    penalty = penalty_init
    max_penalty = 1e6
    no_improve_iters = 0

    for iteration in range(max_iterations):
        # Step 1: Solve bounded NLP (smooth L2^2 penalty with exact analytic gradient)
        try:
            if z_int is not None and penalty > 0:
                z_target = z_int[int_idx_arr].copy()
                rho = float(penalty)

                def penalized_obj(x_val, _zt=z_target, _rho=rho):
                    diff = x_val[int_idx_arr] - _zt
                    return obj_func(x_val) + 0.5 * _rho * np.sum(diff * diff)

                def penalized_grad(x_val, _zt=z_target, _rho=rho):
                    g = np.asarray(obj_grad(x_val), dtype=float).copy()
                    g[int_idx_arr] += _rho * (x_val[int_idx_arr] - _zt)
                    return g

                minimize_kwargs = {
                    "method": eff_method,
                    "bounds": scipy_bounds,
                    "constraints": cons,
                    "options": dict(min_opts),
                }
                if eff_method in ScipyBackend.GRADIENT_METHODS:
                    minimize_kwargs["jac"] = penalized_grad
                result = minimize(penalized_obj, x, **minimize_kwargs)
            else:
                minimize_kwargs = {
                    "method": eff_method,
                    "bounds": scipy_bounds,
                    "constraints": cons,
                    "options": dict(min_opts),
                }
                if eff_method in ScipyBackend.GRADIENT_METHODS:
                    minimize_kwargs["jac"] = obj_grad
                result = minimize(obj_func, x, **minimize_kwargs)

            if not result.success:
                break
            x_nlp = result.x
        except Exception as e:
            logger.debug(f"Feasibility pump NLP solve failed: {e}")
            break

        # Generate OA cuts on nonlinear constraints only (affine ones are already exact)
        if use_oa and nonlinear_cons:
            new_cuts = generate_oa_cuts(x_nlp, nonlinear_cons)
            fp_oa_cuts.extend(new_cuts)
            if len(fp_oa_cuts) > 100:
                fp_oa_cuts = fp_oa_cuts[-100:]

        # Step 2: Round to integer point (SOS1-aware & bound-safe)
        x_rounded = round_integers_sos1_aware(
            x_nlp, int_indices, problem_data.sos1_groups, var_bounds
        )
        int_pattern = tuple(x_rounded[i] for i in int_indices)

        if int_pattern in visited_patterns:
            logger.debug(f"FP iteration {iteration}: cycle detected, perturbing")
            for idx in int_indices:
                if np.random.random() < 0.3:
                    if lb[idx] == 0 and ub[idx] == 1:
                        x_rounded[idx] = 1.0 - x_rounded[idx]
                    else:
                        x_rounded[idx] += np.random.choice([-1, 1])
                        x_rounded[idx] = np.clip(x_rounded[idx], lb[idx], ub[idx])
            int_pattern = tuple(x_rounded[i] for i in int_indices)

        if len(visited_patterns) < max_visited_patterns:
            visited_patterns.add(int_pattern)
        z_int = x_rounded.copy()

        # Try fix-and-optimize at rounded integers
        fixed_x = round_and_fix(
            x_rounded,
            int_indices,
            int_indices_set,
            problem_data,
            cons,
            nlp_method,
            fp_nlp_maxiter,
            nlp_ftol,
            obj_grad=obj_grad,
            var_bounds=var_bounds,
            nlp_options=nlp_options,
        )

        if fixed_x is not None:
            obj = _eval_obj(obj_func, fixed_x)
            if obj < best_obj - 1e-8:
                best_x = fixed_x.copy()
                best_obj = obj
                no_improve_iters = 0
                logger.debug(
                    f"FP iteration {iteration}: found feasible solution, obj={obj:.4e}"
                )
            else:
                no_improve_iters += 1
            # Stop early once we have a feasible incumbent and stopped improving
            if no_improve_iters >= 2:
                break

        # Step 3: MILP projection with exact affine constraints + SOS1 + optional OA cuts
        n_aux = len(int_indices)
        n_total = n_vars + n_aux
        c = np.zeros(n_total, dtype=float)
        c[n_vars:] = 1.0

        lb_ext = np.concatenate([lb, np.zeros(n_aux)])
        ub_ext = np.concatenate([ub, np.full(n_aux, 1e8)])
        integrality_ext = np.concatenate([integrality, np.zeros(n_aux, dtype=int)])

        A_rows = []
        b_lower = []
        b_upper = []

        # |x_i - x_nlp_i| <= d_i
        for aux_idx, orig_idx in enumerate(int_indices):
            row1 = np.zeros(n_total, dtype=float)
            row1[orig_idx] = -1.0
            row1[n_vars + aux_idx] = 1.0
            A_rows.append(row1)
            b_lower.append(-float(x_nlp[orig_idx]))
            b_upper.append(np.inf)

            row2 = np.zeros(n_total, dtype=float)
            row2[orig_idx] = 1.0
            row2[n_vars + aux_idx] = 1.0
            A_rows.append(row2)
            b_lower.append(float(x_nlp[orig_idx]))
            b_upper.append(np.inf)

        # Always include exact affine problem constraints!
        for coeff, blo, bhi in affine_rows:
            row = np.concatenate([coeff, np.zeros(n_aux)])
            A_rows.append(row)
            b_lower.append(blo)
            b_upper.append(bhi)

        # Include SOS1 constraints explicitly if present
        if problem_data.sos1_groups:
            for group in problem_data.sos1_groups:
                row = np.zeros(n_total, dtype=float)
                for idx in group:
                    row[idx] = 1.0
                A_rows.append(row)
                b_lower.append(1.0)
                b_upper.append(1.0)

        # Add OA cuts from nonlinear inequality constraints (when enabled)
        for cut in fp_oa_cuts:
            if not cut.is_equality and len(cut.coefficients) == n_vars:
                row = np.concatenate([cut.coefficients, np.zeros(n_aux)])
                A_rows.append(row)
                b_lower.append(cut.rhs)
                b_upper.append(np.inf)

        milp_constraints = (
            LinearConstraint(np.asarray(A_rows, dtype=float), b_lower, b_upper)
            if A_rows
            else None
        )

        try:
            milp_result = milp(
                c=c,
                constraints=milp_constraints,
                integrality=integrality_ext,
                bounds=Bounds(lb_ext, ub_ext),
                options={"time_limit": time_limit},
            )
            if milp_result.success and milp_result.x is not None:
                x_proj = milp_result.x[:n_vars].copy()
                # Also immediately test the MILP-projected integer point via fix-and-optimize!
                proj_fixed = round_and_fix(
                    x_proj,
                    int_indices,
                    int_indices_set,
                    problem_data,
                    cons,
                    nlp_method,
                    fp_nlp_maxiter,
                    nlp_ftol,
                    obj_grad=obj_grad,
                    var_bounds=var_bounds,
                    nlp_options=nlp_options,
                )
                if proj_fixed is not None:
                    p_obj = _eval_obj(obj_func, proj_fixed)
                    if p_obj < best_obj - 1e-8:
                        best_x = proj_fixed.copy()
                        best_obj = p_obj
                        no_improve_iters = 0
                z_int = np.round(x_proj)
                x = x_proj
            else:
                x = x_nlp.copy()
                for idx in int_indices:
                    x[idx] += np.random.uniform(-0.1, 0.1)
        except Exception as e:
            logger.debug(f"Feasibility pump MILP projection failed: {e}")
            x = x_nlp.copy()
            for idx in int_indices:
                x[idx] += np.random.uniform(-0.1, 0.1)

        penalty = min(penalty * penalty_growth, max_penalty)

    return best_x, best_obj


def round_and_fix(
    x: np.ndarray,
    int_indices: List[int],
    int_indices_set: Set[int],
    problem_data: ProblemData,
    cons: List[Dict],
    nlp_method: str = "SLSQP",
    nlp_maxiter: int = 1000,
    nlp_ftol: float = DEFAULT_NLP_FTOL,
    obj_grad: Callable | None = None,
    var_bounds: Dict[int, Tuple[float, float]] | None = None,
    nlp_options: Dict[str, object] | None = None,
) -> np.ndarray | None:
    """Round integer variables and solve NLP for remaining continuous variables.

    Fast path: if all variables are integer, skips the NLP call entirely and
    checks constraint + bound feasibility directly (also avoids COBYLA 0-dim crash).
    """
    if var_bounds is None:
        var_bounds = extract_simple_bounds(problem_data)

    x_fixed = round_integers_sos1_aware(
        x, int_indices, problem_data.sos1_groups, var_bounds
    )
    n = len(x_fixed)

    # Fast path: pure-integer problem -> no continuous variables to optimize!
    if len(int_indices_set) >= n:
        if _check_feasibility(x_fixed, cons, var_bounds, tol=DEFAULT_CON_TOL):
            return x_fixed
        return None

    # Build bounds respecting both continuous variable bounds and fixed integers
    bounds: List[Tuple[float | None, float | None]] = []
    for i in range(n):
        if i in int_indices_set:
            val = float(x_fixed[i])
            bounds.append((val, val))
        elif i in var_bounds:
            lo, hi = var_bounds[i]
            bounds.append(
                (
                    None if (lo is None or not np.isfinite(lo)) else float(lo),
                    None if (hi is None or not np.isfinite(hi)) else float(hi),
                )
            )
        else:
            bounds.append((None, None))

    obj_func = problem_data.objective_fn
    if obj_grad is None:
        obj_grad = (
            problem_data.objective_grad
            if problem_data.objective_grad is not None
            else grad(obj_func)
        )

    eff_method = (
        nlp_method if nlp_method in ScipyBackend.SUPPORTED_METHODS else "SLSQP"
    )
    min_opts = build_scipy_minimize_options(
        eff_method, min(nlp_maxiter, 250), nlp_ftol, nlp_options
    )

    try:
        minimize_kwargs = {
            "method": eff_method,
            "bounds": bounds,
            "constraints": cons,
            "options": min_opts,
        }
        if eff_method in ScipyBackend.GRADIENT_METHODS:
            minimize_kwargs["jac"] = obj_grad
        result = minimize(obj_func, x_fixed, **minimize_kwargs)
        if result.success and result.x is not None:
            x_cand = np.asarray(result.x, dtype=float).copy()
            # Ensure fixed integers are exact
            for idx in int_indices:
                x_cand[idx] = x_fixed[idx]
            if _check_feasibility(x_cand, cons, var_bounds, tol=DEFAULT_CON_TOL):
                return x_cand
    except Exception as e:
        logger.warning(f"Round-and-fix NLP failed: {e}")

    return None
