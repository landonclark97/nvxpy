from __future__ import annotations

import time
import warnings
from typing import Dict

import autograd.numpy as np
from autograd import grad, hessian
from scipy.optimize import minimize

from ..constants import Curvature
from .base import (
    uses_projection,
    downgrade_for_projection,
    build_scipy_constraints,
    build_scipy_constraint_objects,
    extract_simple_bounds,
    SCIPY_STATUS_MAP,
    ProblemData,
    SolverResult,
    SolverStats,
    SolverStatus,
)


class ScipyBackend:
    SUPPORTED_METHODS = {
        # Gradient-free
        "Nelder-Mead",
        "Powell",
        "COBYLA",
        "COBYQA",
        # Gradient-based
        "CG",
        "BFGS",
        "L-BFGS-B",
        "TNC",
        "SLSQP",
        # Hessian-based
        "Newton-CG",
        "dogleg",
        "trust-ncg",
        "trust-krylov",
        "trust-exact",
        "trust-constr",
    }

    GRADIENT_METHODS = {
        "CG",
        "BFGS",
        "L-BFGS-B",
        "TNC",
        "SLSQP",
        "Newton-CG",
        "dogleg",
        "trust-ncg",
        "trust-krylov",
        "trust-exact",
        "trust-constr",
    }

    HESSIAN_METHODS = {
        "Newton-CG",
        "dogleg",
        "trust-ncg",
        "trust-krylov",
        "trust-exact",
    }

    CONSTRAINED_METHODS = {
        "SLSQP",
        "COBYLA",
        "COBYQA",
        "trust-constr",
    }

    BOUND_METHODS = {
        "Nelder-Mead",
        "Powell",
        "L-BFGS-B",
        "TNC",
        "SLSQP",
        "COBYLA",
        "COBYQA",
        "trust-constr",
    }

    def solve(
        self,
        problem_data: ProblemData,
        solver: str,
        solver_options: Dict[str, object],
    ) -> SolverResult:
        method = str(solver)
        if method not in self.SUPPORTED_METHODS:
            raise ValueError(f"Solver '{method}' is not supported by the SciPy backend")

        if problem_data.integer_vars:
            raise ValueError(
                "SciPy backend does not support integer decision variables"
            )

        x0 = np.asarray(problem_data.x0, dtype=float)
        setup_time = problem_data.setup_time
        solve_time = 0.0

        obj_func = problem_data.objective_fn
        gradient = (
            problem_data.objective_grad
            if problem_data.objective_grad is not None
            else grad(obj_func)
        )

        options = dict(solver_options)
        explicit_bounds = options.pop("bounds", None)
        use_hessian_opt = options.pop("use_hessian", None)

        is_trust_constr = method == "trust-constr"
        default_tc_hess = not uses_projection(problem_data)
        uses_hessian = (method in self.HESSIAN_METHODS) or (
            is_trust_constr
            and (default_tc_hess if use_hessian_opt is None else bool(use_hessian_opt))
        )

        hess_func = None
        if uses_hessian:
            if problem_data.objective_curvature in (
                Curvature.CONSTANT,
                Curvature.AFFINE,
            ):
                n_vars = len(x0)

                def _zero_hess(_x, _n=n_vars):
                    return np.zeros((_n, _n), dtype=float)

                hess_func = _zero_hess
            elif problem_data.objective_hess is not None:
                hess_func = problem_data.objective_hess
            else:
                raw_hess = hessian(obj_func)

                def _exact_hess(x, _h=raw_hess):
                    return np.asarray(_h(x), dtype=float)

                hess_func = _exact_hess

        bounds = self._resolve_bounds(problem_data, explicit_bounds)
        has_bounds = any(lb is not None or ub is not None for lb, ub in bounds)
        uses_bounds = method in self.BOUND_METHODS and has_bounds

        # Build constraints via shared preparation (strips simple bounds, reuses
        # precomputed Jacobians, fast-paths affine constraints to A @ x + b or
        # native SciPy LinearConstraint for trust-constr).
        if is_trust_constr:
            cons = build_scipy_constraint_objects(
                problem_data,
                strip_simple_bounds=uses_bounds,
                for_projection=False,
                include_hess=uses_hessian,
            )
        else:
            cons = build_scipy_constraints(
                problem_data,
                strip_simple_bounds=uses_bounds,
                for_projection=False,
            )

        def dummy_func(_):
            return 0.0

        def dummy_jac(x):
            return np.zeros_like(x)

        def dummy_hess(x):
            return np.zeros((len(x), len(x)), dtype=float)

        uses_gradient = method in self.GRADIENT_METHODS
        uses_constraints = method in self.CONSTRAINED_METHODS

        if cons and not uses_constraints:
            raise ValueError(
                f"Solver '{method}' does not support constraints. "
                f"Use one of: {', '.join(sorted(self.CONSTRAINED_METHODS))}"
            )

        presolve_result = None
        if problem_data.presolve and cons:
            start_time = time.time()
            presolve_kwargs = {
                "method": method,
                "options": dict(options),
                "constraints": cons,
            }
            if uses_bounds:
                presolve_kwargs["bounds"] = bounds
            if uses_gradient:
                presolve_kwargs["jac"] = dummy_jac
            if uses_hessian:
                presolve_kwargs["hess"] = dummy_hess
            presolve_result = minimize(dummy_func, x0, **presolve_kwargs)
            x0 = presolve_result.x
            solve_time += time.time() - start_time

        start_time = time.time()
        if method == "dogleg":
            options.setdefault("initial_trust_radius", 0.1)
            options.setdefault("max_trust_radius", 1.0)

        minimize_kwargs = {
            "method": method,
            "options": options,
        }
        if uses_bounds:
            minimize_kwargs["bounds"] = bounds
        if uses_gradient:
            minimize_kwargs["jac"] = gradient
        if uses_hessian:
            minimize_kwargs["hess"] = hess_func
        if cons:
            minimize_kwargs["constraints"] = cons
        result = minimize(obj_func, x0, **minimize_kwargs)
        solve_time += time.time() - start_time
        x_sol = result.x

        projection_result = None
        if uses_projection(problem_data):
            if is_trust_constr:
                proj_cons = build_scipy_constraint_objects(
                    problem_data,
                    strip_simple_bounds=uses_bounds,
                    for_projection=True,
                    include_hess=uses_hessian,
                )
            else:
                proj_cons = build_scipy_constraints(
                    problem_data,
                    strip_simple_bounds=uses_bounds,
                    for_projection=True,
                )

            if proj_cons:
                proj_options = dict(solver_options)
                proj_options.pop("bounds", None)
                proj_options.pop("use_hessian", None)
                proj_options.setdefault("maxiter", problem_data.projection_maxiter)

                start_time = time.time()
                proj_kwargs = {
                    "method": method,
                    "options": proj_options,
                    "constraints": proj_cons,
                }
                if uses_bounds:
                    proj_kwargs["bounds"] = bounds
                if uses_gradient:
                    proj_kwargs["jac"] = dummy_jac
                if uses_hessian:
                    proj_kwargs["hess"] = dummy_hess
                projection_result = minimize(dummy_func, x_sol, **proj_kwargs)
                solve_time += time.time() - start_time

                if projection_result.success:
                    x_sol = projection_result.x
                else:
                    warnings.warn(
                        f"Projection step failed with status {projection_result.status}"
                    )

        solver_status = self._interpret_status(result, projection_result)

        stats = SolverStats(
            solver_name=method,
            solve_time=solve_time,
            setup_time=setup_time,
            num_iters=getattr(result, "nit", None),
        )

        raw_result = {
            "primary": result,
            "presolve": presolve_result,
            "projection": projection_result,
        }

        return SolverResult(
            x=x_sol,
            status=solver_status,
            stats=stats,
            raw_result=raw_result,
        )

    @staticmethod
    def _interpret_status(result, projection_result) -> SolverStatus:
        status_code = getattr(result, "status", None)
        success = bool(getattr(result, "success", False))

        if success:
            return downgrade_for_projection(SolverStatus.OPTIMAL, projection_result)

        if status_code is None:
            return SolverStatus.UNKNOWN

        return SCIPY_STATUS_MAP.get(status_code, SolverStatus.ERROR)

    @staticmethod
    def _resolve_bounds(problem_data: ProblemData, bounds_opt) -> list:
        n_vars = len(problem_data.x0)

        if bounds_opt is not None:
            bounds = list(bounds_opt)
            if len(bounds) != n_vars:
                raise ValueError(
                    f"bounds must have length {n_vars}, got {len(bounds)}"
                )
            return bounds

        simple_bounds = extract_simple_bounds(problem_data)
        bounds = []
        for i in range(n_vars):
            lb, ub = simple_bounds.get(i, (float("-inf"), float("inf")))
            bounds.append(
                (
                    None if lb == float("-inf") else lb,
                    None if ub == float("inf") else ub,
                )
            )
        return bounds
