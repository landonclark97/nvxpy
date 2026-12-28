"""Direct IPOPT backend using cyipopt."""

from __future__ import annotations

import logging
import time
import warnings
from typing import Dict, List

import autograd.numpy as np
from autograd import grad, hessian

from ..constants import Curvature, DEFAULT_SOLVER_TOL

logger = logging.getLogger(__name__)
from .base import (
    uses_projection,
    downgrade_for_projection,
    build_scipy_constraints,
    extract_simple_bounds,
    ProblemData,
    SolverResult,
    SolverStats,
    SolverStatus,
)


class IpoptBackend:
    """Backend for IPOPT solver using cyipopt directly."""

    def solve(
        self,
        problem_data: ProblemData,
        solver: str,
        solver_options: Dict[str, object],
    ) -> SolverResult:
        try:
            import cyipopt
        except ImportError as exc:
            raise ImportError(
                "IPOPT backend requires 'cyipopt' to be installed. "
                "Install with: pip install cyipopt"
            ) from exc

        if problem_data.integer_vars:
            raise ValueError(
                "IPOPT does not support integer variables. "
                "Use nvx.BNB for mixed-integer problems."
            )

        if problem_data.presolve:
            warnings.warn(
                "presolve=True is ignored by IPOPT (IPOPT uses its own internal feasibility restoration)."
            )

        x0 = np.asarray(problem_data.x0, dtype=float)
        n = len(x0)
        setup_time = problem_data.setup_time

        # Reuse precomputed objective gradient from problem_data
        obj_func = problem_data.objective_fn
        obj_grad = (
            problem_data.objective_grad
            if problem_data.objective_grad is not None
            else grad(obj_func)
        )

        # Variable bounds (default: unbounded), using simple bound constraints
        # when explicit lb/ub arrays are not provided.
        explicit_lb = solver_options.get("lb", None)
        explicit_ub = solver_options.get("ub", None)
        lb = explicit_lb
        ub = explicit_ub
        strip_simple = explicit_lb is None and explicit_ub is None

        if lb is None or ub is None:
            simple_bounds = extract_simple_bounds(problem_data)
            if lb is None:
                lb = np.full(n, -1e20)
                for idx, (lo, _) in simple_bounds.items():
                    if lo > float("-inf"):
                        lb[idx] = lo
            if ub is None:
                ub = np.full(n, 1e20)
                for idx, (_, hi) in simple_bounds.items():
                    if hi < float("inf"):
                        ub[idx] = hi

        if isinstance(lb, (int, float)):
            lb = np.full(n, lb)
        else:
            lb = np.asarray(lb, dtype=float)
        if isinstance(ub, (int, float)):
            ub = np.full(n, ub)
        else:
            ub = np.asarray(ub, dtype=float)
        if len(lb) != n:
            raise ValueError(f"lb must have length {n}, got {len(lb)}")
        if len(ub) != n:
            raise ValueError(f"ub must have length {n}, got {len(ub)}")

        # Prepare constraints via shared fast-path (simple bounds stripped when
        # natively enforced via lb/ub, Jacobians reused, affine A @ x + b cached).
        prepared_cons = build_scipy_constraints(
            problem_data,
            strip_simple_bounds=strip_simple,
            for_projection=False,
        )
        eq_constraints = [c for c in prepared_cons if c["type"] == "eq"]
        ineq_constraints = [c for c in prepared_cons if c["type"] != "eq"]
        ordered_cons = eq_constraints + ineq_constraints

        # Count constraint dimensions
        eq_dims = [self._constraint_dim(c["fun"], x0) for c in eq_constraints]
        ineq_dims = [self._constraint_dim(c["fun"], x0) for c in ineq_constraints]
        n_eq = sum(eq_dims)
        n_ineq = sum(ineq_dims)
        m = n_eq + n_ineq

        # Build combined constraint function and jacobian
        if m > 0:
            con_func, con_jac = self._build_combined_constraints(ordered_cons, n)
        else:

            def con_func(x):
                return np.array([])

            def con_jac(x):
                return np.zeros((0, n))

        # Constraint bounds: equality constraints have cl=cu=0, inequality have cl=0, cu=inf
        cl = np.zeros(m)
        cu = (
            np.concatenate(
                [
                    np.zeros(n_eq),  # equality: g(x) = 0
                    np.full(n_ineq, np.inf),  # inequality: g(x) >= 0
                ]
            )
            if m > 0
            else np.array([])
        )

        # Exact Lagrangian Hessian (enabled by default unless projection
        # constraints are present—whose ||x - proj(x)|| distance has a singular
        # Hessian on the target manifold—or the user disables it).
        default_use_hessian = not uses_projection(problem_data)
        use_hessian = bool(solver_options.get("use_hessian", default_use_hessian))
        if solver_options.get("hessian_approximation") == "limited-memory":
            use_hessian = False

        if use_hessian:
            lag_hess = self._build_lagrangian_hessian(
                obj_func=obj_func,
                obj_curvature=problem_data.objective_curvature,
                ordered_cons=ordered_cons,
                con_dims=eq_dims + ineq_dims,
                n=n,
                obj_hess=problem_data.objective_hess,
            )
            problem_obj = _IpoptProblemWithHessian(
                obj_func, obj_grad, con_func, con_jac, lag_hess, n
            )
        else:
            problem_obj = _IpoptProblem(obj_func, obj_grad, con_func, con_jac)

        # Create the problem
        nlp = cyipopt.Problem(
            n=n,
            m=m,
            problem_obj=problem_obj,
            lb=lb,
            ub=ub,
            cl=cl,
            cu=cu,
        )

        # Set IPOPT options
        nlp.add_option("print_level", solver_options.get("print_level", 0))
        nlp.add_option("max_iter", solver_options.get("maxiter", 1000))
        nlp.add_option("tol", solver_options.get("tol", DEFAULT_SOLVER_TOL))
        if not use_hessian and "hessian_approximation" not in solver_options:
            nlp.add_option("hessian_approximation", "limited-memory")

        # Additional user options
        for key, value in solver_options.items():
            if key not in {"lb", "ub", "print_level", "maxiter", "tol", "use_hessian"}:
                try:
                    nlp.add_option(key, value)
                except Exception as e:
                    logger.warning(f"Invalid option '{key}={value}': {e}")

        # Solve
        start_time = time.time()
        x_sol, info = nlp.solve(x0)
        solve_time = time.time() - start_time

        # Projection phase for <- constraints
        projection_info = None
        if uses_projection(problem_data):
            proj_prepared = build_scipy_constraints(
                problem_data,
                strip_simple_bounds=strip_simple,
                for_projection=True,
            )
            proj_eq = [c for c in proj_prepared if c["type"] == "eq"]
            proj_ineq = [c for c in proj_prepared if c["type"] != "eq"]
            proj_ordered = proj_eq + proj_ineq

            n_proj_eq = sum(self._constraint_dim(c["fun"], x_sol) for c in proj_eq)
            n_proj_ineq = sum(self._constraint_dim(c["fun"], x_sol) for c in proj_ineq)
            m_proj = n_proj_eq + n_proj_ineq

            if m_proj > 0:
                proj_con_func, proj_con_jac = self._build_combined_constraints(
                    proj_ordered, n
                )

                proj_cl = np.zeros(m_proj)
                proj_cu = (
                    np.concatenate(
                        [
                            np.zeros(n_proj_eq),
                            np.full(n_proj_ineq, np.inf),
                        ]
                    )
                    if m_proj > 0
                    else np.array([])
                )

                # Dummy objective for projection (just find feasible point)
                def dummy_obj(_):
                    return 0.0

                def dummy_grad(x):
                    return np.zeros_like(x)

                proj_nlp = cyipopt.Problem(
                    n=n,
                    m=m_proj,
                    problem_obj=_IpoptProblem(
                        dummy_obj, dummy_grad, proj_con_func, proj_con_jac
                    ),
                    lb=lb,
                    ub=ub,
                    cl=proj_cl,
                    cu=proj_cu,
                )

                proj_nlp.add_option("print_level", 0)
                proj_nlp.add_option("max_iter", problem_data.projection_maxiter)
                proj_nlp.add_option(
                    "tol", solver_options.get("tol", DEFAULT_SOLVER_TOL)
                )
                proj_nlp.add_option("hessian_approximation", "limited-memory")

                start_time = time.time()
                proj_x_sol, projection_info = proj_nlp.solve(x_sol)
                solve_time += time.time() - start_time

                if projection_info.get("status", -100) in [0, 1, 6]:
                    x_sol = proj_x_sol
                else:
                    warnings.warn(
                        f"Projection step failed with status {projection_info.get('status')}"
                    )

        # Interpret status
        status = self._interpret_status(info, projection_info)

        stats = SolverStats(
            solver_name="IPOPT",
            solve_time=solve_time,
            setup_time=setup_time,
            num_iters=None,
        )

        return SolverResult(
            x=x_sol,
            status=status,
            stats=stats,
            raw_result={"primary": info, "projection": projection_info},
        )

    @staticmethod
    def _constraint_dim(con_func, x0):
        """Get the dimension of a constraint function."""
        try:
            return len(con_func(x0))
        except Exception:
            return 1

    @staticmethod
    def _build_combined_constraints(
        ordered_cons: List[Dict],
        n: int,
    ):
        """Build combined constraint function and Jacobian reusing per-constraint Jacobians."""
        funs = [c["fun"] for c in ordered_cons]
        jacs = [c["jac"] for c in ordered_cons]

        def combined_con(x):
            results = [np.atleast_1d(np.asarray(fn(x), dtype=float)) for fn in funs]
            return np.concatenate(results) if results else np.array([])

        def combined_jac(x):
            rows = []
            for jfn in jacs:
                J = np.asarray(jfn(x), dtype=float)
                if J.ndim == 1:
                    J = J.reshape(1, n)
                rows.append(J)
            return np.vstack(rows) if rows else np.zeros((0, n))

        return combined_con, combined_jac

    @staticmethod
    def _build_lagrangian_hessian(
        obj_func,
        obj_curvature,
        ordered_cons: List[Dict],
        con_dims: List[int],
        n: int,
        obj_hess=None,
    ):
        """Build exact Lagrangian Hessian H(x, lagrange, obj_factor) = σ∇²f + Σ λ_i ∇²g_i.

        Affine/constant terms have zero second derivative and are skipped cleanly.
        """
        obj_is_linear = obj_curvature in (Curvature.CONSTANT, Curvature.AFFINE)
        if obj_is_linear:
            obj_hess_fn = None
        elif obj_hess is not None:
            obj_hess_fn = obj_hess
        else:
            obj_hess_fn = hessian(obj_func)

        # Collect only nonlinear constraints with their slices in the lagrange vector
        nonlin_con_specs = []
        offset = 0
        for c, dim in zip(ordered_cons, con_dims):
            if "_affine_A" not in c and c.get("curvature") not in (
                Curvature.CONSTANT,
                Curvature.AFFINE,
            ):
                if c.get("hess") is not None:
                    nonlin_con_specs.append((offset, offset + dim, c["hess"]))
                else:
                    fn = c["fun"]

                    def _weighted(x, lam, _fn=fn):
                        return np.sum(np.ravel(_fn(x)) * lam)

                    nonlin_con_specs.append(
                        (offset, offset + dim, hessian(_weighted, argnum=0))
                    )
            offset += dim

        def lagrangian_hessian(x, lagrange, obj_factor):
            H = np.zeros((n, n), dtype=float)
            if obj_hess_fn is not None and obj_factor != 0.0:
                H = H + float(obj_factor) * np.asarray(obj_hess_fn(x), dtype=float)
            for start, end, h_fn in nonlin_con_specs:
                lam_slice = np.asarray(lagrange[start:end], dtype=float)
                if np.any(lam_slice != 0.0):
                    H = H + np.asarray(h_fn(x, lam_slice), dtype=float)
            return H

        return lagrangian_hessian

    @staticmethod
    def _interpret_status(info: dict, projection_info: dict = None) -> SolverStatus:
        """Interpret IPOPT return status."""
        status = info.get("status", -100)

        if status == 0:  # Solve_Succeeded
            base_status = SolverStatus.OPTIMAL
        elif status == 1:  # Solved_To_Acceptable_Level
            base_status = SolverStatus.SUBOPTIMAL
        elif status == 2:  # Infeasible_Problem_Detected
            return SolverStatus.INFEASIBLE
        elif status == 3:  # Search_Direction_Becomes_Too_Small
            return SolverStatus.NUMERICAL_ERROR
        elif status == 4:  # Diverging_Iterates
            return SolverStatus.UNBOUNDED
        elif status == 5:  # User_Requested_Stop
            return SolverStatus.ERROR
        elif status == 6:  # Feasible_Point_Found
            base_status = SolverStatus.OPTIMAL
        elif status == -1:  # Maximum_Iterations_Exceeded
            return SolverStatus.MAX_ITERATIONS
        elif status == -2:  # Restoration_Failed
            return SolverStatus.NUMERICAL_ERROR
        elif status == -3:  # Error_In_Step_Computation
            return SolverStatus.NUMERICAL_ERROR
        elif status == -4:  # Maximum_CpuTime_Exceeded
            return SolverStatus.MAX_ITERATIONS
        elif status == -5:  # Maximum_WallTime_Exceeded
            return SolverStatus.MAX_ITERATIONS
        elif status == -10:  # Not_Enough_Degrees_Of_Freedom
            return SolverStatus.ERROR
        elif status == -11:  # Invalid_Problem_Definition
            return SolverStatus.ERROR
        elif status == -12:  # Invalid_Option
            return SolverStatus.ERROR
        elif status == -13:  # Invalid_Number_Detected
            return SolverStatus.NUMERICAL_ERROR
        else:
            return SolverStatus.UNKNOWN

        return downgrade_for_projection(base_status, projection_info)


class _IpoptProblem:
    """Wrapper class that provides the interface expected by cyipopt (L-BFGS mode)."""

    def __init__(self, objective, gradient, constraints, jacobian):
        self._objective = objective
        self._gradient = gradient
        self._constraints = constraints
        self._jacobian = jacobian

    def objective(self, x):
        return float(self._objective(x))

    def gradient(self, x):
        return np.asarray(self._gradient(x), dtype=float)

    def constraints(self, x):
        return np.asarray(self._constraints(x), dtype=float)

    def jacobian(self, x):
        jac = np.asarray(self._jacobian(x), dtype=float)
        return jac.flatten()


class _IpoptProblemWithHessian(_IpoptProblem):
    """IPOPT problem wrapper supplying exact lower-triangular Lagrangian Hessians."""

    def __init__(self, objective, gradient, constraints, jacobian, lag_hessian, n_vars):
        super().__init__(objective, gradient, constraints, jacobian)
        self._lag_hessian = lag_hessian
        self._n_vars = int(n_vars)
        self._tril_rows, self._tril_cols = np.tril_indices(self._n_vars)

    def hessianstructure(self):
        return self._tril_rows, self._tril_cols

    def hessian(self, x, lagrange, obj_factor):
        H = np.asarray(self._lag_hessian(x, lagrange, obj_factor), dtype=float)
        return H[self._tril_rows, self._tril_cols]
