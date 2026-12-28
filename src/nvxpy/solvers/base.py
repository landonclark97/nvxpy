from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Callable, Dict, List, Protocol, Sequence, Tuple, TYPE_CHECKING

import autograd.numpy as anp  # type: ignore

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from ..constants import Curvature


ArrayLike = anp.ndarray


class SolverStatus(StrEnum):
    OPTIMAL = "optimal"
    SUBOPTIMAL = "suboptimal"
    INFEASIBLE = "infeasible"
    UNBOUNDED = "unbounded"
    MAX_ITERATIONS = "max_iterations"
    NUMERICAL_ERROR = "numerical_error"
    ERROR = "error"
    UNKNOWN = "unknown"


@dataclass
class ConstraintFn:
    """A constraint function ready for use by solver backends.

    Constraint Residual Semantics:
    -----------------------------
    The `fun` callable returns a residual array where the sign indicates feasibility:

    For equality constraints (type="eq"):
        - residual == 0 means constraint is satisfied
        - Original form: left == right
        - Residual: left - right

    For inequality constraints (type="ineq"):
        - residual >= 0 means constraint is satisfied
        - Original forms are normalized to this convention:
            - left >= right  =>  residual = left - right  (>= 0 when satisfied)
            - left <= right  =>  residual = right - left  (>= 0 when satisfied)

    For semidefinite constraints (>> or <<):
        - residual contains eigenvalues of the matrix difference
        - residual >= 0 means all eigenvalues are non-negative (PSD satisfied)

    For projection constraints (<-):
        - residual = ||x - proj(x)|| (the norm of the difference)
        - Backends apply p_tol to get final constraint: p_tol - norm >= 0
        - Use eval_projection_constraint() helper to evaluate with tolerance

    Attributes:
        fun: Callable[[ArrayLike], ArrayLike] - Takes flat x array, returns residual.
        jac: Optional jacobian function. If None, backends compute via autograd.
        type: "eq" for equality constraints, "ineq" for inequality constraints.
        op: Original operator from the constraint (>=, <=, ==, >>, <<, <-).
        curvature: Curvature of the constraint (CONSTANT, AFFINE, CONVEX, etc.)
    """

    fun: Callable[[ArrayLike], ArrayLike]
    type: str  # "eq" or "ineq"
    op: str
    jac: Callable[[ArrayLike], ArrayLike] | None = None
    hess: Callable[[ArrayLike, ArrayLike], ArrayLike] | None = None
    curvature: Curvature | None = None


@dataclass
class ProblemData:
    """Data passed to solver backends.

    The Problem class builds this with ready-to-use callables. Solver backends
    should not need to compile or interpret expressions.
    """

    x0: ArrayLike
    var_names: List[str]
    var_shapes: Dict[str, Tuple[int, ...]]
    var_slices: Dict[str, Tuple[int, int]]
    objective_fn: Callable[[ArrayLike], float]
    objective_grad: Callable[[ArrayLike], ArrayLike] | None  # Pre-computed gradient
    constraint_fns: List[ConstraintFn]
    integer_vars: Sequence[str]  # Variables that are integer (includes binary)
    binary_vars: Sequence[str]  # Variables that are binary (0 or 1)
    projection_tolerance: float
    projection_maxiter: int
    presolve: bool
    setup_time: float = 0.0
    # Original constraints kept for BnB branching logic
    constraints: Sequence[Any] | None = None
    # SOS1 groups: each group is a list of variable indices that must sum to 1
    # Used by rounding heuristics to maintain feasibility when rounding indicators
    sos1_groups: List[List[int]] | None = None
    # Curvature of the objective expression (CONSTANT, AFFINE, CONVEX, etc.)
    objective_curvature: Curvature | None = None
    # True if objective and all constraints are provably convex
    is_convex: bool = False
    # Optional precomputed objective Hessian (e.g. from JAX backend)
    objective_hess: Callable[[ArrayLike], ArrayLike] | None = None

    def unpack(self, x: Sequence[float]) -> Dict[str, ArrayLike]:
        if isinstance(x, anp.ndarray):
            arr = x
        else:
            arr = anp.array(x)
        var_dict: Dict[str, ArrayLike] = {}
        for name in self.var_names:
            start, end = self.var_slices[name]
            shape = self.var_shapes[name]
            segment = arr[start:end]
            if shape:
                var_dict[name] = segment.reshape(shape)
            else:
                var_dict[name] = segment[0] if segment.size == 1 else segment
        return var_dict


@dataclass
class SolverStats:
    solver_name: str
    solve_time: float | None = None
    setup_time: float | None = None
    num_iters: int | None = None


@dataclass
class SolverResult:
    x: ArrayLike
    status: SolverStatus
    stats: SolverStats
    raw_result: object | None = None


class SolverBackend(Protocol):
    def solve(
        self,
        problem_data: ProblemData,
        solver: str,
        solver_options: Dict[str, object],
    ) -> SolverResult: ...


def uses_projection(problem_data: ProblemData) -> bool:
    """Check if any constraint uses the projection operator (<-)."""
    return any(c.op == "<-" for c in problem_data.constraint_fns)


# Standard scipy status codes (shared by scipy_backend and global_scipy_backend)
SCIPY_STATUS_MAP = {
    0: SolverStatus.OPTIMAL,
    1: SolverStatus.MAX_ITERATIONS,
    2: SolverStatus.INFEASIBLE,
    3: SolverStatus.UNBOUNDED,
    4: SolverStatus.NUMERICAL_ERROR,
}


def eval_projection_constraint(
    con_fn: ConstraintFn, x: ArrayLike, p_tol: float
) -> ArrayLike:
    """Evaluate a projection constraint with tolerance.

    For projection constraints (<-), the constraint function returns ||x - proj(x)||.
    This helper computes the final residual: p_tol - ||x - proj(x)||
    which is >= 0 when the constraint is satisfied.

    Args:
        con_fn: The constraint function (must have op == "<-")
        x: The point at which to evaluate
        p_tol: The projection tolerance

    Returns:
        Residual array where >= 0 means satisfied
    """
    norm = con_fn.fun(x)  # Returns ||x - proj(x)||
    return p_tol - norm


def wrap_projection_constraint(
    con_fn: ConstraintFn, p_tol: float
) -> Callable[[ArrayLike], ArrayLike]:
    """Wrap a projection constraint function to apply the tolerance.

    Returns a new function that computes: p_tol - ||x - proj(x)||

    Args:
        con_fn: The constraint function (must have op == "<-")
        p_tol: The projection tolerance

    Returns:
        Wrapped function suitable for scipy (returns >= 0 when satisfied)
    """

    def wrapped(x: ArrayLike) -> ArrayLike:
        norm = con_fn.fun(x)
        return p_tol - norm

    return wrapped


def downgrade_for_projection(
    base_status: SolverStatus,
    projection_result,
) -> SolverStatus:
    """Downgrade status to SUBOPTIMAL if projection failed.

    Args:
        base_status: The status from the main solve
        projection_result: Result from projection phase (or None)

    Returns:
        base_status if projection succeeded, SUBOPTIMAL if it failed
    """
    if projection_result is None:
        return base_status

    # Check scipy-style result
    if hasattr(projection_result, "success"):
        if not getattr(projection_result, "success", True):
            return SolverStatus.SUBOPTIMAL
    # Check dict-style result (IPOPT)
    elif isinstance(projection_result, dict):
        proj_status = projection_result.get("status", 0)
        # IPOPT success codes: 0 (Solve_Succeeded), 1 (Acceptable), 6 (Feasible)
        if proj_status not in [0, 1, 6]:
            return SolverStatus.SUBOPTIMAL

    return base_status


def extract_simple_bounds(problem_data: ProblemData) -> Dict[int, Tuple[float, float]]:
    """
    Extract simple variable bounds from constraints.

    Looks for constraints of the form:
    - var >= constant  (lower bound)
    - var <= constant  (upper bound)
    - constant <= var  (lower bound)
    - constant >= var  (upper bound)

    Returns a dict mapping flat index -> (lb, ub).
    """
    from ..variable import Variable

    var_bounds: Dict[int, Tuple[float, float]] = {}
    n_vars = len(problem_data.x0)

    # Initialize with no bounds
    for i in range(n_vars):
        var_bounds[i] = (float("-inf"), float("inf"))

    if problem_data.constraints is None:
        return {}

    for constraint in problem_data.constraints:
        if constraint.op not in (">=", "<="):
            continue

        # Check if this is a simple bound: var op constant or constant op var
        left = constraint.left
        right = constraint.right

        var = None
        const_values = None
        is_var_on_left = False

        if isinstance(left, Variable):
            values = _as_bound_values(right, left.shape)
            if values is None:
                continue
            var = left
            const_values = values
            is_var_on_left = True
        elif isinstance(right, Variable):
            values = _as_bound_values(left, right.shape)
            if values is None:
                continue
            var = right
            const_values = values
            is_var_on_left = False
        else:
            continue

        if var.name not in problem_data.var_slices:
            continue

        start, end = problem_data.var_slices[var.name]

        # Determine bound type based on operator and which side var is on
        for offset, idx in enumerate(range(start, end)):
            const = const_values[offset]
            current_lb, current_ub = var_bounds[idx]

            if constraint.op == ">=":
                if is_var_on_left:
                    # var >= const -> lower bound
                    current_lb = max(current_lb, const)
                else:
                    # const >= var -> upper bound
                    current_ub = min(current_ub, const)
            elif constraint.op == "<=":
                if is_var_on_left:
                    # var <= const -> upper bound
                    current_ub = min(current_ub, const)
                else:
                    # const <= var -> lower bound
                    current_lb = max(current_lb, const)
            var_bounds[idx] = (current_lb, current_ub)

    # Remove entries with no actual bounds (both inf)
    return {
        idx: bounds
        for idx, bounds in var_bounds.items()
        if bounds[0] > float("-inf") or bounds[1] < float("inf")
    }


def _as_bound_values(value: Any, shape: Tuple[int, ...]) -> List[float] | None:
    """Return flattened numeric bound values broadcast to a variable shape."""
    from ..parameter import Parameter

    if isinstance(value, Parameter):
        if value.value is None:
            return None
        value = value.value

    try:
        arr = anp.asarray(value, dtype=float)
    except (TypeError, ValueError):
        return None

    if arr.ndim == 0:
        arr = anp.full(shape, float(arr))
    else:
        try:
            arr = anp.broadcast_to(arr, shape)
        except ValueError:
            return None

    return [float(v) for v in anp.ravel(arr)]


def is_simple_bound_constraint(constraint: Any, problem_data: ProblemData) -> bool:
    """Return whether a constraint is represented by extract_simple_bounds().

    This intentionally mirrors extract_simple_bounds(): whole-variable bounds
    of the form ``var >= c``, ``var <= c``, ``c <= var``, and ``c >= var``.
    """
    from ..variable import Variable

    if constraint.op not in (">=", "<="):
        return False

    left = constraint.left
    right = constraint.right

    if isinstance(left, Variable):
        return (
            left.name in problem_data.var_slices
            and _as_bound_values(right, left.shape) is not None
        )
    if isinstance(right, Variable):
        return (
            right.name in problem_data.var_slices
            and _as_bound_values(left, right.shape) is not None
        )
    return False


def remove_redundant_equality_constraints(
    constraint_fns: List[ConstraintFn],
    x0: ArrayLike,
    tol: float = 1e-10,
) -> Tuple[List[ConstraintFn], int]:
    """
    Remove linearly dependent AFFINE equality constraints.

    Only processes constraints that are affine (constant Jacobian).
    Nonlinear equality constraints are never removed since their
    Jacobian varies with x, making point-wise redundancy checks invalid.

    Uses QR decomposition with column pivoting to identify and remove
    redundant affine constraints. This prevents singular Jacobian errors
    in solvers.

    This is common in graph problems where degree constraints are
    naturally redundant (e.g., sum of in-degrees = sum of out-degrees).

    Args:
        constraint_fns: List of ConstraintFn objects
        x0: Initial point for Jacobian evaluation
        tol: Tolerance for determining linear dependence

    Returns:
        Tuple of (filtered constraints, number removed)
    """
    from ..constants import Curvature

    # Separate constraints by type and curvature
    # Only affine equality constraints are candidates for redundancy removal
    affine_eq_cons = []
    other_cons = []

    for i, c in enumerate(constraint_fns):
        is_affine = (
            c.curvature in (Curvature.CONSTANT, Curvature.AFFINE)
            if c.curvature
            else False
        )

        if c.type == "eq" and is_affine:
            affine_eq_cons.append((i, c))
        else:
            other_cons.append(c)

    if len(affine_eq_cons) <= 1:
        return constraint_fns, 0

    # Build Jacobian matrix for affine equality constraints only
    try:
        from scipy.linalg import qr as scipy_qr
        from autograd import jacobian

        jac_rows = []
        eq_indices = []
        for orig_idx, c in affine_eq_cons:
            # Use pre-computed jacobian if available, otherwise compute
            jac_fn = c.jac if c.jac else jacobian(c.fun)
            jac = jac_fn(x0)
            if jac.ndim == 1:
                jac = jac.reshape(1, -1)
            for row in jac:
                jac_rows.append(row)
                eq_indices.append(orig_idx)

        if not jac_rows:
            return constraint_fns, 0

        J = anp.vstack(jac_rows)
        n_rows = J.shape[0]

        # Use QR decomposition with column pivoting on J^T to find row rank
        # pivoting=True returns permutation P where P[:rank] are independent rows
        _, R, P = scipy_qr(J.T, pivoting=True)

        # Find rank by counting significant diagonal elements of R
        diag_R = anp.abs(anp.diag(R))
        max_diag = anp.max(diag_R) if len(diag_R) > 0 else 0
        if max_diag > 0:
            rank = int(anp.sum(diag_R > tol * max_diag))
        else:
            rank = 0

        if rank == n_rows:
            # All affine equality constraints are independent
            return constraint_fns, 0

        # Keep only the first 'rank' rows (those corresponding to
        # linearly independent constraints)
        # P gives the permutation - P[:rank] are the indices of independent rows
        keep_row_indices = set(P[:rank])

        # Map back to original constraint indices
        keep_constraint_indices = set()
        for row_idx in keep_row_indices:
            keep_constraint_indices.add(eq_indices[row_idx])

        # Build filtered constraint list: independent affine eq + all others
        filtered_affine_eq = [
            c for orig_idx, c in affine_eq_cons if orig_idx in keep_constraint_indices
        ]

        n_removed = len(affine_eq_cons) - len(filtered_affine_eq)

        return filtered_affine_eq + other_cons, n_removed

    except Exception:
        # If anything fails, return original constraints
        return constraint_fns, 0


def _make_affine_constraint_dict(
    cfn_type: str,
    A: ArrayLike,
    b: ArrayLike,
    curvature: "Curvature | None",
) -> Dict[str, Any]:
    """Create a fast pure-NumPy scipy constraint dict for an affine residual A @ x + b."""
    A_np = anp.asarray(A, dtype=float)
    b_np = anp.asarray(b, dtype=float).ravel()
    if A_np.ndim == 1:
        A_np = A_np.reshape(1, -1)

    def affine_fun(x, _A=A_np, _b=b_np):
        return _A @ anp.asarray(x, dtype=float) + _b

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
    for_projection: bool = False,
) -> List[Dict[str, Any]]:
    """Build scipy constraint dictionaries from problem data.

    Shared across SciPy, GlobalSciPy, IPOPT, and Branch-and-Bound backends:
    - Optionally strips whole-variable simple bound constraints (enforced natively
      via solver `bounds`), preventing duplicate active-set constraints.
    - Reuses precomputed `cfn.jac` when present instead of re-wrapping with autograd.
    - Converts CONSTANT / AFFINE constraints into direct NumPy `A @ x + b` callables
      with cached constant Jacobians (eliminating Autograd tracing on linear constraints).
    - Handles projection constraints (`<-`): wrapped with `projection_tolerance` in
      main solve, or treated as equality `||x - proj(x)|| == 0` in projection phase.
    """
    from autograd import jacobian
    from ..constants import Curvature

    cons: List[Dict[str, Any]] = []
    x0 = anp.asarray(problem_data.x0, dtype=float)
    raw_constraints = problem_data.constraints

    for i, cfn in enumerate(problem_data.constraint_fns):
        constraint = (
            raw_constraints[i]
            if raw_constraints is not None and i < len(raw_constraints)
            else None
        )

        if constraint is not None and constraint.op == "in":
            raise RuntimeError(
                f"Unexpected 'in' constraint found: {constraint}. "
                "DiscreteSet and DiscreteRanges constraints should be "
                "reformulated to indicator variables during Problem construction."
            )

        if (
            strip_simple_bounds
            and constraint is not None
            and is_simple_bound_constraint(constraint, problem_data)
        ):
            continue

        curvature = (
            cfn.curvature
            if cfn.curvature is not None
            else (getattr(constraint, "curvature", None) if constraint is not None else None)
        )

        if cfn.op == "<-":
            if for_projection:
                con_jac = cfn.jac if cfn.jac is not None else jacobian(cfn.fun)
                cons.append(
                    {
                        "type": "eq",
                        "fun": cfn.fun,
                        "jac": con_jac,
                        "hess": cfn.hess,
                        "curvature": curvature,
                    }
                )
            else:
                wrapped_fun = wrap_projection_constraint(
                    cfn, problem_data.projection_tolerance
                )
                if cfn.jac is not None:
                    base_jac = cfn.jac

                    def wrapped_jac(x, _j=base_jac):
                        return -anp.asarray(_j(x), dtype=float)
                else:
                    wrapped_jac = jacobian(wrapped_fun)
                wrapped_hess = None
                if cfn.hess is not None:
                    base_hess = cfn.hess

                    def wrapped_hess(x, v, _h=base_hess):
                        return -anp.asarray(_h(x, v), dtype=float)
                cons.append(
                    {
                        "type": "ineq",
                        "fun": wrapped_fun,
                        "jac": wrapped_jac,
                        "hess": wrapped_hess,
                        "curvature": curvature,
                    }
                )
            continue

        con_jac = cfn.jac if cfn.jac is not None else jacobian(cfn.fun)

        # Fast path for affine / constant constraints: precompute A and b once
        if curvature in (Curvature.CONSTANT, Curvature.AFFINE):
            try:
                J = anp.asarray(con_jac(x0), dtype=float)
                r0 = anp.asarray(cfn.fun(x0), dtype=float).ravel()
                if J.ndim == 1:
                    J = J.reshape(1, -1)
                if (
                    J.shape == (len(r0), len(x0))
                    and anp.all(anp.isfinite(J))
                    and anp.all(anp.isfinite(r0))
                ):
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
                "hess": cfn.hess,
                "curvature": curvature,
            }
        )

    return cons


def build_scipy_constraint_objects(
    problem_data: ProblemData,
    strip_simple_bounds: bool = True,
    for_projection: bool = False,
    include_hess: bool = False,
) -> List[Any]:
    """Build SciPy LinearConstraint / NonlinearConstraint objects from ProblemData.

    Affine constraints are emitted as native ``LinearConstraint`` objects (avoiding
    SciPy's ``delta_grad == 0.0`` quasi-Newton warnings and giving exact linear
    structure to ``trust-constr``, ``differential_evolution``, and ``shgo``).
    Nonlinear constraints reuse precomputed Jacobians and optionally supply exact
    weighted Hessians for ``trust-constr``.
    """
    from scipy.optimize import LinearConstraint, NonlinearConstraint

    dict_cons = build_scipy_constraints(
        problem_data,
        strip_simple_bounds=strip_simple_bounds,
        for_projection=for_projection,
    )
    objects: List[Any] = []
    for c in dict_cons:
        if "_affine_A" in c and "_affine_b" in c:
            A = c["_affine_A"]
            b = c["_affine_b"]
            lb = -b
            ub = -b if c["type"] == "eq" else anp.full(len(b), anp.inf)
            objects.append(LinearConstraint(A, lb, ub))
        else:
            lb = 0.0
            ub = 0.0 if c["type"] == "eq" else anp.inf
            kwargs: Dict[str, Any] = {"jac": c["jac"]}
            if include_hess:
                kwargs["hess"] = (
                    c["hess"]
                    if c.get("hess") is not None
                    else make_constraint_hessian(c["fun"])
                )
            objects.append(NonlinearConstraint(c["fun"], lb, ub, **kwargs))
    return objects


def make_constraint_hessian(
    con_fun: Callable[[ArrayLike], ArrayLike],
) -> Callable[[ArrayLike, ArrayLike], ArrayLike]:
    """Build a SciPy trust-constr constraint Hessian callable H(x, v) = sum_i v_i H_i(x)."""
    from autograd import hessian

    def weighted_con(x, v):
        return anp.sum(anp.ravel(con_fun(x)) * anp.ravel(v))

    weighted_hess = hessian(weighted_con, argnum=0)

    def con_hess(x, v):
        return anp.asarray(weighted_hess(x, v), dtype=float)

    return con_hess
