"""
Branch-and-Bound MINLP Backend

Implements a branch-and-bound algorithm for mixed-integer nonlinear programming
(MINLP) with Outer Approximation (OA) for convex problems and multiple search,
branching, and primal heuristic strategies.

Features:
- O(log N) node selection strategies (best-first, depth-first, hybrid)
- Branching strategies (most fractional, pseudocost, strong, reliability)
  with online pseudocost learning on every child NLP solve
- Outer Approximation (OA) MILP master + fixed-integer NLP loop for convex
  problems (`bb_assume_convex=True` / `bb_use_oa_cuts=True`)
- Primal heuristics (SOS1-aware rounding, fix-and-optimize, smooth L2
  feasibility pump with affine + SOS1 + optional OA MILP projection)
- Precomputed/compiled derivative reuse & pure-NumPy affine constraint fast-path
- Support for SciPy NLP solvers (SLSQP, COBYLA, trust-constr, ...) and IPOPT
- Clean separation of genuinely infeasible branches vs. NLP solver failures

Note on solver character:
This is a "local" MINLP B&B because each node solves a local NLP (SLSQP/IPOPT)
with no guarantee of finding the global continuous relaxation optimum on
non-convex subproblems. For convex MINLP problems, both B&B and OA provide
certified global lower bounds and optimality certificates.
"""

from __future__ import annotations

import heapq
import logging
import time
from typing import Callable, Dict, List, Literal, Tuple

import autograd.numpy as np
from autograd import grad
from scipy.optimize import minimize

from ...constants import (
    Curvature,
    DEFAULT_ABS_GAP,
    DEFAULT_CON_TOL,
    DEFAULT_INT_TOL,
    DEFAULT_NEAR_ZERO,
    DEFAULT_NLP_FTOL,
    DEFAULT_REL_GAP,
)

logger = logging.getLogger(__name__)

from ..base import (
    ProblemData,
    SolverResult,
    SolverStats,
    SolverStatus,
    extract_simple_bounds,
)
from ..scipy_backend import ScipyBackend

from .branching import select_branching_variable
from .cuts import (
    OACut,
    ObjectiveOACut,
    generate_oa_cuts,
    generate_objective_cut,
    prune_cut_pool,
    solve_oa_master_milp,
)
from .heuristics import round_and_fix, rounding_heuristic, run_initial_heuristics
from .node import (
    BBNode,
    BBStats,
    BranchingStrategy,
    NodeSelection,
    PseudocostData,
)
from .utils import (
    bounds_are_feasible,
    build_scipy_constraints,
    build_scipy_minimize_options,
    create_child_nodes,
    get_initial_bounds,
    get_integer_indices,
    get_integer_violations,
    get_scipy_bounds,
    get_warm_start,
    remove_redundant_equality_constraints,
)

NLPOutcome = Literal["optimal", "infeasible", "failed"]


def _pop_option(options: Dict[str, object], primary: str, alias: str | None, default):
    """Pop option supporting both `bb_*` primary name and legacy unprefixed alias."""
    if primary in options:
        val = options.pop(primary)
        if alias is not None:
            options.pop(alias, None)
        return val
    if alias is not None and alias in options:
        return options.pop(alias)
    return default


class BranchAndBoundBackend:
    """
    Comprehensive branch-and-bound solver for mixed-integer nonlinear programs.
    """

    def solve(
        self,
        problem_data: ProblemData,
        solver: str,  # noqa: ARG002 - ignored, uses internal solvers
        solver_options: Dict[str, object],
    ) -> SolverResult:
        """Solve a MINLP using branch-and-bound (or Outer Approximation when convex)."""
        start_time = time.time()
        setup_time = problem_data.setup_time

        options = dict(solver_options)
        max_nodes = int(_pop_option(options, "bb_max_nodes", "max_nodes", 10000))
        max_time = float(_pop_option(options, "bb_max_time", "max_time", 300))
        abs_gap = float(_pop_option(options, "bb_abs_gap", "abs_gap", DEFAULT_ABS_GAP))
        rel_gap = float(_pop_option(options, "bb_rel_gap", "rel_gap", DEFAULT_REL_GAP))
        int_tol = float(_pop_option(options, "bb_int_tol", "int_tol", DEFAULT_INT_TOL))
        verbose = bool(_pop_option(options, "bb_verbose", "verbose", False))

        if verbose:
            logger.setLevel(logging.INFO)
            if not logger.handlers and not logger.parent.handlers:
                handler = logging.StreamHandler()
                handler.setFormatter(logging.Formatter("%(message)s"))
                logger.addHandler(handler)

        node_sel_opt = _pop_option(
            options, "bb_node_selection", "node_selection", "best_first"
        )
        branch_opt = _pop_option(
            options, "bb_branching", "branching", "most_fractional"
        )
        assume_convex_opt = _pop_option(
            options, "bb_assume_convex", "assume_convex", False
        )
        if isinstance(assume_convex_opt, str) and assume_convex_opt.lower() == "auto":
            assume_convex = bool(problem_data.is_convex)
        else:
            assume_convex = bool(assume_convex_opt)
        use_oa_cuts = bool(
            _pop_option(options, "bb_use_oa_cuts", "use_oa_cuts", assume_convex)
        )
        use_heuristics = bool(
            _pop_option(options, "bb_use_heuristics", "use_heuristics", True)
        )
        use_milp_fastpath = bool(
            _pop_option(options, "bb_use_milp_fastpath", "use_milp_fastpath", True)
        )
        strong_limit = int(
            _pop_option(options, "bb_strong_branch_limit", "strong_limit", 5)
        )
        reliability_limit = int(
            _pop_option(options, "bb_reliability_limit", "reliability_limit", 8)
        )
        max_cuts = int(_pop_option(options, "bb_max_cuts", "max_cuts", 200))
        cut_max_age = int(_pop_option(options, "bb_cut_max_age", "cut_max_age", 50))

        # NLP solver options (200 iterations is ample for local node subproblems and
        # prevents SLSQP from burning 1000 iterations on infeasible nonlinear branches)
        nlp_maxiter = int(options.pop("nlp_maxiter", 200))
        nlp_ftol = float(options.pop("nlp_ftol", DEFAULT_NLP_FTOL))
        nlp_method = str(options.pop("nlp_method", "SLSQP"))

        # Feasibility pump options
        fp_max_iterations = int(options.pop("fp_max_iterations", 0))
        fp_penalty_init = float(options.pop("fp_penalty_init", 0.1))
        fp_penalty_growth = float(options.pop("fp_penalty_growth", 1.5))
        fp_use_oa = bool(options.pop("fp_use_oa", False))
        fp_time_limit = float(options.pop("fp_time_limit", 0.5))

        # Remaining options are forwarded to the NLP solver
        nlp_options = dict(options)

        node_selection = self._parse_enum(
            node_sel_opt, NodeSelection, "bb_node_selection"
        )
        branching = self._parse_enum(branch_opt, BranchingStrategy, "bb_branching")

        if verbose:
            logger.info(f"Problem size: {len(problem_data.x0)} variables")
            logger.info(f"Integer variables: {problem_data.integer_vars}")
            logger.info(f"Total constraints: {len(problem_data.constraints)}")

        # If no integer variables, solve as NLP directly
        if not problem_data.integer_vars:
            if verbose:
                logger.info("No integer variables - solving as NLP directly")
            return self._solve_nlp(problem_data, nlp_options, nlp_method)

        stats = BBStats()
        int_indices = get_integer_indices(problem_data)
        int_indices_set = set(int_indices)
        n_vars = len(problem_data.x0)

        # Reuse precomputed objective gradient when available
        obj_func = problem_data.objective_fn
        obj_grad = (
            problem_data.objective_grad
            if problem_data.objective_grad is not None
            else grad(obj_func)
        )

        # Strip simple bounds from nonlinear constraints (enforced natively via `bounds`)
        # and fast-path affine constraints to pure NumPy A @ x + b
        cons = build_scipy_constraints(problem_data, strip_simple_bounds=True)
        cons, _ = remove_redundant_equality_constraints(cons, problem_data.x0, verbose)

        simple_bounds = extract_simple_bounds(problem_data)
        initial_var_bounds = get_initial_bounds(simple_bounds)

        # Early check for trivially infeasible variable bounds
        if not bounds_are_feasible(initial_var_bounds):
            return self._build_result(
                x_sol=problem_data.x0,
                status=SolverStatus.INFEASIBLE,
                solver_name=f"B&B({nlp_method})",
                solve_time=time.time() - start_time,
                setup_time=setup_time,
                stats=stats,
                incumbent_obj=None,
            )

        pseudocosts: Dict[int, PseudocostData] = {
            idx: PseudocostData() for idx in int_indices
        }

        incumbent_x: np.ndarray | None = None
        incumbent_obj = float("inf")

        # ---------------------------------------------------------------------
        # Pure MILP Fast-Path (linear objective + all affine constraints -> HiGHS)
        # ---------------------------------------------------------------------
        is_pure_milp = (
            use_milp_fastpath
            and problem_data.objective_curvature in (Curvature.CONSTANT, Curvature.AFFINE)
            and all("_affine_A" in c and "_affine_b" in c for c in cons)
        )
        if is_pure_milp:
            milp_res = self._solve_pure_milp(
                problem_data=problem_data,
                obj_func=obj_func,
                obj_grad=obj_grad,
                cons=cons,
                int_indices=int_indices,
                initial_var_bounds=initial_var_bounds,
                max_time=max_time,
                start_time=start_time,
                setup_time=setup_time,
                stats=stats,
                verbose=verbose,
            )
            if milp_res is not None:
                return milp_res

        # ---------------------------------------------------------------------
        # Convex Outer Approximation (OA) MILP Master + Fixed-Integer NLP Loop
        # ---------------------------------------------------------------------
        if use_oa_cuts:
            oa_result = self._run_outer_approximation(
                problem_data=problem_data,
                obj_func=obj_func,
                obj_grad=obj_grad,
                cons=cons,
                int_indices=int_indices,
                int_indices_set=int_indices_set,
                initial_var_bounds=initial_var_bounds,
                int_tol=int_tol,
                abs_gap=abs_gap,
                rel_gap=rel_gap,
                max_iters=min(max_nodes, 60),
                max_time=max_time,
                start_time=start_time,
                max_cuts=max_cuts,
                cut_max_age=cut_max_age,
                nlp_method=nlp_method,
                nlp_maxiter=nlp_maxiter,
                nlp_ftol=nlp_ftol,
                nlp_options=nlp_options,
                stats=stats,
                verbose=verbose,
            )
            oa_status, oa_x, oa_obj, oa_lb = oa_result
            if oa_x is not None and oa_obj < incumbent_obj:
                incumbent_x = oa_x
                incumbent_obj = oa_obj
            if oa_status in (SolverStatus.OPTIMAL, SolverStatus.INFEASIBLE):
                stats.best_bound = oa_lb
                if oa_status == SolverStatus.OPTIMAL and incumbent_x is not None:
                    stats.gap = (
                        abs(incumbent_obj - oa_lb) / abs(incumbent_obj)
                        if abs(incumbent_obj) > DEFAULT_NEAR_ZERO
                        else abs(incumbent_obj - oa_lb)
                    )
                return self._build_result(
                    x_sol=incumbent_x if incumbent_x is not None else problem_data.x0,
                    status=oa_status,
                    solver_name=f"B&B-OA({nlp_method})",
                    solve_time=time.time() - start_time,
                    setup_time=setup_time,
                    stats=stats,
                    incumbent_obj=incumbent_obj if incumbent_x is not None else None,
                )

        # Initial primal heuristics
        if use_heuristics:
            if verbose:
                logger.info("Running initial heuristics...")
            heur_x, heur_obj = run_initial_heuristics(
                problem_data,
                obj_func,
                cons,
                int_indices,
                nlp_method,
                nlp_maxiter,
                nlp_ftol,
                fp_max_iterations,
                fp_penalty_init,
                fp_penalty_growth,
                fp_use_oa,
                fp_time_limit,
                obj_grad=obj_grad,
                var_bounds=initial_var_bounds,
                nlp_options=nlp_options,
            )
            if heur_x is not None and float(heur_obj) < incumbent_obj:
                incumbent_x = heur_x
                incumbent_obj = float(heur_obj)
                stats.heuristic_solutions += 1
                if verbose:
                    logger.info(
                        f"Heuristic found initial solution: {incumbent_obj:.6e}"
                    )
            elif verbose:
                logger.info("Initial heuristics found no feasible solution")

        # Optional presolve: find a feasible continuous starting point for the root NLP
        root_x0 = problem_data.x0.copy()
        if problem_data.presolve and cons:
            try:
                presolve_bounds = [
                    (
                        None if (lo is None or not np.isfinite(lo)) else float(lo),
                        None if (hi is None or not np.isfinite(hi)) else float(hi),
                    )
                    for lo, hi in (
                        initial_var_bounds.get(i, (float("-inf"), float("inf")))
                        for i in range(n_vars)
                    )
                ]
                presolve_opts = build_scipy_minimize_options(
                    nlp_method if nlp_method != "IPOPT" else "SLSQP",
                    maxiter=min(nlp_maxiter, 100),
                    ftol=nlp_ftol,
                )
                pre_res = minimize(
                    lambda _x: 0.0,
                    root_x0,
                    method=nlp_method if nlp_method != "IPOPT" else "SLSQP",
                    jac=lambda x: np.zeros_like(x),
                    bounds=presolve_bounds,
                    constraints=cons,
                    options=presolve_opts,
                )
                if pre_res.x is not None and np.all(np.isfinite(pre_res.x)):
                    root_x0 = np.asarray(pre_res.x, dtype=float)
            except Exception as e:
                logger.debug(f"B&B presolve skipped: {e}")

        # Root node + O(log N) dual-heap queue with lazy deletion
        root = BBNode(
            priority=float("-inf"),
            node_id=0,
            depth=0,
            var_bounds=initial_var_bounds,
            parent_solution=root_x0,
            lower_bound=float("-inf"),
        )

        open_nodes: Dict[int, BBNode] = {0: root}
        bound_heap: List[Tuple[float, int]] = [(root.lower_bound, 0)]
        depth_heap: List[Tuple[int, float, int]] = [(0, root.lower_bound, 0)]

        node_counter = 1
        step_counter = 0
        global_lower_bound = float("-inf")

        if verbose:
            logger.info(
                f"Branch-and-Bound: {len(int_indices)} integer variable elements"
            )
            logger.info(
                f"Strategy: {node_selection.value}, Branching: {branching.value}"
            )
            logger.info(f"OA cuts: {use_oa_cuts}, Heuristics: {use_heuristics}")
            logger.info(f"Max nodes: {max_nodes}, Max time: {max_time}s")
            logger.info(
                f"{'Nodes':>8} {'Incumbent':>12} {'Best Bound':>12} {'Gap':>10} {'Time':>8}"
            )
            logger.info("-" * 54)

        # Main B&B loop
        while open_nodes:
            elapsed = time.time() - start_time
            if elapsed > max_time:
                if verbose:
                    logger.info(f"Time limit reached ({max_time}s)")
                break

            if stats.nodes_explored >= max_nodes:
                if verbose:
                    logger.info(f"Node limit reached ({max_nodes})")
                break

            # O(1) amortized best lower bound lookup via bound_heap
            while bound_heap and bound_heap[0][1] not in open_nodes:
                heapq.heappop(bound_heap)
            if bound_heap and np.isfinite(bound_heap[0][0]):
                global_lower_bound = bound_heap[0][0]
            stats.best_bound = global_lower_bound

            # Check optimality gap
            if (
                incumbent_x is not None
                and np.isfinite(stats.best_bound)
                and np.isfinite(incumbent_obj)
            ):
                gap_abs = max(0.0, incumbent_obj - stats.best_bound)
                if abs(incumbent_obj) > DEFAULT_NEAR_ZERO:
                    stats.gap = gap_abs / abs(incumbent_obj)
                else:
                    stats.gap = gap_abs

                if stats.gap <= rel_gap or gap_abs <= abs_gap:
                    if verbose:
                        logger.info(f"Optimality gap reached (gap={stats.gap:.2e})")
                    break

            # Select next open node in O(log N)
            node = self._select_node_fast(
                open_nodes, bound_heap, depth_heap, node_selection, step_counter
            )
            if node is None:
                break
            step_counter += 1
            stats.nodes_explored += 1

            # Prune by bound
            if node.lower_bound >= incumbent_obj - abs_gap:
                stats.nodes_pruned += 1
                continue

            # Trivial bound conflict or affine interval infeasibility check (O(m*n) microseconds)
            if not bounds_are_feasible(node.var_bounds) or self._affine_cons_infeasible(
                cons, node.var_bounds
            ):
                stats.nodes_infeasible += 1
                continue

            # Solve NLP relaxation
            x0 = get_warm_start(node, problem_data)
            bounds = get_scipy_bounds(node, n_vars)

            outcome, x_relaxed, obj_relaxed = self._solve_node_nlp(
                obj_func=obj_func,
                obj_grad=obj_grad,
                x0=x0,
                bounds=bounds,
                cons=cons,
                method=nlp_method,
                maxiter=nlp_maxiter,
                ftol=nlp_ftol,
                nlp_options=nlp_options,
            )
            stats.nlp_solves += 1

            if outcome == "infeasible":
                stats.nodes_infeasible += 1
                continue
            if outcome != "optimal" or x_relaxed is None or obj_relaxed is None:
                stats.nodes_failed += 1
                continue

            # Update pseudocost online from every solved child node!
            if (
                node.branch_var is not None
                and node.branch_var in pseudocosts
                and np.isfinite(node.parent_obj)
            ):
                pseudocosts[node.branch_var].update(
                    node.branch_dir,
                    max(0.0, obj_relaxed - node.parent_obj),
                    node.branch_dist,
                )

            node.lower_bound = obj_relaxed
            node.priority = obj_relaxed

            # Prune by bound
            if obj_relaxed >= incumbent_obj - abs_gap:
                stats.nodes_pruned += 1
                continue

            # Check integer feasibility
            int_violations = get_integer_violations(x_relaxed, int_indices, int_tol)

            if not int_violations:
                if obj_relaxed < incumbent_obj:
                    incumbent_x = x_relaxed.copy()
                    incumbent_obj = obj_relaxed

                    # Prune all open nodes whose bound is no longer strictly better
                    to_prune = [
                        nid
                        for nid, n in open_nodes.items()
                        if n.lower_bound >= incumbent_obj - abs_gap
                    ]
                    for nid in to_prune:
                        del open_nodes[nid]
                    stats.nodes_pruned += len(to_prune)
            else:
                # Periodic primal rounding heuristic (respecting current node bounds)
                if use_heuristics and stats.nodes_explored % 10 == 0:
                    heur_x, heur_obj = rounding_heuristic(
                        x_relaxed,
                        int_indices,
                        int_indices_set,
                        problem_data,
                        obj_func,
                        cons,
                        nlp_method,
                        nlp_maxiter,
                        nlp_ftol,
                        obj_grad=obj_grad,
                        var_bounds=node.var_bounds,
                        nlp_options=nlp_options,
                    )
                    if heur_x is not None and float(heur_obj) < incumbent_obj:
                        incumbent_x = heur_x
                        incumbent_obj = float(heur_obj)
                        stats.heuristic_solutions += 1

                # Select branching variable
                sb_maxiter = max(50, nlp_maxiter // 10)
                sb_ftol = nlp_ftol * 10
                branch_idx, branch_val = select_branching_variable(
                    int_violations,
                    pseudocosts,
                    branching,
                    x_relaxed,
                    obj_relaxed,
                    obj_func,
                    obj_grad,
                    bounds,
                    cons,
                    strong_limit,
                    reliability_limit,
                    stats,
                    nlp_method,
                    sb_maxiter,
                    sb_ftol,
                    nlp_options=nlp_options,
                )

                left_node, right_node = create_child_nodes(
                    node,
                    branch_idx,
                    branch_val,
                    obj_relaxed,
                    x_relaxed,
                    node_counter,
                )
                node_counter += 2

                for child in (left_node, right_node):
                    if bounds_are_feasible(child.var_bounds):
                        open_nodes[child.node_id] = child
                        heapq.heappush(bound_heap, (child.lower_bound, child.node_id))
                        heapq.heappush(
                            depth_heap, (-child.depth, child.lower_bound, child.node_id)
                        )
                    else:
                        stats.nodes_infeasible += 1

            if verbose:
                elapsed_now = time.time() - start_time
                bound_str = (
                    f"{stats.best_bound:>12.4e}"
                    if stats.best_bound > -1e30
                    else "        -inf"
                )
                inc_str = (
                    f"{incumbent_obj:>12.4e}"
                    if incumbent_x is not None
                    else "         inf"
                )
                logger.info(
                    f"{stats.nodes_explored:>8} {inc_str} "
                    f"{bound_str} {stats.gap:>10.2e} "
                    f"{elapsed_now:>7.1f}s"
                )

        # Determine final status
        solve_time = time.time() - start_time

        # Tree exhaustion proves optimality as long as NO nodes suffered unhandled
        # numerical solver failures (genuinely infeasible subtrees are normal pruning!).
        if not open_nodes and incumbent_x is not None and stats.nodes_failed == 0:
            stats.best_bound = incumbent_obj
            stats.gap = 0.0

        if incumbent_x is None:
            # Only certify INFEASIBLE if the entire tree was exhausted without failures;
            # if stopped early by node/time limits with open nodes left, report MAX_ITERATIONS.
            status = (
                SolverStatus.MAX_ITERATIONS
                if open_nodes
                else SolverStatus.INFEASIBLE
            )
            x_sol = problem_data.x0
        else:
            gap_abs = (
                max(0.0, incumbent_obj - stats.best_bound)
                if np.isfinite(stats.best_bound)
                else float("inf")
            )
            if stats.gap <= rel_gap or gap_abs <= abs_gap:
                status = SolverStatus.OPTIMAL
            else:
                status = SolverStatus.SUBOPTIMAL
            x_sol = incumbent_x

        if verbose:
            logger.info("-" * 54)
            logger.info(f"Status: {status}")
            logger.info(f"Nodes explored: {stats.nodes_explored}")
            logger.info(f"NLP solves: {stats.nlp_solves}")
            if stats.cuts_added > 0:
                logger.info(f"OA cuts added: {stats.cuts_added}")
            logger.info(f"Heuristic solutions: {stats.heuristic_solutions}")
            if stats.nodes_infeasible > 0:
                logger.info(f"Nodes infeasible: {stats.nodes_infeasible}")
            if stats.nodes_failed > 0:
                logger.info(f"Nodes failed: {stats.nodes_failed}")
            if incumbent_x is not None:
                logger.info(f"Best objective: {incumbent_obj:.6e}")
                if stats.best_bound > -1e30:
                    logger.info(f"Best bound: {stats.best_bound:.6e}")
                    logger.info(f"Gap: {stats.gap:.2e}")

        return self._build_result(
            x_sol=x_sol,
            status=status,
            solver_name=f"B&B({nlp_method})",
            solve_time=solve_time,
            setup_time=setup_time,
            stats=stats,
            incumbent_obj=incumbent_obj if incumbent_x is not None else None,
        )

    def _solve_pure_milp(
        self,
        problem_data: ProblemData,
        obj_func: Callable,
        obj_grad: Callable,
        cons: List[Dict],
        int_indices: List[int],
        initial_var_bounds: Dict[int, Tuple[float, float]],
        max_time: float,
        start_time: float,
        setup_time: float,
        stats: BBStats,
        verbose: bool,
    ) -> SolverResult | None:
        """Solve a pure linear MIP directly via SciPy's HiGHS MILP solver."""
        from scipy.optimize import Bounds, LinearConstraint, milp

        x0 = np.asarray(problem_data.x0, dtype=float)
        n_vars = len(x0)

        try:
            c = np.asarray(obj_grad(x0), dtype=float).ravel()
            f0 = obj_func(x0)
            f0_scalar = float(f0.item()) if hasattr(f0, "item") else float(np.ravel(f0)[0])
            c0 = f0_scalar - float(np.dot(c, x0))
            if not (len(c) == n_vars and np.all(np.isfinite(c)) and np.isfinite(c0)):
                return None
        except Exception as e:
            logger.debug(f"Pure MILP gradient extraction failed, falling back to B&B: {e}")
            return None

        lb = np.full(n_vars, -np.inf, dtype=float)
        ub = np.full(n_vars, np.inf, dtype=float)
        for idx, (lo, hi) in initial_var_bounds.items():
            if lo is not None and np.isfinite(lo):
                lb[idx] = float(lo)
            if hi is not None and np.isfinite(hi):
                ub[idx] = float(hi)

        integrality = np.zeros(n_vars, dtype=int)
        for idx in int_indices:
            integrality[idx] = 1

        A_rows: List[np.ndarray] = []
        b_lo: List[float] = []
        b_hi: List[float] = []
        for con in cons:
            A_mat = con["_affine_A"]
            b_vec = con["_affine_b"]
            is_eq = con["type"] == "eq"
            for i in range(A_mat.shape[0]):
                A_rows.append(A_mat[i])
                rhs = -float(b_vec[i])
                b_lo.append(rhs)
                b_hi.append(rhs if is_eq else np.inf)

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
                options={"time_limit": max_time, "disp": False},
            )
        except Exception as e:
            logger.debug(f"Pure MILP HiGHS solve failed, falling back to B&B: {e}")
            return None

        solve_time = time.time() - start_time
        stats.nodes_explored = 1

        if res.success and res.x is not None:
            x_sol = np.asarray(res.x, dtype=float)
            obj_val = float(np.dot(c, x_sol) + c0)
            stats.best_bound = obj_val
            stats.gap = 0.0
            if verbose:
                logger.info(
                    f"Pure MILP solved directly via HiGHS in {solve_time * 1000:.1f} ms "
                    f"(obj={obj_val:.6e})"
                )
            return self._build_result(
                x_sol=x_sol,
                status=SolverStatus.OPTIMAL,
                solver_name="B&B-MILP(HiGHS)",
                solve_time=solve_time,
                setup_time=setup_time,
                stats=stats,
                incumbent_obj=obj_val,
            )

        # SciPy milp status codes: 2 = infeasible, 3 = unbounded, 1 = time/iter limit
        if res.status == 2:
            return self._build_result(
                x_sol=problem_data.x0,
                status=SolverStatus.INFEASIBLE,
                solver_name="B&B-MILP(HiGHS)",
                solve_time=solve_time,
                setup_time=setup_time,
                stats=stats,
                incumbent_obj=None,
            )
        if res.status == 3:
            return self._build_result(
                x_sol=problem_data.x0,
                status=SolverStatus.UNBOUNDED,
                solver_name="B&B-MILP(HiGHS)",
                solve_time=solve_time,
                setup_time=setup_time,
                stats=stats,
                incumbent_obj=None,
            )
        return None

    def _run_outer_approximation(
        self,
        problem_data: ProblemData,
        obj_func: Callable,
        obj_grad: Callable,
        cons: List[Dict],
        int_indices: List[int],
        int_indices_set: set[int],
        initial_var_bounds: Dict[int, Tuple[float, float]],
        int_tol: float,
        abs_gap: float,
        rel_gap: float,
        max_iters: int,
        max_time: float,
        start_time: float,
        max_cuts: int,
        cut_max_age: int,
        nlp_method: str,
        nlp_maxiter: int,
        nlp_ftol: float,
        nlp_options: Dict[str, object],
        stats: BBStats,
        verbose: bool,
    ) -> Tuple[SolverStatus | None, np.ndarray | None, float, float]:
        """
        Duran-Grossmann Outer Approximation (OA) for convex MINLPs:
        alternates a HiGHS MILP master (with objective epigraph + nonlinear
        constraint OA cuts + exact affine constraints) with fixed-integer NLP solves.

        Returns (status_or_None_to_fallback, incumbent_x, incumbent_obj, best_bound).
        """
        n_vars = len(problem_data.x0)
        affine_cons = [c for c in cons if "_affine_A" in c and "_affine_b" in c]
        nonlinear_cons = [c for c in cons if c not in affine_cons]
        binary_indices = set()
        for bname in problem_data.binary_vars:
            s, e = problem_data.var_slices[bname]
            binary_indices.update(range(s, e))

        # 1. Solve root NLP relaxation
        root_bounds: List[Tuple[float | None, float | None]] = [(None, None)] * n_vars
        for idx, (lo, hi) in initial_var_bounds.items():
            root_bounds[idx] = (
                None if not np.isfinite(lo) else float(lo),
                None if not np.isfinite(hi) else float(hi),
            )
        outcome, x_root, obj_root = self._solve_node_nlp(
            obj_func=obj_func,
            obj_grad=obj_grad,
            x0=problem_data.x0.copy(),
            bounds=root_bounds,
            cons=cons,
            method=nlp_method,
            maxiter=nlp_maxiter,
            ftol=nlp_ftol,
            nlp_options=nlp_options,
        )
        stats.nlp_solves += 1
        stats.nodes_explored += 1

        if outcome == "infeasible":
            stats.nodes_infeasible += 1
            return SolverStatus.INFEASIBLE, None, float("inf"), float("-inf")
        if outcome != "optimal" or x_root is None or obj_root is None:
            return None, None, float("inf"), float("-inf")

        best_bound = float(obj_root)
        incumbent_x: np.ndarray | None = None
        incumbent_obj = float("inf")

        # If root relaxation is already integer feasible, we are immediately optimal!
        if not get_integer_violations(x_root, int_indices, int_tol):
            return SolverStatus.OPTIMAL, x_root.copy(), float(obj_root), float(obj_root)

        obj_cuts: List[ObjectiveOACut] = []
        con_cuts: List[OACut] = []
        no_good_cuts: List[Tuple[np.ndarray, float]] = []
        visited_ints: Dict[tuple, Tuple[int, np.ndarray | None]] = {}

        def add_cuts_at(x_pt: np.ndarray, include_obj: bool = True) -> None:
            if include_obj:
                oc = generate_objective_cut(x_pt, obj_func, obj_grad)
                if oc is not None:
                    obj_cuts.append(oc)
                    stats.cuts_added += 1
            if nonlinear_cons:
                new_c = generate_oa_cuts(x_pt, nonlinear_cons)
                con_cuts.extend(new_c)
                stats.cuts_added += len(new_c)

        add_cuts_at(x_root)

        # Seed cuts along coordinate perturbations around x_root for unbounded continuous vars
        # so the initial OA polyhedron is well-bounded in all continuous directions
        if nonlinear_cons:
            for j in range(n_vars):
                if j not in int_indices_set:
                    lo, hi = initial_var_bounds.get(j, (float("-inf"), float("inf")))
                    if not (np.isfinite(lo) and np.isfinite(hi)):
                        for step in (-1.0, 1.0):
                            x_p = x_root.copy()
                            x_p[j] += step
                            add_cuts_at(x_p)

        # Also seed cuts at a rounded feasible point if available
        x_seed = round_and_fix(
            x_root,
            int_indices,
            int_indices_set,
            problem_data,
            cons,
            nlp_method,
            nlp_maxiter,
            nlp_ftol,
            obj_grad=obj_grad,
            var_bounds=initial_var_bounds,
            nlp_options=nlp_options,
        )
        if x_seed is not None:
            seed_val = obj_func(x_seed)
            seed_obj = float(seed_val.item()) if hasattr(seed_val, "item") else float(np.ravel(seed_val)[0])
            incumbent_x = x_seed.copy()
            incumbent_obj = seed_obj
            stats.heuristic_solutions += 1
            add_cuts_at(x_seed)

        for _ in range(max_iters):
            if time.time() - start_time > max_time:
                break
            stats.oa_iterations += 1

            # Check gap before MILP solve
            if incumbent_x is not None:
                gap_abs = max(0.0, incumbent_obj - best_bound)
                gap_rel = (
                    gap_abs / abs(incumbent_obj)
                    if abs(incumbent_obj) > DEFAULT_NEAR_ZERO
                    else gap_abs
                )
                if gap_abs <= abs_gap or gap_rel <= rel_gap:
                    return SolverStatus.OPTIMAL, incumbent_x, incumbent_obj, best_bound

            master_res = solve_oa_master_milp(
                n_vars=n_vars,
                int_indices=int_indices,
                var_bounds=initial_var_bounds,
                obj_cuts=obj_cuts,
                con_cuts=con_cuts,
                affine_cons=affine_cons,
                no_good_cuts=no_good_cuts,
                eta_lb=best_bound - 1e-6,
                eta_ub=incumbent_obj if np.isfinite(incumbent_obj) else 1e12,
                time_limit=min(5.0, max(0.2, max_time - (time.time() - start_time))),
            )

            if master_res is None:
                if incumbent_x is not None:
                    return SolverStatus.OPTIMAL, incumbent_x, incumbent_obj, incumbent_obj
                return SolverStatus.INFEASIBLE, None, float("inf"), best_bound

            x_master, eta_master = master_res
            best_bound = max(best_bound, eta_master)

            if incumbent_x is not None:
                gap_abs = max(0.0, incumbent_obj - best_bound)
                gap_rel = (
                    gap_abs / abs(incumbent_obj)
                    if abs(incumbent_obj) > DEFAULT_NEAR_ZERO
                    else gap_abs
                )
                if gap_abs <= abs_gap or gap_rel <= rel_gap:
                    return SolverStatus.OPTIMAL, incumbent_x, incumbent_obj, best_bound

            int_pattern = tuple(int(round(x_master[i])) for i in int_indices)
            prev = visited_ints.get(int_pattern)
            if prev is not None:
                repeat_count, prev_x = prev
                # Tighten continuous approximation at x_master (well-scaled)
                x_cut = x_master if prev_x is None else 0.5 * (x_master + prev_x)
                add_cuts_at(x_cut)
                visited_ints[int_pattern] = (repeat_count + 1, x_cut)
                if repeat_count >= 5:
                    return None, incumbent_x, incumbent_obj, best_bound
                continue

            # Solve fixed-integer NLP subproblem (only continuous vars free)
            x_sub = round_and_fix(
                x_master,
                int_indices,
                int_indices_set,
                problem_data,
                cons,
                nlp_method,
                min(nlp_maxiter, 80),
                nlp_ftol,
                obj_grad=obj_grad,
                var_bounds=initial_var_bounds,
                nlp_options=nlp_options,
            )
            stats.nlp_solves += 1

            if x_sub is not None:
                visited_ints[int_pattern] = (1, x_sub.copy())
                val = obj_func(x_sub)
                sub_obj = float(val.item()) if hasattr(val, "item") else float(np.ravel(val)[0])
                if sub_obj < incumbent_obj:
                    incumbent_x = x_sub.copy()
                    incumbent_obj = sub_obj
                add_cuts_at(x_sub)
            else:
                # Fletcher-Leyffer OA feasibility restoration: minimize constraint violation
                # with integers fixed to z_master, then add OA cuts at the minimum-violation point!
                fixed_bounds: List[Tuple[float | None, float | None]] = []
                x_fix_start = x_root.copy()
                for j in range(n_vars):
                    if j in int_indices_set:
                        v = float(round(x_master[j]))
                        fixed_bounds.append((v, v))
                        x_fix_start[j] = v
                    else:
                        lo, hi = initial_var_bounds.get(j, (float("-inf"), float("inf")))
                        fixed_bounds.append(
                            (None if not np.isfinite(lo) else float(lo), None if not np.isfinite(hi) else float(hi))
                        )
                feas_pt, _ = self._phase1_feasibility_check(x_fix_start, fixed_bounds, cons)
                cut_pt = feas_pt if feas_pt is not None else x_fix_start
                visited_ints[int_pattern] = (1, cut_pt.copy())
                add_cuts_at(cut_pt, include_obj=False)
                # For binary problems, also add exact no-good cut
                if int_indices and all(i in binary_indices for i in int_indices):
                    coeffs = np.zeros(n_vars, dtype=float)
                    ones_count = 0
                    for i in int_indices:
                        if round(x_master[i]) >= 0.5:
                            coeffs[i] = 1.0
                            ones_count += 1
                        else:
                            coeffs[i] = -1.0
                    no_good_cuts.append((coeffs, float(ones_count - 1)))

            if len(con_cuts) > max_cuts:
                for c in con_cuts:
                    c.age += 1
                con_cuts = prune_cut_pool(con_cuts, max_cuts, cut_max_age)

        # Fallback to B&B if OA hit iteration/time cap without closing gap
        return None, incumbent_x, incumbent_obj, best_bound

    def _select_node_fast(
        self,
        open_nodes: Dict[int, BBNode],
        bound_heap: List[Tuple[float, int]],
        depth_heap: List[Tuple[int, float, int]],
        strategy: NodeSelection,
        counter: int,
    ) -> BBNode | None:
        """Select and remove next node in O(log N) amortized using dual lazy-deleted heaps."""
        use_best_first = strategy == NodeSelection.BEST_FIRST or (
            strategy == NodeSelection.HYBRID and counter % 10 == 0
        )

        if use_best_first:
            while bound_heap:
                _, nid = heapq.heappop(bound_heap)
                if nid in open_nodes:
                    return open_nodes.pop(nid)
        else:
            while depth_heap:
                _, _, nid = heapq.heappop(depth_heap)
                if nid in open_nodes:
                    return open_nodes.pop(nid)
        return None

    def _solve_nlp(
        self,
        problem_data: ProblemData,
        options: Dict,
        method: str = "SLSQP",
    ) -> SolverResult:
        """Solve a pure NLP (no integer variables)."""
        if method.upper() == "IPOPT":
            from ..ipopt_backend import IpoptBackend

            return IpoptBackend().solve(problem_data, method, options)
        return ScipyBackend().solve(problem_data, method, options)

    def _solve_node_nlp(
        self,
        obj_func: Callable,
        obj_grad: Callable,
        x0: np.ndarray,
        bounds: List[Tuple[float | None, float | None]],
        cons: List[Dict],
        method: str = "SLSQP",
        maxiter: int = 1000,
        ftol: float = DEFAULT_NLP_FTOL,
        nlp_options: Dict[str, object] | None = None,
    ) -> Tuple[NLPOutcome, np.ndarray | None, float | None]:
        """Solve NLP relaxation at a B&B node, cleanly distinguishing infeasibility from failure."""
        if method.upper() == "IPOPT":
            return self._solve_node_ipopt(
                obj_func, obj_grad, x0, bounds, cons, maxiter, ftol, nlp_options
            )

        min_opts = build_scipy_minimize_options(method, maxiter, ftol, nlp_options)

        def _run_once(start_x: np.ndarray):
            kwargs = {
                "method": method,
                "bounds": bounds,
                "constraints": cons,
                "options": dict(min_opts),
            }
            if method in ScipyBackend.GRADIENT_METHODS:
                kwargs["jac"] = obj_grad
            return minimize(obj_func, start_x, **kwargs)

        try:
            result = _run_once(x0)

            # On line-search / numerical hiccup (SLSQP status 8), retry once from midpoint
            if not result.success and method == "SLSQP" and getattr(result, "status", None) == 8:
                x_mid = x0.copy()
                for i, (lo, hi) in enumerate(bounds):
                    if lo is not None and hi is not None:
                        x_mid[i] = 0.5 * (lo + hi)
                if not np.allclose(x_mid, x0):
                    retry = _run_once(x_mid)
                    if retry.success:
                        result = retry

            if not result.success:
                status_code = getattr(result, "status", None)
                msg = str(getattr(result, "message", "")).lower()
                # SLSQP status 4 = "Inequality constraints incompatible"
                if (
                    (method == "SLSQP" and status_code == 4)
                    or "infeasible" in msg
                    or "incompatible" in msg
                ):
                    return "infeasible", None, None

                # Phase-I feasibility check (L-BFGS-B minimizing sum of squared constraint
                # violations over bounds): cleanly separates genuinely infeasible nonlinear
                # subproblems (e.g. SLSQP status 8/9) from bad-start numerical failures!
                feas_x, min_viol = self._phase1_feasibility_check(x0, bounds, cons)
                if min_viol > DEFAULT_CON_TOL:
                    return "infeasible", None, None
                if feas_x is not None:
                    retry = _run_once(feas_x)
                    if retry.success:
                        result = retry
                    else:
                        return "failed", None, None
                else:
                    return "failed", None, None

            x_sol = np.asarray(result.x, dtype=float)

            # Verify constraint feasibility (against original constraints)
            for con in cons:
                try:
                    con_val = np.asarray(con["fun"](x_sol), dtype=float)
                    if con["type"] == "eq":
                        if np.max(np.abs(con_val)) > DEFAULT_CON_TOL:
                            return "infeasible", None, None
                    else:
                        if -np.min(con_val) > DEFAULT_CON_TOL:
                            return "infeasible", None, None
                except Exception as e:
                    logger.warning(f"Constraint evaluation failed: {e}")
                    return "failed", None, None

            fun = result.fun
            if np.ndim(fun) > 0:
                fun = np.ravel(fun)[0]
            return "optimal", x_sol, float(fun)

        except Exception as e:
            logger.warning(f"Node NLP solve failed: {e}")
            return "failed", None, None

    def _solve_node_ipopt(
        self,
        obj_func: Callable,
        obj_grad: Callable,
        x0: np.ndarray,
        bounds: List[Tuple[float | None, float | None]],
        cons: List[Dict],
        maxiter: int,
        ftol: float,
        nlp_options: Dict[str, object] | None,
    ) -> Tuple[NLPOutcome, np.ndarray | None, float | None]:
        """Solve a single B&B node NLP relaxation using cyipopt (IPOPT)."""
        try:
            import cyipopt
        except ImportError as exc:
            raise ImportError(
                "IPOPT node solver requires 'cyipopt' to be installed. "
                "Install with: pip install cyipopt"
            ) from exc

        from ..ipopt_backend import _IpoptProblem

        n = len(x0)
        lb = np.array(
            [-1e20 if lo is None else float(lo) for lo, _ in bounds], dtype=float
        )
        ub = np.array(
            [1e20 if hi is None else float(hi) for _, hi in bounds], dtype=float
        )

        eq_cons = [c for c in cons if c["type"] == "eq"]
        ineq_cons = [c for c in cons if c["type"] != "eq"]
        ordered_cons = eq_cons + ineq_cons

        dims = [int(np.atleast_1d(c["fun"](x0)).size) for c in ordered_cons]
        n_eq = sum(dims[: len(eq_cons)])
        n_ineq = sum(dims[len(eq_cons) :])
        m = n_eq + n_ineq

        if m > 0:
            def con_func(x):
                return np.concatenate([np.atleast_1d(c["fun"](x)) for c in ordered_cons])

            def con_jac(x):
                rows = []
                for c in ordered_cons:
                    j = np.asarray(c["jac"](x), dtype=float)
                    if j.ndim == 1:
                        j = j.reshape(1, -1)
                    rows.append(j)
                return np.vstack(rows)
        else:
            def con_func(_x):
                return np.array([])

            def con_jac(_x):
                return np.zeros((0, n))

        cl = np.zeros(m, dtype=float)
        cu = (
            np.concatenate([np.zeros(n_eq), np.full(n_ineq, 1e20)])
            if m > 0
            else np.array([])
        )

        try:
            nlp = cyipopt.Problem(
                n=n,
                m=m,
                problem_obj=_IpoptProblem(obj_func, obj_grad, con_func, con_jac),
                lb=lb,
                ub=ub,
                cl=cl,
                cu=cu,
            )
            nlp.add_option("print_level", 0)
            nlp.add_option("max_iter", maxiter)
            nlp.add_option("tol", ftol)
            if nlp_options:
                for k, v in nlp_options.items():
                    try:
                        nlp.add_option(k, v)
                    except Exception:
                        pass

            x_sol, info = nlp.solve(x0)
            status_code = info.get("status", -100)
            if status_code == 2:  # Infeasible_Problem_Detected
                return "infeasible", None, None
            if status_code not in (0, 1, 6):
                return "failed", None, None

            x_sol = np.asarray(x_sol, dtype=float)
            val = obj_func(x_sol)
            fun = float(val.item()) if hasattr(val, "item") else float(np.ravel(val)[0])
            return "optimal", x_sol, fun
        except Exception as e:
            logger.warning(f"IPOPT node NLP solve failed: {e}")
            return "failed", None, None

    @staticmethod
    def _affine_cons_infeasible(
        cons: List[Dict],
        var_bounds: Dict[int, Tuple[float, float]],
        tol: float = 1e-7,
    ) -> bool:
        """Fast interval bound check on affine constraints A x + b >= 0 (or == 0)."""
        for con in cons:
            A = con.get("_affine_A")
            b = con.get("_affine_b")
            if A is None or b is None:
                continue
            is_eq = con["type"] == "eq"
            n_rows, n_cols = A.shape
            for i in range(n_rows):
                row = A[i]
                hi_sum = float(b[i])
                lo_sum = float(b[i])
                hi_finite = True
                lo_finite = True
                for j in range(n_cols):
                    a = float(row[j])
                    if abs(a) < 1e-15:
                        continue
                    lb, ub = var_bounds.get(j, (float("-inf"), float("inf")))
                    if a > 0:
                        if np.isfinite(ub):
                            hi_sum += a * ub
                        else:
                            hi_finite = False
                        if np.isfinite(lb):
                            lo_sum += a * lb
                        else:
                            lo_finite = False
                    else:
                        if np.isfinite(lb):
                            hi_sum += a * lb
                        else:
                            hi_finite = False
                        if np.isfinite(ub):
                            lo_sum += a * ub
                        else:
                            lo_finite = False
                if hi_finite and hi_sum < -tol:
                    return True
                if is_eq and lo_finite and lo_sum > tol:
                    return True
        return False

    @staticmethod
    def _phase1_feasibility_check(
        x0: np.ndarray,
        bounds: List[Tuple[float | None, float | None]],
        cons: List[Dict],
    ) -> Tuple[np.ndarray | None, float]:
        """Minimize sum of squared constraint violations over box bounds via L-BFGS-B.

        Returns (best_x, max_constraint_violation).
        """
        if not cons:
            return x0, 0.0

        def viol_obj_and_grad(x: np.ndarray):
            x_arr = np.asarray(x, dtype=float)
            total = 0.0
            g = np.zeros_like(x_arr)
            for con in cons:
                val = np.atleast_1d(np.asarray(con["fun"](x_arr), dtype=float))
                jac = np.asarray(con["jac"](x_arr), dtype=float)
                if jac.ndim == 1:
                    jac = jac.reshape(1, -1)
                if con["type"] == "eq":
                    total += float(np.dot(val, val))
                    g += 2.0 * (val @ jac)
                else:
                    neg = np.minimum(val, 0.0)
                    if np.any(neg < 0.0):
                        total += float(np.dot(neg, neg))
                        g += 2.0 * (neg @ jac)
            return total, g

        def max_viol(x: np.ndarray) -> float:
            mv = 0.0
            for con in cons:
                val = np.atleast_1d(np.asarray(con["fun"](x), dtype=float))
                if con["type"] == "eq":
                    mv = max(mv, float(np.max(np.abs(val))))
                else:
                    mv = max(mv, float(-np.min(val)))
            return mv

        # Start from box midpoint where bounded
        x_start = np.asarray(x0, dtype=float).copy()
        for i, (lo, hi) in enumerate(bounds):
            if lo is not None and hi is not None:
                x_start[i] = 0.5 * (lo + hi)
            elif lo is not None:
                x_start[i] = max(x_start[i], lo)
            elif hi is not None:
                x_start[i] = min(x_start[i], hi)

        try:
            res = minimize(
                viol_obj_and_grad,
                x_start,
                method="L-BFGS-B",
                jac=True,
                bounds=bounds,
                options={"maxiter": 60, "ftol": 1e-12},
            )
            x_best = np.asarray(res.x, dtype=float)
            return x_best, max_viol(x_best)
        except Exception:
            return None, float("inf")

    @staticmethod
    def _build_result(
        x_sol: np.ndarray,
        status: SolverStatus,
        solver_name: str,
        solve_time: float,
        setup_time: float,
        stats: BBStats,
        incumbent_obj: float | None,
    ) -> SolverResult:
        solver_stats = SolverStats(
            solver_name=solver_name,
            solve_time=solve_time,
            setup_time=setup_time,
            num_iters=stats.nodes_explored,
        )
        return SolverResult(
            x=x_sol,
            status=status,
            stats=solver_stats,
            raw_result={
                "bb_stats": stats,
                "incumbent_obj": incumbent_obj,
                "best_bound": stats.best_bound,
                "gap": stats.gap,
            },
        )

    def _parse_enum(self, value, enum_class, option_name: str):
        """Parse an enum value from string or enum instance."""
        if isinstance(value, enum_class):
            return value
        if isinstance(value, str):
            try:
                return enum_class(value)
            except ValueError:
                pass
            value_upper = value.upper()
            for member in enum_class:
                if member.name == value_upper or member.value.upper() == value_upper:
                    return member
            valid = [m.value for m in enum_class]
            raise ValueError(
                f"Invalid value '{value}' for {option_name}. Valid options: {valid}"
            )
        raise ValueError(
            f"Invalid type for {option_name}: expected string or {enum_class.__name__}, "
            f"got {type(value).__name__}"
        )
