"""
Branching Variable Selection Strategies

This module implements different strategies for selecting which variable
to branch on in the branch-and-bound tree.

Strategies:
- MOST_FRACTIONAL: Branch on the most fractional variable (simple, fast)
- PSEUDOCOST: Use historical bound improvements to estimate branching impact
- STRONG: Solve child NLPs to estimate actual improvement (expensive but accurate)
- RELIABILITY: Use strong branching until pseudocosts become reliable

Note: Discrete set constraints (x ^ [values]) are now reformulated to
binary indicator variables during Problem construction. These are handled
with standard integer branching strategies.
"""

from __future__ import annotations

import logging
from typing import Callable, Dict, List, Tuple

import autograd.numpy as np
from scipy.optimize import minimize

from .node import BBStats, BranchingStrategy, PseudocostData
from .utils import build_scipy_minimize_options
from ...constants import DEFAULT_BRANCH_FTOL

logger = logging.getLogger(__name__)


def select_branching_variable(
    violations: List[Tuple[int, float]],
    pseudocosts: Dict[int, PseudocostData],
    strategy: BranchingStrategy,
    x: np.ndarray,
    obj: float,
    obj_func: Callable,
    obj_grad: Callable,
    bounds: List[Tuple[float | None, float | None]],
    cons: List[Dict],
    strong_limit: int,
    reliability_limit: int,
    stats: BBStats,
    nlp_method: str = "SLSQP",
    nlp_maxiter: int = 100,
    nlp_ftol: float = DEFAULT_BRANCH_FTOL,
    nlp_options: Dict[str, object] | None = None,
) -> Tuple[int, float]:
    """Select branching variable based on strategy."""
    if strategy == BranchingStrategy.MOST_FRACTIONAL:
        return most_fractional_branching(violations)

    elif strategy == BranchingStrategy.PSEUDOCOST:
        return pseudocost_branching(violations, pseudocosts)

    elif strategy == BranchingStrategy.STRONG:
        # Rank candidates by fractionality before capping at strong_limit
        ordered = sorted(violations, key=lambda iv: _fractionality_score(iv[1]))
        return strong_branching(
            ordered[:strong_limit],
            x,
            obj,
            obj_func,
            obj_grad,
            bounds,
            cons,
            stats,
            nlp_method,
            nlp_maxiter,
            nlp_ftol,
            pseudocosts,
            nlp_options,
        )

    else:  # RELIABILITY
        unreliable = [
            (idx, val)
            for idx, val in violations
            if (
                pseudocosts[idx].down_count < reliability_limit
                or pseudocosts[idx].up_count < reliability_limit
            )
        ]
        if unreliable:
            ordered = sorted(unreliable, key=lambda iv: _fractionality_score(iv[1]))
            candidates = ordered[:strong_limit]
            return strong_branching(
                candidates,
                x,
                obj,
                obj_func,
                obj_grad,
                bounds,
                cons,
                stats,
                nlp_method,
                nlp_maxiter,
                nlp_ftol,
                pseudocosts,
                nlp_options,
            )
        else:
            return pseudocost_branching(violations, pseudocosts)


def most_fractional_branching(
    violations: List[Tuple[int, float]],
) -> Tuple[int, float]:
    """Select the most fractional variable for branching."""
    best_idx = violations[0][0]
    best_val = violations[0][1]
    best_score = _fractionality_score(best_val)

    for idx, val in violations[1:]:
        score = _fractionality_score(val)
        if score < best_score:
            best_idx = idx
            best_val = val
            best_score = score

    return best_idx, best_val


def _fractionality_score(val: float) -> float:
    """Compute fractionality score (lower = more fractional = better to branch).

    Score is |0.5 - |val - round(val)||, so values closest to 0.5 get 0.0.
    """
    return abs(0.5 - abs(val - round(val)))


def _global_average_pseudocosts(
    pseudocosts: Dict[int, PseudocostData],
) -> Tuple[float, float]:
    """Compute global average observed down/up pseudocosts (fallback to 1.0)."""
    down_obs = [pc.down_cost for pc in pseudocosts.values() if pc.down_count > 0]
    up_obs = [pc.up_cost for pc in pseudocosts.values() if pc.up_count > 0]
    avg_down = float(np.mean(down_obs)) if down_obs else 1.0
    avg_up = float(np.mean(up_obs)) if up_obs else 1.0
    return avg_down, avg_up


def pseudocost_branching(
    violations: List[Tuple[int, float]],
    pseudocosts: Dict[int, PseudocostData],
) -> Tuple[int, float]:
    """Select variable with best pseudocost score (using observed average for unseen vars)."""
    avg_down, avg_up = _global_average_pseudocosts(pseudocosts)

    best_idx = violations[0][0]
    best_val = violations[0][1]
    best_score = float("-inf")

    for idx, val in violations:
        pc = pseudocosts[idx]
        d_cost = pc.down_cost if pc.down_count > 0 else avg_down
        u_cost = pc.up_cost if pc.up_count > 0 else avg_up

        down_dist = val - float(np.floor(val))
        up_dist = float(np.ceil(val)) - val

        down_score = d_cost * down_dist
        up_score = u_cost * up_dist
        # Product-like robust score (Achterberg): favors balanced high improvements on both sides
        score = min(down_score, up_score) + 0.1 * max(down_score, up_score)

        if score > best_score:
            best_idx = idx
            best_val = val
            best_score = score

    return best_idx, best_val


def strong_branching(
    candidates: List[Tuple[int, float]],
    x: np.ndarray,
    obj: float,
    obj_func: Callable,
    obj_grad: Callable,
    bounds: List[Tuple[float | None, float | None]],
    cons: List[Dict],
    stats: BBStats,
    nlp_method: str = "SLSQP",
    nlp_maxiter: int = 100,
    nlp_ftol: float = DEFAULT_BRANCH_FTOL,
    pseudocosts: Dict[int, PseudocostData] | None = None,
    nlp_options: Dict[str, object] | None = None,
) -> Tuple[int, float]:
    """
    Evaluate candidates by solving child NLPs and update pseudocosts.

    Uses reduced iteration limits for strong branching NLPs since we only need
    approximate objective improvements, not fully converged solutions.
    """
    from ..scipy_backend import ScipyBackend

    # For IPOPT or unsupported scipy methods inside strong branching, fall back to SLSQP
    sb_method = nlp_method if nlp_method in ScipyBackend.SUPPORTED_METHODS else "SLSQP"
    min_opts = build_scipy_minimize_options(sb_method, nlp_maxiter, nlp_ftol, nlp_options)

    best_idx = candidates[0][0]
    best_val = candidates[0][1]
    best_score = float("-inf")

    for idx, val in candidates:
        current_lb, current_ub = bounds[idx]
        fl = float(np.floor(val))
        ce = float(np.ceil(val))

        down_bounds = list(bounds)
        down_bounds[idx] = (current_lb, fl if current_ub is None else min(current_ub, fl))
        x0_down = x.copy()
        x0_down[idx] = fl

        up_bounds = list(bounds)
        up_bounds[idx] = (ce if current_lb is None else max(current_lb, ce), current_ub)
        x0_up = x.copy()
        x0_up[idx] = ce

        # Solve down branch
        down_obj = float("inf")
        if down_bounds[idx][0] is None or down_bounds[idx][0] <= down_bounds[idx][1] + 1e-9:
            try:
                minimize_kwargs = {
                    "method": sb_method,
                    "bounds": down_bounds,
                    "constraints": cons,
                    "options": dict(min_opts),
                }
                if sb_method in ScipyBackend.GRADIENT_METHODS:
                    minimize_kwargs["jac"] = obj_grad
                res_down = minimize(obj_func, x0_down, **minimize_kwargs)
                down_obj = float(np.ravel(res_down.fun)[0]) if res_down.success else float("inf")
            except Exception as e:
                logger.debug(f"Strong branching down-solve failed: {e}")
            stats.strong_branch_calls += 1

        # Solve up branch
        up_obj = float("inf")
        if up_bounds[idx][1] is None or up_bounds[idx][0] <= up_bounds[idx][1] + 1e-9:
            try:
                minimize_kwargs = {
                    "method": sb_method,
                    "bounds": up_bounds,
                    "constraints": cons,
                    "options": dict(min_opts),
                }
                if sb_method in ScipyBackend.GRADIENT_METHODS:
                    minimize_kwargs["jac"] = obj_grad
                res_up = minimize(obj_func, x0_up, **minimize_kwargs)
                up_obj = float(np.ravel(res_up.fun)[0]) if res_up.success else float("inf")
            except Exception as e:
                logger.debug(f"Strong branching up-solve failed: {e}")
            stats.strong_branch_calls += 1

        down_imp = max(0.0, down_obj - obj) if np.isfinite(down_obj) else 0.0
        up_imp = max(0.0, up_obj - obj) if np.isfinite(up_obj) else 0.0

        score = min(down_imp, up_imp) + 0.1 * max(down_imp, up_imp)

        # Update pseudocosts from strong branching results
        if pseudocosts is not None and idx in pseudocosts:
            pc = pseudocosts[idx]
            if np.isfinite(down_obj):
                pc.update(-1, down_imp, val - fl)
            if np.isfinite(up_obj):
                pc.update(+1, up_imp, ce - val)

        if score > best_score:
            best_idx = idx
            best_val = val
            best_score = score

    return best_idx, best_val
