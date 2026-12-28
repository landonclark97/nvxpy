"""Tests for the Branch-and-Bound MINLP solver."""

import autograd.numpy as np
import nvxpy as nvx
from nvxpy.variable import Variable
from nvxpy.problem import Problem, Minimize


def test_bnb_simple_integer():
    """Test B&B with simple integer variable."""
    nvx.reset_variable_ids()
    x = Variable(integer=True, name="x")
    x.value = np.array([0.0])

    # Minimize (x - 2.7)^2, should get x = 3
    prob = Problem(Minimize((x - 2.7) ** 2), [x >= 0, x <= 10])
    result = prob.solve(solver=nvx.BNB)

    assert result.status == nvx.SolverStatus.OPTIMAL
    assert np.isclose(x.value, 3.0, atol=0.1)


def test_bnb_multiple_integers():
    """Test B&B with multiple integer variables."""
    nvx.reset_variable_ids()
    x = Variable(integer=True, name="x")
    y = Variable(integer=True, name="y")
    x.value = np.array([0.0])
    y.value = np.array([0.0])

    # Minimize (x - 1.5)^2 + (y - 2.5)^2
    prob = Problem(
        Minimize((x - 1.5) ** 2 + (y - 2.5) ** 2), [x >= 0, y >= 0, x <= 5, y <= 5]
    )
    result = prob.solve(solver=nvx.BNB)

    assert result.status == nvx.SolverStatus.OPTIMAL
    # x should be 1 or 2, y should be 2 or 3
    assert np.isclose(x.value, 1.0, atol=0.1) or np.isclose(x.value, 2.0, atol=0.1)
    assert np.isclose(y.value, 2.0, atol=0.1) or np.isclose(y.value, 3.0, atol=0.1)


def test_bnb_with_array_bounds():
    """Test B&B extracts elementwise NumPy array bounds."""
    nvx.reset_variable_ids()
    x = Variable(shape=(2,), integer=True, name="x")
    x.value = np.array([0.0, 0.0])

    objective = Minimize((x[0] - 3) ** 2 + (x[1] + 3) ** 2)

    lower = np.array([-1.0, -2.0])
    upper = np.array([1.0, 2.0])
    problem = Problem(objective, [x >= lower, x <= upper])
    result = problem.solve(solver=nvx.BNB)

    assert result.status == nvx.SolverStatus.OPTIMAL
    assert np.allclose(x.value, np.array([1.0, -2.0]), atol=0.1)


def test_bnb_depth_first():
    """Test B&B with depth-first node selection."""
    nvx.reset_variable_ids()
    x = Variable(integer=True, name="x")
    x.value = np.array([0.0])

    prob = Problem(Minimize((x - 5) ** 2), [x >= 0, x <= 10])
    result = prob.solve(
        solver=nvx.BNB, solver_options={"bb_node_selection": "depth_first"}
    )

    assert result.status == nvx.SolverStatus.OPTIMAL
    assert np.isclose(x.value, 5.0, atol=0.1)


def test_bnb_hybrid():
    """Test B&B with hybrid node selection."""
    nvx.reset_variable_ids()
    x = Variable(integer=True, name="x")
    x.value = np.array([0.0])

    prob = Problem(Minimize((x - 5) ** 2), [x >= 0, x <= 10])
    result = prob.solve(solver=nvx.BNB, solver_options={"bb_node_selection": "hybrid"})

    assert result.status == nvx.SolverStatus.OPTIMAL
    assert np.isclose(x.value, 5.0, atol=0.1)


def test_bnb_pseudocost_branching():
    """Test B&B with pseudocost branching."""
    nvx.reset_variable_ids()
    x = Variable(integer=True, name="x")
    y = Variable(integer=True, name="y")
    x.value = np.array([0.0])
    y.value = np.array([0.0])

    prob = Problem(
        Minimize((x - 3) ** 2 + (y - 4) ** 2), [x >= 0, y >= 0, x <= 10, y <= 10]
    )
    result = prob.solve(solver=nvx.BNB, solver_options={"bb_branching": "pseudocost"})

    assert result.status == nvx.SolverStatus.OPTIMAL


def test_bnb_strong_branching():
    """Test B&B with strong branching."""
    nvx.reset_variable_ids()
    x = Variable(integer=True, name="x")
    x.value = np.array([0.0])

    prob = Problem(Minimize((x - 3) ** 2), [x >= 0, x <= 10])
    result = prob.solve(
        solver=nvx.BNB, solver_options={"bb_branching": "strong", "bb_strong_branch_limit": 2}
    )

    assert result.status == nvx.SolverStatus.OPTIMAL
    assert np.isclose(x.value, 3.0, atol=0.1)


def test_bnb_reliability_branching():
    """Test B&B with reliability branching."""
    nvx.reset_variable_ids()
    x = Variable(integer=True, name="x")
    x.value = np.array([0.0])

    prob = Problem(Minimize((x - 3) ** 2), [x >= 0, x <= 10])
    result = prob.solve(
        solver=nvx.BNB,
        solver_options={"bb_branching": "reliability", "bb_reliability_limit": 2},
    )

    assert result.status == nvx.SolverStatus.OPTIMAL


def test_bnb_with_heuristics():
    """Test B&B with heuristics enabled."""
    nvx.reset_variable_ids()
    x = Variable(integer=True, name="x")
    y = Variable(integer=True, name="y")
    x.value = np.array([0.0])
    y.value = np.array([0.0])

    prob = Problem(Minimize((x - 5) ** 2 + (y - 5) ** 2), [x >= 0, y >= 0, x + y <= 15])
    result = prob.solve(solver=nvx.BNB, solver_options={"bb_use_heuristics": True})

    assert result.status == nvx.SolverStatus.OPTIMAL


def test_bnb_with_oa_cuts():
    """Test B&B with outer approximation cuts."""
    nvx.reset_variable_ids()
    x = Variable(integer=True, name="x")
    x.value = np.array([0.0])

    prob = Problem(Minimize((x - 3) ** 2), [x >= 0, x <= 10])
    result = prob.solve(solver=nvx.BNB, solver_options={"bb_use_oa_cuts": True})

    assert result.status == nvx.SolverStatus.OPTIMAL


def test_bnb_verbose():
    """Test B&B with verbose output."""
    nvx.reset_variable_ids()
    x = Variable(integer=True, name="x")
    x.value = np.array([0.0])

    prob = Problem(Minimize((x - 3) ** 2), [x >= 0, x <= 5])
    result = prob.solve(solver=nvx.BNB, solver_options={"verbose": True})

    assert result.status == nvx.SolverStatus.OPTIMAL


def test_bnb_max_nodes():
    """Test B&B with max_nodes limit."""
    nvx.reset_variable_ids()
    x = Variable(integer=True, name="x")
    y = Variable(integer=True, name="y")
    x.value = np.array([0.0])
    y.value = np.array([0.0])

    prob = Problem(
        Minimize((x - 50) ** 2 + (y - 50) ** 2), [x >= 0, y >= 0, x <= 100, y <= 100]
    )
    result = prob.solve(solver=nvx.BNB, solver_options={"bb_max_nodes": 5})

    # May not be optimal due to node limit
    assert result.status in [nvx.SolverStatus.OPTIMAL, nvx.SolverStatus.SUBOPTIMAL]


def test_bnb_gap_tolerance():
    """Test B&B with custom gap tolerance."""
    nvx.reset_variable_ids()
    x = Variable(integer=True, name="x")
    x.value = np.array([0.0])

    prob = Problem(Minimize((x - 3) ** 2), [x >= 0, x <= 10])
    result = prob.solve(solver=nvx.BNB, solver_options={"bb_rel_gap": 0.1, "bb_abs_gap": 1.0})

    assert result.status == nvx.SolverStatus.OPTIMAL


def test_bnb_with_continuous_vars():
    """Test B&B with mixed integer and continuous variables."""
    nvx.reset_variable_ids()
    x = Variable(integer=True, name="x")
    y = Variable(name="y")  # continuous
    x.value = np.array([0.0])
    y.value = np.array([0.0])

    # Minimize (x - 2.5)^2 + (y - 1.7)^2
    prob = Problem(
        Minimize((x - 2.5) ** 2 + (y - 1.7) ** 2), [x >= 0, y >= 0, x <= 5, y <= 5]
    )
    result = prob.solve(solver=nvx.BNB)

    assert result.status == nvx.SolverStatus.OPTIMAL
    # x should be 2 or 3, y should be close to 1.7
    assert np.isclose(x.value, 2.0, atol=0.1) or np.isclose(x.value, 3.0, atol=0.1)
    assert np.isclose(y.value, 1.7, atol=0.1)


def test_bnb_with_constraints():
    """Test B&B with additional constraints."""
    nvx.reset_variable_ids()
    x = Variable(integer=True, name="x")
    y = Variable(integer=True, name="y")
    x.value = np.array([0.0])
    y.value = np.array([0.0])

    # Minimize x + y subject to x + y >= 5
    prob = Problem(Minimize(x + y), [x >= 0, y >= 0, x + y >= 5])
    result = prob.solve(solver=nvx.BNB)

    assert result.status == nvx.SolverStatus.OPTIMAL
    assert x.value + y.value >= 5 - 0.01


def test_bnb_compile():
    """Test B&B with expression compilation."""
    nvx.reset_variable_ids()
    x = Variable(integer=True, name="x")
    x.value = np.array([0.0])

    prob = Problem(Minimize((x - 3) ** 2), [x >= 0, x <= 10], compile=True)
    result = prob.solve(solver=nvx.BNB)

    assert result.status == nvx.SolverStatus.OPTIMAL
    assert np.isclose(x.value, 3.0, atol=0.1)


def test_bnb_discrete_binary():
    """Test B&B with binary-like discrete constraint."""
    nvx.reset_variable_ids()
    x = Variable(integer=True, name="x")
    x.value = np.array([0.0])

    # x in {0, 1} - binary
    prob = Problem(Minimize((x - 0.7) ** 2), [x ^ [0, 1]])
    result = prob.solve(solver=nvx.BNB)

    assert result.status == nvx.SolverStatus.OPTIMAL
    assert np.isclose(x.value, 1.0, atol=0.1).all()


def test_bnb_nonlinear_constraint():
    """Test B&B with nonlinear constraints."""
    nvx.reset_variable_ids()
    x = Variable(integer=True, name="x")
    y = Variable(name="y")
    x.value = np.array([1.0])
    y.value = np.array([1.0])

    # Minimize x + y subject to x^2 + y^2 <= 10
    prob = Problem(Minimize(x + y), [x >= 0, y >= 0, x**2 + y**2 <= 10])
    result = prob.solve(solver=nvx.BNB)

    assert result.status == nvx.SolverStatus.OPTIMAL
    assert x.value**2 + y.value**2 <= 10 + 0.1


def test_bnb_time_limit():
    """Test B&B with time limit."""
    nvx.reset_variable_ids()
    x = Variable(integer=True, name="x")
    y = Variable(integer=True, name="y")
    x.value = np.array([0.0])
    y.value = np.array([0.0])

    prob = Problem(
        Minimize((x - 50) ** 2 + (y - 50) ** 2), [x >= 0, y >= 0, x <= 100, y <= 100]
    )
    result = prob.solve(
        solver=nvx.BNB,
        solver_options={"bb_max_time": 0.5},  # 0.5 second limit
    )

    # Should complete (may or may not be optimal)
    assert result.status in [nvx.SolverStatus.OPTIMAL, nvx.SolverStatus.SUBOPTIMAL]


def test_bnb_int_tolerance():
    """Test B&B with custom integer tolerance."""
    nvx.reset_variable_ids()
    x = Variable(integer=True, name="x")
    x.value = np.array([0.0])

    prob = Problem(Minimize((x - 3) ** 2), [x >= 0, x <= 10])
    result = prob.solve(solver=nvx.BNB, solver_options={"bb_int_tol": 0.01})

    assert result.status == nvx.SolverStatus.OPTIMAL


def test_bnb_nlp_method():
    """Test B&B with different NLP solver method."""
    nvx.reset_variable_ids()
    x = Variable(integer=True, name="x")
    x.value = np.array([0.0])

    # Use COBYLA which supports constraints (derivative-free)
    prob = Problem(Minimize((x - 3) ** 2), [x >= 0, x <= 10])
    result = prob.solve(solver=nvx.BNB, solver_options={"nlp_method": "COBYLA"})

    assert result.status == nvx.SolverStatus.OPTIMAL


def test_bnb_result_stats():
    """Test that B&B returns useful stats."""
    nvx.reset_variable_ids()
    x = Variable(integer=True, name="x")
    x.value = np.array([0.0])

    prob = Problem(Minimize((x - 3) ** 2), [x >= 0, x <= 10])
    result = prob.solve(solver=nvx.BNB)

    assert result.status == nvx.SolverStatus.OPTIMAL
    assert result.stats is not None
    assert "B&B" in result.stats.solver_name


def test_bnb_verbose_with_discrete():
    """Test B&B verbose output with discrete constraints."""
    nvx.reset_variable_ids()
    x = Variable(integer=True, name="x")
    x.value = np.array([0.0])

    prob = Problem(Minimize((x - 5) ** 2), [x ^ [1, 3, 5, 7, 9]])
    result = prob.solve(solver=nvx.BNB, solver_options={"verbose": True})

    assert result.status == nvx.SolverStatus.OPTIMAL
    assert np.isclose(x.value.item(), 5.0, atol=0.1)


def test_bnb_verbose_with_time_limit():
    """Test B&B verbose output when time limit is hit."""
    nvx.reset_variable_ids()
    x = Variable(integer=True, name="x")
    y = Variable(integer=True, name="y")
    x.value = np.array([0.0])
    y.value = np.array([0.0])

    prob = Problem(
        Minimize((x - 50) ** 2 + (y - 50) ** 2), [x >= 0, y >= 0, x <= 100, y <= 100]
    )
    result = prob.solve(
        solver=nvx.BNB, solver_options={"bb_verbose": True, "bb_max_time": 0.01}
    )

    # Just verify it doesn't crash
    assert result.status in [nvx.SolverStatus.OPTIMAL, nvx.SolverStatus.SUBOPTIMAL]


def test_bnb_verbose_with_node_limit():
    """Test B&B verbose output when node limit is hit."""
    nvx.reset_variable_ids()
    x = Variable(integer=True, name="x")
    y = Variable(integer=True, name="y")
    x.value = np.array([0.0])
    y.value = np.array([0.0])

    prob = Problem(
        Minimize((x - 50) ** 2 + (y - 50) ** 2), [x >= 0, y >= 0, x <= 100, y <= 100]
    )
    result = prob.solve(
        solver=nvx.BNB, solver_options={"bb_verbose": True, "bb_max_nodes": 3}
    )

    assert result.status in [nvx.SolverStatus.OPTIMAL, nvx.SolverStatus.SUBOPTIMAL]


def test_bnb_depth_first_with_more_nodes():
    """Test B&B depth-first with enough nodes to exercise loop."""
    nvx.reset_variable_ids()
    x = Variable(integer=True, name="x")
    y = Variable(integer=True, name="y")
    x.value = np.array([0.0])
    y.value = np.array([0.0])

    prob = Problem(
        Minimize((x - 3) ** 2 + (y - 4) ** 2), [x >= 0, y >= 0, x <= 10, y <= 10]
    )
    result = prob.solve(
        solver=nvx.BNB, solver_options={"bb_node_selection": "depth_first"}
    )

    assert result.status == nvx.SolverStatus.OPTIMAL


def test_bnb_hybrid_with_more_nodes():
    """Test B&B hybrid selection with many nodes to hit best-first branch."""
    nvx.reset_variable_ids()
    x = Variable(integer=True, name="x")
    y = Variable(integer=True, name="y")
    z = Variable(integer=True, name="z")
    x.value = np.array([0.0])
    y.value = np.array([0.0])
    z.value = np.array([0.0])

    prob = Problem(
        Minimize((x - 3) ** 2 + (y - 4) ** 2 + (z - 2) ** 2),
        [x >= 0, y >= 0, z >= 0, x <= 10, y <= 10, z <= 10],
    )
    result = prob.solve(solver=nvx.BNB, solver_options={"bb_node_selection": "hybrid"})

    assert result.status == nvx.SolverStatus.OPTIMAL


def test_bnb_pseudocost_with_discrete():
    """Test B&B pseudocost branching with discrete variables."""
    nvx.reset_variable_ids()
    x = Variable(integer=True, name="x")
    y = Variable(integer=True, name="y")
    x.value = np.array([0.0])
    y.value = np.array([0.0])

    prob = Problem(
        Minimize((x - 3) ** 2 + (y - 4) ** 2),
        [x ^ [1, 2, 3, 4, 5], y ^ [1, 2, 3, 4, 5, 6, 7]],
    )
    result = prob.solve(solver=nvx.BNB, solver_options={"bb_branching": "pseudocost"})

    assert result.status == nvx.SolverStatus.OPTIMAL
    assert np.isclose(x.value, 3.0).all()
    assert np.isclose(y.value, 4.0).all()


def test_bnb_strong_with_discrete():
    """Test B&B strong branching with discrete variables."""
    nvx.reset_variable_ids()
    x = Variable(integer=True, name="x")
    x.value = np.array([0.0])

    prob = Problem(Minimize((x - 3) ** 2), [x ^ [1, 2, 3, 4, 5]])
    result = prob.solve(
        solver=nvx.BNB, solver_options={"bb_branching": "strong", "bb_strong_branch_limit": 3}
    )

    assert result.status == nvx.SolverStatus.OPTIMAL
    assert np.isclose(x.value, 3.0, atol=0.1).all()


def test_bnb_reliability_with_multiple_vars():
    """Test B&B reliability branching with multiple variables."""
    nvx.reset_variable_ids()
    x = Variable(integer=True, name="x")
    y = Variable(integer=True, name="y")
    x.value = np.array([0.0])
    y.value = np.array([0.0])

    prob = Problem(
        Minimize((x - 3) ** 2 + (y - 4) ** 2), [x >= 0, y >= 0, x <= 10, y <= 10]
    )
    result = prob.solve(
        solver=nvx.BNB,
        solver_options={"bb_branching": "reliability", "bb_reliability_limit": 1},
    )

    assert result.status == nvx.SolverStatus.OPTIMAL


def test_bnb_heuristics_with_many_nodes():
    """Test B&B heuristics with enough nodes to trigger mid-solve heuristics."""
    nvx.reset_variable_ids()
    x = Variable(integer=True, name="x")
    y = Variable(integer=True, name="y")
    z = Variable(integer=True, name="z")
    x.value = np.array([5.0])
    y.value = np.array([5.0])
    z.value = np.array([5.0])

    prob = Problem(
        Minimize((x - 3) ** 2 + (y - 4) ** 2 + (z - 2) ** 2),
        [x >= 0, y >= 0, z >= 0, x <= 10, y <= 10, z <= 10, x + y + z <= 15],
    )
    result = prob.solve(
        solver=nvx.BNB, solver_options={"bb_use_heuristics": True, "bb_verbose": True}
    )

    assert result.status == nvx.SolverStatus.OPTIMAL


def test_bnb_oa_cuts_with_constraints():
    """Test B&B with OA cuts and multiple constraints."""
    nvx.reset_variable_ids()
    x = Variable(integer=True, name="x")
    y = Variable(name="y")
    x.value = np.array([1.0])
    y.value = np.array([1.0])

    prob = Problem(
        Minimize((x - 3) ** 2 + (y - 2) ** 2), [x >= 0, y >= 0, x + y <= 6, x <= 5]
    )
    result = prob.solve(solver=nvx.BNB, solver_options={"bb_use_oa_cuts": True})

    assert result.status == nvx.SolverStatus.OPTIMAL


def test_bnb_many_discrete_values():
    """Test B&B with many discrete values to exercise fractionality scoring."""
    nvx.reset_variable_ids()
    x = Variable(integer=True, name="x")
    x.value = np.array([0.0])

    # Many discrete values
    prob = Problem(Minimize((x - 7.3) ** 2), [x ^ [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]])
    result = prob.solve(solver=nvx.BNB)

    assert result.status == nvx.SolverStatus.OPTIMAL
    assert np.isclose(x.value, 7.0, atol=0.1).all()


def test_bnb_gap_early_termination():
    """Test B&B with gap tolerance for early termination."""
    nvx.reset_variable_ids()
    x = Variable(integer=True, name="x")
    y = Variable(integer=True, name="y")
    x.value = np.array([0.0])
    y.value = np.array([0.0])

    prob = Problem(
        Minimize((x - 5) ** 2 + (y - 5) ** 2), [x >= 0, y >= 0, x <= 10, y <= 10]
    )
    result = prob.solve(
        solver=nvx.BNB,
        solver_options={"bb_rel_gap": 0.5, "bb_verbose": True},  # Large gap for early stop
    )

    assert result.status == nvx.SolverStatus.OPTIMAL


def test_bnb_equality_constraint():
    """Test B&B with equality constraint."""
    nvx.reset_variable_ids()
    x = Variable(integer=True, name="x")
    y = Variable(name="y")
    x.value = np.array([2.0])
    y.value = np.array([3.0])

    prob = Problem(Minimize((x - 3) ** 2 + (y - 4) ** 2), [x + y == 7, x >= 0, y >= 0])
    result = prob.solve(solver=nvx.BNB)

    assert result.status == nvx.SolverStatus.OPTIMAL
    assert np.isclose(x.value + y.value, 7.0, atol=0.1)


def test_bnb_infeasible():
    """Test B&B with infeasible problem."""
    nvx.reset_variable_ids()
    x = Variable(integer=True, name="x")
    x.value = np.array([5.0])

    # Infeasible: x >= 10 and x <= 5
    prob = Problem(Minimize(x**2), [x >= 10, x <= 5])
    result = prob.solve(solver=nvx.BNB)

    assert result.status == nvx.SolverStatus.INFEASIBLE


def test_bnb_no_integer_vars():
    """Test B&B falls back to NLP when no integer variables."""
    nvx.reset_variable_ids()
    x = Variable(name="x")  # continuous
    y = Variable(name="y")  # continuous
    x.value = np.array([0.0])
    y.value = np.array([0.0])

    prob = Problem(Minimize((x - 3) ** 2 + (y - 4) ** 2), [x >= 0, y >= 0])
    result = prob.solve(solver=nvx.BNB)

    assert result.status == nvx.SolverStatus.OPTIMAL
    assert np.isclose(x.value, 3.0, atol=0.1)
    assert np.isclose(y.value, 4.0, atol=0.1)


def test_bnb_unconstrained_integer():
    """Test B&B with unconstrained integer optimization."""
    nvx.reset_variable_ids()
    x = Variable(integer=True, name="x")
    x.value = np.array([0.0])

    # Minimize (x - 2.7)^2, unconstrained
    prob = Problem(Minimize((x - 2.7) ** 2))
    result = prob.solve(solver=nvx.BNB)

    assert result.status == nvx.SolverStatus.OPTIMAL
    assert np.isclose(x.value, 3.0, atol=0.1)


def test_bnb_strong_branching_many_vars():
    """Test B&B strong branching with many integer variables."""
    nvx.reset_variable_ids()
    x = Variable(integer=True, name="x")
    y = Variable(integer=True, name="y")
    z = Variable(integer=True, name="z")
    x.value = np.array([0.0])
    y.value = np.array([0.0])
    z.value = np.array([0.0])

    prob = Problem(
        Minimize((x - 2.3) ** 2 + (y - 3.7) ** 2 + (z - 1.2) ** 2),
        [x >= 0, y >= 0, z >= 0, x <= 10, y <= 10, z <= 10],
    )
    result = prob.solve(
        solver=nvx.BNB, solver_options={"bb_branching": "strong", "bb_strong_branch_limit": 5}
    )

    assert result.status == nvx.SolverStatus.OPTIMAL


def test_bnb_reliability_low_limit():
    """Test B&B reliability branching with low limit to force strong branching."""
    nvx.reset_variable_ids()
    x = Variable(integer=True, name="x")
    y = Variable(integer=True, name="y")
    z = Variable(integer=True, name="z")
    x.value = np.array([0.0])
    y.value = np.array([0.0])
    z.value = np.array([0.0])

    prob = Problem(
        Minimize((x - 2) ** 2 + (y - 3) ** 2 + (z - 4) ** 2),
        [x >= 0, y >= 0, z >= 0, x <= 10, y <= 10, z <= 10],
    )
    result = prob.solve(
        solver=nvx.BNB,
        solver_options={"bb_branching": "reliability", "bb_reliability_limit": 1},
    )

    assert result.status == nvx.SolverStatus.OPTIMAL


def test_bnb_with_presolve():
    """Test B&B with presolve enabled."""
    nvx.reset_variable_ids()
    x = Variable(integer=True, name="x")
    x.value = np.array([0.0])

    prob = Problem(Minimize((x - 3) ** 2), [x >= 0, x <= 10])
    result = prob.solve(solver=nvx.BNB, presolve=True)

    assert result.status == nvx.SolverStatus.OPTIMAL
    assert np.isclose(x.value, 3.0, atol=0.1)


def test_bnb_verbose_parameter():
    """Test B&B with verbose parameter in solve()."""
    nvx.reset_variable_ids()
    x = Variable(integer=True, name="x")
    x.value = np.array([0.0])

    prob = Problem(Minimize((x - 3) ** 2), [x >= 0, x <= 5])
    result = prob.solve(solver=nvx.BNB, verbose=True)

    assert result.status == nvx.SolverStatus.OPTIMAL


def test_bnb_strong_branching_actually_executes():
    """Verify strong branching option is actually invoked (not silently ignored)."""
    nvx.reset_variable_ids()
    x = Variable(shape=(3,), integer=True, name="x")
    x.value = np.array([0.0, 0.0, 0.0])

    prob = Problem(
        Minimize((x[0] - 2.4) ** 2 + (x[1] - 3.6) ** 2 + (x[2] - 1.5) ** 2),
        [x >= 0, x <= 6, nvx.sum(x) <= 7],
    )
    result = prob.solve(
        solver=nvx.BNB,
        solver_options={
            "bb_branching": "strong",
            "bb_strong_branch_limit": 3,
            "bb_use_heuristics": False,
        },
    )
    assert result.status == nvx.SolverStatus.OPTIMAL
    assert result.raw_result["bb_stats"].strong_branch_calls > 0


def test_bnb_pseudocost_updates_during_tree_search():
    """Verify pseudocosts are updated from regular child node NLP solves."""
    from nvxpy.solvers.bnb.node import PseudocostData

    pc = PseudocostData()
    pc.update(-1, obj_improvement=2.0, distance=0.5)
    pc.update(+1, obj_improvement=3.0, distance=0.5)
    assert pc.down_count == 1 and np.isclose(pc.down_cost, 4.0)
    assert pc.up_count == 1 and np.isclose(pc.up_cost, 6.0)

    nvx.reset_variable_ids()
    x = Variable(shape=(4,), integer=True, name="x")
    x.value = np.array([1.0, 1.0, 1.0, 1.0])
    prob = Problem(
        Minimize(
            10 * (x[0] - 2.45) ** 2
            + (x[1] - 1.55) ** 2
            + 8 * (x[2] - 3.45) ** 2
            + (x[3] - 0.55) ** 2
        ),
        [x >= 0, x <= 4, nvx.sum(x) <= 7],
    )
    result = prob.solve(
        solver=nvx.BNB,
        solver_options={"bb_branching": "pseudocost", "bb_use_heuristics": False},
    )
    assert result.status == nvx.SolverStatus.OPTIMAL
    assert result.raw_result["bb_stats"].strong_branch_calls == 0


def test_bnb_infeasible_branches_still_certify_optimal():
    """Genuinely infeasible subtrees must not downgrade an exhausted tree to SUBOPTIMAL."""
    nvx.reset_variable_ids()
    x = Variable(shape=(4,), integer=True, name="x")
    x.value = np.array([2.0, 2.0, 2.0, 2.0])
    targets = np.array([3.4, 2.6, 1.4, 2.7])
    prob = Problem(
        Minimize(sum((x[i] - targets[i]) ** 2 for i in range(4))),
        [
            x >= 0,
            x <= 4,
            nvx.sum(x) == 8,
            x[0] ** 2 + x[1] ** 2 <= 10.0,
            x[2] ** 2 + x[3] ** 2 <= 10.0,
        ],
    )
    result = prob.solve(solver=nvx.BNB, solver_options={"bb_use_heuristics": False})
    stats = result.raw_result["bb_stats"]
    assert result.status == nvx.SolverStatus.OPTIMAL
    assert stats.nodes_infeasible > 0
    assert stats.nodes_failed == 0
    assert np.isclose(result.raw_result["incumbent_obj"], 2.57, atol=1e-4)


def test_bnb_outer_approximation_convex_minlp():
    """Outer approximation MILP master + fixed-NLP solves convex MINLP to optimality."""
    nvx.reset_variable_ids()
    x = Variable(shape=(3,), integer=True, name="x")
    y = Variable(name="y")
    x.value = np.array([1.0, 1.0, 1.0])
    y.value = np.array([0.5])
    prob = Problem(
        Minimize((x[0] - 2.4) ** 2 + (x[1] - 1.6) ** 2 + (x[2] - 2.5) ** 2 + (y - 1.2) ** 2),
        [x >= 0, x <= 4, nvx.sum(x ** 2) + y ** 2 <= 12.0, nvx.sum(x) >= 5.0],
    )
    result = prob.solve(solver=nvx.BNB, solver_options={"bb_assume_convex": True})
    stats = result.raw_result["bb_stats"]
    assert result.status == nvx.SolverStatus.OPTIMAL
    assert stats.oa_iterations > 0
    assert stats.cuts_added > 0


def test_bnb_feasibility_pump_smooth_l2():
    """Smooth L2 feasibility pump with affine+OA MILP projection finds feasible incumbent."""
    nvx.reset_variable_ids()
    x = Variable(shape=(4,), integer=True, name="x")
    y = Variable(name="y")
    x.value = np.array([0.0, 0.0, 0.0, 0.0])
    y.value = np.array([0.0])
    prob = Problem(
        Minimize(
            (x[0] - 1.3) ** 2
            + (x[1] - 2.7) ** 2
            + (x[2] - 0.8) ** 2
            + (x[3] - 2.2) ** 2
            + (y - 1.5) ** 2
        ),
        [
            x >= 0,
            x <= 4,
            2 * x[0] + 3 * x[1] + 2 * x[2] + 3 * x[3] == 17,
            x[0] ** 2 + x[1] ** 2 + y ** 2 <= 12.0,
            y >= 0.5,
        ],
    )
    result = prob.solve(
        solver=nvx.BNB,
        solver_options={"fp_max_iterations": 8, "fp_use_oa": True},
    )
    assert result.status == nvx.SolverStatus.OPTIMAL
    assert result.raw_result["bb_stats"].heuristic_solutions >= 1


def test_bnb_cobyla_no_ftol_warnings_and_solver_name():
    """Non-SLSQP nlp_method reports its actual name and emits no Unknown solver options warnings."""
    import warnings

    nvx.reset_variable_ids()
    x = Variable(shape=(2,), integer=True, name="x")
    x.value = np.array([0.0, 0.0])
    prob = Problem(
        Minimize((x[0] - 2.3) ** 2 + (x[1] - 1.7) ** 2),
        [x >= 0, x <= 5, x[0] + x[1] <= 4],
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = prob.solve(solver=nvx.BNB, solver_options={"nlp_method": "COBYLA"})
    assert result.status == nvx.SolverStatus.OPTIMAL
    assert result.stats.solver_name == "B&B(COBYLA)"
    assert not any("ftol" in str(w.message) for w in caught)


def test_bnb_legacy_unprefixed_option_aliases():
    """Unprefixed aliases like max_nodes continue to work alongside bb_max_nodes."""
    nvx.reset_variable_ids()
    x = Variable(shape=(4,), integer=True, name="x")
    x.value = np.zeros(4)
    prob = Problem(
        Minimize(sum((x[i] - 2.5) ** 2 for i in range(4))),
        [x >= 0, x <= 5, nvx.sum(x) <= 9],
    )
    result = prob.solve(
        solver=nvx.BNB,
        solver_options={"max_nodes": 3, "use_heuristics": False},
    )
    assert result.raw_result["bb_stats"].nodes_explored <= 3


def test_bnb_pure_milp_fastpath():
    """Pure linear MIPs are automatically solved to global optimality via HiGHS."""
    nvx.reset_variable_ids()
    x = Variable(shape=(5,), binary=True, name="x")
    x.value = np.zeros(5)
    vals = [10, 6, 14, 7, 3]
    wts = [5, 3, 7, 4, 2]
    prob = Problem(
        nvx.Maximize(sum(vals[i] * x[i] for i in range(5))),
        [sum(wts[i] * x[i] for i in range(5)) <= 15],
    )
    result = prob.solve(solver=nvx.BNB)
    assert result.status == nvx.SolverStatus.OPTIMAL
    assert "HiGHS" in result.stats.solver_name
    assert np.isclose(result.raw_result["incumbent_obj"], -30.0)


def test_bnb_max_nodes_no_incumbent_returns_max_iterations():
    """Hitting max_nodes before finding an incumbent returns MAX_ITERATIONS, not INFEASIBLE."""
    nvx.reset_variable_ids()
    x = Variable(shape=(3,), integer=True, name="x")
    x.value = np.zeros(3)
    prob = Problem(
        Minimize((x[0] - 2.4) ** 2 + (x[1] - 3.6) ** 2 + (x[2] - 1.5) ** 2),
        [x >= 0, x <= 6, nvx.sum(x) <= 7],
    )
    result = prob.solve(
        solver=nvx.BNB,
        solver_options={"bb_max_nodes": 1, "bb_use_heuristics": False},
    )
    assert result.status == nvx.SolverStatus.MAX_ITERATIONS
