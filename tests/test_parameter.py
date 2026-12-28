import numpy as np
import pytest

import nvxpy as nvx
from nvxpy.compiler import compile_expression, compile_to_function
from nvxpy.constants import Curvature as C, Sign as S


class TestParameterBasics:
    def test_construction_and_shape(self):
        p_default = nvx.Parameter()
        assert p_default.shape == (1,)
        assert p_default.size == 1
        assert p_default.value is None

        p_scalar = nvx.Parameter(value=3.5)
        assert p_scalar.shape == ()
        assert np.isclose(p_scalar.value, 3.5)

        p_vec = nvx.Parameter((3,), value=[1, 2, 3], name="v")
        assert p_vec.shape == (3,)
        assert p_vec.name == "v"
        assert np.allclose(p_vec.value, [1.0, 2.0, 3.0])

        p_int_shape = nvx.Parameter(4, value=[0, 1, 2, 3])
        assert p_int_shape.shape == (4,)

        p_mat = nvx.Parameter(value=np.eye(2))
        assert p_mat.shape == (2, 2)

        with pytest.raises(ValueError, match="Cannot assign value"):
            p_vec.value = [1.0, 2.0]

        with pytest.raises(ValueError, match="both positive and negative"):
            nvx.Parameter(pos=True, neg=True)

    def test_sign_validation_and_curvature(self):
        x = nvx.Variable((2,), name="x_p")
        p_pos = nvx.Parameter(value=2.0, pos=True)
        p_neg = nvx.Parameter(value=-2.0, neg=True)
        p_unk = nvx.Parameter(value=2.0)

        assert p_pos.curvature == C.CONSTANT
        assert p_pos.sign == S.NONNEG
        assert p_neg.sign == S.NONPOS
        assert p_unk.sign == S.UNKNOWN

        # Curvature uses static declared sign, not runtime value
        assert (p_pos * nvx.norm(x)).curvature == C.CONVEX
        assert (p_neg * nvx.norm(x)).curvature == C.CONCAVE
        assert (p_unk * nvx.norm(x)).curvature == C.UNKNOWN
        assert (p_unk * x).curvature == C.AFFINE
        assert (x**p_pos).curvature == C.UNKNOWN

        # Value setter enforces declared sign
        p_pos.value = 0.0
        assert np.isclose(p_pos.value, 0.0)
        with pytest.raises(ValueError, match="pos=True"):
            p_pos.value = -0.1

        with pytest.raises(ValueError, match="neg=True"):
            p_neg.value = 0.5

        with pytest.raises(ValueError, match="pos=True"):
            nvx.Parameter((2,), value=[1.0, -1.0], pos=True)

    def test_compilers_read_live_parameter_value(self):
        x = nvx.Variable((2,), name="x_c")
        a = nvx.Parameter((2,), value=[1.0, 2.0])
        s = nvx.Parameter(value=3.0)
        expr = s * nvx.sum((x - a) ** 2)

        interp_fn = compile_expression(expr)
        codegen_fn = compile_to_function(expr)

        x_val = np.array([2.0, 4.0])
        assert np.isclose(interp_fn({"x_c": x_val}), 3.0 * (1.0 + 4.0))
        assert np.isclose(codegen_fn({"x_c": x_val}), 3.0 * (1.0 + 4.0))

        # Mutate parameters without recompiling
        a.value = [0.0, 0.0]
        s.value = 2.0
        assert np.isclose(interp_fn({"x_c": x_val}), 2.0 * (4.0 + 16.0))
        assert np.isclose(codegen_fn({"x_c": x_val}), 2.0 * (4.0 + 16.0))


class TestParameterProblems:
    @pytest.mark.parametrize("compile_flag", [False, True])
    def test_repeated_solve_with_updated_target_and_bounds(self, compile_flag):
        x = nvx.Variable((2,), name="x_rep")
        target = nvx.Parameter((2,), value=[3.0, 4.0])
        ub = nvx.Parameter((2,), value=[2.0, 5.0])

        prob = nvx.Problem(
            nvx.Minimize(nvx.norm(x - target) ** 2),
            [x >= 0, x <= ub],
            compile=compile_flag,
        )
        assert prob.is_convex is True

        res1 = prob.solve(solver=nvx.SLSQP)
        assert res1.status == nvx.SolverStatus.OPTIMAL
        assert np.allclose(x.value, [2.0, 4.0], atol=1e-4)

        # Update target & upper bound and re-solve the exact same Problem
        target.value = [1.5, 6.0]
        ub.value = [5.0, 3.0]
        res2 = prob.solve(solver=nvx.SLSQP)
        assert res2.status == nvx.SolverStatus.OPTIMAL
        assert np.allclose(x.value, [1.5, 3.0], atol=1e-4)

    def test_unassigned_parameter_raises_on_solve(self):
        x = nvx.Variable((2,), name="x_uninit")
        p = nvx.Parameter((2,))
        prob = nvx.Problem(nvx.Minimize(nvx.norm(x - p) ** 2), compile=True)

        with pytest.raises(ValueError, match="has no value assigned"):
            prob.solve()

        p.value = [1.0, -2.0]
        res = prob.solve()
        assert res.status == nvx.SolverStatus.OPTIMAL
        assert np.allclose(x.value, [1.0, -2.0], atol=1e-4)

    def test_parameter_in_milp_and_minlp_bnb(self):
        # Pure MILP with parameterized budget (uses HiGHS fast-path)
        w = nvx.Variable((3,), binary=True, name="w_param")
        budget = nvx.Parameter(value=3.0)
        weights = np.array([1.0, 2.0, 3.0])
        values = np.array([2.0, 5.0, 6.0])

        milp = nvx.Problem(
            nvx.Maximize(values @ w),
            [weights @ w <= budget],
            compile=True,
        )
        res1 = milp.solve(solver=nvx.BNB)
        assert res1.status == nvx.SolverStatus.OPTIMAL
        assert np.isclose(values @ w.value, 7.0, atol=1e-4)  # items 0+1

        budget.value = 5.0
        res2 = milp.solve(solver=nvx.BNB)
        assert res2.status == nvx.SolverStatus.OPTIMAL
        assert np.isclose(values @ w.value, 11.0, atol=1e-4)  # items 1+2

        # Convex MINLP with parameterized target
        xc = nvx.Variable((1,), name="xc_p")
        yi = nvx.Variable((1,), integer=True, name="yi_p")
        t = nvx.Parameter((2,), value=[1.2, 2.7])
        minlp = nvx.Problem(
            nvx.Minimize((xc - t[0]) ** 2 + (yi - t[1]) ** 2),
            [xc >= 0, xc <= 5, yi >= 0, yi <= 5],
            compile=True,
        )
        res3 = minlp.solve(solver=nvx.BNB, solver_options={"bb_assume_convex": "auto"})
        assert res3.status == nvx.SolverStatus.OPTIMAL
        assert np.isclose(xc.value[0], 1.2, atol=1e-2)
        assert np.isclose(yi.value[0], 3.0, atol=1e-2)

        t.value = [3.4, 0.8]
        res4 = minlp.solve(solver=nvx.BNB, solver_options={"bb_assume_convex": "auto"})
        assert res4.status == nvx.SolverStatus.OPTIMAL
        assert np.isclose(xc.value[0], 3.4, atol=1e-2)
        assert np.isclose(yi.value[0], 1.0, atol=1e-2)
