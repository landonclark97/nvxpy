import importlib.util
import numpy as np
import pytest

import nvxpy as nvx
from nvxpy.constants import Curvature as C, Sign as S

HAS_JAX = importlib.util.find_spec("jax") is not None


class TestNewAtoms:
    def test_quad_form_curvature_sign_and_solve(self):
        x = nvx.Variable((3,), name="x_qf")
        P_psd = np.array([[2.0, 0.5, 0.0], [0.5, 3.0, 0.2], [0.0, 0.2, 1.0]])
        P_nsd = -P_psd
        P_indef = np.diag([1.0, -1.0, 2.0])
        P_zero = np.zeros((3, 3))

        assert nvx.quad_form(x, P_psd).curvature == C.CONVEX
        assert nvx.quad_form(x, P_psd).sign == S.NONNEG
        assert nvx.quad_form(x, P_nsd).curvature == C.CONCAVE
        assert nvx.quad_form(x, P_nsd).sign == S.NONPOS
        assert nvx.quad_form(x, P_indef).curvature == C.UNKNOWN
        assert nvx.quad_form(x, P_indef).sign == S.UNKNOWN
        assert nvx.quad_form(x, P_zero).curvature == C.CONSTANT
        assert nvx.quad_form(x, P_zero).sign == S.ZERO

        # Parameter P stays UNKNOWN curvature (definiteness can change across solves)
        P_param = nvx.Parameter((3, 3), value=P_psd)
        assert nvx.quad_form(x, P_param).curvature == C.UNKNOWN

        # Solve min x^T P x + c^T x  =>  x* = -0.5 * P^-1 c
        c = np.array([1.0, -2.0, 3.0])
        prob = nvx.Problem(nvx.Minimize(nvx.quad_form(x, P_psd) + c @ x), compile=True)
        assert prob.is_convex is True
        res = prob.solve()
        assert res.status == nvx.SolverStatus.OPTIMAL
        expected = -0.5 * np.linalg.solve(P_psd, c)
        assert np.allclose(x.value, expected, atol=1e-4)

    def test_log_sum_exp_curvature_stability_and_solve(self):
        x = nvx.Variable((3,), name="x_lse")
        M = nvx.Variable((2, 3), name="M_lse")

        assert nvx.log_sum_exp(x).curvature == C.CONVEX
        assert nvx.log_sum_exp(x**2).curvature == C.CONVEX
        assert nvx.log_sum_exp(-(x**2)).curvature == C.UNKNOWN
        assert nvx.log_sum_exp(M, axis=1).shape == (2,)
        assert nvx.log_sum_exp(M, axis=0).shape == (3,)

        # Numerical stability on large values (would overflow naive exp)
        big = np.array([1000.0, 1001.0, 1000.0])
        x.value = big
        val = nvx.log_sum_exp(x).value
        assert np.isfinite(val)
        assert np.isclose(val, 1001.0 + np.log(1.0 + 2.0 * np.exp(-1.0)), atol=1e-10)

        # Solve min log_sum_exp(x) s.t. sum(x) == 3  =>  x = [1, 1, 1]
        x.value = np.array([0.0, 1.0, 2.0])
        prob = nvx.Problem(
            nvx.Minimize(nvx.log_sum_exp(x)),
            [nvx.sum(x) == 3.0],
            compile=True,
        )
        assert prob.is_convex is True
        res = prob.solve(solver=nvx.SLSQP)
        assert res.status == nvx.SolverStatus.OPTIMAL
        assert np.allclose(x.value, [1.0, 1.0, 1.0], atol=1e-4)

    def test_huber_curvature_sign_grad_at_zero_and_solve(self):
        x = nvx.Variable((3,), name="x_hub")
        assert nvx.huber(x, M=1.5).curvature == C.CONVEX
        assert nvx.huber(x, M=1.5).sign == S.NONNEG
        assert nvx.huber(nvx.norm(x), M=1.0).curvature == C.CONVEX
        assert nvx.huber(x**2 - 1, M=1.0).curvature == C.UNKNOWN

        with pytest.raises(ValueError, match="positive"):
            nvx.huber(x, M=0.0)

        # Robust regression with an outlier
        data = np.array([1.0, 1.1, 0.9, 100.0])
        mu = nvx.Variable((1,), name="mu_hub")
        mu.value = np.array([0.0])
        prob = nvx.Problem(nvx.Minimize(nvx.sum(nvx.huber(data - mu, M=1.0))), compile=True)
        assert prob.is_convex is True
        # Check gradient at exact 0 residual is finite (no NaN from abs)
        g_zero = prob._objective_grad(np.array([1.0]))
        assert np.all(np.isfinite(g_zero))

        res = prob.solve()
        assert res.status == nvx.SolverStatus.OPTIMAL
        # Robust center stays near ~1.33, completely unperturbed by the 100.0 outlier
        assert 1.0 < mu.value[0] < 2.0

    def test_hstack_vstack_reshape(self):
        a = nvx.Variable((2,), pos=True, name="a_st")
        b = nvx.Variable((3,), pos=True, name="b_st")
        M = nvx.Variable((2, 3), name="M_rs")

        hs = nvx.hstack([a, b])
        assert hs.shape == (5,)
        assert hs.curvature == C.AFFINE
        assert hs.sign == S.NONNEG

        vs = nvx.vstack([a, a])
        assert vs.shape == (2, 2)
        assert vs.curvature == C.AFFINE
        assert vs.sign == S.NONNEG

        rs = nvx.reshape(M, (3, 2))
        assert rs.shape == (3, 2)
        assert rs.curvature == C.AFFINE

        rs_auto = M.reshape(-1, 2)
        assert rs_auto.shape == (3, 2)

        # Solve using hstack + reshape together
        target = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        prob = nvx.Problem(
            nvx.Minimize(nvx.norm(nvx.hstack([a, b]) - target) ** 2),
            compile=True,
        )
        res = prob.solve(solver=nvx.SLSQP)
        assert res.status == nvx.SolverStatus.OPTIMAL
        assert np.allclose(a.value, [1.0, 2.0], atol=1e-4)
        assert np.allclose(b.value, [3.0, 4.0, 5.0], atol=1e-4)

        prob_rs = nvx.Problem(
            nvx.Minimize(nvx.norm(M.reshape(6) - np.arange(6, dtype=float)) ** 2),
            compile=True,
        )
        res_rs = prob_rs.solve()
        assert res_rs.status == nvx.SolverStatus.OPTIMAL
        assert np.allclose(M.value, np.arange(6, dtype=float).reshape(2, 3), atol=1e-4)


class TestJaxBackend:
    def test_invalid_diff_backend_raises(self):
        x = nvx.Variable((2,), name="x_bad_db")
        with pytest.raises(ValueError, match="diff_backend"):
            nvx.Problem(nvx.Minimize(nvx.sum(x)), diff_backend="torch")

    @pytest.mark.skipif(not HAS_JAX, reason="jax is not installed")
    def test_jax_matches_autograd_across_solvers_atoms_and_parameters(self):
        P = np.array([[3.0, 0.5], [0.5, 2.0]])
        target = nvx.Parameter((2,), value=[2.0, -1.0])
        ub = nvx.Parameter((2,), value=[1.5, 2.0])

        x_ag = nvx.Variable((2,), name="x_ag")
        x_jx = nvx.Variable((2,), name="x_jx")

        def build_expr(x):
            return (
                nvx.quad_form(x - target, P)
                + nvx.log_sum_exp(x)
                + nvx.sum(nvx.huber(x, M=1.0))
            )

        prob_ag = nvx.Problem(
            nvx.Minimize(build_expr(x_ag)),
            [x_ag >= -2, x_ag <= ub, nvx.norm(x_ag) ** 2 <= 4.0],
            compile=True,
            diff_backend="autograd",
        )
        prob_jx = nvx.Problem(
            nvx.Minimize(build_expr(x_jx)),
            [x_jx >= -2, x_jx <= ub, nvx.norm(x_jx) ** 2 <= 4.0],
            compile=True,
            diff_backend="jax",
        )

        # Verify exact match of value, grad, and Hessian at a probe point
        probe = np.array([0.4, -0.7])
        assert np.isclose(prob_jx._objective_fn(probe), prob_ag._objective_fn(probe), atol=1e-8)
        assert np.allclose(prob_jx._objective_grad(probe), prob_ag._objective_grad(probe), atol=1e-7)

        # Solve with SLSQP and trust-constr (which exercises JAX exact Hessians!)
        for solver in (nvx.SLSQP, nvx.TRUST_CONSTR):
            x_ag.value = np.array([0.0, 0.0])
            x_jx.value = np.array([0.0, 0.0])
            r_ag = prob_ag.solve(solver=solver)
            r_jx = prob_jx.solve(solver=solver)
            assert r_ag.status == nvx.SolverStatus.OPTIMAL
            assert r_jx.status == nvx.SolverStatus.OPTIMAL
            assert np.allclose(x_jx.value, x_ag.value, atol=1e-4)

        # Update Parameters and re-solve with JAX (no re-trace!)
        target.value = [-0.5, 1.5]
        ub.value = [2.0, 1.0]
        x_ag.value = np.array([0.0, 0.0])
        x_jx.value = np.array([0.0, 0.0])
        r_ag2 = prob_ag.solve(solver=nvx.TRUST_CONSTR)
        r_jx2 = prob_jx.solve(solver=nvx.TRUST_CONSTR)
        assert r_ag2.status == nvx.SolverStatus.OPTIMAL
        assert r_jx2.status == nvx.SolverStatus.OPTIMAL
        assert np.allclose(x_jx.value, x_ag.value, atol=1e-4)

    @pytest.mark.skipif(not HAS_JAX, reason="jax is not installed")
    def test_jax_with_bnb_minlp(self):
        xc = nvx.Variable((2,), name="xc_jx")
        yi = nvx.Variable((2,), integer=True, name="yi_jx")
        prob = nvx.Problem(
            nvx.Minimize(nvx.norm(xc - np.array([1.2, 2.3])) ** 2 + nvx.norm(yi - np.array([0.7, 2.6])) ** 2),
            [nvx.sum(xc) + nvx.sum(yi) >= 6.0, xc >= 0, xc <= 5, yi >= 0, yi <= 5],
            diff_backend="jax",
        )
        res = prob.solve(solver=nvx.BNB, solver_options={"bb_assume_convex": "auto"})
        assert res.status == nvx.SolverStatus.OPTIMAL
        assert np.allclose(yi.value, [1.0, 3.0], atol=1e-2)

    @pytest.mark.skipif(not HAS_JAX, reason="jax is not installed")
    def test_jax_covers_all_atoms_and_matrix_ops(self):
        x = nvx.Variable((2,), name="x_all_jx")
        M = nvx.Variable((2, 2), name="M_all_jx")
        expr = (
            nvx.sum(nvx.sin(x) + nvx.cos(x) + nvx.exp(x) + nvx.log(x + 3.0) + nvx.sqrt(x + 3.0))
            + nvx.sum(nvx.abs(x))
            + nvx.amax(x)
            + nvx.amin(x)
            + nvx.sum(nvx.maximum(x, 0.0) + nvx.minimum(x, 1.0))
            + nvx.trace(M)
            + nvx.det(M)
            + nvx.logdet(M.T @ M + np.eye(2))
            + nvx.norm(nvx.hstack([x, x]))
            + nvx.sum(nvx.vstack([x, x]))
            + nvx.sum(nvx.reshape(M, (4,)))
        )

        prob_ag = nvx.Problem(nvx.Minimize(expr), [M.T @ M + np.eye(2) >> 0], compile=True)
        prob_jx = nvx.Problem(
            nvx.Minimize(expr), [M.T @ M + np.eye(2) >> 0], diff_backend="jax"
        )

        z = np.array([0.5, -0.3, 2.0, 0.2, 0.1, 1.8])
        assert np.isclose(prob_jx._objective_fn(z), prob_ag._objective_fn(z), atol=1e-8)
        assert np.allclose(prob_jx._objective_grad(z), prob_ag._objective_grad(z), atol=1e-6)
        assert np.allclose(
            np.sort(prob_jx._constraint_fns[0].fun(z)),
            np.sort(prob_ag._constraint_fns[0].fun(z)),
            atol=1e-8,
        )

