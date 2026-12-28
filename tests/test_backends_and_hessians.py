import numpy as np
import pytest

import nvxpy as nvx
from nvxpy.compiler import compile_to_flat_function, compile_to_function
from nvxpy.solvers.base import build_scipy_constraints, build_scipy_constraint_objects
from nvxpy.solvers.ipopt_backend import IpoptBackend, _IpoptProblemWithHessian


class TestFlatCodegenAndSharedPrep:
    def test_compile_to_flat_function_matches_dict_codegen(self):
        x = nvx.Variable((3,), name="x")
        M = nvx.Variable((2, 2), name="M")
        p = nvx.Parameter((3,), value=[1.0, 2.0, 3.0])

        expr = nvx.norm(x - p) ** 2 + nvx.trace(M.T @ M) + nvx.sum(x)
        var_slices = {"x": (0, 3), "M": (3, 7)}
        var_shapes = {"x": (3,), "M": (2, 2)}

        dict_fn = compile_to_function(expr)
        flat_fn = compile_to_flat_function(expr, var_slices, var_shapes)

        # Generated code slices _x directly without a dict lookup
        assert "_x[0:3]" in flat_fn._source
        assert "_x[3:7].reshape((2, 2))" in flat_fn._source

        x_vec = np.array([2.0, -1.0, 4.0, 1.0, 2.0, 3.0, 4.0])
        var_dict = {"x": x_vec[:3], "M": x_vec[3:].reshape(2, 2)}
        assert np.isclose(flat_fn(x_vec), dict_fn(var_dict))

        # Parameter updates take effect immediately
        p.value = [0.0, 0.0, 0.0]
        assert np.isclose(flat_fn(x_vec), dict_fn(var_dict))

    def test_affine_constraints_become_linear_constraint_objects(self):
        from scipy.optimize import LinearConstraint, NonlinearConstraint

        x = nvx.Variable((2,), name="x_lc")
        prob = nvx.Problem(
            nvx.Minimize(nvx.norm(x) ** 2),
            [x >= 0, x[0] + 2 * x[1] >= 3, nvx.norm(x) ** 2 <= 10],
            compile=True,
        )
        # Build minimal ProblemData matching Problem.solve()
        from nvxpy.solvers.base import ProblemData

        pdata = ProblemData(
            x0=np.array([1.0, 1.0]),
            var_names=["x_lc"],
            var_shapes={"x_lc": (2,)},
            var_slices={"x_lc": (0, 2)},
            objective_fn=prob._objective_fn,
            objective_grad=prob._objective_grad,
            constraint_fns=prob._constraint_fns,
            integer_vars=(),
            binary_vars=(),
            projection_tolerance=1e-6,
            projection_maxiter=50,
            presolve=False,
            constraints=prob.constraints,
            objective_curvature=prob.objective.expr.curvature,
            is_convex=prob.is_convex,
        )
        objs = build_scipy_constraint_objects(pdata, strip_simple_bounds=True, include_hess=True)
        # x >= 0 stripped; x[0] + 2*x[1] >= 3 -> LinearConstraint; norm(x)^2 <= 10 -> NonlinearConstraint
        assert len(objs) == 2
        assert isinstance(objs[0], LinearConstraint)
        assert isinstance(objs[1], NonlinearConstraint)


class TestExactHessians:
    def test_trust_constr_exact_hessian_nonlinear_problem(self):
        # Minimize Rosenbrock subject to nonlinear circle & linear inequality
        x = nvx.Variable((2,), name="x_tc")
        x.value = np.array([0.0, 0.0])
        prob = nvx.Problem(
            nvx.Minimize((1 - x[0]) ** 2 + 10 * (x[1] - x[0] ** 2) ** 2),
            [x[0] ** 2 + x[1] ** 2 <= 1.0, x[0] + x[1] >= 0.5],
            compile=True,
        )
        res_exact = prob.solve(
            solver=nvx.TRUST_CONSTR,
            solver_options={"use_hessian": True},
        )
        assert res_exact.status == nvx.SolverStatus.OPTIMAL
        x_exact = x.value.copy()

        x.value = np.array([0.0, 0.0])
        res_qn = prob.solve(
            solver=nvx.TRUST_CONSTR,
            solver_options={"use_hessian": False},
        )
        assert res_qn.status == nvx.SolverStatus.OPTIMAL
        assert np.allclose(x_exact, x.value, atol=1e-3)
        # Exact Hessian should converge in fewer or equal iterations than BFGS
        assert res_exact.stats.num_iters <= res_qn.stats.num_iters + 2

    def test_ipopt_lagrangian_hessian_and_structure(self):
        # f(x) = x0^3 + 2*x1^2
        # g_eq(x) = x0 + x1 - 1 == 0 (affine -> 0 Hessian)
        # g_ineq(x) = 4 - (x0^2 + x1^2) >= 0 (nonlinear -> -2*I Hessian)
        x = nvx.Variable((2,), name="x_ip")
        prob = nvx.Problem(
            nvx.Minimize(x[0] ** 3 + 2 * x[1] ** 2),
            [x[0] + x[1] == 1, x[0] ** 2 + x[1] ** 2 <= 4],
            compile=True,
        )
        from nvxpy.solvers.base import ProblemData

        pdata = ProblemData(
            x0=np.array([1.0, 2.0]),
            var_names=["x_ip"],
            var_shapes={"x_ip": (2,)},
            var_slices={"x_ip": (0, 2)},
            objective_fn=prob._objective_fn,
            objective_grad=prob._objective_grad,
            constraint_fns=prob._constraint_fns,
            integer_vars=(),
            binary_vars=(),
            projection_tolerance=1e-6,
            projection_maxiter=50,
            presolve=False,
            constraints=prob.constraints,
            objective_curvature=prob.objective.expr.curvature,
            is_convex=prob.is_convex,
        )
        prepared = build_scipy_constraints(pdata, strip_simple_bounds=True)
        eq_c = [c for c in prepared if c["type"] == "eq"]
        ineq_c = [c for c in prepared if c["type"] != "eq"]
        ordered = eq_c + ineq_c
        con_dims = [1, 1]

        con_fun, con_jac = IpoptBackend._build_combined_constraints(ordered, 2)
        lag_hess = IpoptBackend._build_lagrangian_hessian(
            pdata.objective_fn, pdata.objective_curvature, ordered, con_dims, 2
        )
        ipopt_prob = _IpoptProblemWithHessian(
            pdata.objective_fn, pdata.objective_grad, con_fun, con_jac, lag_hess, 2
        )

        rows, cols = ipopt_prob.hessianstructure()
        # Lower triangular of 2x2 has 3 entries: (0,0), (1,0), (1,1)
        assert list(zip(rows, cols)) == [(0, 0), (1, 0), (1, 1)]

        # At x = [2, 3], obj_factor = 1.5, lagrange = [5.0, 2.0]:
        # grad^2 f = [[6*x0, 0], [0, 4]] = [[12, 0], [0, 4]]
        # grad^2 g_eq = 0
        # grad^2 g_ineq = [[-2, 0], [0, -2]]
        # H = 1.5 * [[12, 0], [0, 4]] + 2.0 * [[-2, 0], [0, -2]] = [[14, 0], [0, 2]]
        vals = ipopt_prob.hessian(np.array([2.0, 3.0]), np.array([5.0, 2.0]), 1.5)
        assert np.allclose(vals, [14.0, 0.0, 2.0])

    def test_bnb_presolve_and_global_presolve_warning(self):
        xc = nvx.Variable((1,), name="xc_pre")
        yi = nvx.Variable((1,), integer=True, name="yi_pre")
        prob = nvx.Problem(
            nvx.Minimize((xc - 2.2) ** 2 + (yi - 1.7) ** 2),
            [xc + yi >= 3.0, xc >= 0, xc <= 5, yi >= 0, yi <= 5],
            compile=True,
        )
        res = prob.solve(solver=nvx.BNB, presolve=True)
        assert res.status == nvx.SolverStatus.OPTIMAL
        assert np.isclose(yi.value[0], 2.0, atol=1e-2)

        xg = nvx.Variable((2,), name="xg_pre")
        gprob = nvx.Problem(
            nvx.Minimize(nvx.norm(xg - np.array([1.0, 1.0])) ** 2),
            [xg >= 0, xg <= 2],
        )
        with pytest.warns(UserWarning, match="presolve=True is not supported"):
            gprob.solve(solver=nvx.DIFF_EVOLUTION, presolve=True, solver_options={"maxiter": 10})

    def test_projection_constraint_falls_back_from_exact_hessian(self):
        from nvxpy.sets.special_orthogonal import SO

        R = nvx.Variable(shape=(2, 2), name="R_tc_proj")
        R.value = np.array([[0.9, -0.1], [0.1, 0.9]])
        theta = np.pi / 4
        target = np.array(
            [[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]]
        )
        prob = nvx.Problem(
            nvx.Minimize(nvx.norm(R - target, ord="fro")),
            [R ^ SO(2)],
        )
        res = prob.solve(solver=nvx.TRUST_CONSTR)
        assert res.status in (nvx.SolverStatus.OPTIMAL, nvx.SolverStatus.SUBOPTIMAL)
        assert np.allclose(R.value.T @ R.value, np.eye(2), atol=1e-2)
