# Changelog

All notable changes to NVXPY are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.5.0] - 2026-12-28

### Added
- **Parameterized Problems (`nvx.Parameter`)**: Symbolic constants whose `.value` can be updated between `Problem.solve()` calls without rebuilding or recompiling expression trees, with statically declared `pos=True` / `neg=True` sign validation enforced on assignment.
- **Optional JAX Differentiation Backend (`diff_backend="jax"`)**: XLA-JIT compilation of flat-vector expressions, gradients (`jax.grad`), Jacobians (`jax.jacrev`), and lazy exact Hessians (`jax.hessian`) across all 22 built-in atoms and live `Parameter` updates without re-tracing. Install via `pip install "nvxpy[jax]"`.
- **Sign Tracking & Automatic Convexity Detection**: Added `nvx.Sign` (`ZERO`, `NONNEG`, `NONPOS`, `UNKNOWN`), full sign propagation across `Variable`, `Parameter`, `Expr`, and `Atom` subclasses, sign-aware curvature rules (e.g., `norm(x)**2`, `pos_x**3`, `pos_x**0.5`, `1 / pos_x`, `norm(x**2)`), `Problem.is_convex`, and `bb_assume_convex="auto"` in `nvx.BNB`.
- **Exact Hessians for `TRUST_CONSTR` and `IPOPT`**: Exact objective and constraint Hessians in `ScipyBackend` (`trust-constr`) and exact lower-triangular Lagrangian Hessians in `IpoptBackend` (`use_hessian=True` default, with L-BFGS fallback via `use_hessian=False`).
- **New Atoms**: Added `quad_form(x, P)`, `log_sum_exp(x, axis=None)`, `huber(x, M=1.0)`, `hstack(exprs)`, `vstack(exprs)`, and `reshape(expr, shape)` (plus `BaseExpr.reshape()`).
- **Branch-and-Bound Pure-MILP Fast-Path & Outer Approximation**:
  - Direct HiGHS MILP fast-path when objective and all constraints are affine.
  - Real Duran–Grossmann Outer Approximation (OA) MILP master + fixed-integer NLP loop for convex MINLPs (with Fletcher–Leyffer Phase-I feasibility restoration on infeasible subproblems).
  - Online pseudocost learning, smooth $L_2^2$ Feasibility Pump, pure-integer `round_and_fix` fast-path, $O(\log N)$ dual-heap node selection, and IPOPT node solver support.
- **Flat-Vector Codegen Compiler**: Added `CodegenCompiler.compile_flat` / `compile_to_flat_function`, eliminating per-evaluation variable dictionary (`_unpack`) allocations in compiled `Problem` callables.
- **Unified `Atom` Base Class**: Introduced `nvxpy.atoms.Atom` centralizing constant curvature short-circuiting, sign propagation, and axis-reduction shape inference.
- **Package Version Export**: Exposed `nvx.__version__`.

### Changed
- **Shared Backend Preparation**: Unified simple-bound stripping, precomputed gradient/Jacobian reuse, and affine `A @ x + b` / `LinearConstraint` fast-paths across `ScipyBackend`, `GlobalScipyBackend`, `IpoptBackend`, and `BranchAndBoundBackend` (eliminating SciPy `delta_grad == 0.0` warnings).
- **Consistent `presolve` Handling**: Added root-relaxation feasibility presolve in `BNB` and clear warnings on backends that do not use local presolve (`IPOPT`, `GlobalScipyBackend`).
- **Variable Identity & Validation**: Switched `Variable.__hash__` to use `_id` and added duplicate distinct-`Variable` name validation in `Problem.__init__`.
- **Poetry 2 Packaging**: Consolidated optional extras under `[project.optional-dependencies]` (removing legacy `[tool.poetry.extras]`).

### Fixed
- Fixed curvature bugs for `norm(convex)` (now `UNKNOWN` unless nonnegative), nonlinear equalities/LMIs (`==`/`>>`/`<<`), `<-` projection constraints, array-valued `mul`/`div` constants, and `sum([vars])`.
- Fixed Branch-and-Bound infeasibility vs. NLP failure classification (`nodes_infeasible` vs. `nodes_failed`), `MAX_ITERATIONS` status reporting, COBYLA option forwarding and zero-size reshape crashes, and `examples/scheduling.py` / `examples/simple_tsp.py`.

## [0.4.1] - 2026-04-27
- Added simple bound extraction across all solver backends.

## [0.4.0] - 2026-02-17
- API refinements, compiler improvements, and expanded solver/test coverage.

## [0.3.0] - 2025-12-04
- Added additional solvers (including global SciPy optimizers and IPOPT support) and general improvements.

## [0.2.0] - 2025-11-25
- Added Branch-and-Bound MINLP solver, graph constructs, and CI testing pipeline.

## [0.1.3] - 2025-07-18
- Test suite fixes and stability improvements.

## [0.1.2] - 2025-06-09
- Packaging and version updates.

## [0.1.1] - 2025-06-09
- Initial public PyPI release with symbolic DSL, Autograd differentiation, and SciPy solvers.
