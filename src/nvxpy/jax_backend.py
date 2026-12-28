"""Optional JAX differentiation and XLA JIT backend for nvxpy.

Activated via ``Problem(..., diff_backend="jax")``. Requires the optional
``jax`` dependency (``pip install nvxpy[jax]``).

Design highlights:
- Translates nvxpy expression trees directly to flat-vector ``jax.numpy`` code
  with Common Subexpression Elimination (CSE).
- Passes live ``Parameter`` values as explicit dynamic arguments to ``jax.jit``
  so mutating ``param.value`` reuses the compiled XLA executable without
  re-tracing or recompilation.
- Provides JIT-compiled value, gradient (``jax.grad``), Jacobian (``jax.jacrev``),
  and lazy exact Hessians (``jax.hessian``) returning plain float64 NumPy arrays
  for seamless use across SciPy, IPOPT, GlobalSciPy, and Branch-and-Bound.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Tuple

import numpy as np

from .constants import EPSILON
from .constructs.function import FunctionExpr
from .expression import Expr
from .parameter import Parameter
from .variable import Variable


def _import_jax():
    try:
        import jax
        import jax.numpy as jnp
    except ImportError as exc:
        raise ImportError(
            "JAX differentiation backend requires 'jax' to be installed. "
            "Install with: pip install nvxpy[jax]"
        ) from exc
    jax.config.update("jax_enable_x64", True)
    return jax, jnp


def _make_jax_atom(atom: Expr, jnp) -> Callable:
    """Translate a built-in nvxpy Atom into a pure jax.numpy callable."""
    op = atom.op

    if op == "sum":
        axis = getattr(atom, "axis", None)

        def _sum(x, _axis=axis):
            if isinstance(x, (list, tuple)):
                x = jnp.stack(x)
            return jnp.sum(x, axis=_axis)

        return _sum

    if op == "norm":
        ord_val = getattr(atom, "ord", 2)
        axis = getattr(atom, "axis", None)

        def _norm(x, _ord=ord_val, _axis=axis):
            if (_ord == 2 or _ord == "fro") and _axis is None:
                return jnp.sqrt(jnp.sum(x * x) + EPSILON)
            if _ord == 1 and _axis is None:
                return jnp.sum(jnp.sqrt(x * x + EPSILON))
            if _ord == np.inf and _axis is None:
                return jnp.max(jnp.sqrt(x * x + EPSILON))
            raw = jnp.linalg.norm(x, ord=_ord, axis=_axis)
            return jnp.sqrt(raw * raw + EPSILON)

        return _norm

    if op == "abs":
        return jnp.abs
    if op == "exp":
        return jnp.exp
    if op == "log":
        return jnp.log
    if op == "sqrt":
        return jnp.sqrt
    if op == "sin":
        return jnp.sin
    if op == "cos":
        return jnp.cos
    if op == "trace":
        return jnp.trace
    if op == "det":
        return jnp.linalg.det
    if op == "logdet":
        return lambda x: jnp.linalg.slogdet(x)[1]

    if op == "amax":
        axis = getattr(atom, "axis", None)
        return lambda x, _axis=axis: jnp.max(x, axis=_axis)

    if op == "amin":
        axis = getattr(atom, "axis", None)
        return lambda x, _axis=axis: jnp.min(x, axis=_axis)

    if op == "maximum":
        return jnp.maximum

    if op == "minimum":
        return jnp.minimum

    if op == "polar_decomp":

        def _polar(x):
            u, _, vt = jnp.linalg.svd(x, full_matrices=False)
            det_uvt = jnp.linalg.det(u @ vt)
            s = jnp.ones((x.shape[0],), dtype=x.dtype).at[-1].set(jnp.sign(det_uvt))
            return u @ jnp.diag(s) @ vt

        return _polar

    if op == "quad_form":
        return lambda x, P: jnp.ravel(x) @ P @ jnp.ravel(x)

    if op == "log_sum_exp":
        axis = getattr(atom, "axis", None)
        if axis is None:

            def _lse_all(x):
                m = jnp.max(x)
                return m + jnp.log(jnp.sum(jnp.exp(x - m)))

            return _lse_all

        def _lse_axis(x, _axis=axis):
            m = jnp.max(x, axis=_axis, keepdims=True)
            return jnp.squeeze(m, axis=_axis) + jnp.log(
                jnp.sum(jnp.exp(x - m), axis=_axis)
            )

        return _lse_axis

    if op == "huber":
        M = float(atom.M)

        def _huber(x, _M=M):
            ax = jnp.abs(x)
            return jnp.where(ax <= _M, x * x, 2.0 * _M * ax - _M * _M)

        return _huber

    if op == "hstack":
        return jnp.hstack

    if op == "vstack":
        return jnp.vstack

    if op == "reshape":
        target = atom._target_shape
        return lambda x, _s=target: jnp.reshape(x, _s)

    # Custom user Atom subclass: fall back to calling it directly
    return atom


class _JaxCodegenCompiler:
    """Compile an nvxpy expression tree into a flat JAX-traceable Python callable."""

    def __init__(self, jnp):
        self.jnp = jnp
        self.code_lines: List[str] = []
        self.temp_counter = 0
        self.expr_to_temp: Dict[int, str] = {}
        self.var_names: List[str] = []
        self.var_name_to_idx: Dict[str, int] = {}
        self.constants: List[Any] = []
        self.atoms: List[Callable] = []
        self.funcs: List[Tuple[Callable, Dict]] = []
        self.params: List[Parameter] = []
        self.param_id_to_idx: Dict[int, int] = {}

    def _alloc_temp(self) -> str:
        name = f"_t{self.temp_counter}"
        self.temp_counter += 1
        return name

    def _alloc_const(self, value: Any) -> int:
        idx = len(self.constants)
        if isinstance(value, np.ndarray):
            self.constants.append(self.jnp.asarray(value, dtype=self.jnp.float64))
        else:
            self.constants.append(value)
        return idx

    def _emit_node(self, expr) -> str:
        expr_id = id(expr)
        if expr_id in self.expr_to_temp:
            return self.expr_to_temp[expr_id]

        if isinstance(expr, Variable):
            if expr.name not in self.var_name_to_idx:
                v_idx = len(self.var_names)
                self.var_names.append(expr.name)
                self.var_name_to_idx[expr.name] = v_idx
            else:
                v_idx = self.var_name_to_idx[expr.name]
            res = f"_v{v_idx}"
            self.expr_to_temp[expr_id] = res
            return res

        if isinstance(expr, Parameter):
            if expr_id not in self.param_id_to_idx:
                p_idx = len(self.params)
                self.params.append(expr)
                self.param_id_to_idx[expr_id] = p_idx
            else:
                p_idx = self.param_id_to_idx[expr_id]
            res = f"_p{p_idx}"
            self.expr_to_temp[expr_id] = res
            return res

        if isinstance(expr, FunctionExpr):
            arg_names = [self._emit_node(arg) for arg in expr.args]
            f_idx = len(self.funcs)
            kwargs = expr.kwargs if hasattr(expr, "kwargs") else {}
            self.funcs.append((expr.func, kwargs))
            temp = self._alloc_temp()
            args_str = ", ".join(arg_names)
            if kwargs:
                self.code_lines.append(
                    f"{temp} = _F[{f_idx}][0]({args_str}, **_F[{f_idx}][1])"
                )
            else:
                self.code_lines.append(f"{temp} = _F[{f_idx}][0]({args_str})")
            self.expr_to_temp[expr_id] = temp
            return temp

        if isinstance(expr, Expr):
            left_name = self._emit_node(expr.left)
            right_name = (
                self._emit_node(expr.right)
                if expr.right is not None and expr.op != "getitem"
                else None
            )
            temp = self._alloc_temp()

            if expr.op == "add":
                self.code_lines.append(f"{temp} = {left_name} + {right_name}")
            elif expr.op == "sub":
                self.code_lines.append(f"{temp} = {left_name} - {right_name}")
            elif expr.op == "mul":
                self.code_lines.append(f"{temp} = {left_name} * {right_name}")
            elif expr.op == "div":
                self.code_lines.append(f"{temp} = {left_name} / {right_name}")
            elif expr.op == "pow":
                self.code_lines.append(f"{temp} = {left_name} ** {right_name}")
            elif expr.op == "matmul":
                self.code_lines.append(f"{temp} = {left_name} @ {right_name}")
            elif expr.op == "neg":
                self.code_lines.append(f"{temp} = -{left_name}")
            elif expr.op == "transpose":
                self.code_lines.append(f"{temp} = {left_name}.T")
            elif expr.op == "flatten":
                self.code_lines.append(f"{temp} = _jnp.ravel({left_name})")
            elif expr.op == "getitem":
                key_idx = len(self.constants)
                self.constants.append(expr.right)
                self.code_lines.append(f"{temp} = {left_name}[_C[{key_idx}]]")
            elif callable(expr):
                a_idx = len(self.atoms)
                self.atoms.append(_make_jax_atom(expr, self.jnp))
                if right_name is None:
                    self.code_lines.append(f"{temp} = _A[{a_idx}]({left_name})")
                else:
                    self.code_lines.append(
                        f"{temp} = _A[{a_idx}]({left_name}, {right_name})"
                    )
            else:
                raise NotImplementedError(f"JAX codegen for op: {expr.op}")

            self.expr_to_temp[expr_id] = temp
            return temp

        if isinstance(expr, dict):
            parts = []
            for k, v in expr.items():
                v_name = self._emit_node(v)
                k_idx = len(self.constants)
                self.constants.append(k)
                parts.append(f"_C[{k_idx}]: {v_name}")
            temp = self._alloc_temp()
            self.code_lines.append(f"{temp} = {{{', '.join(parts)}}}")
            self.expr_to_temp[expr_id] = temp
            return temp

        if isinstance(expr, (list, tuple)) and not isinstance(expr, np.ndarray):
            elem_names = [self._emit_node(e) for e in expr]
            temp = self._alloc_temp()
            if isinstance(expr, tuple):
                self.code_lines.append(f"{temp} = ({', '.join(elem_names)},)")
            else:
                self.code_lines.append(f"{temp} = [{', '.join(elem_names)}]")
            self.expr_to_temp[expr_id] = temp
            return temp

        c_idx = self._alloc_const(expr)
        return f"_C[{c_idx}]"

    def compile(
        self,
        expr,
        var_slices: Dict[str, Tuple[int, int]],
        var_shapes: Dict[str, Tuple[int, ...]],
    ) -> Tuple[Callable, Tuple[Parameter, ...]]:
        result_name = self._emit_node(expr)

        extractions = []
        for i, name in enumerate(self.var_names):
            start, end = var_slices[name]
            shape = var_shapes[name]
            if not shape:
                extractions.append(
                    f"_v{i} = _x[{start}]"
                    if end - start == 1
                    else f"_v{i} = _x[{start}:{end}]"
                )
            elif len(shape) == 1 and shape[0] == end - start:
                extractions.append(f"_v{i} = _x[{start}:{end}]")
            else:
                extractions.append(f"_v{i} = _x[{start}:{end}].reshape({shape!r})")
        for i in range(len(self.params)):
            extractions.append(f"_p{i} = _P[{i}]")

        extraction_code = "\n    ".join(extractions) if extractions else "pass"
        func_body = "\n    ".join(self.code_lines)
        func_code = f"""def _jax_eval(_x, _P, _C, _A, _F, _jnp):
    {extraction_code}
    {func_body}
    return {result_name}
"""

        local_ns: Dict[str, Any] = {}
        exec(func_code, {"__builtins__": {}}, local_ns)
        inner = local_ns["_jax_eval"]

        const_tuple = tuple(self.constants)
        atom_tuple = tuple(self.atoms)
        func_tuple = tuple(self.funcs)
        jnp_mod = self.jnp

        def raw_jax_fn(x, param_vals):
            return inner(x, param_vals, const_tuple, atom_tuple, func_tuple, jnp_mod)

        return raw_jax_fn, tuple(self.params)


def _read_params(params: Tuple[Parameter, ...], jnp) -> Tuple[Any, ...]:
    if not params:
        return ()
    return tuple(jnp.asarray(p._require_value(), dtype=jnp.float64) for p in params)


def build_jax_objective(
    expr,
    var_slices: Dict[str, Tuple[int, int]],
    var_shapes: Dict[str, Tuple[int, ...]],
) -> Tuple[Callable, Callable, Callable]:
    """Build JIT-compiled (obj_fn, obj_grad, obj_hess) for an objective expression."""
    jax, jnp = _import_jax()
    compiler = _JaxCodegenCompiler(jnp)
    raw_fn, params = compiler.compile(expr, var_slices, var_shapes)

    def scalar_obj(x, p_vals):
        val = jnp.asarray(raw_fn(x, p_vals), dtype=jnp.float64)
        return jnp.squeeze(val) if val.size == 1 else val

    jit_val = jax.jit(scalar_obj)
    jit_grad = jax.jit(jax.grad(scalar_obj, argnums=0))
    jit_hess_holder: List[Callable | None] = [None]

    def obj_fn(x):
        x_j = jnp.asarray(x, dtype=jnp.float64)
        return float(jit_val(x_j, _read_params(params, jnp)))

    def obj_grad(x):
        x_j = jnp.asarray(x, dtype=jnp.float64)
        return np.asarray(jit_grad(x_j, _read_params(params, jnp)), dtype=float)

    def obj_hess(x):
        if jit_hess_holder[0] is None:
            jit_hess_holder[0] = jax.jit(jax.hessian(scalar_obj, argnums=0))
        x_j = jnp.asarray(x, dtype=jnp.float64)
        return np.asarray(
            jit_hess_holder[0](x_j, _read_params(params, jnp)), dtype=float
        )

    return obj_fn, obj_grad, obj_hess


def build_jax_constraint(
    left,
    right,
    op: str,
    var_slices: Dict[str, Tuple[int, int]],
    var_shapes: Dict[str, Tuple[int, ...]],
) -> Tuple[Callable, Callable, Callable]:
    """Build JIT-compiled (con_fn, con_jac, con_hess) for a constraint."""
    jax, jnp = _import_jax()

    left_compiler = _JaxCodegenCompiler(jnp)
    raw_left, left_params = left_compiler.compile(left, var_slices, var_shapes)

    right_compiler = _JaxCodegenCompiler(jnp)
    raw_right, right_params = right_compiler.compile(right, var_slices, var_shapes)

    # Deduplicate parameter list across left & right while preserving index maps
    all_params: List[Parameter] = []
    param_id_map: Dict[int, int] = {}
    left_map: List[int] = []
    for p in left_params:
        pid = id(p)
        if pid not in param_id_map:
            param_id_map[pid] = len(all_params)
            all_params.append(p)
        left_map.append(param_id_map[pid])
    right_map: List[int] = []
    for p in right_params:
        pid = id(p)
        if pid not in param_id_map:
            param_id_map[pid] = len(all_params)
            all_params.append(p)
        right_map.append(param_id_map[pid])

    all_params_tuple = tuple(all_params)
    left_idx_tuple = tuple(left_map)
    right_idx_tuple = tuple(right_map)

    def residual_fn(x, p_vals):
        lp = tuple(p_vals[i] for i in left_idx_tuple)
        rp = tuple(p_vals[i] for i in right_idx_tuple)
        lval = raw_left(x, lp)
        rval = raw_right(x, rp)

        if op == "<-":
            diff = jnp.ravel(lval) - jnp.ravel(rval)
            return jnp.array([jnp.sqrt(jnp.sum(diff * diff) + EPSILON)])
        elif op in (">=", "==", ">>"):
            res = lval - rval
        else:  # <=, <<
            res = rval - lval

        if op in (">>", "<<"):
            sym = 0.5 * (res + res.T)
            res = jnp.linalg.eigvalsh(sym)

        return jnp.ravel(jnp.asarray(res, dtype=jnp.float64))

    jit_val = jax.jit(residual_fn)
    jit_jac = jax.jit(jax.jacrev(residual_fn, argnums=0))
    jit_hess_holder: List[Callable | None] = [None]

    def con_fn(x):
        x_j = jnp.asarray(x, dtype=jnp.float64)
        return np.asarray(jit_val(x_j, _read_params(all_params_tuple, jnp)), dtype=float)

    def con_jac(x):
        x_j = jnp.asarray(x, dtype=jnp.float64)
        return np.asarray(jit_jac(x_j, _read_params(all_params_tuple, jnp)), dtype=float)

    def con_hess(x, v):
        if jit_hess_holder[0] is None:

            def _weighted(x_in, p_in, v_in):
                return jnp.sum(residual_fn(x_in, p_in) * jnp.ravel(v_in))

            jit_hess_holder[0] = jax.jit(jax.hessian(_weighted, argnums=0))
        x_j = jnp.asarray(x, dtype=jnp.float64)
        v_j = jnp.asarray(v, dtype=jnp.float64)
        return np.asarray(
            jit_hess_holder[0](x_j, _read_params(all_params_tuple, jnp), v_j),
            dtype=float,
        )

    return con_fn, con_jac, con_hess
