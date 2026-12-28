import autograd.numpy as np

from .constraint import Constraint
from .set import Set
from .constants import Curvature as C, Sign as S


# Type alias for values that can be used with expressions
ExprLike = "BaseExpr | np.ndarray | int | float | complex"


def broadcast_shapes(left_shape: tuple, right_shape: tuple) -> tuple:
    """Compute the result shape of broadcasting two shapes together (NumPy rules)."""
    if not left_shape or not right_shape:
        return left_shape if not right_shape else right_shape

    left_shape = list(left_shape)
    right_shape = list(right_shape)

    while len(left_shape) < len(right_shape):
        left_shape.insert(0, 1)
    while len(right_shape) < len(left_shape):
        right_shape.insert(0, 1)

    result_shape = []
    for left_dim, right_dim in zip(left_shape, right_shape):
        if left_dim == 1 or right_dim == 1:
            result_shape.append(max(left_dim, right_dim))
        elif left_dim == right_dim:
            result_shape.append(left_dim)
        else:
            raise ValueError(
                f"Incompatible shapes for broadcasting: {tuple(left_shape)}, {tuple(right_shape)}"
            )

    return tuple(result_shape)


def expr_to_str(expr: ExprLike) -> str:
    """Convert an expression-like object to a string representation."""
    if isinstance(expr, BaseExpr):
        return str(expr)
    elif isinstance(expr, np.ndarray):
        return f"Const(shape={expr.shape}, id={id(expr)})"
    elif np.isscalar(expr):
        return f"Const(type={type(expr).__name__}, id={id(expr)})"
    return f"Unknown({type(expr).__name__})"


class BaseExpr:
    """Base class for all expression types in nvxpy.

    Provides arithmetic operators (+, -, *, /, @, **) that build expression trees,
    comparison operators (>=, <=, ==) that create constraints, and matrix operators
    (>>, <<) for semidefinite constraints.

    The ^ operator creates discrete set membership constraints when used with a
    DiscreteSet or list of values.
    """

    __array_priority__ = 100

    @property
    def T(self):
        return Expr("transpose", self)

    def flatten(self):
        return Expr("flatten", self)

    def reshape(self, *shape):
        from .atoms.reshape import reshape

        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            target = shape[0]
        else:
            target = shape
        return reshape(self, target)

    def __add__(self, other):
        return Expr("add", self, other)

    def __radd__(self, other):
        return Expr("add", other, self)

    def __sub__(self, other):
        return Expr("sub", self, other)

    def __rsub__(self, other):
        return Expr("sub", other, self)

    def __mul__(self, other):
        return Expr("mul", self, other)

    def __rmul__(self, other):
        return Expr("mul", other, self)

    def __matmul__(self, other):
        return Expr("matmul", self, other)

    def __rmatmul__(self, other):
        return Expr("matmul", other, self)

    def __truediv__(self, other):
        return Expr("div", self, other)

    def __rtruediv__(self, other):
        return Expr("div", other, self)

    def __pow__(self, other):
        return Expr("pow", self, other)

    def __neg__(self):
        return Expr("neg", self)

    def __getitem__(self, key):
        return Expr("getitem", self, key)

    def __ge__(self, other):
        return Constraint(self, ">=", other)

    def __le__(self, other):
        return Constraint(self, "<=", other)

    def __eq__(self, other):
        return Constraint(self, "==", other)

    def __rshift__(self, other):
        return Constraint(self, ">>", other)

    def __lshift__(self, other):
        return Constraint(self, "<<", other)

    def __xor__(self, other):
        if isinstance(other, (list, tuple)):
            from .sets.discrete_set import _coerce_to_discrete_set

            # Get variable size for shape-aware coercion
            var_size = getattr(self, "size", 1)
            other = _coerce_to_discrete_set(other, var_size=var_size)
        if not isinstance(other, Set):
            raise TypeError("Right operand of ^ must be a Set object")
        return other.constrain(self)


def _combine_signs(signs: set[S]) -> S:
    """Combine a set of signs (e.g., elements of a sum or sequence)."""
    if not signs or signs <= {S.ZERO}:
        return S.ZERO
    if signs <= {S.ZERO, S.NONNEG}:
        return S.NONNEG
    if signs <= {S.ZERO, S.NONPOS}:
        return S.NONPOS
    return S.UNKNOWN


def _negate_sign(sign: S) -> S:
    if sign == S.NONNEG:
        return S.NONPOS
    if sign == S.NONPOS:
        return S.NONNEG
    return sign


def expr_sign(obj) -> S:
    """Return the sign of any Expr, Variable, Parameter, sequence, or raw constant."""
    if isinstance(obj, BaseExpr):
        return obj.sign
    if isinstance(obj, (list, tuple)):
        return _combine_signs({expr_sign(item) for item in obj})
    try:
        arr = np.asarray(obj)
        if arr.size == 0:
            return S.ZERO
        if np.all(arr == 0):
            return S.ZERO
        if np.all(arr >= 0):
            return S.NONNEG
        if np.all(arr <= 0):
            return S.NONPOS
    except Exception:
        pass
    return S.UNKNOWN


def _contains_parameter(obj) -> bool:
    """Return True if obj is a Parameter or an expression containing one."""
    from .parameter import Parameter

    if isinstance(obj, Parameter):
        return True
    if isinstance(obj, Expr):
        return _contains_parameter(obj.left) or (
            obj.right is not None and _contains_parameter(obj.right)
        )
    if isinstance(obj, (list, tuple)):
        return any(_contains_parameter(item) for item in obj)
    return False


def expr_curvature(obj) -> C:
    """Return the curvature of any Expr, Variable, sequence of expressions, or constant."""
    if isinstance(obj, BaseExpr):
        return obj.curvature
    if isinstance(obj, (list, tuple)):
        curvs = {expr_curvature(item) for item in obj}
        if not curvs or curvs <= {C.CONSTANT}:
            return C.CONSTANT
        if curvs <= {C.CONSTANT, C.AFFINE}:
            return C.AFFINE
        if curvs <= {C.CONSTANT, C.AFFINE, C.CONVEX}:
            return C.CONVEX
        if curvs <= {C.CONSTANT, C.AFFINE, C.CONCAVE}:
            return C.CONCAVE
        return C.UNKNOWN
    return C.CONSTANT


class Expr(BaseExpr):
    """An expression node in the computation graph.

    Represents an operation applied to one or two operands. Operations include
    arithmetic (add, sub, mul, div, pow, neg), matrix operations (matmul, transpose),
    and indexing (getitem).

    Attributes:
        op: The operation name (e.g., "add", "mul", "matmul")
        left: The left operand (or only operand for unary operations)
        right: The right operand (None for unary operations)
    """

    def __init__(self, op: str, left, right=None):
        self.op = op
        self.left = left
        self.right = right

    def __repr__(self):
        left_str = expr_to_str(self.left)
        right_str = None
        if self.right is not None:
            right_str = expr_to_str(self.right)
        return (
            f"{self.op}({left_str}, {right_str})"
            if right_str
            else f"{self.op}({left_str})"
        )

    def __hash__(self):
        return hash(str(self))

    @property
    def value(self):
        from .parser import eval_expression

        return eval_expression(self, None, use_value=True)

    @property
    def sign(self) -> S:
        left_s = expr_sign(self.left)
        right_s = expr_sign(self.right) if self.right is not None else None

        if self.op == "add":
            return _combine_signs({left_s, right_s})
        if self.op == "sub":
            return _combine_signs({left_s, _negate_sign(right_s)})
        if self.op == "neg":
            return _negate_sign(left_s)
        if self.op in ("mul", "div"):
            if left_s == S.ZERO:
                return S.ZERO
            if self.op == "mul" and right_s == S.ZERO:
                return S.ZERO
            if left_s == S.NONNEG and right_s == S.NONNEG:
                return S.NONNEG
            if left_s == S.NONPOS and right_s == S.NONPOS:
                return S.NONNEG
            if (left_s == S.NONNEG and right_s == S.NONPOS) or (
                left_s == S.NONPOS and right_s == S.NONNEG
            ):
                return S.NONPOS
            return S.UNKNOWN
        if self.op == "pow":
            if expr_curvature(self.right) == C.CONSTANT and not _contains_parameter(
                self.right
            ):
                rval = self.right.value if isinstance(self.right, BaseExpr) else self.right
                try:
                    exp = float(rval)
                    if exp == 0:
                        return S.NONNEG
                    if exp.is_integer() and int(exp) % 2 == 0:
                        return S.NONNEG
                    if exp.is_integer() and int(exp) % 2 == 1 and left_s == S.NONPOS:
                        return S.NONPOS
                except Exception:
                    pass
            if left_s == S.NONNEG:
                return S.NONNEG
            return S.UNKNOWN
        if self.op == "matmul":
            if left_s == S.ZERO or right_s == S.ZERO:
                return S.ZERO
            if left_s == S.NONNEG and right_s == S.NONNEG:
                return S.NONNEG
            if left_s == S.NONPOS and right_s == S.NONPOS:
                return S.NONNEG
            if (left_s == S.NONNEG and right_s == S.NONPOS) or (
                left_s == S.NONPOS and right_s == S.NONNEG
            ):
                return S.NONPOS
            return S.UNKNOWN
        if self.op in ("getitem", "transpose", "flatten"):
            return left_s
        return S.UNKNOWN

    @property
    def curvature(self):
        def negate_curvature(conv):
            if conv == C.CONVEX:
                return C.CONCAVE
            elif conv == C.CONCAVE:
                return C.CONVEX
            else:
                return conv

        def get_const_val(obj):
            return obj.value if isinstance(obj, BaseExpr) else obj

        left = expr_curvature(self.left)
        right = expr_curvature(self.right) if self.right is not None else None

        # Any deterministic operation on constants is constant
        if left == C.CONSTANT and (right is None or right == C.CONSTANT):
            return C.CONSTANT

        if self.op in ("add", "sub"):
            if self.op == "sub":
                right = negate_curvature(right)
            if left == right:
                return left
            elif C.CONSTANT in (left, right):
                return left if right == C.CONSTANT else right
            elif C.AFFINE in (left, right):
                return left if right == C.AFFINE else right
            else:
                return C.UNKNOWN

        elif self.op == "mul":
            if left == C.CONSTANT:
                if right in (C.CONSTANT, C.AFFINE):
                    return right
                ls = expr_sign(self.left)
                if ls in (S.ZERO, S.NONNEG):
                    return right
                elif ls == S.NONPOS:
                    return negate_curvature(right)
            elif right == C.CONSTANT:
                if left in (C.CONSTANT, C.AFFINE):
                    return left
                rs = expr_sign(self.right)
                if rs in (S.ZERO, S.NONNEG):
                    return left
                elif rs == S.NONPOS:
                    return negate_curvature(left)
            return C.UNKNOWN

        elif self.op == "div":
            if right == C.CONSTANT:
                if left in (C.CONSTANT, C.AFFINE):
                    return left
                rs = expr_sign(self.right)
                if rs == S.NONNEG:
                    return left
                elif rs == S.NONPOS:
                    return negate_curvature(left)
            elif left == C.CONSTANT:
                # c / g(x): for g >= 0 concave (or affine), 1/g is convex
                ls = expr_sign(self.left)
                rs = expr_sign(self.right)
                if rs == S.NONNEG and right in (C.AFFINE, C.CONCAVE):
                    if ls in (S.ZERO, S.NONNEG):
                        return C.CONVEX
                    if ls == S.NONPOS:
                        return C.CONCAVE
            return C.UNKNOWN

        elif self.op == "pow":
            if right == C.CONSTANT and not _contains_parameter(self.right):
                right_val = get_const_val(self.right)
                try:
                    exp = float(right_val) if hasattr(right_val, "__float__") else right_val
                except Exception:
                    return C.UNKNOWN
                if not isinstance(exp, (int, float)):
                    return C.UNKNOWN
                is_integer = isinstance(exp, int) or (
                    isinstance(exp, float) and exp.is_integer()
                )

                if exp == 1:
                    return left
                elif exp == 0:
                    return C.CONSTANT

                # Even integer powers >= 2 of affine expressions are convex regardless of sign
                if is_integer and int(exp) % 2 == 0 and int(exp) >= 2:
                    if left == C.AFFINE:
                        return C.CONVEX

                # Sign-aware power rules on nonnegative base (x >= 0):
                # - p >= 1: convex & nondecreasing -> convex(convex) = convex
                # - 0 < p < 1: concave & nondecreasing -> concave(concave) = concave
                # - p < 0: convex & nonincreasing -> convex(concave) = convex
                if expr_sign(self.left) == S.NONNEG:
                    if exp >= 1 and left in (C.AFFINE, C.CONVEX):
                        return C.CONVEX
                    if 0 < exp < 1 and left in (C.AFFINE, C.CONCAVE):
                        return C.CONCAVE
                    if exp < 0 and left in (C.AFFINE, C.CONCAVE):
                        return C.CONVEX

                return C.UNKNOWN
            else:
                return C.UNKNOWN

        elif self.op == "neg":
            return negate_curvature(left)

        elif self.op == "matmul":
            if (left == C.AFFINE and right == C.CONSTANT) or (
                left == C.CONSTANT and right == C.AFFINE
            ):
                return C.AFFINE
            return C.UNKNOWN

        elif self.op in ("getitem", "transpose", "flatten"):
            return left

        raise NotImplementedError(f"Curvature of Expr: {self.op} is not implemented")

    @property
    def shape(self):
        from .variable import Variable

        def get_shape(obj):
            if isinstance(obj, (Expr, Variable)):
                return obj.shape
            elif isinstance(obj, np.ndarray):
                return obj.shape
            elif np.isscalar(obj):
                return ()
            elif isinstance(obj, (slice, tuple)) or obj is ... or obj is Ellipsis:
                return None
            else:
                raise ValueError(f"Cannot determine shape of {type(obj)}")

        left_shape = get_shape(self.left)
        right_shape = get_shape(self.right) if self.right is not None else None

        if self.op in ("add", "sub", "mul", "div"):
            return broadcast_shapes(left_shape, right_shape)

        elif self.op == "pow":
            return left_shape

        elif self.op == "neg":
            return left_shape

        elif self.op == "matmul":
            # Handle vector @ vector -> scalar
            if len(left_shape) == 1 and len(right_shape) == 1:
                if left_shape[0] != right_shape[0]:
                    raise ValueError(
                        f"Incompatible shapes for matmul: {left_shape}, {right_shape}"
                    )
                return ()

            # Track original 1D status before modifying shapes
            original_left_1d = len(left_shape) == 1
            original_right_1d = len(right_shape) == 1

            # Promote 1D to 2D for computation
            if original_left_1d:
                left_shape = (1,) + left_shape  # Row vector
            if original_right_1d:
                right_shape = right_shape + (1,)  # Column vector

            if left_shape[-1] != right_shape[-2]:
                raise ValueError(
                    f"Incompatible shapes for matmul: {left_shape}, {right_shape}"
                )

            left_batch = left_shape[:-2]
            right_batch = right_shape[:-2]

            max_batch_dims = max(len(left_batch), len(right_batch))
            left_batch = (1,) * (max_batch_dims - len(left_batch)) + left_batch
            right_batch = (1,) * (max_batch_dims - len(right_batch)) + right_batch

            batch_shape = []
            for left_dim, right_dim in zip(left_batch, right_batch):
                if left_dim == 1 or right_dim == 1:
                    batch_shape.append(max(left_dim, right_dim))
                elif left_dim == right_dim:
                    batch_shape.append(left_dim)
                else:
                    raise ValueError(
                        f"Incompatible batch dimensions for matmul: {left_shape}, {right_shape}"
                    )

            result_shape = tuple(batch_shape) + (left_shape[-2], right_shape[-1])

            # Remove dimensions that were added for 1D inputs
            if original_left_1d:
                # Remove the leading dimension from result
                result_shape = (
                    result_shape[1:] if len(result_shape) > 1 else result_shape
                )
            if original_right_1d:
                # Remove the trailing dimension from result
                result_shape = result_shape[:-1] if result_shape else ()

            return result_shape

        elif self.op == "getitem":
            if isinstance(self.right, tuple):
                # Expand ellipsis if present
                indices = list(self.right)
                ellipsis_idx = None
                for i, idx in enumerate(indices):
                    if idx is ... or idx is Ellipsis:
                        if ellipsis_idx is not None:
                            raise IndexError(
                                "an index can only have a single ellipsis ('...')"
                            )
                        ellipsis_idx = i

                if ellipsis_idx is not None:
                    # Count non-ellipsis indices
                    n_explicit = len(indices) - 1
                    n_dims = len(left_shape)
                    n_ellipsis_dims = n_dims - n_explicit
                    if n_ellipsis_dims < 0:
                        raise IndexError(
                            f"too many indices for array of dimension {n_dims}"
                        )
                    # Replace ellipsis with appropriate number of slice(None)
                    expanded = indices[:ellipsis_idx]
                    expanded.extend([slice(None)] * n_ellipsis_dims)
                    expanded.extend(indices[ellipsis_idx + 1 :])
                    indices = expanded

                new_shape = []
                orig_shape = list(left_shape)
                dim_idx = 0
                for idx in indices:
                    if dim_idx >= len(orig_shape):
                        raise IndexError(
                            f"too many indices for array of dimension {len(orig_shape)}"
                        )
                    dim_size = orig_shape[dim_idx]
                    if isinstance(idx, slice):
                        start = 0 if idx.start is None else idx.start
                        stop = dim_size if idx.stop is None else idx.stop
                        step = 1 if idx.step is None else idx.step
                        if step == 0:
                            raise ValueError("Slice step cannot be zero")
                        # Normalize negative indices
                        if start < 0:
                            start = max(0, dim_size + start)
                        if stop < 0:
                            stop = max(0, dim_size + stop)
                        # Clamp to valid range
                        start = min(start, dim_size)
                        stop = min(stop, dim_size)
                        new_shape.append(
                            max(0, (stop - start + step - 1) // step)
                            if step > 0
                            else max(0, (start - stop - step - 1) // (-step))
                        )
                        dim_idx += 1
                    elif isinstance(idx, int):
                        # Validate index bounds
                        if idx < -dim_size or idx >= dim_size:
                            raise IndexError(
                                f"index {idx} is out of bounds for axis {dim_idx} with size {dim_size}"
                            )
                        dim_idx += 1
                        continue
                    else:
                        raise ValueError(f"Unsupported index type: {type(idx)}")
                return tuple(new_shape) if new_shape else ()
            elif self.right is ... or self.right is Ellipsis:
                # x[...] returns the same shape
                return left_shape
            elif isinstance(self.right, (int, slice)):
                if isinstance(self.right, int):
                    dim_size = left_shape[0] if left_shape else 0
                    if self.right < -dim_size or self.right >= dim_size:
                        raise IndexError(
                            f"index {self.right} is out of bounds for axis 0 with size {dim_size}"
                        )
                    return left_shape[1:] if len(left_shape) > 1 else ()  # Scalar
                else:
                    dim_size = left_shape[0] if left_shape else 0
                    start = 0 if self.right.start is None else self.right.start
                    stop = dim_size if self.right.stop is None else self.right.stop
                    step = 1 if self.right.step is None else self.right.step
                    if step == 0:
                        raise ValueError("Slice step cannot be zero")
                    # Normalize negative indices
                    if start < 0:
                        start = max(0, dim_size + start)
                    if stop < 0:
                        stop = max(0, dim_size + stop)
                    # Clamp to valid range
                    start = min(start, dim_size)
                    stop = min(stop, dim_size)
                    slice_len = (
                        max(0, (stop - start + step - 1) // step)
                        if step > 0
                        else max(0, (start - stop - step - 1) // (-step))
                    )
                    return (slice_len,) + left_shape[1:]
            else:
                raise ValueError(f"Unsupported index type: {type(self.right)}")

        elif self.op == "transpose":
            return left_shape[::-1]

        elif self.op == "flatten":
            return (np.prod(left_shape),)

        raise NotImplementedError(
            f"Shape inference for operation {self.op} is not implemented"
        )
