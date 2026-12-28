from __future__ import annotations

import autograd.numpy as np

from ..constants import Curvature as C, EPSILON
from ..expression import ExprLike
from .base import Atom


def _smooth_norm(
    x: np.ndarray, ord: int | float | str = 2, axis: int | None = None
) -> np.ndarray:
    """
    Compute norm with epsilon smoothing to avoid gradient singularity at zero.

    The gradient of ||x|| is x / ||x||, which is undefined when ||x|| = 0.
    We compute sqrt(||x||^2 + eps) instead, which has a well-defined gradient
    everywhere: x / sqrt(||x||^2 + eps).
    """
    if ord == 2 and axis is None:
        # L2 norm (default): sqrt(sum(x^2) + eps)
        return np.sqrt(np.sum(x * x) + EPSILON)
    elif ord == "fro":
        # Frobenius norm: sqrt(sum(x^2) + eps)
        return np.sqrt(np.sum(x * x) + EPSILON)
    elif ord == 1 and axis is None:
        # L1 norm: sum(|x|) - no singularity issue, but use smooth abs
        return np.sum(np.sqrt(x * x + EPSILON))
    elif ord == np.inf and axis is None:
        # Inf norm: max(|x|) - use logsumexp approximation for smoothness
        return np.max(np.sqrt(x * x + EPSILON))
    else:
        # Fall back to numpy for other norms, with post-hoc smoothing
        raw_norm = np.linalg.norm(x, ord=ord, axis=axis)
        return np.sqrt(raw_norm * raw_norm + EPSILON)


class norm(Atom):
    """Vector or matrix norm.

    norm(x, ord=2) computes the L2 norm by default.
    Supports ord=1, 2, inf, 'fro', 'nuc'.

    Curvature rules:
    - For ord >= 1 (or 'fro', 'nuc'): convex for affine arguments
    - For ord < 1: generally non-convex
    """

    def __init__(
        self, left: ExprLike, ord: int | float | str = 2, axis: int | None = None
    ) -> None:
        self.ord = ord
        self.axis = axis
        super().__init__("norm", left)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return _smooth_norm(x, ord=self.ord, axis=self.axis)

    def _atom_curvature(self, left: C, right: C | None = None) -> C:
        o = self.ord
        is_convex_ord = (
            o is None
            or (isinstance(o, (int, float)) and (o >= 1 or np.isposinf(o)))
            or (isinstance(o, str) and o in ("fro", "nuc"))
        )
        # Norm is not globally monotone on R^n, so without nonnegativity sign analysis
        # norm(arg) is only guaranteed convex for affine arguments.
        return C.CONVEX if is_convex_ord and left == C.AFFINE else C.UNKNOWN

    @property
    def shape(self) -> tuple[int, ...]:
        return self._reduced_axis_shape(scalar_shape=(1,))
