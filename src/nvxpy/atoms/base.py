from __future__ import annotations

import autograd.numpy as np

from ..constants import Curvature as C, Sign as S
from ..expression import BaseExpr, Expr, expr_curvature, expr_sign


class Atom(Expr):
    """Base class for atomic functions in NVXPY.

    Handles universal constant curvature short-circuiting, sign propagation,
    and default elementwise shape propagation.
    """

    @property
    def sign(self) -> S:
        left = expr_sign(self.left)
        right = expr_sign(self.right) if self.right is not None else None
        return self._atom_sign(left, right)

    def _atom_sign(self, left: S, right: S | None = None) -> S:
        """Sign of atom output (default: UNKNOWN)."""
        return S.UNKNOWN

    @property
    def curvature(self) -> C:
        left = expr_curvature(self.left)
        right = expr_curvature(self.right) if self.right is not None else None
        if left == C.CONSTANT and (right is None or right == C.CONSTANT):
            return C.CONSTANT
        return self._atom_curvature(left, right)

    def _atom_curvature(self, left: C, right: C | None = None) -> C:
        """Curvature when at least one input is non-constant (default: UNKNOWN)."""
        return C.UNKNOWN

    @property
    def shape(self) -> tuple[int, ...]:
        """Default elementwise unary shape propagation."""
        if isinstance(self.left, BaseExpr):
            return self.left.shape
        return np.shape(self.left) or (1,)

    def _reduced_axis_shape(
        self, scalar_shape: tuple[int, ...] = (1,)
    ) -> tuple[int, ...]:
        """Shape after reducing `self.left` along `self.axis`."""
        axis = getattr(self, "axis", None)
        if axis is None:
            return scalar_shape
        arg_shape = (
            self.left.shape if isinstance(self.left, BaseExpr) else np.shape(self.left)
        )
        ndim = len(arg_shape)
        norm_axis = axis if axis >= 0 else ndim + axis
        if norm_axis < 0 or norm_axis >= ndim:
            raise ValueError(
                f"axis {axis} is out of bounds for array of dimension {ndim}"
            )
        result = list(arg_shape)
        result.pop(norm_axis)
        return tuple(result) if result else scalar_shape
