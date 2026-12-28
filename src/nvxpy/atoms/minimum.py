from __future__ import annotations

import autograd.numpy as np

from ..constants import Curvature as C, Sign as S
from ..expression import BaseExpr, ExprLike, broadcast_shapes
from .base import Atom


class minimum(Atom):
    """Element-wise minimum of two arrays (concave for constant/affine/concave inputs)."""

    def __init__(self, left: ExprLike, right: ExprLike) -> None:
        super().__init__("minimum", left, right)

    def __call__(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return np.minimum(x, y)

    def _atom_sign(self, left: S, right: S | None = None) -> S:
        if left == S.ZERO and right == S.ZERO:
            return S.ZERO
        if left in (S.ZERO, S.NONPOS) or right in (S.ZERO, S.NONPOS):
            return S.NONPOS
        if left == S.NONNEG and right == S.NONNEG:
            return S.NONNEG
        return S.UNKNOWN

    def _atom_curvature(self, left: C, right: C | None = None) -> C:
        if left in (C.CONSTANT, C.AFFINE, C.CONCAVE) and right in (
            C.CONSTANT,
            C.AFFINE,
            C.CONCAVE,
        ):
            return C.CONCAVE
        return C.UNKNOWN

    @property
    def shape(self) -> tuple[int, ...]:
        left_shape = (
            self.left.shape if isinstance(self.left, BaseExpr) else np.shape(self.left)
        )
        right_shape = (
            self.right.shape
            if isinstance(self.right, BaseExpr)
            else np.shape(self.right)
        )
        return broadcast_shapes(left_shape, right_shape)
