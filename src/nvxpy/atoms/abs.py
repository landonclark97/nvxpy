from __future__ import annotations

import autograd.numpy as np

from ..constants import Curvature as C, Sign as S
from ..expression import ExprLike, expr_sign
from .base import Atom


class abs(Atom):
    """Element-wise absolute value (convex for affine, nonneg-convex, or nonpos-concave)."""

    def __init__(self, left: ExprLike) -> None:
        super().__init__("abs", left)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return np.abs(x)

    def _atom_sign(self, left: S, right: S | None = None) -> S:
        return S.ZERO if left == S.ZERO else S.NONNEG

    def _atom_curvature(self, left: C, right: C | None = None) -> C:
        if left == C.AFFINE:
            return C.CONVEX
        arg_sign = expr_sign(self.left)
        if left == C.CONVEX and arg_sign in (S.ZERO, S.NONNEG):
            return C.CONVEX
        if left == C.CONCAVE and arg_sign in (S.ZERO, S.NONPOS):
            return C.CONVEX
        return C.UNKNOWN
