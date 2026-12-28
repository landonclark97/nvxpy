from __future__ import annotations

import autograd.numpy as np

from ..constants import Curvature as C, Sign as S
from ..expression import expr_sign
from .base import Atom


class huber(Atom):
    """Elementwise Huber penalty: x^2 for |x| <= M, 2*M*|x| - M^2 for |x| > M."""

    def __init__(self, x, M: float = 1.0) -> None:
        if not isinstance(M, (int, float)) or isinstance(M, bool) or M <= 0:
            raise ValueError(f"Huber threshold M must be a positive number, got {M}")
        super().__init__("huber", x)
        self.M = float(M)

    def _atom_sign(self, left: S, right: S | None = None) -> S:
        return S.NONNEG

    def _atom_curvature(self, left: C, right: C | None = None) -> C:
        if left == C.AFFINE:
            return C.CONVEX
        ls = expr_sign(self.left)
        if left == C.CONVEX and ls in (S.ZERO, S.NONNEG):
            return C.CONVEX
        if left == C.CONCAVE and ls in (S.ZERO, S.NONPOS):
            return C.CONVEX
        return C.UNKNOWN

    def __call__(self, x):
        ax = np.abs(x)
        return np.where(ax <= self.M, x * x, 2.0 * self.M * ax - self.M * self.M)
