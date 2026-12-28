from __future__ import annotations

import autograd.numpy as np

from ..constants import Curvature as C, Sign as S
from ..expression import ExprLike
from .base import Atom


class exp(Atom):
    """Exponential function (convex and nondecreasing)."""

    def __init__(self, left: ExprLike) -> None:
        super().__init__("exp", left)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return np.exp(x)

    def _atom_sign(self, left: S, right: S | None = None) -> S:
        return S.NONNEG

    def _atom_curvature(self, left: C, right: C | None = None) -> C:
        return C.CONVEX if left in (C.AFFINE, C.CONVEX) else C.UNKNOWN
