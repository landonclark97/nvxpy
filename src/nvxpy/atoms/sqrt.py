from __future__ import annotations

import autograd.numpy as np

from ..constants import Curvature as C, Sign as S
from ..expression import ExprLike
from .base import Atom


class sqrt(Atom):
    """Square root (concave and nondecreasing on x >= 0)."""

    def __init__(self, left: ExprLike) -> None:
        super().__init__("sqrt", left)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return np.sqrt(x)

    def _atom_sign(self, left: S, right: S | None = None) -> S:
        return S.ZERO if left == S.ZERO else S.NONNEG

    def _atom_curvature(self, left: C, right: C | None = None) -> C:
        return C.CONCAVE if left in (C.AFFINE, C.CONCAVE) else C.UNKNOWN
