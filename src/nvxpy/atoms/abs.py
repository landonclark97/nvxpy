from __future__ import annotations

import autograd.numpy as np

from ..constants import Curvature as C
from ..expression import ExprLike
from .base import Atom


class abs(Atom):
    """Element-wise absolute value (convex for affine arguments)."""

    def __init__(self, left: ExprLike) -> None:
        super().__init__("abs", left)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return np.abs(x)

    def _atom_curvature(self, left: C, right: C | None = None) -> C:
        return C.CONVEX if left == C.AFFINE else C.UNKNOWN
