from __future__ import annotations

import autograd.numpy as np

from ..constants import Curvature as C
from ..expression import ExprLike
from .base import Atom


class log(Atom):
    """Natural logarithm (concave and nondecreasing on x > 0)."""

    def __init__(self, left: ExprLike) -> None:
        super().__init__("log", left)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return np.log(x)

    def _atom_curvature(self, left: C, right: C | None = None) -> C:
        return C.CONCAVE if left in (C.AFFINE, C.CONCAVE) else C.UNKNOWN
