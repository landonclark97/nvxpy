from __future__ import annotations

import autograd.numpy as np

from ..constants import Curvature as C, Sign as S
from ..expression import ExprLike
from .base import Atom


class trace(Atom):
    """Sum along the diagonal of a matrix (preserves curvature)."""

    def __init__(self, left: ExprLike, offset: int = 0) -> None:
        self.offset = offset
        super().__init__("trace", left)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return np.trace(x, offset=self.offset)

    def _atom_sign(self, left: S, right: S | None = None) -> S:
        return left

    def _atom_curvature(self, left: C, right: C | None = None) -> C:
        return left

    @property
    def shape(self) -> tuple[int, ...]:
        return (1,)
