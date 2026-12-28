from __future__ import annotations

import autograd.numpy as np

from ..constants import Curvature as C, Sign as S
from ..expression import ExprLike
from .base import Atom


class sum(Atom):
    """Sum of array elements along an axis (preserves curvature)."""

    def __init__(self, left: ExprLike, axis: int | None = None) -> None:
        self.axis = axis
        super().__init__("sum", left)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return np.sum(x, axis=self.axis)

    def _atom_sign(self, left: S, right: S | None = None) -> S:
        return left

    def _atom_curvature(self, left: C, right: C | None = None) -> C:
        return left

    @property
    def shape(self) -> tuple[int, ...]:
        return self._reduced_axis_shape(scalar_shape=())
