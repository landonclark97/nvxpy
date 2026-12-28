from __future__ import annotations

import autograd.numpy as np

from ..constants import Curvature as C
from .base import Atom


class log_sum_exp(Atom):
    """Numerically stable log(sum(exp(x), axis=axis))."""

    def __init__(self, x, axis: int | None = None) -> None:
        super().__init__("log_sum_exp", x)
        self.axis = axis

    def _atom_curvature(self, left: C, right: C | None = None) -> C:
        if left in (C.AFFINE, C.CONVEX):
            return C.CONVEX
        return C.UNKNOWN

    def __call__(self, x):
        if self.axis is None:
            m = np.max(x)
            return m + np.log(np.sum(np.exp(x - m)))
        m = np.max(x, axis=self.axis, keepdims=True)
        shifted = np.exp(x - m)
        return np.squeeze(m, axis=self.axis) + np.log(np.sum(shifted, axis=self.axis))

    @property
    def shape(self) -> tuple[int, ...]:
        return self._reduced_axis_shape()
