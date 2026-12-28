from __future__ import annotations

import autograd.numpy as np

from ..expression import ExprLike
from .base import Atom


class det(Atom):
    """Matrix determinant (generally non-convex)."""

    def __init__(self, left: ExprLike) -> None:
        super().__init__("det", left)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return np.linalg.det(x)

    @property
    def shape(self) -> tuple[int, ...]:
        return (1,)
