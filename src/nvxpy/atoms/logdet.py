from __future__ import annotations

import autograd.numpy as np

from ..expression import ExprLike
from .base import Atom


class logdet(Atom):
    """Log-determinant of a matrix (concave on the positive definite cone)."""

    def __init__(self, left: ExprLike) -> None:
        super().__init__("logdet", left)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return np.log(np.linalg.det(x))

    @property
    def shape(self) -> tuple[int, ...]:
        return (1,)
