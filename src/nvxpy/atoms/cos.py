from __future__ import annotations

import autograd.numpy as np

from ..expression import ExprLike
from .base import Atom


class cos(Atom):
    """Elementwise cosine."""

    def __init__(self, left: ExprLike) -> None:
        super().__init__("cos", left)

    def __call__(self, x):
        return np.cos(x)
