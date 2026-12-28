from __future__ import annotations

import autograd.numpy as np

from ..expression import ExprLike
from .base import Atom


class sin(Atom):
    """Elementwise sine."""

    def __init__(self, left: ExprLike) -> None:
        super().__init__("sin", left)

    def __call__(self, x):
        return np.sin(x)
