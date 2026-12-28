from __future__ import annotations

import autograd.numpy as np

from ..expression import BaseExpr, ExprLike
from ..overrides import svd
from .base import Atom


class PolarDecomposition(Atom):
    """Polar decomposition of a matrix (orthogonal factor R from X = R @ P)."""

    def __init__(self, left: ExprLike) -> None:
        super().__init__("polar_decomp", left)
        if isinstance(left, BaseExpr):
            if len(left.shape) != 2:
                raise ValueError("PolarDecomposition requires a 2D matrix input")
        elif hasattr(left, "shape"):
            if len(left.shape) != 2:
                raise ValueError("PolarDecomposition requires a 2D matrix input")

    def __call__(self, x: np.ndarray) -> np.ndarray:
        U, _, Vt = svd(x, full_matrices=False)
        det_UVt = np.linalg.det(U @ Vt)
        S = np.ones((x.shape[0],))
        S[-1] = np.sign(det_UVt)
        return U @ np.diag(S) @ Vt
