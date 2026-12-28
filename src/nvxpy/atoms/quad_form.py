from __future__ import annotations

import autograd.numpy as np

from ..constants import Curvature as C, Sign as S
from ..expression import BaseExpr, _contains_parameter
from .base import Atom


class quad_form(Atom):
    """Quadratic form x^T P x."""

    def __init__(self, x, P) -> None:
        super().__init__("quad_form", x, P)
        self._p_definiteness: str | None = None

    def _classify_P(self) -> str:
        """Classify constant matrix P as 'zero', 'psd', 'nsd', or 'indefinite'."""
        if self._p_definiteness is not None:
            return self._p_definiteness

        if _contains_parameter(self.right):
            self._p_definiteness = "indefinite"
            return self._p_definiteness

        P_val = self.right.value if isinstance(self.right, BaseExpr) else self.right
        try:
            P_arr = np.asarray(P_val, dtype=float)
            if P_arr.ndim != 2 or P_arr.shape[0] != P_arr.shape[1]:
                self._p_definiteness = "indefinite"
                return self._p_definiteness
            P_sym = 0.5 * (P_arr + P_arr.T)
            eigs = np.linalg.eigvalsh(P_sym)
            scale = max(1.0, float(np.max(np.abs(eigs)))) if eigs.size else 1.0
            tol = 1e-10 * scale
            if np.all(np.abs(eigs) <= tol):
                self._p_definiteness = "zero"
            elif np.all(eigs >= -tol):
                self._p_definiteness = "psd"
            elif np.all(eigs <= tol):
                self._p_definiteness = "nsd"
            else:
                self._p_definiteness = "indefinite"
        except Exception:
            self._p_definiteness = "indefinite"

        return self._p_definiteness

    def _atom_sign(self, left: S, right: S | None = None) -> S:
        if right is not None and not _contains_parameter(self.right):
            from ..expression import expr_curvature

            if expr_curvature(self.right) == C.CONSTANT:
                kind = self._classify_P()
                if kind == "zero":
                    return S.ZERO
                if kind == "psd":
                    return S.NONNEG
                if kind == "nsd":
                    return S.NONPOS
        return S.UNKNOWN

    def _atom_curvature(self, left: C, right: C | None = None) -> C:
        if left in (C.CONSTANT, C.AFFINE) and right == C.CONSTANT:
            kind = self._classify_P()
            if kind == "zero":
                return C.CONSTANT
            if kind == "psd":
                return C.CONVEX
            if kind == "nsd":
                return C.CONCAVE
        return C.UNKNOWN

    def __call__(self, x, P):
        xv = np.ravel(x)
        return xv @ P @ xv

    @property
    def shape(self) -> tuple[int, ...]:
        return (1,)
