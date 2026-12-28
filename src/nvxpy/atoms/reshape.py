from __future__ import annotations

import autograd.numpy as np

from ..constants import Curvature as C, Sign as S
from ..expression import BaseExpr
from .base import Atom


class reshape(Atom):
    """Reshape an expression to a target shape (linear bijection)."""

    def __init__(self, x, shape: tuple[int, ...] | int) -> None:
        if isinstance(shape, int) and not isinstance(shape, bool):
            target = (shape,)
        elif isinstance(shape, (tuple, list)):
            target = tuple(int(d) for d in shape)
        else:
            raise TypeError("shape must be an int or tuple of ints")
        if len(target) == 0:
            raise ValueError("shape must be non-empty")
        super().__init__("reshape", x)
        self._target_shape = target

    def _atom_sign(self, left: S, right: S | None = None) -> S:
        return left

    def _atom_curvature(self, left: C, right: C | None = None) -> C:
        return left

    def __call__(self, x):
        return np.reshape(x, self._target_shape)

    @property
    def shape(self) -> tuple[int, ...]:
        if -1 not in self._target_shape:
            return self._target_shape
        in_shape = (
            self.left.shape if isinstance(self.left, BaseExpr) else np.shape(self.left)
        )
        total = int(np.prod(in_shape)) if in_shape else 1
        known = 1
        neg_idx = None
        for idx, d in enumerate(self._target_shape):
            if d == -1:
                if neg_idx is not None:
                    raise ValueError("Can only specify one unknown dimension (-1)")
                neg_idx = idx
            else:
                known *= d
        if total % known != 0:
            raise ValueError(
                f"Cannot reshape size {total} into shape {self._target_shape}"
            )
        resolved = list(self._target_shape)
        resolved[neg_idx] = total // known
        return tuple(resolved)
