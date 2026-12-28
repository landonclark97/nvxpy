from __future__ import annotations

from typing import Sequence

import autograd.numpy as np

from ..constants import Curvature as C, Sign as S
from ..expression import BaseExpr
from .base import Atom


def _elem_shape(item) -> tuple[int, ...]:
    if isinstance(item, BaseExpr):
        return item.shape
    return np.shape(item)


class hstack(Atom):
    """Stack expressions horizontally (column-wise for 2-D, concatenation for 1-D)."""

    def __init__(self, exprs: Sequence) -> None:
        items = tuple(exprs)
        if len(items) == 0:
            raise ValueError("hstack requires at least one expression")
        super().__init__("hstack", items)

    def _atom_sign(self, left: S, right: S | None = None) -> S:
        return left

    def _atom_curvature(self, left: C, right: C | None = None) -> C:
        return left

    def __call__(self, vals):
        return np.hstack(vals)

    @property
    def shape(self) -> tuple[int, ...]:
        shapes = [np.atleast_1d(np.empty(_elem_shape(e))).shape for e in self.left]
        if all(len(s) == 1 for s in shapes):
            return (sum(s[0] for s in shapes),)
        return (shapes[0][0], sum(s[1] for s in shapes))


class vstack(Atom):
    """Stack expressions vertically (row-wise)."""

    def __init__(self, exprs: Sequence) -> None:
        items = tuple(exprs)
        if len(items) == 0:
            raise ValueError("vstack requires at least one expression")
        super().__init__("vstack", items)

    def _atom_sign(self, left: S, right: S | None = None) -> S:
        return left

    def _atom_curvature(self, left: C, right: C | None = None) -> C:
        return left

    def __call__(self, vals):
        return np.vstack(vals)

    @property
    def shape(self) -> tuple[int, ...]:
        shapes = [np.atleast_2d(np.empty(_elem_shape(e))).shape for e in self.left]
        return (sum(s[0] for s in shapes), shapes[0][1])
