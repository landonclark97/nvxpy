from __future__ import annotations

import threading

import autograd.numpy as np

from .constants import Curvature as C, Sign as S
from .expression import BaseExpr

_thread_local = threading.local()


def _get_next_param_id() -> int:
    """Get the next parameter ID in a thread-safe manner."""
    if not hasattr(_thread_local, "param_id"):
        _thread_local.param_id = 0
    current = _thread_local.param_id
    _thread_local.param_id += 1
    return current


def reset_parameter_ids() -> None:
    """Reset the parameter ID counter for the current thread."""
    _thread_local.param_id = 0


class Parameter(BaseExpr):
    """Symbolic constant whose numeric value can be updated between solves.

    Using a ``Parameter`` instead of a raw Python/NumPy constant allows a
    ``Problem`` to be constructed and compiled once, then solved repeatedly
    for different parameter values without rebuilding or recompiling the
    expression trees::

        target = nvx.Parameter((2,), value=[1.0, 2.0])
        x = nvx.Variable((2,))
        prob = nvx.Problem(nvx.Minimize(nvx.norm(x - target) ** 2), compile=True)
        prob.solve()

        target.value = [3.0, -1.0]
        prob.solve()  # reuses compiled objective & gradients

    Sign properties (``pos=True`` / ``neg=True``) are declared statically at
    construction time and enforced whenever ``.value`` is assigned, keeping
    expression curvature invariant across re-solves.
    """

    __array_priority__ = 100

    def __init__(
        self,
        shape: tuple[int, ...] | int | None = None,
        value=None,
        name: str | None = None,
        pos: bool = False,
        neg: bool = False,
    ) -> None:
        if pos and neg:
            raise ValueError("Parameter cannot be both positive and negative")

        if shape is None:
            if value is not None:
                inferred = np.asarray(value).shape
                shape_tuple = tuple(int(d) for d in inferred)
            else:
                shape_tuple = (1,)
        elif isinstance(shape, int) and not isinstance(shape, bool):
            if shape <= 0:
                raise ValueError("Shape dimensions must be positive integers")
            shape_tuple = (shape,)
        elif isinstance(shape, tuple):
            if not all(isinstance(s, int) and not isinstance(s, bool) for s in shape):
                raise TypeError("Shape must be a tuple of integers")
            if not all(s > 0 for s in shape):
                raise ValueError("Shape must be a tuple of positive integers")
            shape_tuple = shape
        else:
            raise TypeError("Shape must be a tuple of integers, an int, or None")

        param_id = _get_next_param_id()
        self._id = param_id
        self.name = name if name else f"p{param_id}"
        self.shape = shape_tuple
        self.size = int(np.prod(shape_tuple)) if shape_tuple else 1
        self._is_pos = bool(pos)
        self._is_neg = bool(neg)
        self._value = None

        if value is not None:
            self.value = value

    @property
    def value(self):
        return self._value

    @value.setter
    def value(self, val) -> None:
        if val is None:
            self._value = None
            return
        arr = np.asarray(val, dtype=float)
        if arr.size != self.size:
            raise ValueError(
                f"Cannot assign value with {arr.size} elements to parameter "
                f"'{self.name}' with shape {self.shape} ({self.size} elements)"
            )
        arr = arr.reshape(self.shape)
        if self._is_pos and not bool(np.all(arr >= 0)):
            raise ValueError(
                f"Parameter '{self.name}' is declared pos=True; cannot assign negative values"
            )
        if self._is_neg and not bool(np.all(arr <= 0)):
            raise ValueError(
                f"Parameter '{self.name}' is declared neg=True; cannot assign positive values"
            )
        self._value = arr

    def _require_value(self):
        if self._value is None:
            raise ValueError(
                f"Parameter '{self.name}' has no value assigned. "
                "Set param.value before evaluating or solving."
            )
        return self._value

    def __repr__(self) -> str:
        return f"Param({self.name}, shape={self.shape})"

    def __hash__(self) -> int:
        return hash(self._id)

    @property
    def curvature(self) -> C:
        return C.CONSTANT

    @property
    def sign(self) -> S:
        if self._is_pos:
            return S.NONNEG
        if self._is_neg:
            return S.NONPOS
        return S.UNKNOWN
