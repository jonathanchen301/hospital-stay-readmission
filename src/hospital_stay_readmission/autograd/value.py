"""Array-backed graph node for scalars, vectors, and matrices."""

from __future__ import annotations

import numpy as np

_NUMERIC_KINDS = frozenset("biuf")
_NUMERIC_SCALAR_TYPES = (bool, int, float, np.bool_, np.integer, np.floating)


def _object_array_as_float64(array: np.ndarray) -> np.ndarray:
    for item in array.reshape(-1):
        if not isinstance(item, _NUMERIC_SCALAR_TYPES):
            raise TypeError(f"unsupported dtype {array.dtype}")
    return np.array(array, dtype=np.float64, copy=True)


def _as_float64(data: object) -> np.ndarray:
    if isinstance(data, Value):
        raise TypeError("Value cannot be used as numeric input; pass .data")
    if data is None or isinstance(data, str):
        raise TypeError(f"cannot convert {type(data).__name__} to a numeric array")
    array = np.asarray(data)
    if array.dtype.kind == "O":
        return _object_array_as_float64(array)
    if array.dtype.kind not in _NUMERIC_KINDS:
        raise TypeError(f"unsupported dtype {array.dtype}")
    return np.array(array, dtype=np.float64, copy=True)


def _assign_buffer(buffer: np.ndarray, value: object) -> None:
    array = _as_float64(value)
    if array.shape != buffer.shape:
        raise ValueError(
            f"shape {array.shape} does not match shape {buffer.shape}"
        )
    buffer[...] = array


class Value:
    __slots__ = ("_data", "_grad", "_parents", "_backward")
    __array_ufunc__ = None

    def __init__(
        self,
        data: object,
        *,
        requires_grad: bool = True,
        _parents: tuple[Value, ...] | list[Value] = (),
    ) -> None:
        array = _as_float64(data)
        if array.ndim > 2:
            raise ValueError(
                f"rank {array.ndim} is not supported; expected rank 0, 1, or 2"
            )
        if array.size == 0:
            raise ValueError("empty input is not allowed")
        self._data = array
        self._grad = np.zeros_like(array) if requires_grad else None
        self._parents = tuple(_parents)
        self._backward = None

    @property
    def data(self) -> np.ndarray:
        return self._data

    @data.setter
    def data(self, value: object) -> None:
        _assign_buffer(self._data, value)

    @property
    def grad(self) -> np.ndarray | None:
        return self._grad

    @grad.setter
    def grad(self, value: object) -> None:
        if self._grad is None:
            raise RuntimeError("cannot assign grad when requires_grad is False")
        _assign_buffer(self._grad, value)

    @property
    def requires_grad(self) -> bool:
        return self._grad is not None

    @property
    def shape(self) -> tuple[int, ...]:
        return self._data.shape

    def item(self) -> float:
        if self._data.size != 1:
            raise ValueError(
                f"item() requires a single element, got shape {self._data.shape}"
            )
        return float(self._data.item())

    def zero_grad(self) -> None:
        if self._grad is not None:
            self._grad.fill(0.0)

    def __repr__(self) -> str:
        return f"Value({self._data!r}, requires_grad={self.requires_grad})"
