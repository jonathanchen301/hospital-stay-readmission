"""Array-backed graph node for scalars, vectors, and matrices."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

_NUMERIC_KINDS = frozenset("biuf")
_NUMERIC_SCALAR_TYPES = (bool, int, float, np.bool_, np.integer, np.floating)
_WRAP_HINT = "wrap it with Value(array, requires_grad=False)"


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


def _as_operand(other: object) -> Value:
    if isinstance(other, Value):
        return other
    if isinstance(other, _NUMERIC_SCALAR_TYPES):
        return Value(other, requires_grad=False)
    if isinstance(other, np.ndarray):
        if other.ndim == 0:
            return Value(other, requires_grad=False)
        raise TypeError(f"raw array operand is not allowed; {_WRAP_HINT}")
    if other is None or isinstance(other, (str, complex)):
        raise TypeError(f"cannot use {type(other).__name__} as an operand")
    if np.asarray(other).ndim != 0:
        raise TypeError(f"raw non-scalar operand is not allowed; {_WRAP_HINT}")
    return Value(other, requires_grad=False)


def _require_elementwise_shapes(left: Value, right: Value) -> None:
    if left.shape == right.shape or left.shape == () or right.shape == ():
        return
    raise ValueError(
        f"shapes {left.shape} and {right.shape} must be equal or one rank 0"
    )


def _accumulate(operand: Value, local: np.ndarray) -> None:
    if operand._grad is None:
        return
    contribution = np.asarray(local, dtype=np.float64)
    if operand._data.ndim == 0:
        contribution = np.asarray(contribution.sum(), dtype=np.float64)
    operand.grad += contribution


def _result_node(
    data: np.ndarray,
    operands: tuple[Value, ...],
    backward: Callable[[np.ndarray], None],
) -> Value:
    tracked = tuple(operand for operand in operands if operand.requires_grad)
    out = Value(data, requires_grad=bool(tracked), _parents=tracked)
    if tracked:
        out._backward = backward
    return out


def _passthrough_grad(
    grad: np.ndarray, _left: Value, _right: Value
) -> np.ndarray:
    return grad


def _mul_left_grad(grad: np.ndarray, _left: Value, right: Value) -> np.ndarray:
    return grad * right._data


def _mul_right_grad(grad: np.ndarray, left: Value, _right: Value) -> np.ndarray:
    return grad * left._data


def _elementwise(
    left: Value,
    other: object,
    forward: Callable[[np.ndarray, np.ndarray], np.ndarray],
    left_local: Callable[[np.ndarray, Value, Value], np.ndarray],
    right_local: Callable[[np.ndarray, Value, Value], np.ndarray],
) -> Value:
    right = _as_operand(other)
    _require_elementwise_shapes(left, right)

    def backward(grad: np.ndarray) -> None:
        _accumulate(left, left_local(grad, left, right))
        _accumulate(right, right_local(grad, left, right))

    return _result_node(forward(left._data, right._data), (left, right), backward)


def _stable_sigmoid(data: np.ndarray) -> np.ndarray:
    return np.exp(np.minimum(data, 0.0)) / (1.0 + np.exp(-np.abs(data)))


def _stable_softplus(data: np.ndarray) -> np.ndarray:
    return np.maximum(data, 0.0) + np.log1p(np.exp(-np.abs(data)))


def _unary(
    operand: Value,
    data: np.ndarray,
    derivative: Callable[[], np.ndarray],
) -> Value:
    def backward(grad: np.ndarray) -> None:
        _accumulate(operand, grad * derivative())

    return _result_node(data, (operand,), backward)


def _require_matmul_shapes(left: Value, right: Value) -> None:
    if left._data.ndim not in (1, 2) or right._data.ndim != 1:
        raise ValueError(
            f"matmul expects rank 1 or 2 @ rank 1, got {left.shape} @ {right.shape}"
        )
    if left._data.shape[-1] != right._data.shape[0]:
        raise ValueError(
            f"matmul inner dimensions do not match: {left.shape} @ {right.shape}"
        )


class Value:
    __slots__ = ("_data", "_grad", "_parents", "_backward")
    __array_ufunc__ = None

    def __init__(self, data: object, *, requires_grad: bool = True, _parents: tuple[Value, ...] | list[Value] = ()) -> None:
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
        self._backward: Callable[[np.ndarray], None] | None = None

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

    def __array_function__(self, func, types, args, kwargs):
        return NotImplemented

    def __add__(self, other: object) -> Value:
        return _elementwise(
            self, other, np.add, _passthrough_grad, _passthrough_grad
        )

    def __mul__(self, other: object) -> Value:
        return _elementwise(
            self, other, np.multiply, _mul_left_grad, _mul_right_grad
        )

    def __neg__(self) -> Value:
        return self * -1.0

    def __sub__(self, other: object) -> Value:
        return self + (-_as_operand(other))

    def __rsub__(self, other: object) -> Value:
        return _as_operand(other) + (-self)

    def __matmul__(self, other: object) -> Value:
        if not isinstance(other, Value):
            raise TypeError("matmul requires both operands to be Value")
        _require_matmul_shapes(self, other)
        left = self
        right = other

        def backward(grad: np.ndarray) -> None:
            if left._data.ndim == 1:
                _accumulate(left, grad * right._data)
                _accumulate(right, grad * left._data)
                return
            if left.requires_grad:
                _accumulate(left, np.outer(grad, right._data))
            if right.requires_grad:
                _accumulate(right, left._data.T @ grad)

        return _result_node(left._data @ right._data, (left, right), backward)

    def sum(self) -> Value:
        source = self

        def backward(grad: np.ndarray) -> None:
            _accumulate(source, grad)

        return _result_node(np.asarray(source._data.sum()), (source,), backward)

    def mean(self) -> Value:
        return self.sum() * (1.0 / self._data.size)

    def exp(self) -> Value:
        forwarded = np.exp(self._data)
        return _unary(self, forwarded, lambda: forwarded)

    def log(self) -> Value:
        source = self
        return _unary(source, np.log(source._data), lambda: 1.0 / source._data)

    def sigmoid(self) -> Value:
        forwarded = _stable_sigmoid(self._data)
        return _unary(self, forwarded, lambda: forwarded * (1.0 - forwarded))

    def softplus(self) -> Value:
        data = self._data
        return _unary(self, _stable_softplus(data), lambda: _stable_sigmoid(data))

    __radd__ = __add__
    __rmul__ = __mul__
