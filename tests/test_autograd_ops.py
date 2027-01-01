import gc
import weakref
from array import array

import numpy as np
import pytest

from hospital_stay_readmission.autograd import Value


def _assert_float64_result(result, expected, shape):
    assert isinstance(result, Value)
    assert result.shape == shape
    assert result.data.dtype == np.float64
    np.testing.assert_array_equal(result.data, expected)


@pytest.mark.parametrize(
    "left_data, right_data, expected, shape",
    [
        (
            [3.5, 4.5, 5.5],
            [6.5, 7.5, 8.5],
            [10.0, 12.0, 14.0],
            (3,),
        ),
        (
            [[3.5, 4.5], [5.5, 6.5]],
            [[7.5, 8.5], [9.5, 10.5]],
            [[11.0, 13.0], [15.0, 17.0]],
            (2, 2),
        ),
        (3.5, 4.5, 8.0, ()),
        ([3.5, 4.5, 5.5], 6.5, [10.0, 11.0, 12.0], (3,)),
        (6.5, [3.5, 4.5, 5.5], [10.0, 11.0, 12.0], (3,)),
    ],
)
def test_add_forward_matches_numpy(left_data, right_data, expected, shape):
    left = Value(left_data)
    right = Value(right_data)
    _assert_float64_result(left + right, expected, shape)
    np.testing.assert_array_equal((left + right).data, np.asarray(left_data) + np.asarray(right_data))


@pytest.mark.parametrize(
    "left_data, right_data, expected, shape",
    [
        (
            [3.5, 4.5, 5.5],
            [6.5, 7.5, 8.5],
            [22.75, 33.75, 46.75],
            (3,),
        ),
        (
            [[3.5, 4.5], [5.5, 6.5]],
            [[7.5, 8.5], [9.5, 10.5]],
            [[26.25, 38.25], [52.25, 68.25]],
            (2, 2),
        ),
        (3.5, 4.5, 15.75, ()),
        ([3.5, 4.5, 5.5], 6.5, [22.75, 29.25, 35.75], (3,)),
        (6.5, [3.5, 4.5, 5.5], [22.75, 29.25, 35.75], (3,)),
    ],
)
def test_mul_forward_matches_numpy(left_data, right_data, expected, shape):
    left = Value(left_data)
    right = Value(right_data)
    _assert_float64_result(left * right, expected, shape)
    np.testing.assert_array_equal((left * right).data, np.asarray(left_data) * np.asarray(right_data))


@pytest.mark.parametrize(
    "expression, expected",
    [
        (lambda v: 2.5 * v, [8.75, 11.25, 13.75]),
        (lambda v: v * 2.5, [8.75, 11.25, 13.75]),
        (lambda v: 3 + v, [6.5, 7.5, 8.5]),
        (lambda v: v + 3, [6.5, 7.5, 8.5]),
        (lambda v: np.float64(2.5) * v, [8.75, 11.25, 13.75]),
        (lambda v: np.int64(3) + v, [6.5, 7.5, 8.5]),
        (lambda v: np.array(2.5) * v, [8.75, 11.25, 13.75]),
        (lambda v: memoryview(np.array(2.5)) * v, [8.75, 11.25, 13.75]),
    ],
)
def test_scalar_constants_wrap_as_untracked(expression, expected):
    vector = Value([3.5, 4.5, 5.5])
    result = expression(vector)
    _assert_float64_result(result, expected, (3,))
    assert result._parents == (vector,)


def test_negation_and_subtraction_forward():
    vector = Value([3.5, 4.5, 5.5])
    left = Value([6.5, 7.5, 8.5])
    right = Value([3.5, 4.5, 5.5])
    _assert_float64_result(-vector, [-3.5, -4.5, -5.5], (3,))
    _assert_float64_result(left - right, [3.0, 3.0, 3.0], (3,))
    _assert_float64_result(vector - 1.5, [2.0, 3.0, 4.0], (3,))
    _assert_float64_result(1.5 - vector, [-2.0, -3.0, -4.0], (3,))


def test_matmul_forward_matrix_vector_and_dot():
    matrix = Value(
        [
            [3.5, 4.5, 5.5],
            [6.5, 7.5, 8.5],
            [9.5, 10.5, 11.5],
            [12.5, 13.5, 14.5],
        ]
    )
    vector = Value([3.5, 4.5, 5.5])
    product = matrix @ vector
    expected = matrix.data @ vector.data
    _assert_float64_result(product, expected, (4,))

    left = Value([3.5, 4.5, 5.5])
    right = Value([6.5, 7.5, 8.5])
    dot = left @ right
    _assert_float64_result(dot, left.data @ right.data, ())


@pytest.mark.parametrize(
    "data, shape",
    [
        ([3.5, 4.5, 5.5], (3,)),
        ([[3.5, 4.5, 5.5], [6.5, 7.5, 8.5]], (2, 3)),
        (3.5, ()),
    ],
)
def test_sum_and_mean_forward(data, shape):
    value = Value(data)
    summed = value.sum()
    averaged = value.mean()
    _assert_float64_result(summed, np.asarray(data).sum(), ())
    assert averaged.shape == ()
    assert averaged.data.dtype == np.float64
    np.testing.assert_allclose(averaged.data, np.mean(data))


@pytest.mark.parametrize("size", [3, 12])
def test_mean_forward_uses_reciprocal_size(size):
    data = np.linspace(3.5, 8.5, size)
    value = Value(data)
    np.testing.assert_allclose(value.mean().data, np.mean(data))


def test_add_rule_equal_shapes_and_rank_zero():
    left = Value([3.5, 4.5, 5.5])
    right = Value([6.5, 7.5, 8.5])
    seed = np.array([0.3, 0.7, 1.1])
    out = left + right
    out._backward(seed)
    np.testing.assert_array_equal(left.grad, seed)
    np.testing.assert_array_equal(right.grad, seed)

    array = Value([3.5, 4.5, 5.5])
    scalar = Value(6.5)
    mixed = array + scalar
    mixed._backward(seed)
    np.testing.assert_array_equal(array.grad, seed)
    assert scalar.grad.shape == ()
    np.testing.assert_array_equal(scalar.grad, seed.sum())

    scalar_left = Value(6.5)
    array_right = Value([3.5, 4.5, 5.5])
    reverse = scalar_left + array_right
    reverse._backward(seed)
    assert scalar_left.grad.shape == ()
    np.testing.assert_array_equal(scalar_left.grad, seed.sum())
    np.testing.assert_array_equal(array_right.grad, seed)


def test_mul_rule_equal_shapes_and_rank_zero():
    left = Value([3.5, 4.5, 5.5])
    right = Value([6.5, 7.5, 8.5])
    seed = np.array([0.3, 0.7, 1.1])
    out = left * right
    out._backward(seed)
    np.testing.assert_array_equal(left.grad, seed * right.data)
    np.testing.assert_array_equal(right.grad, seed * left.data)

    array = Value([3.5, 4.5, 5.5])
    scalar = Value(6.5)
    mixed = array * scalar
    mixed._backward(seed)
    np.testing.assert_array_equal(array.grad, seed * scalar.data)
    assert scalar.grad.shape == ()
    np.testing.assert_array_equal(scalar.grad, (seed * array.data).sum())

    scalar_left = Value(6.5)
    array_right = Value([3.5, 4.5, 5.5])
    reverse = scalar_left * array_right
    reverse._backward(seed)
    assert scalar_left.grad.shape == ()
    np.testing.assert_array_equal(scalar_left.grad, (seed * array_right.data).sum())
    np.testing.assert_array_equal(array_right.grad, seed * scalar_left.data)


def test_matmul_rule_matrix_vector_and_dot():
    matrix = Value(
        [
            [3.5, 4.5, 5.5],
            [6.5, 7.5, 8.5],
            [9.5, 10.5, 11.5],
            [12.5, 13.5, 14.5],
        ]
    )
    vector = Value([3.5, 4.5, 5.5])
    seed = np.array([0.3, 0.7, 1.1, 1.9])
    product = matrix @ vector
    product._backward(seed)
    np.testing.assert_array_equal(matrix.grad, np.outer(seed, vector.data))
    np.testing.assert_array_equal(vector.grad, matrix.data.T @ seed)

    left = Value([3.5, 4.5, 5.5])
    right = Value([6.5, 7.5, 8.5])
    dot = left @ right
    scale = np.array(1.7)
    dot._backward(scale)
    np.testing.assert_array_equal(left.grad, scale * right.data)
    np.testing.assert_array_equal(right.grad, scale * left.data)


def test_sum_and_mean_rules():
    matrix = Value([[3.5, 4.5, 5.5], [6.5, 7.5, 8.5]])
    summed = matrix.sum()
    summed._backward(np.array(2.5))
    np.testing.assert_array_equal(matrix.grad, np.full((2, 3), 2.5))

    vector = Value([3.5, 4.5, 5.5])
    averaged = vector.mean()
    averaged._backward(np.array(3.0))
    for parent in averaged._parents:
        if parent._backward is not None:
            parent._backward(parent.grad)
    np.testing.assert_allclose(vector.grad, np.ones(3))


def test_negation_and_subtraction_rules():
    left = Value([3.5, 4.5, 5.5])
    right = Value([6.5, 7.5, 8.5])
    seed = np.array([0.3, 0.7, 1.1])
    difference = left - right
    difference._backward(seed)
    for parent in difference._parents:
        if parent._backward is not None:
            parent._backward(parent.grad)
    np.testing.assert_array_equal(left.grad, seed)
    np.testing.assert_array_equal(right.grad, -seed)

    vector = Value([3.5, 4.5, 5.5])
    reverse = 1.5 - vector
    reverse._backward(seed)
    for parent in reverse._parents:
        if parent._backward is not None:
            parent._backward(parent.grad)
    np.testing.assert_array_equal(vector.grad, -seed)


def test_repeated_operands_accumulate_twice():
    vector = Value([3.5, 4.5, 5.5])
    seed = np.array([0.3, 0.7, 1.1])

    summed = vector + vector
    assert summed._parents == (vector, vector)
    summed._backward(seed)
    np.testing.assert_array_equal(vector.grad, 2.0 * seed)

    vector.zero_grad()
    squared = vector * vector
    assert squared._parents == (vector, vector)
    squared._backward(seed)
    np.testing.assert_array_equal(vector.grad, 2.0 * vector.data * seed)

    vector.zero_grad()
    dot = vector @ vector
    assert dot._parents == (vector, vector)
    scale = np.array(1.7)
    dot._backward(scale)
    np.testing.assert_array_equal(vector.grad, 2.0 * scale * vector.data)


def test_rules_accumulate_into_existing_grad_and_keep_buffer():
    left = Value([3.5, 4.5, 5.5])
    right = Value([6.5, 7.5, 8.5])
    left.grad = np.array([0.2, 0.4, 0.6])
    buffer = left.grad
    seed = np.array([0.3, 0.7, 1.1])
    first = left + right
    first._backward(seed)
    assert left.grad is buffer
    np.testing.assert_array_equal(left.grad, np.array([0.2, 0.4, 0.6]) + seed)

    second = left * Value(3.5)
    second._backward(seed)
    assert left.grad is buffer
    np.testing.assert_array_equal(
        left.grad, np.array([0.2, 0.4, 0.6]) + seed + seed * 3.5
    )


def test_tracking_filters_untracked_parents():
    tracked = Value([3.5, 4.5, 5.5])
    untracked = Value([6.5, 7.5, 8.5], requires_grad=False)
    mixed = tracked + untracked
    assert mixed.requires_grad is True
    assert mixed._parents == (tracked,)
    assert callable(mixed._backward)
    np.testing.assert_array_equal(mixed.grad, np.zeros(3))

    reverse = untracked + tracked
    assert reverse._parents == (tracked,)

    neither = untracked + Value([3.5, 4.5, 5.5], requires_grad=False)
    assert neither.requires_grad is False
    assert neither._parents == ()
    assert neither._backward is None
    assert neither.grad is None

    features = Value(
        [
            [3.5, 4.5, 5.5],
            [6.5, 7.5, 8.5],
            [9.5, 10.5, 11.5],
            [12.5, 13.5, 14.5],
        ],
        requires_grad=False,
    )
    weights = Value([3.5, 4.5, 5.5])
    product = features @ weights
    assert product._parents == (weights,)


def test_untracked_operands_keep_grad_none():
    features = Value(
        [
            [3.5, 4.5, 5.5],
            [6.5, 7.5, 8.5],
            [9.5, 10.5, 11.5],
            [12.5, 13.5, 14.5],
        ],
        requires_grad=False,
    )
    weights = Value([3.5, 4.5, 5.5])
    seed = np.array([0.3, 0.7, 1.1, 1.9])
    product = features @ weights
    product._backward(seed)
    assert features.grad is None
    np.testing.assert_array_equal(weights.grad, features.data.T @ seed)

    labels = Value([3.5, 4.5, 5.5], requires_grad=False)
    logits = Value([6.5, 7.5, 8.5])
    scaled = labels * logits
    scaled_seed = np.array([0.3, 0.7, 1.1])
    scaled._backward(scaled_seed)
    assert labels.grad is None
    np.testing.assert_array_equal(logits.grad, scaled_seed * labels.data)

    matrix = Value(
        [
            [3.5, 4.5, 5.5],
            [6.5, 7.5, 8.5],
            [9.5, 10.5, 11.5],
            [12.5, 13.5, 14.5],
        ]
    )
    frozen = Value([3.5, 4.5, 5.5], requires_grad=False)
    mixed = matrix @ frozen
    mixed._backward(seed)
    np.testing.assert_array_equal(matrix.grad, np.outer(seed, frozen.data))
    assert frozen.grad is None


def test_operation_leaves_operands_unchanged_and_unshared():
    left = Value([3.5, 4.5, 5.5])
    right = Value([6.5, 7.5, 8.5])
    left_before = left.data.copy()
    right_before = right.data.copy()
    result = left + right
    np.testing.assert_array_equal(left.data, left_before)
    np.testing.assert_array_equal(right.data, right_before)
    assert not np.shares_memory(result.data, left.data)
    assert not np.shares_memory(result.data, right.data)


@pytest.mark.parametrize(
    "left_data, right_data",
    [
        ([3.5, 4.5, 5.5], [6.5, 7.5]),
        ([[3.5], [4.5], [5.5]], [6.5, 7.5, 8.5]),
        ([3.5], [6.5, 7.5, 8.5]),
        ([[3.5, 4.5, 5.5], [6.5, 7.5, 8.5], [9.5, 10.5, 11.5], [12.5, 13.5, 14.5]], [3.5, 4.5, 5.5]),
    ],
)
def test_elementwise_shape_mismatches_raise(left_data, right_data):
    left = Value(left_data)
    right = Value(right_data)
    with pytest.raises(ValueError, match="shape"):
        left + right
    with pytest.raises(ValueError, match="shape"):
        left * right


def test_elementwise_equal_and_scalar_shapes_are_accepted():
    vector = Value([3.5, 4.5, 5.5])
    other = Value([6.5, 7.5, 8.5])
    scalar = Value(4.5)
    assert (vector + other).shape == (3,)
    assert (scalar + vector).shape == (3,)
    assert (vector + scalar).shape == (3,)
    assert (scalar + Value(6.5)).shape == ()


@pytest.mark.parametrize(
    "left_data, right_data",
    [
        (3.5, [6.5, 7.5, 8.5]),
        ([3.5, 4.5, 5.5], [[6.5], [7.5], [8.5]]),
        (
            [[3.5, 4.5], [5.5, 6.5]],
            [[7.5, 8.5], [9.5, 10.5]],
        ),
        ([3.5, 4.5], [6.5, 7.5, 8.5]),
        (
            [[3.5, 4.5, 5.5], [6.5, 7.5, 8.5]],
            [3.5, 4.5],
        ),
    ],
)
def test_matmul_rejected_shapes_raise(left_data, right_data):
    with pytest.raises(ValueError):
        Value(left_data) @ Value(right_data)


@pytest.mark.parametrize(
    "raw",
    [
        [3.5, 4.5, 5.5],
        (3.5, 4.5, 5.5),
        np.array([3.5, 4.5, 5.5]),
        range(3, 6),
        array("d", [3.5, 4.5, 5.5]),
        memoryview(np.array([3.5, 4.5, 5.5])),
        "label",
        None,
        1 + 2j,
    ],
)
def test_raw_operands_raise_type_error_on_both_sides(raw):
    vector = Value([3.5, 4.5, 5.5])
    for operator in (
        lambda left, right: left + right,
        lambda left, right: left * right,
        lambda left, right: left - right,
    ):
        with pytest.raises(TypeError) as left_error:
            operator(vector, raw)
        with pytest.raises(TypeError) as right_error:
            operator(raw, vector)
        if not isinstance(raw, (str, type(None), complex)):
            assert "requires_grad=False" in str(left_error.value)
            assert "requires_grad=False" in str(right_error.value)


@pytest.mark.parametrize(
    "raw, type_name",
    [
        (None, "NoneType"),
        ("label", "str"),
        (1 + 2j, "complex"),
    ],
)
def test_invalid_scalar_operands_name_the_rejected_type(raw, type_name):
    vector = Value([3.5, 4.5, 5.5])
    pattern = f"cannot use {type_name} as an operand"
    with pytest.raises(TypeError, match=pattern):
        vector + raw
    with pytest.raises(TypeError, match=pattern):
        raw + vector
    with pytest.raises(TypeError, match=pattern):
        vector * raw
    with pytest.raises(TypeError, match=pattern):
        raw * vector
    with pytest.raises(TypeError, match=pattern):
        vector - raw
    with pytest.raises(TypeError, match=pattern):
        raw - vector


@pytest.mark.parametrize(
    "expression",
    [
        lambda v: v @ np.array([3.5, 4.5, 5.5]),
        lambda v: v @ 2.0,
        lambda v: np.array([3.5, 4.5, 5.5]) @ v,
        lambda v: 2.0 @ v,
    ],
)
def test_matmul_rejects_non_value_operands(expression):
    with pytest.raises(TypeError):
        expression(Value([3.5, 4.5, 5.5]))


def test_numpy_functions_on_value_raise():
    vector = Value([3.5, 4.5, 5.5])
    with pytest.raises(TypeError):
        np.dot(vector, vector)
    with pytest.raises(TypeError):
        np.sum(vector)
    with pytest.raises(TypeError):
        np.mean(vector)


def test_result_data_has_no_reference_cycle():
    gc.disable()
    try:
        vector = Value([3.5, 4.5, 5.5])
        result = vector * vector
        watched = weakref.ref(result.data)
        del result
        assert watched() is None
    finally:
        gc.enable()


def test_loss_expressions_match_numpy():
    features = Value(
        np.array(
            [
                [3.5, 4.5, 5.5],
                [6.5, 7.5, 8.5],
                [9.5, 10.5, 11.5],
                [12.5, 13.5, 14.5],
                [15.5, 16.5, 17.5],
            ]
        ),
        requires_grad=False,
    )
    targets = Value([3.5, 4.5, 5.5, 6.5, 7.5], requires_grad=False)
    weights = Value([0.3, 0.5, 0.7])
    intercept = Value(1.5)
    l2 = 0.4

    residual = features @ weights + intercept - targets
    stay_loss = (residual * residual).mean() + l2 * (weights * weights).sum()
    numpy_residual = features.data @ weights.data + intercept.data - targets.data
    numpy_stay = (numpy_residual * numpy_residual).mean() + l2 * (weights.data * weights.data).sum()
    assert stay_loss.shape == ()
    assert stay_loss.requires_grad is True
    np.testing.assert_allclose(stay_loss.data, numpy_stay)
    assert features.grad is None
    assert targets.grad is None

    linear = (targets * (features @ weights + intercept)).mean()
    numpy_linear = (targets.data * (features.data @ weights.data + intercept.data)).mean()
    np.testing.assert_allclose(linear.data, numpy_linear)
