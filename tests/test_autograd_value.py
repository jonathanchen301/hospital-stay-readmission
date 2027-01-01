import numpy as np
import pytest

from hospital_stay_readmission.autograd import Value


def test_requires_grad_defaults_to_true():
    value = Value([1.0, 2.0, 3.0])
    assert value.requires_grad is True
    assert value.grad is not None
    np.testing.assert_array_equal(value.grad, np.zeros(3))


def test_python_integers_outside_fixed_width_become_float64():
    scalar = Value(2**64)
    assert scalar.shape == ()
    assert scalar.data.dtype == np.float64
    assert scalar.item() == float(2**64)

    vector = Value([2**64, -(2**63) - 1])
    assert vector.shape == (2,)
    np.testing.assert_array_equal(
        vector.data, [float(2**64), float(-(2**63) - 1)]
    )

    tracked = Value([1.0, 2.0])
    tracked.data = [2**64, 3]
    np.testing.assert_array_equal(tracked.data, [float(2**64), 3.0])


def test_python_and_numpy_scalars_become_rank_zero_float64():
    cases = (
        (1.5, 1.5),
        (3, 3.0),
        (True, 1.0),
        (False, 0.0),
        (np.float64(2.25), 2.25),
        (np.int64(4), 4.0),
        (np.bool_(True), 1.0),
    )
    for raw, expected in cases:
        value = Value(raw)
        assert value.shape == ()
        assert value.data.dtype == np.float64
        assert value.data == expected
        assert value.item() == expected


def test_vectors_and_matrices_from_lists_tuples_and_arrays():
    cases = (
        ([1, 2, 3], (3,), [1.0, 2.0, 3.0]),
        ((4.5, 5.5), (2,), [4.5, 5.5]),
        (np.array([6, 7], dtype=np.int32), (2,), [6.0, 7.0]),
        (np.array([1.25, 2.5], dtype=np.float32), (2,), [1.25, 2.5]),
        (np.array([True, False, True]), (3,), [1.0, 0.0, 1.0]),
        ([[1, 2], [3, 4]], (2, 2), [[1.0, 2.0], [3.0, 4.0]]),
        (((1.0, 0.0, 2.0),), (1, 3), [[1.0, 0.0, 2.0]]),
        (np.array([[True, False], [False, True]]), (2, 2), [[1.0, 0.0], [0.0, 1.0]]),
    )
    for raw, shape, expected in cases:
        value = Value(raw)
        assert value.shape == shape
        assert value.data.dtype == np.float64
        np.testing.assert_array_equal(value.data, expected)


def test_model_fixture_shapes_and_tracking():
    features = Value(np.arange(12, dtype=np.float64).reshape(4, 3), requires_grad=False)
    targets = Value(np.array([1.0, 2.0, 3.0, 4.0]), requires_grad=False)
    weights = Value(np.array([0.1, 0.2, 0.3]))
    intercept = Value(0.0)

    assert features.shape == (4, 3)
    assert targets.shape == (4,)
    assert weights.shape == (3,)
    assert intercept.shape == ()
    assert features.grad is None
    assert targets.grad is None
    np.testing.assert_array_equal(weights.grad, np.zeros(3))
    np.testing.assert_array_equal(intercept.grad, np.zeros(()))
    assert weights.requires_grad is True
    assert intercept.requires_grad is True


def test_constructor_and_data_assignment_copy():
    source = np.array([1.0, 2.0, 3.0])
    value = Value(source)
    source[0] = 99.0
    np.testing.assert_array_equal(value.data, [1.0, 2.0, 3.0])

    replacement = np.array([4.0, 5.0, 6.0])
    value.data = replacement
    replacement[1] = 0.0
    np.testing.assert_array_equal(value.data, [4.0, 5.0, 6.0])
    np.testing.assert_array_equal(source, [99.0, 2.0, 3.0])


def test_none_and_string_report_the_input_type():
    with pytest.raises(TypeError, match="NoneType"):
        Value(None)
    with pytest.raises(TypeError, match="str"):
        Value("label")
    tracked = Value([1.0, 2.0])
    with pytest.raises(TypeError, match="NoneType"):
        tracked.data = None
    with pytest.raises(TypeError, match="str"):
        tracked.grad = "nope"


@pytest.mark.parametrize(
    "bad",
    [
        "label",
        None,
        [1, "two"],
        1 + 2j,
        object(),
        [1, None],
        np.array(["1.5"], dtype=object),
        Value(1.0),
        [Value(1.0), Value(2.0)],
    ],
)
def test_rejected_types_raise_type_error(bad):
    with pytest.raises(TypeError):
        Value(bad)


@pytest.mark.parametrize(
    "bad",
    [
        np.zeros((2, 2, 2)),
        [],
        np.zeros((0, 3)),
        [[1, 2], [3]],
    ],
)
def test_rejected_shapes_raise_value_error(bad):
    with pytest.raises(ValueError):
        Value(bad)


def test_rank_two_and_size_one_are_accepted():
    matrix = Value([[7.0]])
    assert matrix.shape == (1, 1)
    assert matrix.item() == 7.0
    row = Value(np.array([[1.0, 2.0, 3.0]]))
    assert row.shape == (1, 3)


def test_gradient_buffer_is_zeros_same_shape_and_independent():
    value = Value([[1.0, 2.0], [3.0, 4.0]])
    assert value.grad is not None
    assert value.grad.shape == (2, 2)
    assert value.grad.dtype == np.float64
    np.testing.assert_array_equal(value.grad, np.zeros((2, 2)))
    assert not np.shares_memory(value.data, value.grad)


def test_gradient_assignment_writes_in_place_and_accumulates():
    value = Value([0.0, 0.0])
    buffer = value.grad
    value.grad = np.array([1.5, -2.0])
    assert value.grad is buffer
    np.testing.assert_array_equal(value.grad, [1.5, -2.0])

    step = np.array([0.5, 0.5])
    value.grad += step
    value.grad += step
    assert value.grad is buffer
    np.testing.assert_array_equal(value.grad, [2.5, -1.0])


@pytest.mark.parametrize(
    "bad",
    [
        np.ones(3),
        1.0,
        np.ones((2, 1)),
    ],
)
def test_wrong_shape_gradient_raises_and_leaves_grad_unchanged(bad):
    value = Value([1.0, 2.0])
    value.grad = np.array([0.25, 0.75])
    before = value.grad.copy()
    buffer = value.grad
    with pytest.raises(ValueError, match="shape"):
        value.grad = bad
    assert value.grad is buffer
    np.testing.assert_array_equal(value.grad, before)


def test_untracked_value_has_no_gradient():
    value = Value([1.0, 2.0], requires_grad=False)
    assert value.grad is None
    assert value.requires_grad is False
    with pytest.raises(RuntimeError):
        value.grad = np.array([1.0, 1.0])
    value.zero_grad()
    assert value.grad is None
    np.testing.assert_array_equal(value.data, [1.0, 2.0])


def test_zero_grad_resets_gradient_buffer_and_leaves_data():
    value = Value([1.0, 2.0, 3.0])
    value.grad = np.array([4.0, 5.0, 6.0])
    buffer = value.grad
    value.zero_grad()
    assert value.grad is buffer
    np.testing.assert_array_equal(value.grad, np.zeros(3))
    np.testing.assert_array_equal(value.data, [1.0, 2.0, 3.0])


def test_data_update_in_place_and_rejects_bad_assignment():
    scalar = Value(4.0)
    scalar_buffer = scalar.data
    scalar.grad = np.array(1.25)
    scalar.data -= 1.5
    assert scalar.data is scalar_buffer
    assert scalar.item() == 2.5
    assert scalar.grad == 1.25

    vector = Value([1.0, 2.0, 3.0])
    vector_buffer = vector.data
    vector.grad = np.array([0.1, 0.2, 0.3])
    vector.data -= 0.5
    assert vector.data is vector_buffer
    np.testing.assert_array_equal(vector.data, [0.5, 1.5, 2.5])
    np.testing.assert_array_equal(vector.grad, [0.1, 0.2, 0.3])

    vector.data = np.array([9.0, 8.0, 7.0])
    assert vector.data is vector_buffer
    np.testing.assert_array_equal(vector.data, [9.0, 8.0, 7.0])

    before = vector.data.copy()
    with pytest.raises(ValueError, match="shape"):
        vector.data = np.array([1.0, 2.0])
    np.testing.assert_array_equal(vector.data, before)
    with pytest.raises(TypeError):
        vector.data = "nope"
    np.testing.assert_array_equal(vector.data, before)


def test_item_returns_python_float_for_single_element_shapes():
    assert Value(3.5).item() == 3.5
    assert type(Value(3.5).item()) is float
    assert Value([8.0]).item() == 8.0
    assert type(Value([8.0]).item()) is float
    assert Value([[9.0]]).item() == 9.0
    assert type(Value([[9.0]]).item()) is float
    with pytest.raises(ValueError, match="single element"):
        Value([1.0, 2.0]).item()


def test_repr_includes_class_name_and_requires_grad():
    text = repr(Value(1.0))
    assert "Value(" in text
    assert "requires_grad=True" in text
    assert "requires_grad=False" in repr(Value(1.0, requires_grad=False))


def test_leaf_graph_fields_and_parent_tuple():
    left = Value(1.0)
    right = Value(2.0)
    leaf = Value(3.0)
    assert leaf._parents == ()
    assert leaf._backward is None

    child = Value(4.0, _parents=[left, right])
    assert child._parents == (left, right)
    assert child._parents[0] is left
    assert child._parents[1] is right


def test_equality_is_identity_and_values_are_hashable():
    first = Value([1.0, 2.0])
    second = Value([1.0, 2.0])
    assert first == first
    assert first != second
    assert {first, second, first} == {first, second}
    mapping = {first: "left", second: "right"}
    assert mapping[first] == "left"
    assert mapping[second] == "right"


def test_unknown_attribute_and_numpy_ufuncs_raise():
    value = Value([1.0, 2.0])
    with pytest.raises(AttributeError):
        value.grads = np.zeros(2)
    with pytest.raises(TypeError):
        np.exp(value)
    with pytest.raises(TypeError):
        np.add(np.ones(2), value)
