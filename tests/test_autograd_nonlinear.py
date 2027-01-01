import gc
import weakref

import numpy as np
import pytest

from hospital_stay_readmission.autograd import Value, log_loss_from_logits

_MIXED = np.array([-2.5, -0.5, 1.5, 3.5])
_POSITIVE = np.array([0.4, 0.7, 2.5, 3.5])
_SEED = np.array([0.3, 0.7, 1.1, 1.9])
_MATRIX = np.array([[-2.5, -0.5, 1.5], [2.5, 3.5, 4.5]])
_LOG_MATRIX = np.array([[0.4, 0.7, 1.5], [2.5, 3.5, 4.5]])
_EXTREME = np.array([-800.0, -40.0, 40.0, 800.0])
_LOSS_LOGITS = np.array([-2.5, -0.5, 1.5, 2.5, 3.5])
_LOSS_LABELS = np.array([1.0, 0.0, 1.0, 0.3, 0.0])
_EXTREME_LOGITS = np.array([800.0, -800.0, 40.0, -40.0, 800.0, -800.0])
_EXTREME_LABELS = np.array([1.0, 0.0, 0.0, 1.0, 0.0, 1.0])


def _assert_float64_result(result, expected, shape):
    assert isinstance(result, Value)
    assert result.shape == shape
    assert result.data.dtype == np.float64
    np.testing.assert_array_equal(result.data, expected)


def _textbook_sigmoid(data):
    return 1.0 / (1.0 + np.exp(-data))


def _textbook_softplus(data):
    return np.log(1.0 + np.exp(data))


def _numpy_log_loss(logits, labels):
    probability = _textbook_sigmoid(logits)
    return -(
        labels * np.log(probability) + (1.0 - labels) * np.log(1.0 - probability)
    ).mean()


def _engine_naive_log_loss(logits, labels):
    probability = logits.sigmoid()
    return -(
        labels * probability.log() + (1.0 - labels) * (1.0 - probability).log()
    ).mean()


@pytest.mark.parametrize(
    "data, shape",
    [
        (_MIXED, (4,)),
        (_MATRIX, (2, 3)),
        (1.5, ()),
    ],
)
def test_exp_forward_matches_numpy(data, shape):
    value = Value(data)
    _assert_float64_result(value.exp(), np.exp(np.asarray(data, dtype=np.float64)), shape)


@pytest.mark.parametrize(
    "data, shape",
    [
        (_POSITIVE, (4,)),
        (_LOG_MATRIX, (2, 3)),
        (2.5, ()),
    ],
)
def test_log_forward_matches_numpy(data, shape):
    value = Value(data)
    _assert_float64_result(value.log(), np.log(np.asarray(data, dtype=np.float64)), shape)


@pytest.mark.parametrize(
    "data, shape",
    [
        (_MIXED, (4,)),
        (_MATRIX, (2, 3)),
        (1.5, ()),
    ],
)
def test_sigmoid_and_softplus_forward_match_textbook(data, shape):
    value = Value(data)
    array = np.asarray(data, dtype=np.float64)
    sigmoid = value.sigmoid()
    softplus = value.softplus()
    assert sigmoid.shape == shape
    assert softplus.shape == shape
    assert sigmoid.data.dtype == np.float64
    assert softplus.data.dtype == np.float64
    np.testing.assert_allclose(sigmoid.data, _textbook_sigmoid(array), rtol=1e-12)
    np.testing.assert_allclose(softplus.data, _textbook_softplus(array), rtol=1e-12)


def test_sigmoid_and_softplus_at_zero():
    zero = Value(0.0)
    assert zero.sigmoid().item() == 0.5
    assert zero.softplus().item() == np.log(2.0)


def test_sigmoid_and_softplus_are_stable_at_extreme_inputs():
    value = Value(_EXTREME)
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        sigmoid = value.sigmoid()
        softplus = value.softplus()
    np.testing.assert_array_equal(sigmoid.data[[0, 2, 3]], [0.0, 1.0, 1.0])
    np.testing.assert_allclose(sigmoid.data[1], np.exp(-40.0), rtol=1e-12)
    np.testing.assert_array_equal(softplus.data[[0, 2, 3]], [0.0, 40.0, 800.0])
    np.testing.assert_allclose(softplus.data[1], np.exp(-40.0), rtol=1e-12)
    assert np.isfinite(sigmoid.data).all()
    assert np.isfinite(softplus.data).all()


def test_exp_rule():
    value = Value(_MIXED)
    out = value.exp()
    out._backward(_SEED)
    np.testing.assert_array_equal(value.grad, _SEED * np.exp(_MIXED))


def test_log_rule():
    value = Value(_POSITIVE)
    out = value.log()
    out._backward(_SEED)
    np.testing.assert_allclose(value.grad, _SEED / _POSITIVE, rtol=1e-12)


def test_sigmoid_rule():
    value = Value(_MIXED)
    out = value.sigmoid()
    out._backward(_SEED)
    probability = out.data
    np.testing.assert_allclose(
        value.grad, _SEED * probability * (1.0 - probability), rtol=1e-12
    )


def test_softplus_rule():
    value = Value(_MIXED)
    out = value.softplus()
    out._backward(_SEED)
    np.testing.assert_allclose(value.grad, _SEED * _textbook_sigmoid(_MIXED), rtol=1e-12)

    extreme = Value([800.0, -800.0])
    seed = np.array([0.3, 1.1])
    extreme.softplus()._backward(seed)
    np.testing.assert_array_equal(extreme.grad, [0.3, 0.0])
    assert np.isfinite(extreme.grad).all()


@pytest.mark.parametrize(
    "method, data",
    [
        ("exp", 1.5),
        ("log", 2.5),
        ("sigmoid", 1.5),
        ("softplus", 1.5),
    ],
)
def test_rank_zero_forward_and_rule(method, data):
    value = Value(data)
    out = getattr(value, method)()
    assert out.shape == ()
    seed = np.array(1.7)
    out._backward(seed)
    assert value.grad.shape == ()
    if method == "exp":
        expected = seed * np.exp(data)
    elif method == "log":
        expected = seed / data
    elif method == "sigmoid":
        probability = out.data
        expected = seed * probability * (1.0 - probability)
    else:
        expected = seed * _textbook_sigmoid(np.asarray(data))
    np.testing.assert_allclose(value.grad, expected, rtol=1e-12)


@pytest.mark.parametrize("method, data", [("exp", _MIXED), ("log", _POSITIVE), ("sigmoid", _MIXED), ("softplus", _MIXED)])
def test_rules_accumulate_into_existing_grad_and_keep_buffer(method, data):
    value = Value(data)
    value.grad = np.array([0.2, 0.4, 0.6, 0.8])
    buffer = value.grad
    before = buffer.copy()
    out = getattr(value, method)()
    out._backward(_SEED)
    assert value.grad is buffer
    if method == "exp":
        contribution = _SEED * np.exp(data)
    elif method == "log":
        contribution = _SEED / data
    elif method == "sigmoid":
        contribution = _SEED * out.data * (1.0 - out.data)
    else:
        contribution = _SEED * _textbook_sigmoid(data)
    np.testing.assert_allclose(value.grad, before + contribution, rtol=1e-12)


@pytest.mark.parametrize("method, data", [("exp", _MIXED), ("log", _POSITIVE), ("sigmoid", _MIXED), ("softplus", _MIXED)])
def test_tracking_follows_the_operand(method, data):
    tracked = Value(data)
    tracked_out = getattr(tracked, method)()
    assert tracked_out.requires_grad is True
    assert tracked_out._parents == (tracked,)
    assert callable(tracked_out._backward)
    np.testing.assert_array_equal(tracked_out.grad, np.zeros_like(tracked.data))

    untracked = Value(data, requires_grad=False)
    untracked_out = getattr(untracked, method)()
    assert untracked_out.requires_grad is False
    assert untracked_out._parents == ()
    assert untracked_out._backward is None
    assert untracked_out.grad is None


@pytest.mark.parametrize("method, data", [("exp", _MIXED), ("log", _POSITIVE), ("sigmoid", _MIXED), ("softplus", _MIXED)])
def test_operation_leaves_operand_unchanged_and_unshared(method, data):
    value = Value(data)
    before = value.data.copy()
    result = getattr(value, method)()
    np.testing.assert_array_equal(value.data, before)
    assert not np.shares_memory(result.data, value.data)


@pytest.mark.parametrize("method, data", [("exp", _MIXED), ("log", _POSITIVE), ("sigmoid", _MIXED), ("softplus", _MIXED)])
def test_result_data_has_no_reference_cycle(method, data):
    gc.disable()
    try:
        value = Value(data)
        result = getattr(value, method)()
        watched = weakref.ref(result.data)
        del result
        assert watched() is None
    finally:
        gc.enable()


@pytest.mark.parametrize(
    "expression, expected",
    [
        (lambda: Value(0.0).log(), -np.inf),
        (lambda: Value(-1.5).log(), np.nan),
        (lambda: Value(800.0).exp(), np.inf),
    ],
)
def test_exp_and_log_pass_through_numpy_edge_inputs(expression, expected):
    with pytest.warns(RuntimeWarning):
        result = expression()
    if np.isnan(expected):
        assert np.isnan(result.data)
    else:
        assert result.data == expected


def test_log_loss_matches_numpy_on_moderate_logits():
    logits = Value(_LOSS_LOGITS)
    labels = Value(_LOSS_LABELS, requires_grad=False)
    loss = log_loss_from_logits(logits, labels)
    numpy_loss = _numpy_log_loss(_LOSS_LOGITS, _LOSS_LABELS)
    naive = _engine_naive_log_loss(logits, labels)
    np.testing.assert_allclose(loss.data, numpy_loss, rtol=1e-12)
    np.testing.assert_allclose(loss.data, naive.data, rtol=1e-12)
    np.testing.assert_allclose(naive.data, numpy_loss, rtol=1e-12)


def test_log_loss_is_finite_on_extreme_logits():
    logits = Value(_EXTREME_LOGITS)
    labels = Value(_EXTREME_LABELS, requires_grad=False)
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        loss = log_loss_from_logits(logits, labels)
    assert loss.item() == 280.0


def test_naive_log_loss_is_not_finite_on_extreme_logits():
    logits = Value(_EXTREME_LOGITS)
    labels = Value(_EXTREME_LABELS, requires_grad=False)
    with np.errstate(all="ignore"):
        naive = _engine_naive_log_loss(logits, labels)
    assert not np.isfinite(naive.data)


def test_log_loss_node_shape_and_tracking():
    logits = Value(_LOSS_LOGITS)
    labels = Value(_LOSS_LABELS, requires_grad=False)
    tracked = log_loss_from_logits(logits, labels)
    assert tracked.shape == ()
    assert tracked.requires_grad is True
    assert labels.grad is None

    frozen_logits = Value(_LOSS_LOGITS, requires_grad=False)
    untracked = log_loss_from_logits(frozen_logits, labels)
    assert untracked.shape == ()
    assert untracked.requires_grad is False
    assert labels.grad is None


def test_log_loss_on_model_logits():
    features = Value(
        [
            [3.5, 4.5, 5.5],
            [6.5, 7.5, 8.5],
            [9.5, 10.5, 11.5],
            [12.5, 13.5, 14.5],
            [15.5, 16.5, 17.5],
        ],
        requires_grad=False,
    )
    weights = Value([0.03, 0.05, 0.07])
    intercept = Value(0.15)
    labels = Value([1.0, 0.0, 1.0, 0.0, 1.0], requires_grad=False)
    logits = features @ weights + intercept
    loss = log_loss_from_logits(logits, labels)
    numpy_loss = _numpy_log_loss(logits.data, labels.data)
    np.testing.assert_allclose(loss.data, numpy_loss, rtol=1e-12)
    assert features.grad is None
    assert labels.grad is None


@pytest.mark.parametrize(
    "logits, labels",
    [
        (Value(_LOSS_LOGITS), _LOSS_LABELS),
        (_LOSS_LOGITS, Value(_LOSS_LABELS)),
        (Value(_LOSS_LOGITS), 1.0),
        (1.0, Value(_LOSS_LABELS)),
    ],
)
def test_log_loss_rejects_non_value_arguments(logits, labels):
    with pytest.raises(TypeError):
        log_loss_from_logits(logits, labels)


def test_log_loss_rejects_mismatched_shapes():
    logits = Value(_LOSS_LOGITS)
    labels = Value(_LOSS_LABELS.reshape(-1, 1), requires_grad=False)
    with pytest.raises(ValueError, match="shape"):
        log_loss_from_logits(logits, labels)
