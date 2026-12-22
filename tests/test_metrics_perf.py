import re

import numpy as np

import pytest

try:
    import torch
    backends = ["numpy", "pytorch", None]
except ImportError:
    backends = ["numpy", None]

from tslearn.utils import to_time_series_dataset
from tslearn.metrics import performance


def test_inputs():

    for be in backends:
        if be is not None:
            y_true = to_time_series_dataset([1, 2, 3], be=be)
            y_pred = to_time_series_dataset([0, 1, 2], be=be)
        else:
            y_true = [1, 2, 3]
            y_pred = [0, 1, 2]

        assert performance.mae(y_true, y_pred) == 1
        assert performance.mae(y_true, y_pred, timestamps_weights=[1, 0, 0]) == 1
        assert performance.mae(y_true, y_pred, multioutput=[1]) == 1
        assert performance.mse(y_true, y_pred) == 1
        assert performance.mse(y_true, y_pred, timestamps_weights=[1, 0, 0]) == 1
        assert performance.mse(y_true, y_pred, multioutput=[1]) == 1
        assert performance.mase(y_true, y_pred, y_true) == 1


@pytest.mark.parametrize(
    "metric", [performance.mae, performance.mse, performance.mase]
)
@pytest.mark.parametrize(
    "prediction_shape",
    [
        (3, 2, 2), (2, 2, 3), (1, 6, 2), (2, 6, 1), (1, 3, 4),
        (1, 3, 2), (2, 2, 2), (2, 3, 1)
    ]
)
def test_metrics_reject_mismatched_shapes(metric, prediction_shape):
    y_true = np.arange(12.0).reshape(2, 3, 2)
    y_pred = np.arange(np.prod(prediction_shape)).reshape(prediction_shape)
    kwargs = {"train_data": y_true} if metric is performance.mase else {}
    message = (
        "y_true and y_pred must have the same shape, "
        f"got {y_true.shape} and {y_pred.shape}."
    )
    with pytest.raises(ValueError, match=re.escape(message)):
        metric(y_true, y_pred, **kwargs)


@pytest.mark.parametrize(
    "metric", [performance.mae, performance.mse, performance.mase]
)
@pytest.mark.parametrize("prediction_shape", [(3,), (1, 3), (1, 3, 1)])
def test_metrics_accept_equivalent_dataset_shapes(metric, prediction_shape):
    y_true = [[[0.0], [1.0], [2.0]]]
    y_pred = np.arange(1.0, 4.0).reshape(prediction_shape)
    kwargs = {"train_data": y_true} if metric is performance.mase else {}

    assert metric(y_true, y_pred, **kwargs) == 1.0
    assert metric(y_pred, y_true, **kwargs) == 1.0


def test_mae():
    y_true = [
        [[1, 2], [2, 3], [3, 4]],
        [[1, 2], [2, 3], [3, 4]]
    ]
    y_pred = [
        [[1, 2], [2, 3], [3, 4]],
        [[0, 1], [1, 2], [2, 3]]
    ]
    mae_ = performance.mae(y_pred, y_true)
    assert mae_ == 1/2
    mae_ = performance.mae(y_pred, y_true, ts_weights=[0, 1])
    assert mae_ == 1
    mae_ = performance.mae(y_pred, y_true, timestamps_weights=[0, 1, 0])
    assert mae_ == 1/2
    mae_ = performance.mae(y_pred, y_true, multioutput=[0, 1])
    assert mae_ == 1/2
    mae_ = performance.mae(y_pred, y_true, multioutput="raw_values")
    np.testing.assert_almost_equal(mae_, [1/2, 1/2])
    mae_ = performance.mae(
        y_pred,
        y_true,
        ts_weights=[0, 1],
        timestamps_weights=[0, 1, 0]
    )
    assert mae_ == 1
    mae_ = performance.mae(
        y_pred,
        y_true,
        ts_weights=[0, 1],
        timestamps_weights=[0, 1, 0],
        multioutput=[0, 1]
    )
    assert mae_ == 1
    mae_ = performance.mae(
        y_pred,
        y_true,
        ts_weights=[0, 1],
        timestamps_weights=[0, 1, 0],
        multioutput="raw_values"
    )
    np.testing.assert_almost_equal(mae_, [1, 1])

    rng = np.random.default_rng(0)
    sz = 10000
    y_true = [0] * sz

    # Uniform distribution
    y_pred = np.array(y_true) + rng.uniform(-0.5, 0.5, sz)
    mae_ = performance.mae(y_pred, y_true)
    np.testing.assert_almost_equal(mae_, 0.25, decimal=2)

    # Normal distribution
    y_pred = np.array(y_true) + rng.normal(0, 0.5, sz)
    mae_ = performance.mae(y_pred, y_true)
    np.testing.assert_almost_equal(mae_, np.sqrt(2/np.pi)*0.5, decimal=2)

    assert performance.mae(y_pred, y_true) == performance.mae(y_true, y_pred)


def test_mse():
    y_true = [
        [[0.5, 2], [2, 3], [1, 4]],
        [[1, 2], [2, 3], [3, 4]]
    ]
    y_pred = [
        [[1, 2], [2, 3], [3, 4]],
        [[0, 1], [1, 2], [2, 3]]
    ]

    assert performance.mse(y_pred, y_true) == performance.mse(y_true, y_pred)

    mse_ = performance.mse(y_pred, y_true)
    assert mse_ == 5.125/6
    mse_ = performance.mse(y_pred, y_true, ts_weights=[0, 1])
    assert mse_ == 1
    mse_ = performance.mse(y_pred, y_true, timestamps_weights=[1, 0, 1])
    assert mse_ == 8.25/8
    mse_ = performance.mse(y_pred, y_true, multioutput=[0, 1])
    assert mse_ == 1/2
    mse_ = performance.mse(y_pred, y_true, multioutput="raw_values")
    np.testing.assert_almost_equal(mse_, [7.25/6, 1/2])
    mse_ = performance.mse(
        y_pred,
        y_true,
        ts_weights=[0, 1],
        timestamps_weights=[0, 1, 0]
    )
    assert mse_ == 1
    mse_ = performance.mse(
        y_pred,
        y_true,
        ts_weights=[0, 1],
        timestamps_weights=[0, 1, 0],
        multioutput=[0, 1]
    )
    assert mse_ == 1
    mse_ = performance.mse(
        y_pred,
        y_true,
        ts_weights=[0, 1],
        timestamps_weights=[0, 1, 0],
        multioutput="raw_values"
    )
    np.testing.assert_almost_equal(mse_, [1, 1])

    rng = np.random.default_rng(0)
    sz = 1000
    y_true = [0] * sz

    # Normal distribution
    y_pred = np.array(y_true) + rng.normal(0, 0.5, sz)
    mse_ = performance.mse(y_pred, y_true)
    np.testing.assert_almost_equal(mse_, 0.25, decimal=2)

    # Uniform distribution
    y_pred = np.array(y_true) + rng.uniform(-0.5, 0.5, sz)
    mse_ = performance.mse(y_pred, y_true)
    np.testing.assert_almost_equal(mse_, 1/12, decimal=2)


def test_mase():

    y_train= [[[3, 4], [5, 5], [5, 6], [6, 7], [7, 8]]]
    y_true = [
        [[1, 2], [2, 3], [3, 4]],
    ]
    y_pred = [
        [[0, 1], [1, 2], [2, 3]]
    ]

    assert performance.mse(y_pred, y_true) == performance.mae(y_true, y_pred)

    mase_ = performance.mase(y_pred, y_true, y_train)
    assert mase_ == 1
    mase_ = performance.mase(y_pred*100, y_true*100, y_train*100)
    assert mase_ == 1

    y_train = [1, 2, 3, 4, 5, 0, 1, 2, 3, 4]
    mase_ = performance.mase(y_pred, y_true, y_train)
    assert mase_ == 9/13
    mase_ = performance.mase(y_pred, y_true, y_train, seasonal_period=5)
    assert mase_ == 1
    mase_ = performance.mase(y_pred, y_true, y_train, seasonal_period=5, multioutput=[0, 1])
    assert mase_ == 1
    mase_ = performance.mase(y_pred, y_true, y_train, seasonal_period=1, multioutput="raw_values")
    np.testing.assert_allclose(mase_, [9/13, 9/13])

    # Each feature is scaled by its own in-sample naive forecast error
    y_train = [[[0, 0], [1, 100], [2, 200], [3, 300]]]
    mase_ = performance.mase(y_pred, y_true, y_train, multioutput="raw_values")
    np.testing.assert_allclose(mase_, [1, 1/100])
    mase_ = performance.mase(y_pred, y_true, y_train)
    np.testing.assert_allclose(mase_, (1 + 1/100) / 2)
    mase_ = performance.mase(y_pred, y_true, y_train, multioutput=[1, 0])
    np.testing.assert_allclose(mase_, 1)
    mase_ = performance.mase(
        y_pred, y_true, y_train, multioutput=np.array([0, 1])
    )
    np.testing.assert_allclose(mase_, 1/100)

    # NaN padding of variable length training series is ignored
    y_train = [[1, 2, 3, 4], [1, 2]]
    mase_ = performance.mase(y_pred, y_true, y_train)
    np.testing.assert_allclose(mase_, 1)

    y_train = [0] * 10
    with pytest.warns(RuntimeWarning, match="divide by zero"):
        mase_ = performance.mase(y_pred, y_true, y_train)
    assert mase_ == np.inf


@pytest.mark.parametrize(
    "dtype, scale", [(np.float16, 2**14), (np.int64, 2**61)]
)
@pytest.mark.parametrize(
    "metric, axis, expected",
    [
        (performance.mae, "timestamps_weights", 2.7),
        (performance.mse, "timestamps_weights", 8.5),
        (performance.mase, "timestamps_weights", 1.9),
        (performance.mae, "multioutput", 2.6),
        (performance.mse, "multioutput", 8.0),
    ],
)
def test_large_weight_sums(metric, axis, expected, dtype, scale):
    # The weights fit in their dtype but their sum does not.
    weights = np.array([2 * scale, 3 * scale], dtype=dtype)
    y_true = np.zeros((1, 2, 2))
    y_pred = [[[1, 2], [3, 4]]]
    kwargs = {axis: weights}
    if metric is performance.mase:
        kwargs["train_data"] = [[[0, 0], [1, 2]]]
    np.testing.assert_allclose(metric(y_true, y_pred, **kwargs), expected)
