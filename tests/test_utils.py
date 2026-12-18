from tempfile import gettempdir
from os.path import join
import warnings

import numpy as np
from numpy.testing import assert_allclose

import pytest

import tslearn.utils

__author__ = 'Romain Tavenard romain.tavenard[at]univ-rennes2.fr'


EXAMPLE_FILE = join(gettempdir(), "tslearn_pytest_file.txt")


def test_save_load_random():
    n, sz, d = 15, 10, 3
    rng = np.random.RandomState(0)
    dataset = rng.randn(n, sz, d)
    tslearn.utils.save_timeseries_txt(EXAMPLE_FILE, dataset)
    reloaded_dataset = tslearn.utils.load_timeseries_txt(EXAMPLE_FILE)
    assert_allclose(dataset, reloaded_dataset)


def test_save_load_known():
    dataset = tslearn.utils.to_time_series_dataset([[1, 2, 3, 4], [1, 2, 3]])
    tslearn.utils.save_timeseries_txt(EXAMPLE_FILE, dataset)
    reloaded_dataset = tslearn.utils.load_timeseries_txt(EXAMPLE_FILE)
    for ts0, ts1 in zip(dataset, reloaded_dataset):
        assert_allclose(ts0[:tslearn.utils.ts_size(ts0)],
                        ts1[:tslearn.utils.ts_size(ts1)])


def test_conversions():
    n, sz, d = 15, 10, 3
    rng = np.random.RandomState(0)
    tslearn_dataset = rng.randn(n, sz, d)

    assert_allclose(
        tslearn_dataset,
        tslearn.utils.from_pyts_dataset(
            tslearn.utils.to_pyts_dataset(tslearn_dataset)
        )
    )

    assert_allclose(
        tslearn_dataset,
        tslearn.utils.from_seglearn_dataset(
            tslearn.utils.to_seglearn_dataset(tslearn_dataset)
        )
    )

    assert_allclose(
        tslearn_dataset,
        tslearn.utils.from_stumpy_dataset(
            tslearn.utils.to_stumpy_dataset(tslearn_dataset)
        )
    )


def test_from_tsfresh_dataset_preserves_id_order():
    pd = pytest.importorskip("pandas")
    frame = pd.DataFrame({
        "id": [1, 0, 1],
        "time": [0, 0, 1],
        "b": [10, 20, 11],
        "a": [100, 200, 101],
    })

    expected = np.array([
        [[10, 100], [11, 101]],
        [[20, 200], [np.nan, np.nan]],
    ])
    assert_allclose(tslearn.utils.from_tsfresh_dataset(frame), expected)


def test_conversions_with_pandas():
    pytest.importorskip('pandas')
    n, sz, d = 15, 10, 3
    rng = np.random.RandomState(0)
    tslearn_dataset = rng.randn(n, sz, d)

    assert_allclose(
        tslearn_dataset,
        tslearn.utils.from_sktime_dataset(
            tslearn.utils.to_sktime_dataset(tslearn_dataset)
        )
    )

    assert_allclose(
        tslearn_dataset,
        tslearn.utils.from_tsfresh_dataset(
            tslearn.utils.to_tsfresh_dataset(tslearn_dataset)
        )
    )

    tslearn_dataset = rng.randn(1, sz, d)
    assert_allclose(
        tslearn_dataset,
        tslearn.utils.from_pyflux_dataset(
            tslearn.utils.to_pyflux_dataset(tslearn_dataset)
        )
    )


def test_conversions_cesium():
    pytest.importorskip('cesium')
    n, sz, d = 15, 10, 3
    rng = np.random.RandomState(0)
    tslearn_dataset = rng.randn(n, sz, d)

    assert_allclose(
        tslearn_dataset,
        tslearn.utils.from_cesium_dataset(
            tslearn.utils.to_cesium_dataset(tslearn_dataset)
        )
    )


def test_check_array():
    with warnings.catch_warnings():
        warnings.simplefilter("error", category=FutureWarning)
        tslearn.utils.check_array([[0]], force_all_finite=False)


def test_check_X_y():
    with warnings.catch_warnings():
        warnings.simplefilter("error", category=FutureWarning)
        tslearn.utils.check_X_y([[0]], [0], force_all_finite=False)


def test_check_equal_size():
    assert tslearn.utils.check_equal_size([])
    assert tslearn.utils.check_equal_size([[0], [0]])
    assert not tslearn.utils.check_equal_size([[0], [0, 0]])
