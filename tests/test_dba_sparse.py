import numpy as np

from tslearn.barycenters import (
    dtw_barycenter_averaging,
    dtw_barycenter_averaging_petitjean,
    dtw_barycenter_averaging_subgradient,
)
from tslearn.barycenters.dba import _mm_valence_warping
from tslearn.utils import to_time_series_dataset


def test_weighted_dba_variable_lengths():
    rng = np.random.RandomState(123)
    lengths = [11, 19, 14, 20, 9, 17]
    X = to_time_series_dataset([rng.randn(sz, 3) for sz in lengths])
    kwargs = {
        "init_barycenter": rng.randn(12, 3),
        "weights": np.array([1.5, 0.0, 0.75, 2.25, 0.5, 1.0]),
        "max_iter": 6,
        "tol": 0.0,
    }
    expected = dtw_barycenter_averaging_petitjean(X, **kwargs)
    actual = dtw_barycenter_averaging(X, **kwargs)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


def test_subgradient_repeated_alignment():
    # Both samples align to the only barycenter row. The zero-weight
    # series contributes nothing, and the mean series weight is 0.25.
    X = to_time_series_dataset([
        [[2., 4.], [4., 8.]],
        [[1., 2.], [2., 3.], [3., 4.]],
    ])
    bar = dtw_barycenter_averaging_subgradient(
        X, init_barycenter=np.array([[1., 2.]]),
        max_iter=1, initial_step_size=0.05,
        weights=np.array([0.5, 0.0]), random_state=0,
    )
    # [1, 2] - (2 * 0.05 / 0.25) * ([1, 2] - [3, 6])
    np.testing.assert_allclose(bar, [[1.8, 3.6]])


def test_dba_weights_applied_before_summing():
    # Summing before weighting would overflow even though the mean is finite.
    X = np.array([[[1e308, 4.], [1e308, 4.]]])
    bar = dtw_barycenter_averaging(
        X, init_barycenter=np.array([[1e308, 0.]]),
        max_iter=1, weights=np.array([0.5]),
    )
    np.testing.assert_allclose(bar, [[1e308, 4.]])


def test_warping_storage_scales_with_path_length():
    size = 1000
    path = [(i, i) for i in range(size)]
    _, warping = _mm_valence_warping([path], size, np.ones(1))
    rows, cols, _ = warping[0]
    assert rows.nbytes + cols.nbytes <= 2 * size * np.dtype(np.intp).itemsize
