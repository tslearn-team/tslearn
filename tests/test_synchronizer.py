import numpy as np

import pytest

from tslearn.preprocessing import TimeSeriesFeatureSynchronizer


def test_TimeSeriesFeatureSynchronizer():
    synchronizer = TimeSeriesFeatureSynchronizer()

    data = [
        [[1, 2], [2, np.nan]],
        [[1, 2], [np.nan, 3]],
    ]
    transformed = synchronizer.fit_transform(data)
    expected = np.array([[[1., 2.], [2., 2.]], [[1., 2.], [np.nan, np.nan]]])
    np.testing.assert_array_equal(transformed, expected)

    data = [
        [[1, 2], [2, 4] , [9, np.nan]],
    ]

    timestamps = np.array([
        [np.array(["2025-01-01", "2025-01-02"], dtype='datetime64'),
         np.array(["2025-01-03", "2025-01-07"], dtype='datetime64'),
         np.array(["2025-01-10", "nat"], dtype='datetime64')],
    ])
    transformed = synchronizer.fit_transform(data, timestamps=timestamps)
    expected = np.array([[[1, 2], [2, 2.4] , [9, 4]]])
    np.testing.assert_array_equal(transformed, expected)

    synchronizer.reference_feature_index = 1
    transformed = synchronizer.fit_transform(data, timestamps=timestamps)
    expected = np.array([[[1.5, 2], [6, 4]]])
    np.testing.assert_array_equal(transformed, expected)

    # Timestamps should be increasing
    timestamps = np.array([
        [np.array(["2025-01-01", "2025-01-02"], dtype='datetime64'),
         np.array(["2025-01-03", "2024-01-04"], dtype='datetime64'),
         np.array(["2025-01-05", "nat"], dtype='datetime64')],
    ])
    with pytest.raises(ValueError):
        synchronizer.fit_transform(data, timestamps=timestamps)

    # dataset and timestamps should be of same shape
    timestamps = np.array([
        [np.array(["2025-01-01", "2025-01-02"], dtype='datetime64'),
         np.array(["2025-01-03", "2025-01-04"], dtype='datetime64')]
    ])
    with pytest.raises(ValueError):
        synchronizer.fit_transform(data, timestamps=timestamps)


@pytest.mark.parametrize("use_timestamps", [False, True])
def test_synchronize_missing_feature(use_timestamps):
    data = np.array([
        [[1, np.nan, 10], [2, np.nan, 30], [3, np.nan, np.nan]],
        [[4, 5, 6], [7, 8, 9], [np.nan, np.nan, np.nan]],
    ])
    timestamps = None
    if use_timestamps:
        timestamps = np.array([
            [[0, "NaT", 0], [1, "NaT", 2], [2, "NaT", "NaT"]],
            [[0, 0, 0], [1, 1, 1], ["NaT", "NaT", "NaT"]],
        ], dtype="datetime64[D]")

    expected = data.copy()
    expected[0, :, 2] = [10, 20, 30]
    result = TimeSeriesFeatureSynchronizer().fit_transform(
        data, timestamps=timestamps
    )
    np.testing.assert_array_equal(result, expected)


def test_missing_reference_feature():
    data = [[[1, 2], [3, 4]], [[5, np.nan], [6, np.nan]]]
    synchronizer = TimeSeriesFeatureSynchronizer(reference_feature_index=1)
    with pytest.raises(ValueError, match="reference feature"):
        synchronizer.fit_transform(data)
