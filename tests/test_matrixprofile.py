import numpy as np
import pytest

__author__ = 'Romain Tavenard romain.tavenard[at]univ-rennes2.fr'


def test_consistent_with_stumpy():
    pytest.importorskip('stumpy')
    import stumpy
    from tslearn.matrix_profile import MatrixProfile

    rng = np.random.RandomState(0)
    X = rng.randn(1, 20, 1)
    X_stumpy = X.ravel()

    mp = MatrixProfile(subsequence_length=10)
    mp_stumpy = MatrixProfile(subsequence_length=10, implementation="stump")

    X_tr = mp.fit_transform(X)
    X_tr_stumpy_wrap = mp_stumpy.fit_transform(X)
    X_tr_stumpy = stumpy.stump(X_stumpy, m=10)[:, 0].astype(float)

    np.testing.assert_allclose(X_tr.ravel(), X_tr_stumpy)
    np.testing.assert_allclose(X_tr, X_tr_stumpy_wrap)


@pytest.mark.parametrize("scale", [True, False])
def test_variable_length(scale):
    from tslearn.matrix_profile import MatrixProfile
    from tslearn.utils import to_time_series_dataset

    rng = np.random.RandomState(0)
    short_ts = rng.randn(15, 1)
    long_ts = rng.randn(20, 1)
    X = to_time_series_dataset([short_ts, long_ts])

    mp = MatrixProfile(subsequence_length=4, scale=scale)
    X_tr = mp.fit_transform(X)

    assert X_tr.shape == (2, 17, 1)
    np.testing.assert_allclose(X_tr[0, :12], mp.fit_transform([short_ts])[0])
    np.testing.assert_array_equal(X_tr[0, 12:], np.inf)
    np.testing.assert_allclose(X_tr[1], mp.fit_transform([long_ts])[0])


def test_matrix_profile_generator():
    from tslearn.matrix_profile import MatrixProfile

    rng = np.random.RandomState(0)
    n_ts, sz, d = (2, 20, 1)
    X = rng.randn(n_ts, sz, d)

    subsequence_length, window = 4, 8

    # Stream
    gen = MatrixProfile(subsequence_length=subsequence_length).get_matrix_profile_generator(n_ts=n_ts, window=window)
    for i in range(sz):
        profile = gen.send(X[:, i])
        if i<(window - 1):
            np.testing.assert_array_equal(profile, np.empty((n_ts, 0, d)))
        else:
            np.testing.assert_allclose(
                profile,
                MatrixProfile(subsequence_length=subsequence_length).fit_transform(
                    X[:, i - window + 1:i + 1]
                )
            )
    gen.close()

    # Initialize window and batch
    gen = MatrixProfile(subsequence_length=subsequence_length).get_matrix_profile_generator(n_ts=n_ts, window=window)
    profile = gen.send(X[:, :window])
    np.testing.assert_array_equal(
        profile,
        MatrixProfile(subsequence_length=subsequence_length).fit_transform(
            X[:, :window]
        )
    )
    profile = gen.send(X[:, window:window + 5])
    np.testing.assert_allclose(
        profile,
        MatrixProfile(subsequence_length=subsequence_length).fit_transform(
            X[:, 5:window + 5]
        )
    )
    gen.close()
