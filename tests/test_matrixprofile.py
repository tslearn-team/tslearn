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


def test_multivariate_profile_uses_one_partner_per_subspace():
    from tslearn.matrix_profile import MatrixProfile

    # The first window matches channel 0 at both 4 and 8. Channels 1 and 2
    # have their best matches at different starts, so they cannot be combined.
    X = np.array([[0, 0, 0], [1, 1, 1], [2, 2, 2], [8, 8, 8],
                  [0, 0, 10], [1, 2, 11], [2, 4, 12], [7, 7, 7],
                  [0, 10, 0], [1, 11, 2], [2, 12, 4]])
    mp = MatrixProfile(subsequence_length=3, scale=False)
    profile = mp.fit_transform([X])

    assert profile.shape == (1, 9, 3)
    expected = [0, np.sqrt(5) / 2, (np.sqrt(5) + np.sqrt(300)) / 3]
    np.testing.assert_allclose(profile[0, 0], expected)
    np.testing.assert_allclose(mp.transform([X[:, ::-1]]), profile)


@pytest.mark.parametrize("scale", [True, False])
def test_multivariate_profile_padding_and_constants(scale):
    from tslearn.matrix_profile import MatrixProfile
    from tslearn.utils import to_time_series_dataset

    rng = np.random.RandomState(42)
    short = rng.randn(10, 3)
    short[:, 0] = 1
    X = to_time_series_dataset([short, rng.randn(16, 3)])
    mp = MatrixProfile(subsequence_length=4, scale=scale)
    profile = mp.fit_transform(X)

    assert profile.shape == (2, 13, 3)
    np.testing.assert_allclose(profile[0, :7], mp.transform([short])[0])
    np.testing.assert_array_equal(profile[0, 7:], np.inf)
    np.testing.assert_array_equal(profile[0, :7, 0], 0)
    assert (np.diff(profile[1], axis=1) >= 0).all()


def test_multivariate_profile_exclusion_and_missing_channel():
    from tslearn.matrix_profile import MatrixProfile

    X = np.column_stack((np.arange(5.), [np.nan, 1., 2., 3., 4.]))
    mp = MatrixProfile(subsequence_length=3, scale=False)
    profile = mp.fit_transform([X])
    # Only starts 0 and 2 are outside each other's exclusion zones.
    expected = [[np.sqrt(12), np.inf], [np.inf, np.inf],
                [np.sqrt(12), np.inf]]
    np.testing.assert_allclose(profile[0], expected)


def test_multivariate_profile_constant_channels_at_different_levels():
    from tslearn.matrix_profile import MatrixProfile

    # The mean of three 0.1 values can differ from 0.1 by one ULP.
    X = np.column_stack(([0.1] * 3 + [4.] + [1.] * 3, np.arange(7.)))
    profile = MatrixProfile(subsequence_length=3).fit_transform([X])
    np.testing.assert_allclose(profile[0, [0, 4]], 0., atol=1e-12)


def test_multivariate_profile_large_float32_values():
    from tslearn.matrix_profile import MatrixProfile

    X = np.arange(10, dtype=np.float32).reshape(5, 2) * 1e20
    mp = MatrixProfile(subsequence_length=3, scale=False)
    np.testing.assert_allclose(mp.fit_transform([X])[0, 0], 4e20 * np.sqrt(3),
                               rtol=1e-6)


def test_multivariate_profile_gpu_unsupported():
    from tslearn.matrix_profile import MatrixProfile

    mp = MatrixProfile(subsequence_length=3, implementation="gpu_stump")
    with pytest.raises(NotImplementedError, match="multivariate"):
        mp.fit_transform(np.ones((1, 6, 2)))


def test_multivariate_profile_without_stumpy(monkeypatch):
    from tslearn.matrix_profile import MatrixProfile, matrix_profile

    monkeypatch.setattr(matrix_profile, "STUMPY_INSTALLED", False)
    X = np.ones((1, 6, 2))
    mp = MatrixProfile(subsequence_length=3)
    np.testing.assert_array_equal(mp.fit(X).transform(X), np.zeros((1, 4, 2)))
    with pytest.raises(ImportError, match="stumpy"):
        mp.set_params(implementation="stump").fit_transform(X)


@pytest.mark.parametrize("scale", [True, False])
def test_multivariate_profile_matches_stumpy(scale):
    pytest.importorskip("stumpy")
    from tslearn.matrix_profile import MatrixProfile

    X = np.random.RandomState(11).randn(2, 24, 3)
    numpy_mp = MatrixProfile(subsequence_length=5, scale=scale)
    stump_mp = MatrixProfile(subsequence_length=5, scale=scale,
                             implementation="stump")
    np.testing.assert_allclose(numpy_mp.fit_transform(X),
                               stump_mp.fit_transform(X), atol=1e-7)
