import numpy as np

import pytest

from sklearn import config_context
from sklearn.exceptions import NotFittedError

from tslearn.metrics import cdist_gak
from tslearn.svm import TimeSeriesSVC, TimeSeriesSVR
from tslearn.svm import svm

__author__ = 'Romain Tavenard romain.tavenard[at]univ-rennes2.fr'



def test_gamma_value_svm():
    n, sz, d = 5, 10, 3
    rng = np.random.RandomState(0)
    time_series = rng.randn(n, sz, d)
    labels = rng.randint(low=0, high=2, size=n)

    gamma = 10.
    for ModelClass in [TimeSeriesSVC, TimeSeriesSVR]:
        gak_model = ModelClass(kernel="gak", gamma=gamma)
        sklearn_X, *_ = gak_model._preprocess_sklearn(time_series,
                                                     labels,
                                                     fit_time=True)

        cdist_mat = cdist_gak(time_series, sigma=np.sqrt(gamma / 2.))
        np.testing.assert_allclose(sklearn_X, cdist_mat)

    # Invalid gamma 0 for gak kernel
    for cls in [TimeSeriesSVC, TimeSeriesSVR]:
        estimator = cls(kernel="gak", gamma=0)
        with pytest.raises(RuntimeError):
            estimator.fit(time_series, labels)

    # Invalid computed gamma for gak kernel
    X = ([np.ones(3), np.ones(3)])
    y = [0, 1]

    for cls in [TimeSeriesSVC, TimeSeriesSVR]:
        estimator = cls(kernel="gak")
        with pytest.raises(RuntimeError):
            estimator.fit(X, y)


def test_gak_svm_long_time_series():
    # Non-regression test for
    # https://github.com/tslearn-team/tslearn/issues/450
    # The GAK kernel matrix used to be filled with NaN for time series longer
    # than about 405 samples, which made both estimators fail at fit time with
    # "ValueError: Input X contains NaN".
    n, sz, d = 6, 500, 1
    rng = np.random.RandomState(0)
    time_series = rng.randn(n, sz, d)
    labels = np.array([0, 0, 0, 1, 1, 1])

    cdist_mat = cdist_gak(time_series, sigma=1.0)
    assert np.isfinite(cdist_mat).all()

    for ModelClass in [TimeSeriesSVC, TimeSeriesSVR]:
        estimator = ModelClass(kernel="gak")
        estimator.fit(time_series, labels)
        assert np.isfinite(estimator.predict(time_series)).all()


def test_attributes():
    n, sz, d = 5, 10, 3
    rng = np.random.RandomState(0)
    time_series = rng.randn(n, sz, d)
    labels = rng.randint(low=0, high=2, size=n)

    for ModelClass in [TimeSeriesSVC, TimeSeriesSVR]:
        linear_model = ModelClass(kernel="linear")

        for attr in ['coef_', 'support_', 'support_vectors_',
                     'dual_coef_', 'coef_', 'intercept_']:
            with pytest.raises(NotFittedError):
                getattr(linear_model, attr)

        linear_model.fit(time_series, labels)
        for attr in ['coef_', 'support_', 'support_vectors_',
                     'dual_coef_', 'coef_', 'intercept_']:
            assert hasattr(linear_model, attr)


def test_svr_epsilon_is_used():
    # TimeSeriesSVR accepted and documented `epsilon` but never passed it on
    # to the underlying sklearn SVR, so the epsilon-tube width was stuck at
    # the sklearn default whatever the user asked for.
    n, sz, d = 40, 20, 1
    rng = np.random.RandomState(0)
    time_series = rng.randn(n, sz, d)
    targets = time_series[:, :, 0].mean(axis=1) * 5.

    # `linear` keeps the fit deterministic (gak's gamma="auto" subsamples).
    small = TimeSeriesSVR(kernel="linear", epsilon=0.1).fit(time_series, targets)
    large = TimeSeriesSVR(kernel="linear", epsilon=5.).fit(time_series, targets)

    assert small.svm_estimator_.epsilon == 0.1
    assert large.svm_estimator_.epsilon == 5.

    # A tube that wide leaves no point outside it, hence no support vector.
    assert len(small.svm_estimator_.support_) > 0
    assert len(large.svm_estimator_.support_) == 0


def test_auto_gamma_non_gak_kernels():
    n, sz, d = 40, 10, 2
    rng = np.random.RandomState(0)
    time_series = rng.randn(n, sz, d)
    labels = np.array([0, 1] * (n // 2))

    for kernel in ["rbf", "poly", "sigmoid"]:
        clf = TimeSeriesSVC(kernel=kernel).fit(time_series, labels)
        assert clf.svm_estimator_.gamma == "auto"

        reg = TimeSeriesSVR(kernel=kernel).fit(time_series, labels)
        assert reg.svm_estimator_.gamma == "auto"


@pytest.mark.parametrize("is_classifier", [True, False])
def test_gak_svm_inference_batches_only_required_kernel_columns(
    monkeypatch, is_classifier
):
    rng = np.random.RandomState(34)
    labels = np.tile(np.arange(3), 8)
    training = rng.normal(0., 0.02, size=(len(labels), 6, 2))
    training += labels[:, None, None]
    query = training[:5, :4].copy()
    query[0, -1] = np.nan
    if is_classifier:
        estimator = TimeSeriesSVC(gamma=2., probability=True, random_state=1)
        methods = (
            "predict", "decision_function", "predict_log_proba", "predict_proba"
        )
    else:
        estimator = TimeSeriesSVR(gamma=2.)
        methods = ("predict",)

    estimator.fit(training, labels)
    assert 0 < len(estimator.support_) < len(training)
    full_kernel = cdist_gak(query, training, sigma=1.)
    original_cdist_gak = svm._cdist_gak
    batch_shapes = []

    def record_batch(left, right, **kwargs):
        batch_shapes.append((len(left), len(right)))
        return original_cdist_gak(left, right, **kwargs)

    monkeypatch.setattr(svm, "_cdist_gak", record_batch)
    with config_context(working_memory=0):
        for method in methods:
            expected = getattr(estimator.svm_estimator_, method)(full_kernel)
            actual = getattr(estimator, method)(query)
            np.testing.assert_array_equal(actual, expected)
    assert len(batch_shapes) == len(query) * len(methods)
    assert set(batch_shapes) == {(1, len(estimator.support_))}


def test_gak_svr_prediction_without_support_vectors():
    training = np.arange(24.).reshape(4, 6)
    target = np.ones(len(training))
    estimator = TimeSeriesSVR(gamma=2., epsilon=1.).fit(training, target)
    assert len(estimator.support_) == 0
    with config_context(working_memory=0):
        np.testing.assert_array_equal(estimator.predict(training), target)
