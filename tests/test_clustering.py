import math
import warnings

import numpy as np

import pytest

from scipy.spatial.distance import cdist

from sklearn.exceptions import ConvergenceWarning, NotFittedError
from sklearn.utils.validation import check_is_fitted

from tslearn.barycenters import dtw_barycenter_averaging_petitjean
from tslearn.clustering import (
    EmptyClusterError,
    TimeSeriesKMeans,
    KernelKMeans,
    KShape,
    TimeSeriesDBSCAN
)
from tslearn.clustering.utils import (
    _check_full_length,
    _check_no_empty_cluster,
    silhouette_score,
    silhouette_samples
)
from tslearn.generators import random_walks
from tslearn.metrics import cdist_dtw, cdist_soft_dtw, dtw
from tslearn.preprocessing import TimeSeriesScalerMeanVariance
from tslearn.utils import to_time_series_dataset, ts_size


__author__ = 'Romain Tavenard romain.tavenard[at]univ-rennes2.fr'


def test_check_no_empty_cluster():
    labels = np.array([1, 1, 2, 0, 2])
    _check_no_empty_cluster(labels, 3)
    np.testing.assert_raises(EmptyClusterError, _check_no_empty_cluster,
                             labels, 4)


def test_check_full_length():
    centroids = to_time_series_dataset([[1, 2, 3], [1, 2, 3, 4, 5]])
    arr = _check_full_length(centroids)
    np.testing.assert_allclose(arr,
                               to_time_series_dataset([[1, 1.5, 2, 2.5, 3],
                                                       [1, 2, 3, 4, 5]]))


def test_kernel_kmeans():
    n, sz, d = 15, 10, 3
    rng = np.random.RandomState(0)
    time_series = rng.randn(n, sz, d)

    gak_km = KernelKMeans(n_clusters=3,
                          verbose=False,
                          max_iter=5,
                          kernel_params={"sigma": "auto"},
                          random_state=0).fit(time_series)
    np.testing.assert_allclose(gak_km.labels_, gak_km.predict(time_series))
    assert np.isclose(gak_km.sigma_gak_, 6.7384149084372655)

    gak_km = KernelKMeans(n_clusters=3,
                          verbose=False,
                          max_iter=5,
                          random_state=rng).fit(time_series)
    np.testing.assert_allclose(gak_km.labels_, gak_km.predict(time_series))

    with pytest.warns(ConvergenceWarning, match="empty cluster"):
        gak_km = KernelKMeans(n_clusters=101,
                              verbose=False,
                              max_iter=5,
                              random_state=rng).fit(time_series)
    assert gak_km._X_fit is None
    assert gak_km.labels_ is None

    with pytest.raises(RuntimeError):
        KernelKMeans(n_clusters=101,
                     verbose=False,
                     max_iter=5,
                     kernel_params={"sigma": 0},
                     random_state=rng).fit(time_series)

    gak_km = KernelKMeans(n_clusters=2,
                          verbose=False,
                          kernel="rbf",
                          kernel_params={"gamma": 1.},
                          max_iter=5,
                          random_state=rng).fit(time_series)
    assert gak_km.sigma_gak_ is None


def test_kernel_kmeans_refit_recomputes_auto_sigma():
    X = np.array([[0., 0.5], [1., 1.5], [4., 4.5], [6., 6.5]])[..., None]
    kernel_params = {"sigma": "auto"}
    model = KernelKMeans(n_clusters=2,
                         kernel_params=kernel_params,
                         random_state=0)
    model.fit(X)
    original_sigma = model.sigma_gak_
    assert kernel_params == model.kernel_params

    model.fit(16 * X)
    fitted_sigma = model.sigma_gak_
    assert fitted_sigma == pytest.approx(16 * original_sigma)

    with pytest.raises(ValueError):
        model.fit(np.full_like(X, np.nan))
    with pytest.raises(NotFittedError):
        model.predict(X)
    assert kernel_params == model.kernel_params


def test_kernel_kmeans_all_inits_empty_cluster():
    # 15 time series with only 3 distinct values cannot be split into 4
    # non-empty clusters, so every initialization raises EmptyClusterError.
    # The model must then be left in an unfitted state instead of exposing
    # the labels of a failed attempt.
    X = np.repeat([0., 1., 5.], 5)[:, None, None]

    model = KernelKMeans(n_clusters=4, kernel="rbf", random_state=0)
    with pytest.warns(ConvergenceWarning, match="empty cluster"):
        model.fit(X)

    assert model._X_fit is None
    assert model.labels_ is None
    assert model.inertia_ == np.inf
    assert model.n_iter_ == 0
    assert not hasattr(model, "n_features_in_")

    with pytest.raises(NotFittedError):
        model.predict(X)

    model = KernelKMeans(n_clusters=4, kernel="rbf", random_state=0)
    with pytest.warns(ConvergenceWarning, match="empty cluster"):
        labels = model.fit_predict(X)
    assert labels is None

    # A regular fit on the same model instance recovers a fitted state
    model.set_params(n_clusters=3)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit(X)
    assert model.labels_ is not None
    assert model.n_features_in_ == 1
    np.testing.assert_array_equal(model.predict(X), model.labels_)


# KernelKMeans.fit: results on a worked example with and without weights, the
# best of n_init runs, and the error raised for a sigma close to 0.
def _rbf_kernel_kmeans_inertia(clusters, weights):
    # kernel trick with k(x, x) = 1: the distance from x to the centroid
    # of C is 2 - 2 * sum_{c in C} w_c k(x, c) / sum_{c in C} w_c
    inertia = 0.
    for points, w in zip(clusters, weights):
        for x in points:
            sim = sum(w_c * math.exp(-(x - c) ** 2)
                      for c, w_c in zip(points, w))
            inertia += 2 - 2 * sim / sum(w)
    return inertia


@pytest.mark.parametrize("sample_weight", [None, [1., 3., 1., 1., 2.]])
def test_kernel_kmeans_rbf_worked_example(sample_weight):
    X = np.array([0., .1, .3, 5., 5.1])[:, None, None]
    weights = [1.] * 5 if sample_weight is None else sample_weight

    model = KernelKMeans(n_clusters=2, kernel="rbf",
                         kernel_params={"gamma": 1.}, random_state=0)
    model.fit(X, sample_weight=sample_weight)

    labels = model.labels_
    assert labels[0] == labels[1] == labels[2] != labels[3] == labels[4]
    np.testing.assert_array_equal(model.predict(X), labels)
    expected = _rbf_kernel_kmeans_inertia(
        [[0., .1, .3], [5., 5.1]], [weights[:3], weights[3:]])
    assert model.inertia_ == pytest.approx(expected, rel=1e-12)


def test_kernel_kmeans_gak_auto_sigma_results():
    X = np.random.RandomState(0).randn(15, 10, 3)
    model = KernelKMeans(n_clusters=3, max_iter=5,
                         kernel_params={"sigma": "auto"}, random_state=0)
    model.fit(X)

    # current output on main, pinned before the refactoring
    assert model.sigma_gak_ == pytest.approx(6.738414908437266)
    assert model.inertia_ == pytest.approx(10.709613083132563)
    assert model.n_iter_ == 4
    np.testing.assert_array_equal(
        model.labels_, [0, 2, 2, 2, 0, 1, 0, 1, 1, 0, 2, 1, 1, 2, 1])
    np.testing.assert_array_equal(model.predict(X), model.labels_)


def test_kernel_kmeans_keeps_the_best_init():
    X = np.random.RandomState(1).randn(20, 6, 1)
    params = dict(n_clusters=3, kernel="rbf", kernel_params={"gamma": .1},
                  random_state=8)

    single = KernelKMeans(**params).fit(X)
    best = KernelKMeans(n_init=5, **params).fit(X)

    # with random_state=8 the 4th of the 5 runs is the best: neither the
    # first nor the last (current output on main, pinned)
    assert single.inertia_ == pytest.approx(16.035897986210692)
    assert single.n_iter_ == 4
    assert best.inertia_ == pytest.approx(14.787966566331729)
    assert best.n_iter_ == 6
    np.testing.assert_array_equal(
        best.labels_,
        [2, 2, 1, 0, 1, 1, 1, 0, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 2])
    np.testing.assert_array_equal(best.predict(X), best.labels_)


def test_kernel_kmeans_one_member_cluster():
    X = np.array([0., .1, 5.])[:, None, None]
    model = KernelKMeans(n_clusters=2, kernel="rbf",
                         kernel_params={"gamma": 1.}, random_state=0)
    model.fit(X)

    labels = model.labels_
    assert labels[0] == labels[1] != labels[2]
    expected = _rbf_kernel_kmeans_inertia([[0., .1], [5.]], [[1., 1.], [1.]])
    assert model.inertia_ == pytest.approx(expected, rel=1e-12)


def test_kernel_kmeans_keeps_the_first_of_tied_inits():
    # every run finds the same split, so all inertias are equal; with
    # random_state=0 the later runs number the two clusters the other way
    X = np.array([0., .1, .3, 5., 5.1])[:, None, None]
    params = dict(n_clusters=2, kernel="rbf", kernel_params={"gamma": 1.},
                  random_state=0)

    single = KernelKMeans(**params).fit(X)
    tied = KernelKMeans(n_init=3, **params).fit(X)

    np.testing.assert_array_equal(single.labels_, [1, 1, 1, 0, 0])
    np.testing.assert_array_equal(tied.labels_, single.labels_)


@pytest.mark.parametrize("verbose, n_init, random_state, expected", [
    (0, 2, 3, ""),
    (1, 1, 3, "2.000 --> 0.000 --> \n"),
    (1, 2, 3, "Init 1\n2.000 --> 0.000 --> \n"
              "Init 2\nResumed because of empty cluster\n"
              "Init 2\n3.333 --> 0.000 --> \n"),
    # 10 attempts at most (max(n_init, 10)): 9 for the first run, 1 failing
    (1, 2, 1, "Init 1\nResumed because of empty cluster\n" * 8
              + "Init 1\n0.843 --> 0.000 --> \n"
              "Init 2\nResumed because of empty cluster\n"),
])
def test_kernel_kmeans_verbose_output(capsys, verbose, n_init, random_state,
                                      expected):
    X = np.repeat([0., 1., 5.], 2)[:, None, None]
    model = KernelKMeans(n_clusters=3, kernel="rbf", n_init=n_init,
                         verbose=verbose, max_iter=2,
                         random_state=random_state)
    model.fit(X)
    assert capsys.readouterr().out == expected


@pytest.mark.parametrize("sigma, auto", [(0, ""), ("auto", " auto computed")])
def test_kernel_kmeans_sigma_close_to_zero(sigma, auto):
    # constant series make the auto-computed sigma 0
    X = (np.zeros((4, 5, 1)) if sigma == "auto"
         else np.random.RandomState(0).randn(4, 5, 1))
    model = KernelKMeans(n_clusters=2, kernel_params={"sigma": sigma})
    msg = ("The%s `sigma` parameter is close to 0 and cannot be used with "
           "gak kernel." % auto)
    with pytest.raises(RuntimeError) as excinfo:
        model.fit(X)
    assert str(excinfo.value) == msg


def test_kmeans():
    n, sz, d = 15, 10, 3
    rng = np.random.RandomState(0)
    time_series = rng.randn(n, sz, d)

    km = TimeSeriesKMeans(n_clusters=3, metric="euclidean", max_iter=5,
                          verbose=False, random_state=rng).fit(time_series)
    dists = cdist(time_series.reshape((n, -1)),
                  km.cluster_centers_.reshape((3, -1)))
    np.testing.assert_allclose(km.labels_, dists.argmin(axis=1))
    np.testing.assert_allclose(km.labels_, km.predict(time_series))
    expected_inertia = np.sum(
        np.fromiter(
            (dists[i, km.labels_[i]] ** 2 for i in range(n)),
            dtype=float
        )
    ) / n

    assert km.inertia_ == expected_inertia

    km_dtw_inertia = TimeSeriesKMeans(
        n_clusters=3,
        metric="euclidean",
        max_iter=5,
        verbose=False,
        dtw_inertia=True,
        random_state=rng
    ).fit(time_series)
    dists = cdist_dtw(time_series, km_dtw_inertia.cluster_centers_)
    expected_inertia = np.sum(
        np.fromiter(
            (dists[i, km_dtw_inertia.labels_[i]]**2 for i in range(n)),
            dtype=float
        )
    ) / n
    assert km_dtw_inertia.inertia_ == expected_inertia
    assert km.inertia_ >= km_dtw_inertia.inertia_

    assert km_dtw_inertia.inertia_ < km.inertia_

    km_dba = TimeSeriesKMeans(n_clusters=3,
                              metric="dtw",
                              max_iter=5,
                              verbose=False,
                              random_state=rng).fit(time_series)
    dists = cdist_dtw(time_series, km_dba.cluster_centers_)
    np.testing.assert_allclose(km_dba.labels_, dists.argmin(axis=1))
    np.testing.assert_allclose(km_dba.labels_, km_dba.predict(time_series))

    km_sdtw = TimeSeriesKMeans(n_clusters=3,
                               metric="softdtw",
                               max_iter=5,
                               verbose=False,
                               random_state=rng).fit(time_series)
    dists = cdist_soft_dtw(time_series, km_sdtw.cluster_centers_)
    np.testing.assert_allclose(km_sdtw.labels_, dists.argmin(axis=1))
    np.testing.assert_allclose(km_sdtw.labels_, km_sdtw.predict(time_series))

    with pytest.warns(ConvergenceWarning, match="empty cluster"):
        km_nofit = TimeSeriesKMeans(n_clusters=101,
                                    verbose=False,
                                    random_state=rng).fit(time_series)
    assert km_nofit.labels_ is None
    assert km_nofit.cluster_centers_ is None
    with pytest.raises(ValueError):
        check_is_fitted(km_nofit)

    with pytest.raises(ValueError):
        KShape(n_clusters=101, verbose=False, init="random").fit(time_series)

    with pytest.raises(ValueError):
        KShape(n_clusters=2, verbose=False, init="invalid").fit(time_series)

    X_bis = to_time_series_dataset([[1, 2, 3, 4],
                                    [1, 2, 3],
                                    [2, 5, 6, 7, 8, 9]])
    TimeSeriesKMeans(n_clusters=2, verbose=False, max_iter=5,
                     metric="softdtw", random_state=0).fit(X_bis)
    TimeSeriesKMeans(n_clusters=2, verbose=False, max_iter=5,
                     metric="dtw", random_state=0,
                     init="random").fit(X_bis)
    TimeSeriesKMeans(n_clusters=2, verbose=False, max_iter=5,
                     metric="dtw", random_state=0,
                     init="k-means++").fit(X_bis)
    TimeSeriesKMeans(n_clusters=2, verbose=False, max_iter=5,
                     metric="dtw", init=X_bis[:2]).fit(X_bis)

    # Barycenter size (nb of timestamps)
    # Case 1. kmeans++ / random init
    n, sz, d = 15, 10, 1
    n_clusters = 3
    time_series = rng.randn(n, sz, d)

    sizes_all_same_series = [sz] * n_clusters
    km_euc = TimeSeriesKMeans(n_clusters=3,
                              metric="euclidean",
                              max_iter=5,
                              verbose=False,
                              init="k-means++",
                              random_state=rng).fit(time_series)
    np.testing.assert_equal(sizes_all_same_series,
                            [ts_size(b) for b in km_euc.cluster_centers_])
    km_dba = TimeSeriesKMeans(n_clusters=3,
                              metric="dtw",
                              max_iter=5,
                              verbose=False,
                              init="random",
                              random_state=rng).fit(time_series)
    np.testing.assert_equal(sizes_all_same_series,
                            [ts_size(b) for b in km_dba.cluster_centers_])

    # Case 2. forced init
    barys = to_time_series_dataset([[1., 2., 3.],
                                    [1., 2., 2., 3., 4.],
                                    [3., 2., 1.]])
    sizes_all_same_bary = [barys.shape[1]] * n_clusters
    # Three groups of series, each one close to one of the initial
    # barycenters, so that no cluster ends up empty
    time_series = np.concatenate([
        np.linspace(1., 3., sz) + .1 * rng.randn(5, sz),
        np.linspace(1., 4., sz) + .1 * rng.randn(5, sz),
        np.linspace(3., 1., sz) + .1 * rng.randn(5, sz)
    ])[:, :, None]
    # If Euclidean is used, barycenters size should be that of the input series
    km_euc = TimeSeriesKMeans(n_clusters=3,
                              metric="euclidean",
                              max_iter=5,
                              verbose=False,
                              init=barys,
                              random_state=rng)
    np.testing.assert_raises(ValueError, km_euc.fit, time_series)

    km_dba = TimeSeriesKMeans(n_clusters=3,
                              metric="dtw",
                              max_iter=5,
                              verbose=False,
                              init=barys,
                              random_state=rng).fit(time_series)
    np.testing.assert_equal(sizes_all_same_bary,
                            [ts_size(b) for b in km_dba.cluster_centers_])
    km_sdtw = TimeSeriesKMeans(n_clusters=3,
                               metric="softdtw",
                               max_iter=5,
                               verbose=False,
                               init=barys,
                               random_state=rng).fit(time_series)
    np.testing.assert_equal(sizes_all_same_bary,
                            [ts_size(b) for b in km_sdtw.cluster_centers_])

    # A simple dataset, can we extract the correct number of clusters?
    time_series = to_time_series_dataset([[1, 2, 3],
                                   [7, 8, 9, 11],
                                   [.1, .2, 2.],
                                   [1, 1, 1, 9],
                                   [10, 20, 30, 1000]])
    preds = TimeSeriesKMeans(n_clusters=3, metric="dtw", max_iter=5,
                             random_state=rng).fit_predict(time_series)
    np.testing.assert_equal(set(preds), set(range(3)))
    preds = TimeSeriesKMeans(n_clusters=4, metric="dtw", max_iter=5,
                             random_state=rng).fit_predict(time_series)
    np.testing.assert_equal(set(preds), set(range(4)))


@pytest.mark.parametrize("metric", ["euclidean", "dtw", "softdtw"])
def test_kmeans_inertia_matches_centers_at_iteration_limit(metric):
    X = np.array([0., 2., 8., 10.]).reshape(-1, 1, 1)
    model = TimeSeriesKMeans(n_clusters=1, max_iter=1, metric=metric,
                            init=X[:1]).fit(X)

    np.testing.assert_allclose(model.cluster_centers_, [[[5.]]])
    distances = model.transform(X)
    if metric == "softdtw":
        # Soft-dtw can be negative
        assert model.inertia_ == pytest.approx(np.mean(distances[:, 0]))
    else:
        assert model.inertia_ == pytest.approx(np.mean(distances[:, 0] ** 2))


@pytest.mark.parametrize("metric", ["euclidean", "dtw", "softdtw"])
def test_kmeans_selects_restart(metric):
    n_init = 4
    X = random_walks(n_ts=5, sz=12, d=1, random_state=1)
    params = dict(metric=metric, n_clusters=3, max_iter=5, max_iter_barycenter=5, init="random")
    rng = np.random.RandomState(0)
    candidates = [TimeSeriesKMeans(random_state=rng, **params).fit(X)
                  for _ in range(n_init)]
    if metric == "softdtw":
        candidate_scores = [np.mean(model.transform(X).min(axis=1))
                            for model in candidates]
    else:
        candidate_scores = [np.mean(model.transform(X).min(axis=1) ** 2)
                            for model in candidates]

    selected = TimeSeriesKMeans(n_init=n_init, random_state=0, **params).fit(X)
    if metric == "softdtw":
        selected_score = np.mean(selected.transform(X).min(axis=1))
    else:
        selected_score = np.mean(selected.transform(X).min(axis=1) ** 2)

    assert selected_score == pytest.approx(min(candidate_scores))
    assert selected.inertia_ == pytest.approx(selected_score)


def test_kmeans_dtw_uses_max_iter_barycenter():
    # One k-means iteration from fixed centers updates each center with DBA
    X = random_walks(n_ts=20, sz=16, d=1, random_state=0)
    init = X[:2].copy()
    labels = cdist_dtw(X, init).argmin(axis=1)
    model = TimeSeriesKMeans(n_clusters=2, metric="dtw", max_iter=1,
                             max_iter_barycenter=1, init=init).fit(X)
    for k in range(2):
        expected = dtw_barycenter_averaging_petitjean(
            X[labels == k], init_barycenter=init[k], max_iter=1)
        np.testing.assert_allclose(model.cluster_centers_[k], expected)


def test_kmeans_softdtw_gamma_zero_is_squared_dtw():
    # Soft-DTW with gamma=0 is the squared DTW cost
    rng = np.random.RandomState(0)
    X = rng.randn(10, 5, 3)
    model = TimeSeriesKMeans(n_clusters=2, metric="softdtw",
                             metric_params={"gamma": 0}, max_iter=3,
                             random_state=0).fit(X)
    dists = cdist_dtw(X, model.cluster_centers_)
    np.testing.assert_allclose(model.transform(X), dists ** 2)
    np.testing.assert_array_equal(model.predict(X), dists.argmin(axis=1))


def test_kshape():
    n, sz, d = 15, 10, 3
    rng = np.random.RandomState(0)
    time_series = rng.randn(n, sz, d)

    ks = KShape(n_clusters=3, n_init=1, verbose=False,
                random_state=rng).fit(time_series)
    np.testing.assert_allclose(ks.labels_, ks.predict(time_series))

    with pytest.raises(ValueError):
        KShape(n_clusters=101, verbose=False, random_state=rng).fit(time_series)

    with pytest.raises(ValueError):
        KShape(n_clusters=2, verbose=False, init="invalid").fit(time_series)

    # Test that shape extraction operates on second features
    feature_1 = rng.randn(1, 10, 1)
    feature_2_0 = rng.randn(1, 10, 1) + 10
    feature_2_1 = rng.randn(1, 10, 1) - 10
    X1 = np.dstack((feature_1, feature_2_0))
    X2 = np.dstack((feature_1, feature_2_1))
    X = np.vstack((
        np.repeat(X1, 10, axis=0),
        np.repeat(X2, 10, axis=0),
    ))

    kshape = KShape(n_clusters=2, n_init=5, random_state=rng).fit(X)
    assert all(kshape.labels_[0] == kshape.labels_[:10])
    assert all(kshape.labels_[10] == kshape.labels_[10:])
    assert kshape.labels_[0] != kshape.labels_[10]


def test_kshape_integer_initial_centers():
    X = np.array([[-2, -1, 1, 2], [-2, -1, 2, 1], [-1, -2, 1, 2]])
    X = X[..., np.newaxis]
    init = X[:1].copy()
    expected = KShape(n_clusters=1, init=init.astype(float)).fit(X)
    model = KShape(n_clusters=1, init=init).fit(X)

    np.testing.assert_allclose(model.cluster_centers_, expected.cluster_centers_)
    np.testing.assert_allclose(model.inertia_, expected.inertia_)
    np.testing.assert_array_equal(init, X[:1])


def test_kshape_unnormalized_input():
    # predict z-normalizes its input, so fit must too, or labels_ disagrees
    # with predict on the training data
    rng = np.random.RandomState(0)
    X = rng.randn(15, 30, 1).cumsum(axis=1)

    ks = KShape(n_clusters=3, random_state=0).fit(X)
    np.testing.assert_array_equal(ks.labels_, ks.predict(X))

    X_norm = TimeSeriesScalerMeanVariance().fit_transform(X)
    ks_norm = KShape(n_clusters=3, random_state=0).fit(X_norm)
    np.testing.assert_array_equal(ks.labels_, ks_norm.labels_)


def test_kshape_multivariate_centroid_sign():
    # When channel 0 opposes the remaining channels, sign selection in
    # _shape_extraction must compare each eigenvector against its own channel
    # rather than broadcasting across all channels.
    w = np.array([1.0, 2.0, 4.0, 3.0, 1.0, 0.0])
    ts = np.stack([w, -w, -w], axis=-1)
    X = np.repeat(ts[None], 3, axis=0)
    X_norm = TimeSeriesScalerMeanVariance().fit_transform(X)

    ks = KShape(n_clusters=1, random_state=0).fit(X)
    np.testing.assert_allclose(ks.cluster_centers_[0], X_norm[0], atol=1e-6)
    assert ks.inertia_ == pytest.approx(0.0, abs=1e-12)

    # Same check with 2 clusters and noisy multivariate series
    rng = np.random.RandomState(0)
    c1 = np.stack(
        [
            np.sin(np.linspace(0, 2 * np.pi, 6)),
            np.cos(np.linspace(0, 2 * np.pi, 6)),
            -np.cos(np.linspace(0, 2 * np.pi, 6)),
        ],
        axis=-1,
    )
    X_noisy = np.concatenate(
        [
            ts[None] + 0.05 * rng.randn(5, 6, 3),
            c1[None] + 0.05 * rng.randn(5, 6, 3),
        ],
        axis=0,
    )
    X_noisy_norm = TimeSeriesScalerMeanVariance().fit_transform(X_noisy)
    ks2 = KShape(n_clusters=2, n_init=1, random_state=0).fit(X_noisy)
    for k in range(2):
        cluster_mean = X_noisy_norm[ks2.labels_ == k].mean(axis=0)
        for ch in range(3):
            corr = np.corrcoef(
                cluster_mean[:, ch], ks2.cluster_centers_[k, :, ch]
            )[0, 1]
            assert corr > 0.95


@pytest.mark.parametrize("estimator_class", [KShape, TimeSeriesKMeans])
def test_all_inits_empty_cluster(estimator_class):
    # 12 identical series cannot be split into 2 non-empty clusters, so every
    # initialization raises EmptyClusterError. The model must then be left in
    # an unfitted state instead of exposing attributes from a failed attempt.
    n, sz = 12, 20
    X = np.tile(np.sin(np.linspace(0, 2 * np.pi, sz)), (n, 1))[:, :, None]
    X = TimeSeriesScalerMeanVariance().fit_transform(X)

    model = estimator_class(n_clusters=2, n_init=8, random_state=0)
    with pytest.warns(ConvergenceWarning, match="empty cluster"):
        model.fit(X)

    assert model.labels_ is None
    assert model.cluster_centers_ is None
    assert model.inertia_ == np.inf
    assert model.n_iter_ == 0
    assert not hasattr(model, "n_features_in_")

    with pytest.raises(NotFittedError):
        model.predict(X)
    if hasattr(model, "transform"):
        with pytest.raises(NotFittedError):
            model.transform(X)

    model = estimator_class(n_clusters=2, n_init=8, random_state=0)
    with pytest.warns(ConvergenceWarning, match="empty cluster"):
        labels = model.fit_predict(X)
    assert labels is None

    # A regular fit on the same model instance recovers a fitted state
    rng = np.random.RandomState(0)
    X_ok = TimeSeriesScalerMeanVariance().fit_transform(rng.randn(n, sz, 1))
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit(X_ok)
    assert model.labels_ is not None
    assert model.cluster_centers_ is not None
    assert model.n_features_in_ == 1
    np.testing.assert_array_equal(model.predict(X_ok), model.labels_)


def test_silhouette():
    np.random.seed(0)
    X = random_walks(n_ts=20, sz=16, d=1)
    labels = np.random.randint(2, size=20)
    assert math.isclose(
        silhouette_score(X, labels, metric="dtw"),
        0.13383800,
        rel_tol=1e-07
    )
    assert math.isclose(
        silhouette_score(X, labels, metric=dtw),
        0.13383800,
        rel_tol=1e-07
    )
    assert math.isclose(
        silhouette_score(cdist_dtw(X), labels, metric="precomputed"),
        0.13383800,
        rel_tol=1e-07
    )
    assert math.isclose(
        silhouette_score(X, labels, metric="euclidean"),
        0.09126917,
        rel_tol=1e-07
    )
    assert math.isclose(
        silhouette_score(X, labels, metric="softdtw"),
        0.17953934,
        rel_tol=1e-07
    )


def test_silhouette_samples():
    np.random.seed(0)
    X = random_walks(n_ts=20, sz=16, d=1)
    labels = np.random.randint(2, size=20)
    for metric, expected in [
        ("dtw", 0.13383800),
        (dtw, 0.13383800),
        ("precomputed", 0.13383800),
        ("euclidean", 0.09126917),
        ("softdtw", 0.17953934)
    ]:
        if metric == "precomputed":
            samples = silhouette_samples(cdist_dtw(X), labels,
                                         metric="precomputed")
        else:
            samples = silhouette_samples(X, labels, metric=metric)
        assert samples.shape == (20,)
        assert np.all((samples >= -1.) & (samples <= 1.))
        assert math.isclose(float(np.mean(samples)), expected, rel_tol=1e-07)
    # sample_size / random_state are not special-cased here (unlike
    # silhouette_score): they are forwarded like any other kwarg, mirroring
    # sklearn's own silhouette_score/silhouette_samples pair. For metrics
    # whose cross-distance function has a fixed signature (dtw, softdtw, a
    # callable), an unsupported kwarg raises naturally from that call.
    for metric in ["dtw", "softdtw", dtw]:
        for bad_kw in [{"sample_size": 10}, {"random_state": 0}]:
            with pytest.raises(TypeError):
                silhouette_samples(X, labels, metric=metric, **bad_kw)
    # euclidean/precomputed ignore metric_params entirely, so an unsupported
    # kwarg there is a silent no-op, same as passing one to sklearn's own
    # silhouette_samples with metric="precomputed" or "euclidean"
    silhouette_samples(X, labels, metric="euclidean", sample_size=10)
    silhouette_samples(cdist_dtw(X), labels, metric="precomputed",
                       random_state=0)
    # unlike silhouette_score, an explicit None value is not special-cased
    # either: it is forwarded like any other value and still raises for
    # dtw/softdtw/a callable, since the underlying call has no such
    # parameter regardless of its value
    with pytest.raises(TypeError):
        silhouette_samples(X, labels, metric="dtw", sample_size=None,
                           random_state=None)
    # ...but is a no-op for euclidean/precomputed, same as any other value
    silhouette_samples(X, labels, metric="euclidean", sample_size=None,
                       random_state=None)
    # metric kwargs passed directly via **kwds are forwarded to the metric
    constrained = silhouette_samples(X, labels, metric="dtw",
                                     global_constraint="sakoe_chiba",
                                     sakoe_chiba_radius=2)
    unconstrained = silhouette_samples(X, labels, metric="dtw")
    assert not np.allclose(constrained, unconstrained)
    # n_jobs inside metric_params is stripped and handled by the n_jobs arg
    samples_njobs = silhouette_samples(X, labels, metric="dtw",
                                       metric_params={"n_jobs": 1})
    assert samples_njobs.shape == (20,)
    assert math.isclose(float(np.mean(samples_njobs)), 0.13383800,
                        rel_tol=1e-07)
    # metric_params are forwarded to a callable metric

    def sakoe_dtw(x, y, sakoe_chiba_radius=0):
        if sakoe_chiba_radius == 0:
            return dtw(x, y)
        return dtw(x, y, global_constraint="sakoe_chiba",
                   sakoe_chiba_radius=sakoe_chiba_radius)

    constrained = silhouette_samples(
        X, labels, metric=sakoe_dtw,
        metric_params={"sakoe_chiba_radius": 3})
    unconstrained = silhouette_samples(X, labels, metric=sakoe_dtw)
    assert not np.allclose(constrained, unconstrained)


def test_silhouette_samples_softdtw_njobs_verbose(monkeypatch):
    np.random.seed(0)
    X = random_walks(n_ts=20, sz=16, d=1)
    labels = np.random.randint(2, size=20)
    # Prove the softdtw branch forwards n_jobs/verbose to the metric
    captured = {}

    def spy_cdist_soft_dtw_normalized(dataset1, dataset2=None, **kwargs):
        captured.update(kwargs)
        dist = cdist_soft_dtw(dataset1, dataset2,
                              gamma=kwargs.get("gamma", 1.0))
        # Mirror _cdist_soft_dtw_normalized: subtract half the self-distances
        d_ii = np.diag(dist)
        dist = dist - 0.5 * (d_ii[:, None] + d_ii[None, :])
        np.fill_diagonal(dist, 0.)
        return dist

    monkeypatch.setattr(
        "tslearn.clustering.utils.cdist_soft_dtw_normalized",
        spy_cdist_soft_dtw_normalized)
    silhouette_samples(X, labels, metric="softdtw", n_jobs=2, verbose=1)
    assert captured.get("n_jobs") == 2
    assert captured.get("verbose") == 1
    # metric_params verbose is stripped so it cannot collide with the
    # explicit verbose argument
    silhouette_samples(X, labels, metric="softdtw",
                       metric_params={"verbose": 1})


@pytest.mark.parametrize("silhouette_func",
                         [silhouette_score, silhouette_samples])
@pytest.mark.parametrize(
    "metric_params, extra_kwds",
    [
        ({"be": "ignored", "n_jobs": -1, "verbose": 99}, {}),
        (None, {"be": "ignored"}),
    ],
    ids=["metric-params", "direct-keyword"]
)
def test_silhouette_controlled_metric_params_are_not_forwarded(
        monkeypatch, silhouette_func, metric_params, extra_kwds):
    X = np.arange(8, dtype=float).reshape(4, 2, 1)
    labels = np.array([0, 0, 1, 1])
    distances = np.array([
        [0., 1., 5., 6.],
        [1., 0., 4., 5.],
        [5., 4., 0., 1.],
        [6., 5., 1., 0.],
    ])
    captured = {}

    def fake_cdist_dtw(dataset1, dataset2=None, *, n_jobs=None, verbose=0,
                       be=None, **forwarded_params):
        captured.update(n_jobs=n_jobs, verbose=verbose, be=be,
                        forwarded_params=forwarded_params)
        return distances

    monkeypatch.setattr("tslearn.clustering.utils._cdist_dtw",
                        fake_cdist_dtw)

    silhouette_func(X, labels, metric="dtw", metric_params=metric_params,
                    n_jobs=2, verbose=3, **extra_kwds)

    assert captured["n_jobs"] == 2
    assert captured["verbose"] == 3
    assert captured["be"] != "ignored"
    assert captured["forwarded_params"] == {}


def test_dbscan():
    # Basic clustering
    X = np.vstack((
        np.eye(3).reshape(-1, 3),
        -1 * np.eye(3).reshape(-1, 3)
    ))
    X = np.insert(X, 0, 0, axis=1)
    X = np.append(X, np.zeros((X.shape[0], 1)), axis=1)
    X = to_time_series_dataset(X)

    db = TimeSeriesDBSCAN(eps=1e-6, min_ts=3)

    # Test invalid metric
    db.set_params(metric='gak')
    with pytest.raises(ValueError, match="Metric must be one of"):
        db.fit(X)

    # Test TSlearn metrics
    metrics = ['dtw', 'ctw', 'frechet']
    for metric in metrics:
        db.set_params(metric=metric)
        db.fit(X)
        np.testing.assert_equal(db.labels_, [0, 0, 0, 1, 1, 1])
        np.testing.assert_equal(db.components_, X)
        np.testing.assert_equal(db.core_ts_indices_, np.arange(X.shape[0]))

    # Euclidean, no clustering performed
    db.set_params(metric='euclidean')
    db.fit(X)
    np.testing.assert_equal(db.labels_, [-1, -1, -1, -1, -1, -1])
    np.testing.assert_equal(db.components_, np.array([]).reshape((0, 5, 1)))
    np.testing.assert_equal(db.core_ts_indices_, np.array([]))

    # Test precomputed
    db.set_params(metric='precomputed')
    db.fit(cdist_dtw(X))
    np.testing.assert_equal(db.labels_, [0, 0, 0, 1, 1, 1])
    np.testing.assert_equal(db.core_ts_indices_, np.arange(X.shape[0]))

    # Softdtw-normalized with gamma metric param
    db.set_params(metric='softdtw_normalized')
    db.fit(X)
    np.testing.assert_equal(db.labels_, [-1, -1, -1, -1, -1, -1])
    db.set_params(eps=0.1)
    db.set_params(metric_params={'gamma': 0.1})
    db.fit(X)
    np.testing.assert_equal(db.labels_, [0, 0, 0, 1, 1, 1])
    np.testing.assert_equal(db.core_ts_indices_, [1, 4])

    # Clustering with outliers
    X = np.append(X, np.array([[0], [1.5], [0], [0], [0]])).reshape(-1, 5)
    X = to_time_series_dataset(X)
    db = TimeSeriesDBSCAN(eps=1e-6, min_ts=3)
    db.fit(X)
    np.testing.assert_equal(db.labels_, [0, 0, 0, 1, 1, 1, -1])
    np.testing.assert_equal(db.components_, X[:-1])
    np.testing.assert_equal(db.core_ts_indices_, np.arange(X.shape[0] - 1))

    # Check eps: increase eps so that last point is clustered
    db.set_params(eps=0.5)
    db.fit(X)
    np.testing.assert_equal(db.labels_, [0, 0, 0, 1, 1, 1, 0])
    np.testing.assert_equal(db.components_, X)
    np.testing.assert_equal(db.core_ts_indices_, np.arange(X.shape[0]))

    # Check min_ts: last point only has 1 neighboor within the eps range.
    # Therefore, it is not considered a core component
    X[0, 1, 0] = 0.9
    X[1, 2, 0] = 0.9
    db.fit(X)
    np.testing.assert_equal(db.labels_, [0, 0, 0, 1, 1, 1, 0])
    np.testing.assert_equal(db.components_, X[:-1])
    np.testing.assert_equal(db.core_ts_indices_, np.arange(X.shape[0] -1))

    # Check nb_jobs
    db = TimeSeriesDBSCAN(n_jobs=5, metric_params={'n_jobs': 1}).fit(X)
    assert db._get_metric_params() == {'n_jobs': 5}

    # Ensure unused params don't raise
    TimeSeriesDBSCAN(metric="softdtw_normalized", n_jobs=1, metric_params={'n_jobs': 1}).fit(X)
    TimeSeriesDBSCAN(metric="dtw", metric_params={'gamma': 2}).fit(X)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        TimeSeriesDBSCAN(metric="euclidean", metric_params={'whatever': "trimmed"}).fit(X)


@pytest.mark.parametrize("d", [1, 2])
def test_dbscan_components_shape_without_core_samples(d):
    X = np.arange(12 * d, dtype=np.float32).reshape(4, 3, d)
    normalized_X = to_time_series_dataset(X)

    db = TimeSeriesDBSCAN(
        metric="euclidean", eps=0.01, min_ts=2
    ).fit(X)

    assert db.core_ts_indices_.size == 0
    assert db.components_.shape == (0, X.shape[1], d)
    assert db.components_.dtype == normalized_X.dtype
