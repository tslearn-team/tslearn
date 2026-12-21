"""Clustering related toolbox."""
import warnings
from numbers import Integral

from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics.cluster import silhouette_score as sklearn_silhouette
from sklearn.metrics.cluster import silhouette_samples as \
    sklearn_silhouette_samples
from sklearn.utils import check_random_state
from sklearn.utils.validation import (
    assert_all_finite, check_consistent_length, column_or_1d
)
from scipy.spatial.distance import cdist
import numpy

from tslearn.backend import instantiate_backend
from tslearn.bases import TimeSeriesMixin
from tslearn.metrics import (_cdist_dtw, _cdist_soft_dtw_normalized,
                            cdist_soft_dtw_normalized)
from tslearn.preprocessing import TimeSeriesResampler
from tslearn.utils import to_time_series_dataset
from tslearn.utils.utils import _to_time_series


__author__ = 'Romain Tavenard romain.tavenard[at]univ-rennes2.fr'


class EmptyClusterError(Exception):
    def __init__(self, message=""):
        super().__init__()
        self.message = message

    def __str__(self):
        if len(self.message) > 0:
            suffix = " (%s)" % self.message
        else:
            suffix = ""
        return "Cluster assignments lead to at least one empty cluster" + \
               suffix


def _check_no_empty_cluster(labels, n_clusters):
    """Check that all clusters have at least one sample assigned.
    """

    for k in range(n_clusters):
        if numpy.sum(labels == k) == 0:
            raise EmptyClusterError


def _check_full_length(centroids):
    """Check that provided centroids are full-length (ie. not padded with
    nans).

    If some centroids are found to be padded with nans, TimeSeriesResampler is
    used to resample the centroids.
    """
    resampler = TimeSeriesResampler(sz=centroids.shape[1])
    return resampler.fit_transform(centroids)


def _compute_inertia(distances, assignments, squared=True):
    """Derive inertia (average of squared distances) from pre-computed
    distances and assignments.

    Examples
    --------
    >>> dists = numpy.array([[1., 2., 0.5], [0., 3., 1.]])
    >>> assign = numpy.array([2, 0])
    >>> float(_compute_inertia(dists, assign))
    0.125
    """
    n_ts = distances.shape[0]
    if squared:
        return numpy.sum(distances[numpy.arange(n_ts),
                                   assignments] ** 2) / n_ts
    else:
        return numpy.sum(distances[numpy.arange(n_ts), assignments]) / n_ts


def silhouette_score(X, labels, metric=None, sample_size=None,
                     metric_params=None, n_jobs=None, verbose=0,
                     random_state=None, **kwds):
    """Compute the mean Silhouette Coefficient of all samples (cf.  [1]_ and
    [2]_).

    Read more in the `scikit-learn documentation
    <http://scikit-learn.org/stable/modules/clustering.html\
    #silhouette-coefficient>`_.

    Parameters
    ----------
    X : array [n_ts, n_ts] if metric == "precomputed", or, \
             [n_ts, sz, d] otherwise
        Array of pairwise distances between time series, or a time series
        dataset.
    labels : array, shape = [n_ts]
         Predicted labels for each time series.
    metric : string, callable or None (default: None)
        The metric to use when calculating distance between time series.
        Should be one of {'dtw', 'softdtw', 'euclidean'} or a callable distance
        function or None.
        If 'softdtw' is passed, a normalized version of Soft-DTW is used that
        is defined as `sdtw_(x,y) := sdtw(x,y) - 1/2(sdtw(x,x)+sdtw(y,y))`.
        If X is the distance array itself, use ``metric="precomputed"``.
        If None, dtw is used.
    sample_size : int or None (default: None)
        The size of the sample to use when computing the Silhouette Coefficient
        on a random subset of the data. For the built-in distance metrics,
        only distances between the sampled time series are computed.
        If ``sample_size is None``, no sampling is used.
    metric_params : dict or None (default: None)
        Parameter values for the chosen metric.
        For metrics that accept parallelization of the cross-distance matrix
        computations, `n_jobs` and `verbose` keys passed in `metric_params`
        are overridden by the corresponding function arguments. The `be` key
        is ignored because the backend is inferred from `X`.

    n_jobs : int or None, optional (default=None)
        The number of jobs to run in parallel for cross-distance matrix
        computations.
        Ignored if the cross-distance matrix cannot be computed using
        parallelization.
        ``None`` means 1 unless in a :obj:`joblib.parallel_backend` context.
        ``-1`` means using all processors. See scikit-learn's
        `Glossary <https://scikit-learn.org/stable/glossary.html#term-n_jobs>`_
        for more details.

    verbose : int (default: 0)
        If nonzero, print information about the inertia while learning
        the model and joblib progress messages are printed.

    random_state : int, RandomState instance or None, optional (default: None)
        The generator used to randomly select a subset of samples.  If int,
        random_state is the seed used by the random number generator; If
        RandomState instance, random_state is the random number generator; If
        None, the random number generator is the RandomState instance used by
        `np.random`. Used when ``sample_size is not None``.
    **kwds : optional keyword parameters
        Any further parameters are passed directly to the distance function,
        just as for the `metric_params` parameter.
        The `be` keyword is ignored because the backend is inferred from `X`.

    Returns
    -------
    silhouette : float
        Mean Silhouette Coefficient for all samples.

    References
    ----------
    .. [1] `Peter J. Rousseeuw (1987). "Silhouettes: a Graphical Aid to the
       Interpretation and Validation of Cluster Analysis". Computational
       and Applied Mathematics 20: 53-65.
       <http://www.sciencedirect.com/science/article/pii/0377042787901257>`_
    .. [2] `Wikipedia entry on the Silhouette Coefficient
           <https://en.wikipedia.org/wiki/Silhouette_(clustering)>`_

    Examples
    --------
    >>> from tslearn.generators import random_walks
    >>> from tslearn.metrics import cdist_dtw
    >>> from tslearn.metrics import dtw
    >>> numpy.random.seed(0)
    >>> X = random_walks(n_ts=20, sz=16, d=1)
    >>> labels = numpy.random.randint(2, size=20)
    >>> float(silhouette_score(X, labels, metric="dtw")) # doctest: +ELLIPSIS
    0.13383800...
    >>> float(silhouette_score(X, labels, metric="euclidean"))  # doctest: +ELLIPSIS
    0.09126917...
    >>> float(silhouette_score(X, labels, metric="softdtw"))  # doctest: +ELLIPSIS
    0.17953934...
    >>> float(silhouette_score(X, labels, metric="softdtw",
    ...                        metric_params={"gamma": 2.})) \
    # doctest: +ELLIPSIS
    0.17591060...
    >>> float(silhouette_score(cdist_dtw(X), labels,
    ...                        metric="precomputed"))  # doctest: +ELLIPSIS
    0.13383800...
    >>> float(silhouette_score(X, labels, metric=dtw))  # doctest: +ELLIPSIS
    0.13383800...
    """
    be = instantiate_backend(X)
    sklearn_metric = "precomputed"
    if metric_params is None:
        metric_params_ = {}
    else:
        metric_params_ = metric_params.copy()
    kwds.pop("be", None)
    metric_params_.update(kwds)
    for k in ("be", "n_jobs", "verbose"):
        metric_params_.pop(k, None)
    if metric != "precomputed":
        X = to_time_series_dataset(X, be=be)

    sample_order = None
    if (
        metric in (None, "dtw", "softdtw", "euclidean")
        and isinstance(sample_size, Integral)
        and 0 < sample_size < len(X)
    ):
        if metric == "euclidean":
            assert_all_finite(X, input_name="X")
        labels = column_or_1d(labels, warn=True)
        assert_all_finite(labels, input_name="y")
        check_consistent_length(X, labels)
        generator = check_random_state(random_state)
        indices = generator.permutation(len(X))[:sample_size]
        # Keep the original pair orientation while computing distances. Restore
        # sklearn's sampled order before reducing the scores.
        sorted_indices = numpy.sort(indices)
        sample_order = numpy.searchsorted(sorted_indices, indices)
        X = X[sorted_indices]
        labels = labels[indices]
        sample_size = None

    if metric == "precomputed":
        sklearn_X = X
    elif metric == "dtw" or metric is None:
        sklearn_X = _cdist_dtw(
            X,
            n_jobs=n_jobs,
            verbose=verbose,
            be=be,
            **metric_params_
        )
    elif metric == "softdtw":
        sklearn_X = _cdist_soft_dtw_normalized(
            X,
            n_jobs=n_jobs,
            verbose=verbose,
            be=be,
            **metric_params_
        )
    elif metric == "euclidean":
        X_ = X.reshape((X.shape[0], -1))
        sklearn_X = cdist(X_, X_, metric="euclidean")
    else:
        n, sz, d = X.shape
        sklearn_X = X.reshape((n, -1))

        def sklearn_metric(x, y):
            return metric(
                _to_time_series(x.reshape(sz, d),
                                remove_nans=True,
                                backend=be),
                _to_time_series(y.reshape(sz, d),
                                remove_nans=True,
                                backend=be)
            )
    if sample_order is not None:
        sklearn_X = sklearn_X[sample_order].T[sample_order].T

    return sklearn_silhouette(X=sklearn_X,
                              labels=labels,
                              metric=sklearn_metric,
                              sample_size=sample_size,
                              random_state=random_state,
                              **kwds)


def silhouette_samples(X, labels, metric=None, metric_params=None,
                       n_jobs=None, verbose=0, **kwds):
    """Compute the Silhouette Coefficient for each sample (cf.  [1]_ and
    [2]_).

    Read more in the `scikit-learn documentation
    <http://scikit-learn.org/stable/modules/clustering.html\
    #silhouette-coefficient>`_.

    Parameters
    ----------
    X : array [n_ts, n_ts] if metric == "precomputed", or, \
             [n_ts, sz, d] otherwise
        Array of pairwise distances between time series, or a time series
        dataset.
    labels : array, shape = [n_ts]
         Predicted labels for each time series.
    metric : string, callable or None (default: None)
        The metric to use when calculating distance between time series.
        Should be one of {'dtw', 'softdtw', 'euclidean'} or a callable distance
        function or None.
        If 'softdtw' is passed, a normalized version of Soft-DTW is used that
        is defined as `sdtw_(x,y) := sdtw(x,y) - 1/2(sdtw(x,x)+sdtw(y,y))`.
        If X is the distance array itself, use ``metric="precomputed"``.
        If None, dtw is used.
    metric_params : dict or None (default: None)
        Parameter values for the chosen metric.
        For metrics that accept parallelization of the cross-distance matrix
        computations, `n_jobs` and `verbose` keys passed in `metric_params`
        are overridden by the corresponding function arguments. The `be` key
        is ignored because the backend is inferred from `X`.

    n_jobs : int or None, optional (default=None)
        The number of jobs to run in parallel for cross-distance matrix
        computations.
        Ignored if the cross-distance matrix cannot be computed using
        parallelization.
        ``None`` means 1 unless in a :obj:`joblib.parallel_backend` context.
        ``-1`` means using all processors. See scikit-learn's
        `Glossary <https://scikit-learn.org/stable/glossary.html#term-n_jobs>`_
        for more details.

    verbose : int (default: 0)
        If nonzero, joblib progress messages are printed during the
        cross-distance matrix computation (only used by the dtw and softdtw
        branches).

    **kwds : optional keyword parameters
        Any further parameters are passed directly to the distance function,
        just as for the `metric_params` parameter.
        The `be` keyword is ignored because the backend is inferred from `X`.
        Note that, unlike :func:`tslearn.clustering.silhouette_score`,
        ``sample_size`` and ``random_state`` have no effect here: sklearn's
        per-sample ``silhouette_samples`` has no subsampling, so these are
        simply forwarded to the distance function like any other keyword,
        mirroring sklearn's own ``silhouette_score``/``silhouette_samples``
        pair.

    Returns
    -------
    silhouette : array, shape = [n_ts]
        Silhouette Coefficient for each sample.

    References
    ----------
    .. [1] `Peter J. Rousseeuw (1987). "Silhouettes: a Graphical Aid to the
       Interpretation and Validation of Cluster Analysis". Computational
       and Applied Mathematics 20: 53-65.
       <http://www.sciencedirect.com/science/article/pii/0377042787901257>`_
    .. [2] `Wikipedia entry on the Silhouette Coefficient
           <https://en.wikipedia.org/wiki/Silhouette_(clustering)>`_

    Examples
    --------
    >>> from tslearn.generators import random_walks
    >>> from tslearn.metrics import cdist_dtw
    >>> from tslearn.metrics import dtw
    >>> numpy.random.seed(0)
    >>> X = random_walks(n_ts=20, sz=16, d=1)
    >>> labels = numpy.random.randint(2, size=20)
    >>> float(numpy.mean(silhouette_samples(X, labels, metric="dtw"))) \
    # doctest: +ELLIPSIS
    0.13383800...
    >>> float(numpy.mean(silhouette_samples(X, labels,
    ...                                     metric="euclidean"))) \
    # doctest: +ELLIPSIS
    0.09126917...
    >>> float(numpy.mean(silhouette_samples(X, labels,
    ...                                     metric="softdtw"))) \
    # doctest: +ELLIPSIS
    0.17953934...
    >>> float(numpy.mean(silhouette_samples(X, labels, metric="softdtw",
    ...                                     metric_params={"gamma": 2.}))) \
    # doctest: +ELLIPSIS
    0.17591060...
    >>> float(numpy.mean(silhouette_samples(cdist_dtw(X), labels,
    ...                                     metric="precomputed"))) \
    # doctest: +ELLIPSIS
    0.13383800...
    >>> float(numpy.mean(silhouette_samples(X, labels, metric=dtw))) \
    # doctest: +ELLIPSIS
    0.13383800...
    """
    if metric == "precomputed":
        return sklearn_silhouette_samples(X=X,
                                          labels=labels,
                                          metric="precomputed")
    be = instantiate_backend(X)
    if metric_params is None:
        metric_params_ = {}
    else:
        metric_params_ = metric_params.copy()
    kwds.pop("be", None)
    metric_params_.update(kwds)
    for k in ("be", "n_jobs", "verbose"):
        metric_params_.pop(k, None)
    if metric == "dtw" or metric is None:
        X = to_time_series_dataset(X, be=be)
        sklearn_X = _cdist_dtw(
            X,
            n_jobs=n_jobs,
            verbose=verbose,
            be=be,
            **metric_params_
        )
    elif metric == "softdtw":
        sklearn_X = cdist_soft_dtw_normalized(X, n_jobs=n_jobs,
                                              verbose=verbose, be=be,
                                              **metric_params_)
    elif metric == "euclidean":
        X_ = to_time_series_dataset(X, be=be)
        X_ = X_.reshape((X_.shape[0], -1))
        sklearn_X = cdist(X_, X_, metric="euclidean")
    else:
        X_ = to_time_series_dataset(X, be=be)
        n, sz, d = X_.shape
        X_flat = X_.reshape((n, -1))

        def sklearn_metric(x, y):
            return be.to_numpy(metric(
                _to_time_series(x.reshape(sz, d),
                                remove_nans=True,
                                backend=be),
                _to_time_series(y.reshape(sz, d),
                                remove_nans=True,
                                backend=be),
                **metric_params_
            ))
        sklearn_X = cdist(X_flat, X_flat, metric=sklearn_metric)
    return sklearn_silhouette_samples(X=sklearn_X,
                                      labels=labels,
                                      metric="precomputed")


def _check_initial_guess(init, n_clusters):
    if hasattr(init, '__array__'):
        assert init.shape[0] == n_clusters, \
            "Initial guess index array must contain {} samples," \
            " {} given".format(n_clusters, init.shape[0])


class TimeSeriesCentroidBasedClusteringMixin(TimeSeriesMixin):
    """Mixin class for centroid-based clustering of time series."""

    def __sklearn_is_fitted__(self):
        # ``cluster_centers_`` is reset to None when every initialization
        # failed (see ``_post_fit``), in which case the model must not be
        # considered fitted even though the attribute exists.
        return getattr(self, "cluster_centers_", None) is not None

    def _post_fit(self, X_fitted, centroids, inertia):
        if numpy.isfinite(inertia) and (centroids is not None):
            self.cluster_centers_ = centroids
            self._assign(X_fitted)  # updates self.labels_, self.inertia_
            self.n_features_in_ = X_fitted.shape[-1]
        else:
            # Every initialization raised EmptyClusterError: discard the
            # attributes left over from the last failed attempt so that the
            # model does not look fitted.
            self.labels_ = None
            self.cluster_centers_ = None
            self.inertia_ = numpy.inf
            self.n_iter_ = 0
            warnings.warn(
                "All initializations of %s led to at least one empty "
                "cluster, so no valid clustering could be found. The model "
                "is left unfitted (labels_ and cluster_centers_ are None, "
                "and predict will raise NotFittedError). Consider "
                "decreasing n_clusters or increasing n_init."
                % type(self).__name__,
                ConvergenceWarning
            )
