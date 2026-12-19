"""K-means related clustering for time series."""
import warnings

import numpy

from scipy.spatial.distance import cdist

from sklearn.base import ClusterMixin, TransformerMixin, BaseEstimator
from sklearn.cluster._kmeans import _kmeans_plusplus
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics.pairwise import pairwise_kernels
from sklearn.utils import check_random_state
from sklearn.utils.validation import _check_sample_weight
from sklearn.utils.validation import check_is_fitted

from tslearn.barycenters import (
    dtw_barycenter_averaging_petitjean,
    softdtw_barycenter,
)
from tslearn.bases import BaseModelPackage, TimeSeriesMixin
from tslearn.metrics import (
    _cdist_dtw,
    _cdist_gak,
    _cdist_soft_dtw,
    _sigma_gak as sigma_gak
)
from tslearn.utils import (
    check_array,
    check_dims,
    to_sklearn_dataset,
    to_time_series_dataset
)

from .utils import (
    EmptyClusterError,
    TimeSeriesCentroidBasedClusteringMixin,
    _check_full_length,
    _check_initial_guess,
    _check_no_empty_cluster,
    _compute_inertia,
)

__author__ = "Romain Tavenard romain.tavenard[at]univ-rennes2.fr"
# Kernel k-means is derived from https://gist.github.com/mblondel/6230787 by
# Mathieu Blondel, under BSD 3 clause license


def _k_init_metric(X, n_clusters, cdist_metric, random_state, n_local_trials=None):
    """Init n_clusters seeds according to k-means++ with a custom distance
    metric.

    Parameters
    ----------
    X : array, shape (n_samples, n_timestamps, n_features)
        The data to pick seeds for.

    n_clusters : integer
        The number of seeds to choose

    cdist_metric : function
        Function to be called for cross-distance computations

    random_state : RandomState instance
        Generator used to initialize the centers.

    n_local_trials : integer, optional
        The number of seeding trials for each center (except the first),
        of which the one reducing inertia the most is greedily chosen.
        Set to None to make the number of trials depend logarithmically
        on the number of seeds (2+log(k)); this is the default.

    Notes
    -----
    Selects initial cluster centers for k-mean clustering in a smart way
    to speed up convergence. see: Arthur, D. and Vassilvitskii, S.
    "k-means++: the advantages of careful seeding". ACM-SIAM symposium
    on Discrete algorithms. 2007

    Version adapted from scikit-learn for use with a custom metric in place of
    Euclidean distance.
    """
    n_samples, n_timestamps, n_features = X.shape

    centers = numpy.empty((n_clusters, n_timestamps, n_features), dtype=X.dtype)

    # Set the number of local seeding trials if none is given
    if n_local_trials is None:
        # This is what Arthur/Vassilvitskii tried, but did not report
        # specific results for other than mentioning in the conclusion
        # that it helped.
        n_local_trials = 2 + int(numpy.log(n_clusters))

    # Pick first center randomly
    center_id = random_state.randint(n_samples)
    centers[0] = X[center_id]

    # Initialize list of closest distances and calculate current potential
    closest_dist_sq = cdist_metric(centers[0, numpy.newaxis], X) ** 2
    current_pot = closest_dist_sq.sum()

    # Pick the remaining n_clusters-1 points
    for c in range(1, n_clusters):
        # Choose center candidates by sampling with probability proportional
        # to the squared distance to the closest existing center
        rand_vals = random_state.random_sample(n_local_trials) * current_pot
        candidate_ids = numpy.searchsorted(numpy.cumsum(closest_dist_sq, dtype=numpy.float64), rand_vals)
        # XXX: numerical imprecision can result in a candidate_id out of range
        numpy.clip(candidate_ids, None, closest_dist_sq.size - 1, out=candidate_ids)

        # Compute distances to center candidates
        distance_to_candidates = cdist_metric(X[candidate_ids], X) ** 2

        # update closest distances squared and potential for each candidate
        numpy.minimum(
            closest_dist_sq, distance_to_candidates, out=distance_to_candidates
        )
        candidates_pot = distance_to_candidates.sum(axis=1)

        # Decide which candidate is the best
        best_candidate = numpy.argmin(candidates_pot)
        current_pot = candidates_pot[best_candidate]
        closest_dist_sq = distance_to_candidates[best_candidate]
        best_candidate = candidate_ids[best_candidate]

        # Permanently add best center candidate found in local tries
        centers[c] = X[best_candidate]

    return centers


class KernelKMeans(TimeSeriesMixin, ClusterMixin, BaseEstimator, BaseModelPackage):
    """Kernel K-means.

    Parameters
    ----------
    n_clusters : int (default: 3)
        Number of clusters to form.

    kernel : string, or callable (default: "gak")
        The kernel should either be "gak", in which case the Global Alignment
        Kernel from [2]_ is used or a value that is accepted as a metric
        by `scikit-learn's pairwise_kernels
        <https://scikit-learn.org/stable/modules/generated/\
        sklearn.metrics.pairwise.pairwise_kernels.html>`_

    max_iter : int (default: 50)
        Maximum number of iterations of the k-means algorithm for a single run.

    tol : float (default: 1e-6)
        Inertia variation threshold. If at some point, inertia varies less than
        this threshold between two consecutive
        iterations, the model is considered to have converged and the algorithm
        stops.

    n_init : int (default: 1)
        Number of time the k-means algorithm will be run with different
        centroid seeds. The final results will be the
        best output of n_init consecutive runs in terms of inertia.

    kernel_params : dict or None (default: None)
        Kernel parameters to be passed to the kernel function.
        None means no kernel parameter is set.

        For Global Alignment Kernel, the only parameter of interest is `sigma`.
        If set to 'auto', it is computed based on a sampling of the training
        set
        (cf :ref:`tslearn.metrics.sigma_gak <fun-tslearn.metrics.sigma_gak>`).
        If no specific value is set for `sigma`, its defaults to 1.
        A `RuntimeError` is raised at fit time when computed or explicit value is
        close to 0 and therefore not compatible with 'gak' kernel.

    n_jobs : int or None, optional (default=None)
        The number of jobs to run in parallel for GAK cross-similarity matrix
        computations.
        ``None`` means 1 unless in a :obj:`joblib.parallel_backend` context.
        ``-1`` means using all processors. See scikit-learn's
        `Glossary <https://scikit-learn.org/stable/glossary.html#term-n_jobs>`_
        for more details.

    verbose : int (default: 0)
        If nonzero, joblib progress messages are printed.

    random_state : integer or numpy.RandomState, optional
        Generator used to initialize the centers. If an integer is given, it
        fixes the seed. Defaults to the global
        numpy random number generator.

    Attributes
    ----------
    labels_ : numpy.ndarray
        Labels of each point

    inertia_ : float
        Sum of squared distances of samples to their closest cluster center
        in the kernel feature space (computed using the kernel trick).

    sample_weight_ : numpy.ndarray
        The weight given to each sample from the data provided to fit.

    n_iter_ : int
        The number of iterations performed during fit.

    sigma_gak_: float or None
        For Global Alignment Kernel, the sigma used for computation. Either computed based on a sampling
        of the training set when kernel_params sigma is auto, or provided or default value (1.).
        None otherwise.

    Notes
    -----
        The training data are saved to disk if this model is
        serialized and may result in a large model file if the training
        dataset is large.

    Examples
    --------
    >>> from tslearn.generators import random_walks
    >>> X = random_walks(n_ts=50, sz=32, d=1)
    >>> gak_km = KernelKMeans(n_clusters=3, kernel="gak", random_state=0)
    >>> gak_km.fit(X)  # doctest: +ELLIPSIS
    KernelKMeans(...)
    >>> print(numpy.unique(gak_km.labels_))
    [0 1 2]

    References
    ----------
    .. [1] Kernel k-means, Spectral Clustering and Normalized Cuts.
           Inderjit S. Dhillon, Yuqiang Guan, Brian Kulis. KDD 2004.

    .. [2] Fast Global Alignment Kernels. Marco Cuturi.
       ICML 2011.
    """

    def __init__(
        self,
        n_clusters=3,
        kernel="gak",
        max_iter=50,
        tol=1e-6,
        n_init=1,
        kernel_params=None,
        n_jobs=None,
        verbose=0,
        random_state=None,
    ):
        self.n_clusters = n_clusters
        self.kernel = kernel
        self.max_iter = max_iter
        self.tol = tol
        self.n_init = n_init
        self.kernel_params = kernel_params
        self.n_jobs = n_jobs
        self.verbose = verbose
        self.random_state = random_state

    def __sklearn_is_fitted__(self):
        # ``_X_fit`` is None when every initialization failed (see ``fit``),
        # in which case the model must not be considered fitted even though
        # the attribute exists.
        return getattr(self, "_X_fit", None) is not None

    def _get_model_params(self):
        params = super()._get_model_params()
        params.update({"_X_fit": self._X_fit,
                       "_centroids_sq_norm": self._centroids_sq_norm})
        return params

    @staticmethod
    def _organize_model(cls, model):
        inst = super()._organize_model(cls, model)
        if getattr(inst, "_centroids_sq_norm", None) is None:
            # Model saved by a version that did not store the centroid norms
            inst._centroids_sq_norm = inst._compute_centroids_sq_norm(
                inst._get_kernel(inst._X_fit)
            )
        return inst

    def _get_kernel_params(self):
        if self.kernel_params is None:
            kernel_params = {}
        else:
            kernel_params = self.kernel_params.copy()
        if self.kernel == "gak" and hasattr(self, "sigma_gak_"):
            kernel_params["sigma"] = self.sigma_gak_
        return kernel_params

    def _get_kernel(self, X, Y=None):
        kernel_params = self._get_kernel_params()
        if self.kernel == "gak":
            try:
                return _cdist_gak(
                    X, Y, n_jobs=self.n_jobs, verbose=self.verbose, **kernel_params
                )
            except ZeroDivisionError:
                raise RuntimeError(
                    "The{} `sigma` parameter is close to 0 and "
                    "cannot be used with gak kernel."
                    .format(" auto computed" if self.kernel_params.get("sigma") == "auto" else ""))

        else:
            X_sklearn = to_sklearn_dataset(X)
            if Y is not None:
                Y_sklearn = to_sklearn_dataset(Y)
            else:
                Y_sklearn = Y
            return pairwise_kernels(
                X_sklearn,
                Y_sklearn,
                metric=self.kernel,
                n_jobs=self.n_jobs,
                **kernel_params
            )

    def _fit_one_init(self, K, rs):
        n_samples = K.shape[0]
        K_diag = numpy.diag(K)

        self.labels_ = rs.randint(self.n_clusters, size=n_samples)

        dist = numpy.empty((n_samples, self.n_clusters))
        old_inertia = numpy.inf

        for it in range(self.max_iter):
            dist.fill(0)
            centroids_sq_norm = self._compute_centroids_sq_norm(K)
            self._compute_dist(K, dist, centroids_sq_norm, K_diag)
            self.labels_ = dist.argmin(axis=1)
            _check_no_empty_cluster(self.labels_, self.n_clusters)
            self.inertia_ = self._compute_inertia(dist)
            if self.verbose:
                print("%.3f" % self.inertia_, end=" --> ")

            if numpy.abs(old_inertia - self.inertia_) < self.tol:
                break
            old_inertia = self.inertia_
        if self.verbose:
            print("")

        self._iter = it + 1

        return self

    def fit(self, X, y=None, sample_weight=None):
        """Compute kernel k-means clustering.

        Parameters
        ----------
        X : array-like of shape=(n_ts, sz, d)
            Time series dataset.

        y
            Ignored
        sample_weight : array-like of shape=(n_ts, ) or None (default: None)
            Weights to be given to time series in the learning process. By
            default, all time series weights are equal.
        """

        X = check_array(X, allow_nd=True, force_all_finite=False)
        X = check_dims(X)

        sample_weight = _check_sample_weight(sample_weight=sample_weight, X=X)

        rs = check_random_state(self.random_state)

        max_attempts = max(self.n_init, 10)

        self.labels_ = None
        self.inertia_ = None
        self.sample_weight_ = None
        self._X_fit = None
        self._centroids_sq_norm = None
        # n_iter_ will contain the number of iterations the most
        # successful run required.
        self.n_iter_ = 0

        # Reset sigma_gak_ to ensure proper recompute
        if hasattr(self, 'sigma_gak_'):
            del self.sigma_gak_

        kernel_params = self._get_kernel_params()
        if self.kernel == "gak":
            self.sigma_gak_ = kernel_params.get("sigma", 1.0)
            if self.sigma_gak_ == "auto":
                self.sigma_gak_ = sigma_gak(X, random_state=rs)
        else:
            self.sigma_gak_ = None

        n_samples = X.shape[0]
        K = self._get_kernel(X)
        sw = sample_weight if sample_weight is not None else numpy.ones(n_samples)
        self.sample_weight_ = sw

        last_correct_labels = None
        min_inertia = numpy.inf
        n_attempts = 0
        n_successful = 0
        while n_successful < self.n_init and n_attempts < max_attempts:
            try:
                if self.verbose and self.n_init > 1:
                    print("Init %d" % (n_successful + 1))
                n_attempts += 1
                self._fit_one_init(K, rs)
                if self.inertia_ < min_inertia:
                    last_correct_labels = self.labels_
                    min_inertia = self.inertia_
                    self.n_iter_ = self._iter
                n_successful += 1
            except EmptyClusterError:
                if self.verbose:
                    print("Resumed because of empty cluster")
        if n_successful > 0:
            self.labels_ = last_correct_labels
            self.inertia_ = min_inertia
            self._centroids_sq_norm = self._compute_centroids_sq_norm(K)
            self._X_fit = X
            self.n_features_in_ = X.shape[-1]
        else:
            # Every initialization raised EmptyClusterError: discard the
            # attributes left over from the last failed attempt so that the
            # model does not look fitted.
            self.labels_ = None
            self.inertia_ = numpy.inf
            warnings.warn(
                "All initializations of %s led to at least one empty "
                "cluster, so no valid clustering could be found. The model "
                "is left unfitted (labels_ is None, and predict will raise "
                "NotFittedError). Consider decreasing n_clusters or "
                "increasing n_init."
                % type(self).__name__,
                ConvergenceWarning
            )
        return self

    def _compute_centroids_sq_norm(self, K):
        """Compute the squared norms of the cluster centroids in the kernel
        feature space.

        `K` is the Gram matrix of the training time series. A centroid is the
        weighted mean of the feature maps of the cluster members, so its
        squared norm is the weighted mean of `K` over pairs of members.
        """
        sw = self.sample_weight_
        centroids_sq_norm = numpy.empty(self.n_clusters)

        for j in range(self.n_clusters):
            mask = self.labels_ == j

            if numpy.sum(mask) == 0:
                raise EmptyClusterError(
                    "try smaller n_cluster or better " "kernel parameters"
                )

            w = sw[mask]
            centroids_sq_norm[j] = (
                w.dot(K[numpy.ix_(mask, mask)]).dot(w) / w.sum() ** 2
            )
        return centroids_sq_norm

    def _compute_dist(self, K, dist, centroids_sq_norm, K_diag=0.):
        """Compute a n_samples x n_clusters matrix of squared distances to the
        cluster centroids in the kernel feature space (kernel trick).

        `K` holds the kernel values between the samples and the training time
        series, and `K_diag` the kernel value k(x, x) of each sample. The
        latter does not depend on the cluster: it can be left out when the
        distances are only used to find the closest centroid.
        """
        sw = self.sample_weight_

        for j in range(self.n_clusters):
            mask = self.labels_ == j
            dist[:, j] = (
                K_diag
                - 2 * numpy.sum(sw[mask] * K[:, mask], axis=1) / sw[mask].sum()
                + centroids_sq_norm[j]
            )

    @staticmethod
    def _compute_inertia(dist_sq):
        return dist_sq.min(axis=1).sum()

    def fit_predict(self, X, y=None):
        """Fit kernel k-means clustering using X and then predict the closest
        cluster each time series in X belongs to.

        It is more efficient to use this method than to sequentially call fit
        and predict.

        Parameters
        ----------
        X : array-like of shape=(n_ts, sz, d)
            Time series dataset to predict.

        y
            Ignored

        Returns
        -------
        labels : array of shape=(n_ts, )
            Index of the cluster each sample belongs to.
        """
        return self.fit(X, y).labels_

    def predict(self, X):
        """Predict the closest cluster each time series in X belongs to.

        Parameters
        ----------
        X : array-like of shape=(n_ts, sz, d)
            Time series dataset to predict.

        Returns
        -------
        labels : array of shape=(n_ts, )
            Index of the cluster each sample belongs to.
        """
        X = check_array(X, allow_nd=True, force_all_finite=False)
        check_is_fitted(self)
        X = check_dims(X, X_fit_dims=self._X_fit.shape, check_n_features_only=True)
        K = self._get_kernel(X, self._X_fit)
        n_samples = X.shape[0]
        dist = numpy.zeros((n_samples, self.n_clusters))
        # k(x, x) is left out as it does not change the closest centroid
        self._compute_dist(K, dist, self._centroids_sq_norm)
        return dist.argmin(axis=1)

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.allow_nan = True
        tags.allow_variable_length = True
        return tags


class TimeSeriesKMeans(
    TimeSeriesCentroidBasedClusteringMixin,
    TransformerMixin,
    ClusterMixin,
    BaseEstimator,
    BaseModelPackage,
):
    """K-means clustering for time-series data.

    Parameters
    ----------
    n_clusters : int (default: 3)
        Number of clusters to form.

    max_iter : int (default: 50)
        Maximum number of iterations of the k-means algorithm for a single run.

    tol : float (default: 1e-6)
        Inertia variation threshold. If at some point, inertia varies less than
        this threshold between two consecutive
        iterations, the model is considered to have converged and the algorithm
        stops.

    n_init : int (default: 1)
        Number of time the k-means algorithm will be run with different
        centroid seeds. The final results will be the best output of n_init
        consecutive runs in terms of inertia.

    metric : {"euclidean", "dtw", "softdtw"} (default: "euclidean")
        Metric to be used for both cluster assignment and barycenter
        computation. If "dtw", DBA is used for barycenter
        computation.

    max_iter_barycenter : int (default: 100)
        Number of iterations for the barycenter computation process. Only used
        if `metric="dtw"` or `metric="softdtw"`.

    metric_params : dict or None (default: None)
        Parameter values for the chosen metric.
        For metrics that accept parallelization of the cross-distance matrix
        computations, `n_jobs` key passed in `metric_params` is overridden by
        the `n_jobs` argument.

    n_jobs : int or None, optional (default=None)
        The number of jobs to run in parallel for cross-distance matrix
        computations.
        Ignored if the cross-distance matrix cannot be computed using
        parallelization.
        ``None`` means 1 unless in a :obj:`joblib.parallel_backend` context.
        ``-1`` means using all processors. See scikit-learn's
        `Glossary <https://scikit-learn.org/stable/glossary.html#term-n_jobs>`_
        for more details.

    dtw_inertia: bool (default: False)
        Whether to compute DTW inertia even if DTW is not the chosen metric.

    verbose : int (default: 0)
        If nonzero, print information about the inertia while learning
        the model and joblib progress messages are printed.

    random_state : integer or numpy.RandomState, optional
        Generator used to initialize the centers. If an integer is given, it
        fixes the seed. Defaults to the global
        numpy random number generator.

    init : {'k-means++', 'random' or an ndarray} (default: 'k-means++')
        Method for initialization:
        'k-means++' : use k-means++ heuristic. See `scikit-learn's k_init_
        <https://github.com/scikit-learn/scikit-learn/blob/master/sklearn/\
        cluster/_kmeans.py>`_ for more.
        'random': choose k observations (rows) at random from data for the
        initial centroids.
        If an ndarray is passed, it should be of shape (n_clusters, ts_size, d)
        and gives the initial centers.

    Attributes
    ----------
    labels_ : numpy.ndarray
        Labels of each point.

    cluster_centers_ : numpy.ndarray of shape (n_clusters, sz, d)
        Cluster centers.
        `sz` is the size of the time series used at fit time if the init method
        is 'k-means++' or 'random', and the size of the longest initial
        centroid if those are provided as a numpy array through init parameter.

    inertia_ : float
        Sum of distances of samples to their closest cluster center.

    n_iter_ : int
        The number of iterations performed during fit.

    Notes
    -----
        If `metric` is set to `"euclidean"`, the algorithm expects a dataset of
        equal-sized time series.

    Examples
    --------
    >>> from tslearn.generators import random_walks
    >>> X = random_walks(n_ts=50, sz=32, d=1)
    >>> km = TimeSeriesKMeans(n_clusters=3, metric="euclidean", max_iter=5,
    ...                       random_state=0).fit(X)
    >>> km.cluster_centers_.shape
    (3, 32, 1)
    >>> km_dba = TimeSeriesKMeans(n_clusters=3, metric="dtw", max_iter=5,
    ...                           max_iter_barycenter=5,
    ...                           random_state=0).fit(X)
    >>> km_dba.cluster_centers_.shape
    (3, 32, 1)
    >>> km_sdtw = TimeSeriesKMeans(n_clusters=3, metric="softdtw", max_iter=5,
    ...                            max_iter_barycenter=5,
    ...                            metric_params={"gamma": .5},
    ...                            random_state=0).fit(X)
    >>> km_sdtw.cluster_centers_.shape
    (3, 32, 1)
    >>> X_bis = to_time_series_dataset([[1, 2, 3, 4],
    ...                                 [1, 2, 3],
    ...                                 [2, 5, 6, 7, 8, 9]])
    >>> km = TimeSeriesKMeans(n_clusters=2, max_iter=5,
    ...                       metric="dtw", random_state=0).fit(X_bis)
    >>> km.cluster_centers_.shape
    (2, 6, 1)
    """

    def __init__(
        self,
        n_clusters=3,
        max_iter=50,
        tol=1e-6,
        n_init=1,
        metric="euclidean",
        max_iter_barycenter=100,
        metric_params=None,
        n_jobs=None,
        dtw_inertia=False,
        verbose=0,
        random_state=None,
        init="k-means++",
    ):
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.tol = tol
        self.n_init = n_init
        self.metric = metric
        self.max_iter_barycenter = max_iter_barycenter
        self.metric_params = metric_params
        self.n_jobs = n_jobs
        self.dtw_inertia = dtw_inertia
        self.verbose = verbose
        self.random_state = random_state
        self.init = init

    def _get_metric_params(self):
        if self.metric_params is None:
            metric_params = {}
        else:
            metric_params = self.metric_params.copy()
        if "n_jobs" in metric_params.keys():
            del metric_params["n_jobs"]
        return metric_params

    def _fit_one_init(self, X, x_squared_norms, rs):
        metric_params = self._get_metric_params()
        n_ts, sz, d = X.shape
        if hasattr(self.init, "__array__"):
            self.cluster_centers_ = self.init.copy()
        elif isinstance(self.init, str) and self.init == "k-means++":
            if self.metric == "euclidean":
                sample_weight = _check_sample_weight(None, X, dtype=X.dtype)
                self.cluster_centers_ = _kmeans_plusplus(
                    X.reshape((n_ts, -1)),
                    self.n_clusters,
                    x_squared_norms=x_squared_norms,
                    sample_weight=sample_weight,
                    random_state=rs,
                )[0].reshape((-1, sz, d))
            else:
                if self.metric == "dtw":

                    def metric_fun(x, y):
                        return _cdist_dtw(
                            x,
                            y,
                            n_jobs=self.n_jobs,
                            verbose=self.verbose,
                            **metric_params
                        )

                elif self.metric == "softdtw":

                    def metric_fun(x, y):
                        return _cdist_soft_dtw(
                            x,
                            y,
                            n_jobs=self.n_jobs,
                            verbose=self.verbose,
                            **metric_params
                        )

                else:
                    raise ValueError(
                        "Incorrect metric: %s (should be one of 'dtw', "
                        "'softdtw', 'euclidean')" % self.metric
                    )
                self.cluster_centers_ = _k_init_metric(
                    X, self.n_clusters, cdist_metric=metric_fun, random_state=rs
                )
        elif self.init == "random":
            indices = rs.choice(X.shape[0], self.n_clusters, replace=False)
            self.cluster_centers_ = X[indices].copy()
        else:
            raise ValueError("Value %r for parameter 'init'" "is invalid" % self.init)
        self.cluster_centers_ = _check_full_length(self.cluster_centers_)
        self._assign(X)
        if self.verbose:
            print("%.3f" % self.inertia_, end=" --> ")

        self._iter = 0
        for it in range(self.max_iter):
            old_inertia = self.inertia_
            self._update_centroids(X)
            self._assign(X)
            self._iter += 1
            if self.verbose:
                print("%.3f" % self.inertia_, end=" --> ")

            if numpy.abs(old_inertia - self.inertia_) < self.tol:
                break

        if self.verbose:
            print("")

        return self

    def _transform(self, X):
        metric_params = self._get_metric_params()
        if self.metric == "euclidean":
            return cdist(
                X.reshape((X.shape[0], -1)),
                self.cluster_centers_.reshape((self.n_clusters, -1)),
                metric="euclidean",
            )
        elif self.metric == "dtw":
            return _cdist_dtw(
                X,
                self.cluster_centers_,
                n_jobs=self.n_jobs,
                verbose=self.verbose,
                **metric_params
            )
        elif self.metric == "softdtw":
            return _cdist_soft_dtw(
                X,
                self.cluster_centers_,
                n_jobs=self.n_jobs,
                verbose=self.verbose,
                **metric_params
            )
        else:
            raise ValueError(
                "Incorrect metric: %s (should be one of 'dtw', "
                "'softdtw', 'euclidean')" % self.metric
            )

    def _assign(self, X, update_class_attributes=True):
        dists = self._transform(X)
        matched_labels = dists.argmin(axis=1)
        if update_class_attributes:
            self.labels_ = matched_labels
            _check_no_empty_cluster(self.labels_, self.n_clusters)
            if self.dtw_inertia and self.metric != "dtw":
                inertia_dists = _cdist_dtw(
                    X, self.cluster_centers_, n_jobs=self.n_jobs, verbose=self.verbose
                )
            else:
                inertia_dists = dists
            self.inertia_ = _compute_inertia(
                inertia_dists, self.labels_, self._squared_inertia
            )
        return matched_labels

    def _update_centroids(self, X):
        metric_params = self._get_metric_params()
        for k in range(self.n_clusters):
            if self.metric == "dtw":
                self.cluster_centers_[k] = dtw_barycenter_averaging_petitjean(
                    X=X[self.labels_ == k],
                    barycenter_size=None,
                    init_barycenter=self.cluster_centers_[k],
                    max_iter=self.max_iter_barycenter,
                    metric_params=metric_params,
                    verbose=False,
                    n_jobs=self.n_jobs
                )
            elif self.metric == "softdtw":
                self.cluster_centers_[k] = softdtw_barycenter(
                    X=X[self.labels_ == k],
                    max_iter=self.max_iter_barycenter,
                    init=self.cluster_centers_[k],
                    n_jobs=self.n_jobs,
                    **metric_params
                )
            else:
                # Euclidean
                self.cluster_centers_[k] = numpy.average(X[self.labels_ == k],
                                                         axis=0)

    def fit(self, X, y=None):
        """Compute k-means clustering.

        Parameters
        ----------
        X : array-like of shape=(n_ts, sz, d)
            Time series dataset.

        y
            Ignored
        """

        X = check_array(
            X,
            allow_nd=True,
            # For variable length time series with dedicated metric
            force_all_finite="allow-nan" if self.metric != "euclidean" else True
        )

        if hasattr(self.init, "__array__"):
            X = check_dims(
                X,
                X_fit_dims=self.init.shape,
                extend=True,
                check_n_features_only=(self.metric != "euclidean"),
            )

        self.labels_ = None
        self.inertia_ = numpy.inf
        self.cluster_centers_ = None
        # Soft-DTW can be negative
        self._squared_inertia = self.metric != "softdtw" or self.dtw_inertia

        self.n_iter_ = 0

        max_attempts = max(self.n_init, 10)

        X_ = to_time_series_dataset(X)
        rs = check_random_state(self.random_state)

        if (
            isinstance(self.init, str)
            and self.init == "k-means++"
            and self.metric == "euclidean"
        ):
            x_squared_norms = numpy.linalg.norm(X_, axis = (1, 2)) ** 2
        else:
            x_squared_norms = None
        _check_initial_guess(self.init, self.n_clusters)

        best_correct_centroids = None
        min_inertia = numpy.inf
        n_successful = 0
        n_attempts = 0
        while n_successful < self.n_init and n_attempts < max_attempts:
            try:
                if self.verbose and self.n_init > 1:
                    print("Init %d" % (n_successful + 1))
                n_attempts += 1
                self._fit_one_init(X_, x_squared_norms, rs)
                if self.inertia_ < min_inertia:
                    best_correct_centroids = self.cluster_centers_.copy()
                    min_inertia = self.inertia_
                    self.n_iter_ = self._iter
                n_successful += 1
            except EmptyClusterError:
                if self.verbose:
                    print("Resumed because of empty cluster")
        self._post_fit(X_, best_correct_centroids, min_inertia)
        return self

    def fit_predict(self, X, y=None):
        """Fit k-means clustering using X and then predict the closest cluster
        each time series in X belongs to.

        It is more efficient to use this method than to sequentially call fit
        and predict.

        Parameters
        ----------
        X : array-like of shape=(n_ts, sz, d)
            Time series dataset to predict.

        y
            Ignored

        Returns
        -------
        labels : array of shape=(n_ts, )
            Index of the cluster each sample belongs to.
        """
        X = check_array(X, allow_nd=True, force_all_finite="allow-nan")
        return self.fit(X, y).labels_

    def predict(self, X):
        """Predict the closest cluster each time series in X belongs to.

        Parameters
        ----------
        X : array-like of shape=(n_ts, sz, d)
            Time series dataset to predict.

        Returns
        -------
        labels : array of shape=(n_ts, )
            Index of the cluster each sample belongs to.
        """
        X = check_array(
            X,
            allow_nd=True,
            force_all_finite="allow-nan" if self.metric != "euclidean" else True
        )
        check_is_fitted(self)
        X = check_dims(
            X,
            X_fit_dims=self.cluster_centers_.shape,
            extend=True,
            check_n_features_only=(self.metric != "euclidean"),
        )
        return self._assign(X, update_class_attributes=False)

    def transform(self, X):
        """Transform X to a cluster-distance space.

        Parameters
        ----------
        X : array-like of shape=(n_ts, sz, d)
            Time series dataset. The number of features `d` must match
            that of the fitted cluster centers. With `metric="dtw"` or
            `metric="softdtw"`, `sz` can differ from the center length.
            Use :func:`~tslearn.utils.to_time_series_dataset` to pad
            unequal-length series with trailing NaNs. With
            `metric="euclidean"`, every series must match the center length.

        Returns
        -------
        distances : array of shape=(n_ts, n_clusters)
            Entry `[i, j]` is the distance from input series `i` to
            `cluster_centers_[j]`.

        Examples
        --------
        >>> X_train = to_time_series_dataset([[0, 0], [0, 1, 0],
        ...                                   [10, 10], [10, 9, 10]])
        >>> km = TimeSeriesKMeans(n_clusters=2, metric="dtw",
        ...                       random_state=0).fit(X_train)
        >>> X_query = to_time_series_dataset([[0, 0, 1, 0], [10, 10], [0]])
        >>> km.transform(X_query).shape
        (3, 2)
        """
        X = check_array(
            X,
            allow_nd=True,
            force_all_finite="allow-nan" if self.metric != "euclidean" else True
        )
        check_is_fitted(self)
        X = check_dims(
            X,
            X_fit_dims=self.cluster_centers_.shape,
            extend=True,
            check_n_features_only=(self.metric != "euclidean"),
        )
        return self._transform(X)

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.allow_nan = self.metric != "euclidean"
        tags.allow_variable_length = self.metric != "euclidean"
        return tags
