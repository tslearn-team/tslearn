from numba import njit

import numpy

try:
    import torch
except ImportError:
    torch = None

from tslearn.backend import instantiate_backend
from tslearn.utils import to_time_series

from ._masks import (
    GLOBAL_CONSTRAINT_CODE,
    _compute_mask,
    _njit_compute_mask,
)
from .utils import _local_squared_dist, _njit_local_squared_dist


def _check_eps(eps):
    """Validate the LCSS matching threshold ``eps``.

    ``eps`` is a maximum matching distance, so it must be non-negative; a
    negative or NaN value makes even identical series score 0 similarity.
    """
    if eps < 0 or eps != eps:  # eps != eps catches NaN
        raise ValueError("eps must be non-negative")


def lcss(
    s1,
    s2,
    eps=1.0,
    global_constraint=None,
    sakoe_chiba_radius=None,
    itakura_max_slope=None,
    be=None,
):
    r"""Compute the Longest Common Subsequence (LCSS) similarity measure
    between (possibly multidimensional) time series and return the
    similarity.

    LCSS is computed by matching indexes that are met up until the eps
    threshold, so it leaves some points unmatched and focuses on the
    similar parts of two sequences. The matching can occur even if the
    time indexes are different. One can set additional constraints to the
    set of acceptable paths: the Sakoe-Chiba band (corresponding to the parameter
    :math:`\delta` mentioned in [1]_), which is parametrized by a
    radius or the Itakura parallelogram which is parametrized by a maximum slope.
    Both these constraints consists in forcing paths to lie close
    to the diagonal. To retrieve a meaningful similarity value from the
    length of the longest common subsequence, the percentage of that value
    regarding the length of the shortest time series is returned.

    According to this definition, the values returned by LCSS range from
    0 to 1, the highest value taken when two time series fully match,
    and vice-versa. It is not required that both time series share the
    same size, but they must be the same dimension. LCSS was originally
    presented in [1]_ and is discussed in more details in our
    :ref:`dedicated user-guide page <lcss>`.

    Notes
    -----
    Contrary to Dynamic Time Warping and variants, an LCSS path does not need to be contiguous.

    Parameters
    ----------
    s1 : array-like, shape=(sz1, d) or (sz1,)
        A time series. If shape is (sz1,), the time series is assumed to be univariate.
    s2 : array-like, shape=(sz2, d) or (sz2,)
        Another time series. If shape is (sz2,), the time series is assumed to be univariate.
    eps : float (default: 1.)
        Maximum matching distance threshold.
    global_constraint : {"itakura", "sakoe_chiba"} or None (default: None)
        Global constraint to restrict admissible paths for LCSS. Using `itakura` constraint does not
        reduce the computational complexity.
    sakoe_chiba_radius : int or None (default: None)
        Radius to be used for Sakoe-Chiba band global constraint.
        The Sakoe-Chiba radius corresponds to the parameter :math:`\delta` mentioned in [1]_,
        it controls how far in time we can go in order to match a given
        point from one time series to a point in another time series.
        If None and `global_constraint` is set to "sakoe_chiba", a radius of
        1 is used.
        If both `sakoe_chiba_radius` and `itakura_max_slope` are set,
        `global_constraint` is used to infer which constraint to use among the
        two. In this case, if `global_constraint` corresponds to no global
        constraint, a `RuntimeWarning` is raised and no global constraint is
        used.
    itakura_max_slope : float or None (default: None)
        Maximum slope for the Itakura parallelogram constraint.
        If None and `global_constraint` is set to "itakura", a maximum slope
        of 2. is used.
        If both `sakoe_chiba_radius` and `itakura_max_slope` are set,
        `global_constraint` is used to infer which constraint to use among the
        two. In this case, if `global_constraint` corresponds to no global
        constraint, a `RuntimeWarning` is raised and no global constraint is
        used.
    be : Backend object or string or None
        Backend. If `be` is an instance of the class `NumPyBackend` or the string `"numpy"`,
        the NumPy backend is used.
        If `be` is an instance of the class `PyTorchBackend` or the string `"pytorch"`,
        the PyTorch backend is used.
        If `be` is `None`, the backend is determined by the input arrays.
        See our :ref:`dedicated user-guide page <backend>` for more information.

    Returns
    -------
    float
        Similarity score

    Examples
    --------
    >>> lcss([1, 2, 3], [1., 2., 2., 3.])
    1.0
    >>> lcss([1, 2, 3], [1., 2., 2., 4., 7.])
    1.0
    >>> lcss([1, 2, 3], [1., 2., 2., 2., 3.], eps=0)
    1.0
    >>> lcss([1, 2, 3], [-2., 5., 7.], eps=3)
    0.6666666666666666

    See Also
    --------
    lcss_path: Get both the matching path and the similarity score for LCSS
    lcss_path_from_metric: Compute LCSS using a user-defined distance metric

    References
    ----------
    .. [1] M. Vlachos, D. Gunopoulos, and G. Kollios. 2002. "Discovering
            Similar Multidimensional Trajectories", In Proceedings of the
            18th International Conference on Data Engineering (ICDE '02).
            IEEE Computer Society, USA, 673.

    """
    _check_eps(eps)
    be = instantiate_backend(be, s1, s2)
    s1 = to_time_series(s1, remove_nans=True, be=be)
    s2 = to_time_series(s2, remove_nans=True, be=be)

    if s1.shape[0] == 0 or s2.shape[0] == 0:
        raise ValueError(
            "One of the input time series contains only nans or has zero length."
        )

    if s1.shape[1] != s2.shape[1]:
        raise ValueError("All input time series must have the same feature size.")

    global_constraint_ = GLOBAL_CONSTRAINT_CODE[global_constraint]

    lcss_ = _njit_lcss if be.is_numpy else _lcss
    return lcss_(s1, s2, eps, global_constraint_, sakoe_chiba_radius, itakura_max_slope)


def __make_lcss_accumulated_matrix(backend):

    if backend is numpy:
        local_squared_dist_ = _njit_local_squared_dist
    else:
        local_squared_dist_ = _local_squared_dist

    def lcss_accumulated_matrix_generic(s1, s2, eps, mask, full_compute):
        l1 = s1.shape[0]
        l2 = s2.shape[0]
        acc_cost_mat = backend.full((l1 + 1, l2 + 1), 0)

        for i in range(1, l1 + 1):
            for j in range(1, l2 + 1):
                if full_compute:
                    # Restrict accumulation to the mask
                    if mask[i - 1, j - 1] and backend.sqrt(local_squared_dist_(s1[i - 1],
                                                                               s2[j - 1])) <= eps:
                        acc_cost_mat[i, j] = 1 + acc_cost_mat[i - 1, j - 1]
                    else:
                        acc_cost_mat[i, j] = max(
                            acc_cost_mat[i, j - 1],
                            acc_cost_mat[i - 1, j]
                        )

                else:
                    # Restrict computation and accumulation to the mask
                    if mask[i - 1, j - 1]:
                        if numpy.sqrt(local_squared_dist_(s1[i - 1], s2[j - 1])) <= eps:
                            acc_cost_mat[i, j] = 1 + acc_cost_mat[i - 1, j - 1]
                        else:
                            acc_cost_mat[i, j] = max(
                                acc_cost_mat[i, j - 1],
                                acc_cost_mat[i - 1, j - 1],
                                acc_cost_mat[i - 1, j]
                            )
        return acc_cost_mat

    if backend is numpy:
        return njit(nogil=True)(lcss_accumulated_matrix_generic)
    else:
        return lcss_accumulated_matrix_generic


_njit_lcss_accumulated_matrix = __make_lcss_accumulated_matrix(numpy)
if torch is not None:
    _lcss_accumulated_matrix = __make_lcss_accumulated_matrix(instantiate_backend("torch"))
else:
    _lcss_accumulated_matrix = _njit_lcss_accumulated_matrix


def __make_lcss(backend):

    if backend is numpy:
        compute_mask_ = _njit_compute_mask
        lcss_accumulated_matrix = _njit_lcss_accumulated_matrix
    else:
        compute_mask_ = _compute_mask
        lcss_accumulated_matrix = _lcss_accumulated_matrix

    def lcss_generic(s1, s2, eps, global_constraint, sakoe_chiba_radius, itakura_max_slope):
        l1 = s1.shape[0]
        l2 = s2.shape[0]

        full_compute = True
        if global_constraint == 2 or (
            global_constraint == 0 and sakoe_chiba_radius is not None
        ):
            full_compute = False

        mask = compute_mask_(
            l1,
            l2,
            global_constraint,
            sakoe_chiba_radius,
            itakura_max_slope
        )
        acc_cost_mat = lcss_accumulated_matrix(s1, s2, eps, mask, full_compute)

        return float(acc_cost_mat[-1][-1]) / min([l1, l2])

    if backend is numpy:
        return njit(nogil=True)(lcss_generic)
    else:
        return lcss_generic


_njit_lcss = __make_lcss(numpy)
if torch is not None:
    _lcss = __make_lcss(instantiate_backend("torch"))
else:
    _lcss = _njit_lcss


def lcss_path(
    s1,
    s2,
    eps=1,
    global_constraint=None,
    sakoe_chiba_radius=None,
    itakura_max_slope=None,
    be=None,
):
    r"""Compute the Longest Common Subsequence (LCSS) similarity measure
    between (possibly multidimensional) time series and return both the
    path and the similarity.

    LCSS is computed by matching indexes that are met up until the eps
    threshold, so it leaves some points unmatched and focuses on the
    similar parts of two sequences. The matching can occur even if the
    time indexes are different. One can set additional constraints to
    the set of acceptable paths: the Sakoe-Chiba band (corresponding to the parameter
    :math:`\delta` mentioned in [1]_), which is parametrized by a
    radius or the Itakura parallelogram which is parametrized by a
    maximum slope. Both these constraints consists in forcing paths to lie
    close to the diagonal.

    To retrieve a meaningful similarity value from the length of the
    longest common subsequence, the percentage of that value regarding
    the length of the shortest time series is returned.

    According to this definition, the values returned by LCSS range from
    0 to 1, the highest value taken when two time series fully match,
    and vice-versa. It is not required that both time series share the
    same size, but they must be the same dimension. LCSS was originally
    presented in [1]_ and is discussed in more details in our
    :ref:`dedicated user-guide page <lcss>`.

    Notes
    -----
    Contrary to Dynamic Time Warping and variants, an LCSS path does not need to be contiguous.

    Parameters
    ----------
    s1 : array-like, shape=(sz1, d) or (sz1,)
        A time series. If shape is (sz1,), the time series is assumed to be univariate.
    s2 : array-like, shape=(sz2, d) or (sz2,)
        Another time series. If shape is (sz2,), the time series is assumed to be univariate.
    eps : float (default: 1.)
        Maximum matching distance threshold.
    global_constraint : {"itakura", "sakoe_chiba"} or None (default: None)
        Global constraint to restrict admissible paths for LCSS. Using `itakura` constraint does not
        reduce the computational complexity.
    sakoe_chiba_radius : int or None (default: None)
        Radius to be used for Sakoe-Chiba band global constraint.
        The Sakoe-Chiba radius corresponds to the parameter :math:`\delta` mentioned in [1]_,
        it controls how far in time we can go in order to match a given
        point from one time series to a point in another time series.
        If None and `global_constraint` is set to "sakoe_chiba", a radius of
        1 is used.
        If both `sakoe_chiba_radius` and `itakura_max_slope` are set,
        `global_constraint` is used to infer which constraint to use among the
        two. In this case, if `global_constraint` corresponds to no global
        constraint, a `RuntimeWarning` is raised and no global constraint is
        used.
    itakura_max_slope : float or None (default: None)
        Maximum slope for the Itakura parallelogram constraint.
        If None and `global_constraint` is set to "itakura", a maximum slope
        of 2. is used.
        If both `sakoe_chiba_radius` and `itakura_max_slope` are set,
        `global_constraint` is used to infer which constraint to use among the
        two. In this case, if `global_constraint` corresponds to no global
        constraint, a `RuntimeWarning` is raised and no global constraint is
        used.
    be : Backend object or string or None
        Backend. If `be` is an instance of the class `NumPyBackend` or the string `"numpy"`,
        the NumPy backend is used.
        If `be` is an instance of the class `PyTorchBackend` or the string `"pytorch"`,
        the PyTorch backend is used.
        If `be` is `None`, the backend is determined by the input arrays.
        See our :ref:`dedicated user-guide page <backend>` for more information.

    Returns
    -------
    list of integer pairs
        Matching path represented as a list of index pairs. In each pair, the
        first index corresponds to s1 and the second one corresponds to s2

    float
        Similarity score

    Examples
    --------
    >>> path, sim = lcss_path([1., 2., 3.], [1., 2., 2., 3.])
    >>> path
    [(0, 1), (1, 2), (2, 3)]
    >>> sim
    1.0
    >>> lcss_path([1., 2., 3.], [1., 2., 2., 4.])[1]
    1.0

    See Also
    --------
    lcss : Get only the similarity score for LCSS
    lcss_path_from_metric: Compute LCSS using a user-defined distance metric

    References
    ----------
    .. [1] M. Vlachos, D. Gunopoulos, and G. Kollios. 2002. "Discovering
            Similar Multidimensional Trajectories", In Proceedings of the
            18th International Conference on Data Engineering (ICDE '02).
            IEEE Computer Society, USA, 673.

    """
    _check_eps(eps)
    be = instantiate_backend(be, s1, s2)
    s1 = to_time_series(s1, remove_nans=True, be=be)
    s2 = to_time_series(s2, remove_nans=True, be=be)

    if s1.shape[0] == 0 or s2.shape[0] == 0:
        raise ValueError(
            "One of the input time series contains only nans or has zero length."
        )

    if s1.shape[1] != s2.shape[1]:
        raise ValueError("All input time series must have the same feature size.")

    full_compute = True
    if global_constraint == "sakoe_chiba" or (
        global_constraint == None and sakoe_chiba_radius is not None
    ):
        full_compute = False

    l1, l2 = s1.shape[0], s2.shape[0]

    compute_mask_ = _njit_compute_mask if be.is_numpy else _compute_mask
    mask = compute_mask_(
        l1,
        l2,
        GLOBAL_CONSTRAINT_CODE[global_constraint],
        sakoe_chiba_radius,
        itakura_max_slope,
    )

    lcss_accumulated_matrix_ = _njit_lcss_accumulated_matrix if be.is_numpy else _lcss_accumulated_matrix
    lccs_path_ = _njit_lcss_path if be.is_numpy else _lcss_path

    acc_cost_mat = lcss_accumulated_matrix_(s1, s2, eps, mask, full_compute)
    path = lccs_path_(s1, s2, eps, mask, acc_cost_mat)

    return path, float(acc_cost_mat[-1][-1]) / min([l1, l2])


def __make_lcss_path(backend):
    if backend is numpy:
        local_squared_dist_ = _njit_local_squared_dist
    else:
        local_squared_dist_ = _local_squared_dist

    def lcss_path_generic(s1, s2, eps, mask, acc_cost_mat):
        i, j = s1.shape[0], s2.shape[0]
        path = []

        while i > 0 and j > 0:
            if mask[i - 1, j - 1] and backend.sqrt(local_squared_dist_(s1[i - 1], s2[j - 1])) <= eps:
                path.append((i - 1, j - 1))
                i, j = i - 1, j - 1
            elif acc_cost_mat[i - 1, j] > acc_cost_mat[i, j - 1]:
                i = i - 1
            else:
                j = j - 1
        return path[::-1]

    if backend is numpy:
        return njit(nogil=True)(lcss_path_generic)
    else:
        return lcss_path_generic


_njit_lcss_path = __make_lcss_path(numpy)
if torch is not None:
    _lcss_path = __make_lcss_path(instantiate_backend("torch"))
else:
    _lcss_path = _njit_lcss_path


def lcss_path_from_metric(
    s1,
    s2=None,
    eps=1,
    metric="euclidean",
    global_constraint=None,
    sakoe_chiba_radius=None,
    itakura_max_slope=None,
    be=None,
    **kwds
):
    r"""Compute the Longest Common Subsequence (LCSS) similarity measure between
    (possibly multidimensional) time series using a distance metric defined by
    the user and return both the path and the similarity.

    Having the length of the longest commom subsequence between two time series,
    the similarity is computed as the percentage of that value regarding the
    length of the shortest time series.

    It is not required that both time series share the same size, but they must
    be the same dimension. LCSS was originally presented in [1]_.

    Valid values for metric are the same as for scikit-learn
    `pairwise_distances`_ function i.e. a string (e.g. "euclidean",
    "sqeuclidean", "hamming") or a function that is used to compute the
    pairwise distances. See `scikit`_ and `scipy`_ documentations for more
    information about the available metrics.

    Parameters
    ----------
    s1 : array-like, shape=(sz1, d) or (sz1,) if metric!="precomputed", (sz1, sz2) otherwise
        A time series or an array of pairwise distances between samples.
        If shape is (sz1,), the time series is assumed to be univariate.
    s2 : array-like, shape=(sz2, d) or (sz2,), optional (default: None)
        A second time series, only allowed if metric != "precomputed".
        If shape is (sz2,), the time series is assumed to be univariate.
    eps : float (default: 1.)
        Maximum matching distance threshold.
    metric : string or callable (default: "euclidean")
        Function used to compute the pairwise distances between each points of
        `s1` and `s2`.
        If metric is "precomputed", `s1` is assumed to be a distance matrix.
        If metric is an other string, it must be one of the options compatible
        with sklearn.metrics.pairwise_distances.
        Alternatively, if metric is a callable function, it is called on pairs
        of rows of `s1` and `s2`. The callable should take two 1 dimensional
        arrays as input and return a value indicating the distance between
        them.
    global_constraint : {"itakura", "sakoe_chiba"} or None (default: None)
        Global constraint to restrict admissible paths for LCSS. Using `itakura` constraint does not
        reduce the computational complexity.
    sakoe_chiba_radius : int or None (default: None)
        Radius to be used for Sakoe-Chiba band global constraint.
        The Sakoe-Chiba radius corresponds to the parameter :math:`\delta` mentioned in [1]_,
        it controls how far in time we can go in order to match a given
        point from one time series to a point in another time series.
        If None and `global_constraint` is set to "sakoe_chiba", a radius of
        1 is used.
        If both `sakoe_chiba_radius` and `itakura_max_slope` are set,
        `global_constraint` is used to infer which constraint to use among the
        two. In this case, if `global_constraint` corresponds to no global
        constraint, a `RuntimeWarning` is raised and no global constraint is
        used.
    itakura_max_slope : float or None (default: None)
        Maximum slope for the Itakura parallelogram constraint.
        If None and `global_constraint` is set to "itakura", a maximum slope
        of 2. is used.
        If both `sakoe_chiba_radius` and `itakura_max_slope` are set,
        `global_constraint` is used to infer which constraint to use among the
        two. In this case, if `global_constraint` corresponds to no global
        constraint, a `RuntimeWarning` is raised and no global constraint is
        used.
    be : Backend object or string or None
        Backend. If `be` is an instance of the class `NumPyBackend` or the string `"numpy"`,
        the NumPy backend is used.
        If `be` is an instance of the class `PyTorchBackend` or the string `"pytorch"`,
        the PyTorch backend is used.
        If `be` is `None`, the backend is determined by the input arrays.
        See our :ref:`dedicated user-guide page <backend>` for more information.
    **kwds
        Additional arguments to pass to sklearn pairwise_distances to compute
        the pairwise distances.

    Returns
    -------
    list of integer pairs
        Matching path represented as a list of index pairs. In each pair, the
        first index corresponds to s1 and the second one corresponds to s2.
    float
        Similarity score.

    Examples
    --------
    Lets create 2 numpy arrays to wrap:

    >>> import numpy as np
    >>> rng = np.random.RandomState(0)
    >>> s1, s2 = rng.rand(5, 2), rng.rand(6, 2)

    The wrapping can be done by passing a string indicating the metric to pass
    to scikit-learn pairwise_distances:

    >>> lcss_path_from_metric(s1, s2,
    ...                      metric="sqeuclidean")  # doctest: +ELLIPSIS
    ([(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)], 1.0)

    Or by defining a custom distance function:

    >>> sqeuclidean = lambda x, y: np.sum((x-y)**2)
    >>> lcss_path_from_metric(s1, s2, metric=sqeuclidean)  # doctest: +ELLIPSIS
    ([(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)], 1.0)

    Or by using a precomputed distance matrix as input:

    >>> from sklearn.metrics.pairwise import pairwise_distances
    >>> dist_matrix = pairwise_distances(s1, s2, metric="sqeuclidean")
    >>> lcss_path_from_metric(dist_matrix,
    ...                      metric="precomputed")  # doctest: +ELLIPSIS
    ([(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)], 1.0)

    Notes
    -----
    By using a squared euclidean distance metric as shown above, the output
    path and similarity is the same as the one obtained by using lcss_path
    (which uses the euclidean distance) simply because with the sum of squared
    distances the matching threshold is still not reached.
    Also, contrary to Dynamic Time Warping and variants, an LCSS path does not need to be contiguous.

    See Also
    --------
    lcss: Get only the similarity score for LCSS
    lcss_path : Get both the matching path and the similarity score for LCSS

    References
    ----------
    .. [1] M. Vlachos, D. Gunopoulos, and G. Kollios. 2002. "Discovering
            Similar Multidimensional Trajectories", In Proceedings of the
            18th International Conference on Data Engineering (ICDE '02).
            IEEE Computer Society, USA, 673.

    .. _pairwise_distances: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.pairwise_distances.html

    .. _scikit: https://scikit-learn.org/stable/modules/metrics.html

    .. _scipy: https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.distance.pdist.html

    """  # noqa: E501
    _check_eps(eps)
    be = instantiate_backend(be, s1, s2)

    compute_mask_ = _njit_compute_mask if be.is_numpy else _compute_mask

    if metric == "precomputed":  # Pairwise distance given as input
        s1 = be.array(s1)
        sz1, sz2 = s1.shape
        mask = compute_mask_(
            sz1,
            sz2,
            GLOBAL_CONSTRAINT_CODE[global_constraint],
            sakoe_chiba_radius,
            itakura_max_slope
        )
        dist_mat = s1
    else:
        s1 = to_time_series(s1, remove_nans=True, be=be)
        s2 = to_time_series(s2, remove_nans=True, be=be)

        sz1, sz2 = s1.shape[0], s2.shape[0]

        mask = compute_mask_(
            sz1,
            sz2,
            GLOBAL_CONSTRAINT_CODE[global_constraint],
            sakoe_chiba_radius,
            itakura_max_slope
        )
        dist_mat = be.array(be.pairwise_distances(s1, s2, metric=metric, **kwds))

    full_compute = True
    if global_constraint == "sakoe_chiba" or (
        global_constraint == None and sakoe_chiba_radius is not None
    ):
        full_compute = False

    if be.is_numpy:
        acc_cost_mat = _njit_lcss_accumulated_matrix_from_dist_matrix(
            dist_mat, eps, mask, full_compute
        )
        path = _njit_lcss_path_from_dist_matrix(
            dist_mat, eps, mask, acc_cost_mat
        )
    else:
        acc_cost_mat = _lcss_accumulated_matrix_from_dist_matrix(
            dist_mat, eps, mask, full_compute
        )
        path = _lcss_path_from_dist_matrix(
            dist_mat, eps, mask, acc_cost_mat
        )

    return path, float(acc_cost_mat[-1][-1]) / min([sz1, sz2])


def __make_lcss_accumulated_matrix_from_dist_matrix(backend):

    def lcss_accumulated_matrix_from_dist_matrix_generic(dist_matrix, eps, mask, full_compute):
        l1, l2 = dist_matrix.shape
        acc_cost_mat = numpy.full((l1 + 1, l2 + 1), 0)

        for i in range(1, l1 + 1):
            for j in range(1, l2 + 1):
                if full_compute:
                    # Restrict accumulation to the mask
                    if mask[i - 1, j - 1] and dist_matrix[i - 1, j - 1] <= eps:
                        acc_cost_mat[i][j] = 1 + acc_cost_mat[i - 1][j - 1]
                    else:
                        acc_cost_mat[i][j] = max(
                            acc_cost_mat[i][j - 1],
                            acc_cost_mat[i - 1][j]
                        )

                else:
                    # Restrict computation and accumulation to the mask
                    if mask[i - 1, j - 1]:
                        if dist_matrix[i - 1, j - 1] <= eps:
                            acc_cost_mat[i, j] = 1 + acc_cost_mat[i - 1, j - 1]
                        else:
                            acc_cost_mat[i, j] = max(
                                acc_cost_mat[i, j - 1],
                                acc_cost_mat[i - 1, j - 1],
                                acc_cost_mat[i - 1, j]
                            )
        return acc_cost_mat

    if backend is numpy:
        return njit(nogil=True)(lcss_accumulated_matrix_from_dist_matrix_generic)
    else:
        return lcss_accumulated_matrix_from_dist_matrix_generic


_njit_lcss_accumulated_matrix_from_dist_matrix = __make_lcss_accumulated_matrix_from_dist_matrix(numpy)
if torch is not None:
    _lcss_accumulated_matrix_from_dist_matrix = __make_lcss_accumulated_matrix_from_dist_matrix(
        instantiate_backend("torch")
    )
else:
    _lcss_accumulated_matrix_from_dist_matrix = _njit_lcss_accumulated_matrix_from_dist_matrix


def __make_lcss_path_from_dist_matrix(backend):

    def lcss_path_from_dist_matrix_generic(dist_matrix, eps, mask, acc_cost_mat):
        i, j = dist_matrix.shape
        path = []

        while i > 0 and j > 0:
            if mask[i - 1, j - 1] and dist_matrix[i - 1, j - 1] <= eps:
                path.append((i - 1, j - 1))
                i, j = (i - 1, j - 1)
            elif acc_cost_mat[i - 1, j] > acc_cost_mat[i, j - 1]:
                i = i - 1
            else:
                j = j - 1
        return path[::-1]

    if backend is numpy:
        return njit(nogil=True)(lcss_path_from_dist_matrix_generic)
    else:
        return lcss_path_from_dist_matrix_generic


_njit_lcss_path_from_dist_matrix = __make_lcss_path_from_dist_matrix(numpy)
if torch is not None:
    _lcss_path_from_dist_matrix = __make_lcss_path_from_dist_matrix(instantiate_backend("torch"))
else:
    _lcss_path_from_dist_matrix = _njit_lcss_path_from_dist_matrix
