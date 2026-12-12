import numpy

from numba import njit, prange

from tslearn.backend import instantiate_backend
from tslearn.utils import to_time_series


__author__ = "Romain Tavenard romain.tavenard[at]univ-rennes2.fr"

GLOBAL_CONSTRAINT_CODE = {None: 0, "": 0, "itakura": 1, "sakoe_chiba": 2}


@njit()
def _njit_local_squared_dist(x, y):
    """Compute the squared distance between two vectors.

    Parameters
    ----------
    x : array-like, shape=(d,)
        A vector.
    y : array-like, shape=(d,)
        Another vector.

    Returns
    -------
    dist : float
        Squared distance between x and y.
    """
    dist = 0.0
    for di in range(x.shape[0]):
        diff = x[di] - y[di]
        dist += diff * diff
    return dist


def _local_squared_dist(x, y, be=None):
    """Compute the squared distance between two vectors.

    Parameters
    ----------
    x : array-like, shape=(d,)
        A vector.
    y : array-like, shape=(d,)
        Another vector.
    be : Backend object or string or None
        Backend. If `be` is an instance of the class `NumPyBackend` or the string `"numpy"`,
        the NumPy backend is used.
        If `be` is an instance of the class `PyTorchBackend` or the string `"pytorch"`,
        the PyTorch backend is used.
        If `be` is `None`, the backend is determined by the input arrays.
        See our :ref:`dedicated user-guide page <backend>` for more information.

    Returns
    -------
    dist : float
        Squared distance between x and y.
    """
    be = instantiate_backend(be, x, y)
    x = be.array(x)
    y = be.array(y)
    dist = 0.0
    for di in range(be.shape(x)[0]):
        diff = x[di] - y[di]
        dist += diff * diff
    return dist


def _max_steps(i, j, max_length, length_1, length_2):
    """Maximum number of steps required in a L-DTW process to reach a given
    cell.

    Parameters
    ----------
    i : int
        Cell row index

    j : int
        Cell column index

    max_length : int
        Maximum allowed length

    length_1 : int
        Length of the first time series

    length_2 : int
        Length of the second time series

    Returns
    -------
    int
        Number of steps
    """
    candidate_1 = i + j
    candidate_2 = max_length - max(length_1 - i - 1, length_2 - j - 1)
    return min(candidate_1, candidate_2)


def _limited_warping_length_cost(s1, s2, max_length, be=None):
    r"""Compute accumulated scores necessary fo L-DTW.

    Parameters
    ----------
    s1 : array-like, shape=(sz1, d)
        A time series.
    s2 : array-like, shape=(sz2, d)
        Another time series.
    max_length : int
        Maximum allowed warping path length. Should be an integer between
        XXX and YYY.  # TODO
    be : Backend object or string or None
        Backend. If `be` is an instance of the class `NumPyBackend` or the string `"numpy"`,
        the NumPy backend is used.
        If `be` is an instance of the class `PyTorchBackend` or the string `"pytorch"`,
        the PyTorch backend is used.
        If `be` is `None`, the backend is determined by the input arrays.
        See our :ref:`dedicated user-guide page <backend>` for more information.

    Returns
    -------
    dict_costs : dict
        Accumulated scores. This dict associates (i, j) pairs (keys) to
        dictionaries with desired length as key and associated score as value.
    """
    be = instantiate_backend(be, s1, s2)
    s1 = be.array(s1)
    s2 = be.array(s2)
    dict_costs = {}
    for i in range(s1.shape[0]):
        for j in range(s2.shape[0]):
            dict_costs[i, j] = {}

    # Init
    dict_costs[0, 0][0] = _local_squared_dist(s1[0], s2[0], be=be)
    for i in range(1, s1.shape[0]):
        pred = dict_costs[i - 1, 0][i - 1]
        dict_costs[i, 0][i] = pred + _local_squared_dist(s1[i], s2[0], be=be)
    for j in range(1, s2.shape[0]):
        pred = dict_costs[0, j - 1][j - 1]
        dict_costs[0, j][j] = pred + _local_squared_dist(s1[0], s2[j], be=be)

    # Main loop
    for i in range(1, s1.shape[0]):
        for j in range(1, s2.shape[0]):
            min_s = max(i, j)
            max_s = _max_steps(i, j, max_length - 1, s1.shape[0], s2.shape[0])
            if min_s > max_s:
                continue
            local_cost = _local_squared_dist(s1[i], s2[j], be=be)
            for s in range(min_s, max_s + 1):
                dict_costs[i, j][s] = local_cost + min(
                    dict_costs[i, j - 1].get(s - 1, be.inf),
                    dict_costs[i - 1, j].get(s - 1, be.inf),
                    dict_costs[i - 1, j - 1].get(s - 1, be.inf),
                )
    return dict_costs


def dtw_limited_warping_length(s1, s2, max_length, be=None):
    r"""Compute Dynamic Time Warping (DTW) similarity measure between
    (possibly multidimensional) time series under an upper bound constraint on
    the resulting path length and return the similarity cost.

    DTW is computed as the Euclidean distance between aligned time series,
    i.e., if :math:`\pi` is the optimal alignment path:

    .. math::

        DTW(X, Y) = \sqrt{\sum_{(i, j) \in \pi} \|X_{i} - Y_{j}\|^2}

    Note that this formula is still valid for the multivariate case.

    It is not required that both time series share the same size, but they must
    be the same dimension. DTW was originally presented in [1]_.
    This constrained-length variant was introduced in [2]_.
    Both bariants are
    discussed in more details in our :ref:`dedicated user-guide page <dtw>`

    Parameters
    ----------
    s1 : array-like, shape=(sz1, d) or (sz1,)
        A time series. If shape is (sz1,), the time series is assumed to be univariate.
    s2 : array-like, shape=(sz2, d) or (sz2,)
        Another time series. If shape is (sz2,), the time series is assumed to be univariate.
    max_length : int
        Maximum allowed warping path length.
        If greater than len(s1) + len(s2), then it is equivalent to
        unconstrained DTW.
        If lower than max(len(s1), len(s2)), no path can be found and a
        ValueError is raised.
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
    >>> float(dtw_limited_warping_length([1, 2, 3], [1., 2., 2., 3.], 5))
    0.0
    >>> float(dtw_limited_warping_length([1, 2, 3], [1., 2., 2., 3., 4.], 5))
    1.0

    See Also
    --------
    dtw : Get the similarity score for DTW
    dtw_path_limited_warping_length : Get both the warping path and the
        similarity score for DTW with limited warping path length

    References
    ----------
    .. [1] H. Sakoe, S. Chiba, "Dynamic programming algorithm optimization for
           spoken word recognition," IEEE Transactions on Acoustics, Speech and
           Signal Processing, vol. 26(1), pp. 43--49, 1978.
    .. [2] Z. Zhang, R. Tavenard, A. Bailly, X. Tang, P. Tang, T. Corpetti
           Dynamic time warping under limited warping path length.
           Information Sciences, vol. 393, pp. 91--107, 2017.
    """
    be = instantiate_backend(be, s1, s2)
    s1 = to_time_series(s1, remove_nans=True, be=be)
    s2 = to_time_series(s2, remove_nans=True, be=be)

    if max_length < max(s1.shape[0], s2.shape[0]):
        raise ValueError(
            "Cannot find a path of length {} to align given "
            "time series.".format(max_length)
        )

    accumulated_costs = _limited_warping_length_cost(s1, s2, max_length, be=be)
    idx_pair = (s1.shape[0] - 1, s2.shape[0] - 1)
    optimal_cost = min(accumulated_costs[idx_pair].values())
    return be.sqrt(optimal_cost)


def _return_path_limited_warping_length(
    accum_costs, target_indices, optimal_length, be=None
):
    """Return the optimal path under an upper bound constraint on
    the path length.

    Parameters
    ----------
    accum_costs : dict
        Accumulated scores. This dict associates (i, j) pairs (keys) to
        dictionaries with desired length as key and associated score as value.
    target_indices : tuple (a pair of integers)
        Target indices.
    optimal_length : int
        Optimal length.
    be : Backend object or string or None
        Backend. If `be` is an instance of the class `NumPyBackend` or the string `"numpy"`,
        the NumPy backend is used.
        If `be` is an instance of the class `PyTorchBackend` or the string `"pytorch"`,
        the PyTorch backend is used.
        If `be` is `None`, the backend is determined by the input arrays.
        See our :ref:`dedicated user-guide page <backend>` for more information.

    Returns
    -------
    path : list of integer pairs
        Matching path represented as a list of index pairs. In each pair, the
        first index corresponds to a first time series s1 and the second one
        corresponds to a second time series s2.
    """
    be = instantiate_backend(be)
    path = [target_indices]
    cur_length = optimal_length
    while path[-1] != (0, 0):
        i, j = path[-1]
        if i == 0:
            path.append((0, j - 1))
        elif j == 0:
            path.append((i - 1, 0))
        else:
            arr = be.array(
                [
                    accum_costs[i - 1, j - 1].get(cur_length - 1, be.inf),
                    accum_costs[i - 1, j].get(cur_length - 1, be.inf),
                    accum_costs[i, j - 1].get(cur_length - 1, be.inf),
                ]
            )
            argmin = be.argmin(arr)
            if argmin == 0:
                path.append((i - 1, j - 1))
            elif argmin == 1:
                path.append((i - 1, j))
            else:
                path.append((i, j - 1))
            cur_length -= 1
    return path[::-1]


def dtw_path_limited_warping_length(s1, s2, max_length, be=None):
    r"""Compute Dynamic Time Warping (DTW) similarity measure between
    (possibly multidimensional) time series under an upper bound constraint on
    the resulting path length and return the path as well as the similarity
    cost.

    DTW is computed as the Euclidean distance between aligned time series,
    i.e., if :math:`\pi` is the optimal alignment path:

    .. math::

        DTW(X, Y) = \sqrt{\sum_{(i, j) \in \pi} \|X_{i} - Y_{j}\|^2}

    Note that this formula is still valid for the multivariate case.

    It is not required that both time series share the same size, but they must
    be the same dimension. DTW was originally presented in [1]_.
    This constrained-length variant was introduced in [2]_.
    Both variants are
    discussed in more details in our :ref:`dedicated user-guide page <dtw>`

    Parameters
    ----------
    s1 : array-like, shape=(sz1, d) or (sz1,)
        A time series. If shape is (sz1,), the time series is assumed to be univariate.
    s2 : array-like, shape=(sz2, d) or (sz2,)
        Another time series. If shape is (sz2,), the time series is assumed to be univariate.
    max_length : int
        Maximum allowed warping path length.
        If greater than len(s1) + len(s2), then it is equivalent to
        unconstrained DTW.
        If lower than max(len(s1), len(s2)), no path can be found and a
        ValueError is raised.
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
        Optimal path
    float
        Similarity score

    Examples
    --------
    >>> path, cost = dtw_path_limited_warping_length([1, 2, 3],
    ...                                              [1., 2., 2., 3.], 5)
    >>> float(cost)
    0.0
    >>> path
    [(0, 0), (1, 1), (1, 2), (2, 3)]
    >>> path, cost = dtw_path_limited_warping_length([1, 2, 3],
    ...                                              [1., 2., 2., 3., 4.], 5)
    >>> float(cost)
    1.0
    >>> path
    [(0, 0), (1, 1), (1, 2), (2, 3), (2, 4)]

    See Also
    --------
    dtw_limited_warping_length : Get the similarity score for DTW with limited
        warping path length
    dtw_path : Get both the matching path and the similarity score for DTW

    References
    ----------
    .. [1] H. Sakoe, S. Chiba, "Dynamic programming algorithm optimization for
           spoken word recognition," IEEE Transactions on Acoustics, Speech and
           Signal Processing, vol. 26(1), pp. 43--49, 1978.
    .. [2] Z. Zhang, R. Tavenard, A. Bailly, X. Tang, P. Tang, T. Corpetti
           Dynamic time warping under limited warping path length.
           Information Sciences, vol. 393, pp. 91--107, 2017.
    """
    be = instantiate_backend(be, s1, s2)
    s1 = to_time_series(s1, remove_nans=True, be=be)
    s2 = to_time_series(s2, remove_nans=True, be=be)

    if max_length < max(s1.shape[0], s2.shape[0]):
        raise ValueError(
            "Cannot find a path of length {} to align given "
            "time series.".format(max_length)
        )

    accumulated_costs = _limited_warping_length_cost(s1, s2, max_length, be=be)
    idx_pair = (s1.shape[0] - 1, s2.shape[0] - 1)
    optimal_length = -1
    optimal_cost = be.inf
    for k, v in accumulated_costs[idx_pair].items():
        if v < optimal_cost:
            optimal_cost = v
            optimal_length = k
    path = _return_path_limited_warping_length(
        accumulated_costs, idx_pair, optimal_length, be=be
    )
    return path, be.sqrt(optimal_cost)


@njit()
def _njit_subsequence_cost_matrix(subseq, longseq):
    """Compute the accumulated cost matrix score between a subsequence and
    a reference time series.

    Parameters
    ----------
    subseq : array-like, shape=(sz1, d)
        Subsequence time series.
    longseq : array-like, shape=(sz2, d)
        Reference time series.

    Returns
    -------
    mat : array-like, shape=(sz1, sz2)
        Accumulated cost matrix.
    """
    l1 = subseq.shape[0]
    l2 = longseq.shape[0]
    cum_sum = numpy.full((l1 + 1, l2 + 1), numpy.inf)
    cum_sum[0, :] = 0.0

    for i in range(l1):
        for j in range(l2):
            cum_sum[i + 1, j + 1] = _njit_local_squared_dist(subseq[i], longseq[j])
            cum_sum[i + 1, j + 1] += min(
                cum_sum[i, j + 1], cum_sum[i + 1, j], cum_sum[i, j]
            )
    return cum_sum[1:, 1:]


def _subsequence_cost_matrix(subseq, longseq, be=None):
    """Compute the accumulated cost matrix score between a subsequence and
    a reference time series.

    Parameters
    ----------
    subseq : array-like, shape=(sz1, d)
        Subsequence time series.
    longseq : array-like, shape=(sz2, d)
        Reference time series.
    be : Backend object or string or None
        Backend. If `be` is an instance of the class `NumPyBackend` or the string `"numpy"`,
        the NumPy backend is used.
        If `be` is an instance of the class `PyTorchBackend` or the string `"pytorch"`,
        the PyTorch backend is used.
        If `be` is `None`, the backend is determined by the input arrays.
        See our :ref:`dedicated user-guide page <backend>` for more information.

    Returns
    -------
    mat : array-like, shape=(sz1, sz2)
        Accumulated cost matrix.
    """
    be = instantiate_backend(be, subseq, longseq)
    subseq = be.array(subseq)
    longseq = be.array(longseq)
    l1 = subseq.shape[0]
    l2 = longseq.shape[0]
    cum_sum = be.full((l1 + 1, l2 + 1), be.inf)
    cum_sum[0, :] = 0.0

    for i in range(l1):
        for j in range(l2):
            cum_sum[i + 1, j + 1] = _local_squared_dist(subseq[i], longseq[j], be=be)
            cum_sum[i + 1, j + 1] += min(
                cum_sum[i, j + 1], cum_sum[i + 1, j], cum_sum[i, j]
            )
    return cum_sum[1:, 1:]


def _sakoe_chiba_start_radius(global_constraint, sakoe_chiba_radius):
    """Validate the global constraint arguments of the subsequence functions.

    Returns
    -------
    int or None
        The radius of the band measured from the start of the match, or None
        if no constraint is requested.
    """
    if global_constraint in (None, ""):
        return None
    if global_constraint != "sakoe_chiba":
        raise ValueError(
            "global_constraint must be None or 'sakoe_chiba' for subsequence "
            "matching, got %r." % (global_constraint,)
        )
    if sakoe_chiba_radius is None:
        sakoe_chiba_radius = 1
    if int(sakoe_chiba_radius) != sakoe_chiba_radius or sakoe_chiba_radius < 0:
        raise ValueError(
            "sakoe_chiba_radius must be a non-negative integer, got %r."
            % (sakoe_chiba_radius,)
        )
    return int(sakoe_chiba_radius)


@njit()
def _njit_band_table(subseq, longseq, radius, start):
    """Accumulated costs of the paths that start at ``(0, start)`` and stay in
    the band ``|j - start - i| <= radius``.

    Cell ``(i, j)`` is stored at ``table[i, j - start - i + radius]``.
    """
    l1 = subseq.shape[0]
    l2 = longseq.shape[0]
    width = 2 * radius + 1
    table = numpy.full((l1, width), numpy.inf)
    table[0, radius] = _njit_local_squared_dist(subseq[0], longseq[start])
    for i in range(1, l1):
        for k in range(width):
            j = start + i + k - radius
            if j < start or j >= l2:
                continue
            best = table[i - 1, k]
            if k + 1 < width and table[i - 1, k + 1] < best:
                best = table[i - 1, k + 1]
            if k > 0 and table[i, k - 1] < best:
                best = table[i, k - 1]
            table[i, k] = _njit_local_squared_dist(subseq[i], longseq[j]) + best
    return table


@njit()
def _njit_band_cost_matrix(subseq, longseq, radius):
    l1 = subseq.shape[0]
    l2 = longseq.shape[0]
    width = 2 * radius + 1
    mat = numpy.full((l1, l2), numpy.inf)
    starts = numpy.zeros(l2, dtype=numpy.int64)
    for start in range(l2):
        table = _njit_band_table(subseq, longseq, radius, start)
        for i in range(l1):
            for k in range(width):
                j = start + i + k - radius
                if j < start or j >= l2:
                    continue
                if table[i, k] < mat[i, j]:
                    mat[i, j] = table[i, k]
                    if i == l1 - 1:
                        starts[j] = start
    return mat, starts


def _band_table(subseq, longseq, radius, start, be):
    l1 = subseq.shape[0]
    l2 = longseq.shape[0]
    width = 2 * radius + 1
    table = be.full((l1, width), be.inf)
    table[0, radius] = _local_squared_dist(subseq[0], longseq[start], be=be)
    for i in range(1, l1):
        for k in range(width):
            j = start + i + k - radius
            if j < start or j >= l2:
                continue
            best = table[i - 1, k]
            if k + 1 < width and table[i - 1, k + 1] < best:
                best = table[i - 1, k + 1]
            if k > 0 and table[i, k - 1] < best:
                best = table[i, k - 1]
            table[i, k] = _local_squared_dist(subseq[i], longseq[j], be=be) + best
    return table


def _band_cost_matrix(subseq, longseq, radius, be):
    l1 = subseq.shape[0]
    l2 = longseq.shape[0]
    width = 2 * radius + 1
    mat = be.full((l1, l2), be.inf)
    starts = [0] * l2
    for start in range(l2):
        table = _band_table(subseq, longseq, radius, start, be)
        for i in range(l1):
            for k in range(width):
                j = start + i + k - radius
                if j < start or j >= l2:
                    continue
                if table[i, k] < mat[i, j]:
                    mat[i, j] = table[i, k]
                    if i == l1 - 1:
                        starts[j] = start
    return mat, starts


def _cap_radius(radius, subseq, longseq):
    # A band wider than the longest possible offset is the same as no band.
    return min(radius, subseq.shape[0] + longseq.shape[0])


def _band_cost_matrix_and_starts(subseq, longseq, radius, be):
    radius = _cap_radius(radius, subseq, longseq)
    if be.is_numpy:
        return _njit_band_cost_matrix(subseq, longseq, radius)
    return _band_cost_matrix(subseq, longseq, radius, be)


def _band_path(subseq, longseq, radius, start, idx_path_end, be):
    """Optimal path from ``(0, start)`` to ``(len(subseq) - 1, idx_path_end)``
    inside the band."""
    radius = _cap_radius(radius, subseq, longseq)
    if be.is_numpy:
        table = _njit_band_table(subseq, longseq, radius, int(start))
    else:
        table = _band_table(subseq, longseq, radius, int(start), be)
    i = subseq.shape[0] - 1
    j = int(idx_path_end)
    k = j - int(start) - i + radius
    path = [(i, j)]
    while i != 0:
        candidates = [
            (table[i - 1, k], i - 1, j - 1, k),
            (table[i - 1, k + 1] if k + 1 < table.shape[1] else be.inf, i - 1, j, k + 1),
            (table[i, k - 1] if k > 0 else be.inf, i, j - 1, k - 1),
        ]
        best = candidates[0]
        for cand in candidates[1:]:
            if cand[0] < best[0]:
                best = cand
        _, i, j, k = best
        path.append((i, j))
    return path[::-1]


def subsequence_cost_matrix(
    subseq, longseq, be=None, global_constraint=None, sakoe_chiba_radius=None
):
    """Compute the accumulated cost matrix score between a subsequence and
    a reference time series.

    Parameters
    ----------
    subseq : array-like, shape=(sz1, d) or (sz1,)
        Subsequence time series. If shape is (sz1,), the time series is assumed to be univariate.
    longseq : array-like, shape=(sz2, d) or (sz2,)
        Reference time series. If shape is (sz2,), the time series is assumed to be univariate.
    be : Backend object or string or None
        Backend. If `be` is an instance of the class `NumPyBackend` or the string `"numpy"`,
        the NumPy backend is used.
        If `be` is an instance of the class `PyTorchBackend` or the string `"pytorch"`,
        the PyTorch backend is used.
        If `be` is `None`, the backend is determined by the input arrays.
        See our :ref:`dedicated user-guide page <backend>` for more information.
    global_constraint : {"sakoe_chiba"} or None (default: None)
        Global constraint to restrict admissible paths. If "sakoe_chiba", the
        band is measured from the position where the match starts: if a path
        starts at column `s` of `longseq`, only the cells `(i, j)` with
        `|j - s - i| <= sakoe_chiba_radius` can be used. This keeps the
        matched window close to the length of `subseq`.
        "itakura" is not supported for subsequence matching.
    sakoe_chiba_radius : int or None (default: None)
        Radius to be used for the Sakoe-Chiba band. If None and
        `global_constraint` is set to "sakoe_chiba", a radius of 1 is used.
        Ignored if `global_constraint` is None.

    Returns
    -------
    mat : array-like, shape=(sz1, sz2)
        Accumulated cost matrix. When a global constraint is used, cell
        `(i, j)` holds the lowest cost over all the starting positions of the
        paths that end in `(i, j)` and stay in the band of their own start.
        Cells that cannot be reached are `inf`. Such a matrix cannot be passed
        to :func:`subsequence_path` (which does not know the band): use
        :func:`dtw_subsequence_path` to get a constrained path.
    """
    be = instantiate_backend(be, subseq, longseq)
    subseq = to_time_series(subseq, remove_nans=True, be=be)
    longseq = to_time_series(longseq, remove_nans=True, be=be)
    radius = _sakoe_chiba_start_radius(global_constraint, sakoe_chiba_radius)
    if radius is not None:
        return _band_cost_matrix_and_starts(subseq, longseq, radius, be)[0]
    if be.is_numpy:
        return _njit_subsequence_cost_matrix(subseq, longseq)
    return _subsequence_cost_matrix(subseq, longseq, be=be)


@njit()
def _njit_subsequence_path(acc_cost_mat, idx_path_end):
    r"""Compute the optimal path through an accumulated cost matrix given the
    endpoint of the sequence.

    Parameters
    ----------
    acc_cost_mat: array-like, shape=(sz1, sz2)
        Accumulated cost matrix comparing subsequence from a longer sequence.
    idx_path_end: int
        The end position of the matched subsequence in the longer sequence.

    Returns
    -------
    path: list of tuples of integer pairs
        Matching path represented as a list of index pairs. In each pair, the
        first index corresponds to `subseq` and the second one corresponds to
        `longseq`. The startpoint of the Path is :math:`P_0 = (0, ?)` and it
        ends at :math:`P_L = (len(subseq)-1, idx\_path\_end)`
    """
    sz1, sz2 = acc_cost_mat.shape
    path = [(sz1 - 1, idx_path_end)]
    while path[-1][0] != 0:
        i, j = path[-1]
        if i == 0:
            path.append((0, j - 1))
        elif j == 0:
            path.append((i - 1, 0))
        else:
            arr = numpy.array(
                [
                    acc_cost_mat[i - 1][j - 1],
                    acc_cost_mat[i - 1][j],
                    acc_cost_mat[i][j - 1],
                ]
            )
            argmin = numpy.argmin(arr)
            if argmin == 0:
                path.append((i - 1, j - 1))
            elif argmin == 1:
                path.append((i - 1, j))
            else:
                path.append((i, j - 1))
    return path[::-1]


def _subsequence_path(acc_cost_mat, idx_path_end, be=None):
    r"""Compute the optimal path through an accumulated cost matrix given the
    endpoint of the sequence.

    Parameters
    ----------
    acc_cost_mat: array-like, shape=(sz1, sz2)
        Accumulated cost matrix comparing subsequence from a longer sequence.
    idx_path_end: int
        The end position of the matched subsequence in the longer sequence.
    be : Backend object or string or None
        Backend. If `be` is an instance of the class `NumPyBackend` or the string `"numpy"`,
        the NumPy backend is used.
        If `be` is an instance of the class `PyTorchBackend` or the string `"pytorch"`,
        the PyTorch backend is used.
        If `be` is `None`, the backend is determined by the input arrays.
        See our :ref:`dedicated user-guide page <backend>` for more information.

    Returns
    -------
    path: list of tuples of integer pairs
        Matching path represented as a list of index pairs. In each pair, the
        first index corresponds to `subseq` and the second one corresponds to
        `longseq`. The startpoint of the Path is :math:`P_0 = (0, ?)` and it
        ends at :math:`P_L = (len(subseq)-1, idx\_path\_end)`
    """
    be = instantiate_backend(be, acc_cost_mat)
    acc_cost_mat = be.array(acc_cost_mat)
    sz1, sz2 = acc_cost_mat.shape
    path = [(sz1 - 1, idx_path_end)]
    while path[-1][0] != 0:
        i, j = path[-1]
        if i == 0:
            path.append((0, j - 1))
        elif j == 0:
            path.append((i - 1, 0))
        else:
            arr = be.array(
                [
                    acc_cost_mat[i - 1][j - 1],
                    acc_cost_mat[i - 1][j],
                    acc_cost_mat[i][j - 1],
                ]
            )
            argmin = be.argmin(arr)
            if argmin == 0:
                path.append((i - 1, j - 1))
            elif argmin == 1:
                path.append((i - 1, j))
            else:
                path.append((i, j - 1))
    return path[::-1]


def subsequence_path(acc_cost_mat, idx_path_end, be=None):
    r"""Compute the optimal path through an accumulated cost matrix given the
    endpoint of the sequence.

    Parameters
    ----------
    acc_cost_mat: array-like, shape=(sz1, sz2)
        Accumulated cost matrix comparing subsequence from a longer sequence.
    idx_path_end: int
        The end position of the matched subsequence in the longer sequence.
    be : Backend object or string or None
        Backend. If `be` is an instance of the class `NumPyBackend` or the string `"numpy"`,
        the NumPy backend is used.
        If `be` is an instance of the class `PyTorchBackend` or the string `"pytorch"`,
        the PyTorch backend is used.
        If `be` is `None`, the backend is determined by the input arrays.
        See our :ref:`dedicated user-guide page <backend>` for more information.

    Returns
    -------
    path: list of tuples of integer pairs
        Matching path represented as a list of index pairs. In each pair, the
        first index corresponds to `subseq` and the second one corresponds to
        `longseq`. The startpoint of the Path is :math:`P_0 = (0, ?)` and it
        ends at :math:`P_L = (len(subseq)-1, idx\_path\_end)`

    Examples
    --------

    >>> acc_cost_mat = numpy.array([[1., 0., 0., 1., 4.],
    ...                             [5., 1., 1., 0., 1.]])
    >>> # calculate the globally optimal path
    >>> optimal_end_point = numpy.argmin(acc_cost_mat[-1, :])
    >>> path = subsequence_path(acc_cost_mat, optimal_end_point)
    >>> path
    [(0, 2), (1, 3)]

    See Also
    --------
    dtw_subsequence_path : Get the similarity score for DTW
    subsequence_cost_matrix: Calculate the required cost matrix

    """
    be = instantiate_backend(be, acc_cost_mat)
    acc_cost_mat = be.array(acc_cost_mat)
    if be.is_numpy:
        return _njit_subsequence_path(acc_cost_mat, idx_path_end)
    return _subsequence_path(acc_cost_mat, idx_path_end, be=be)


def dtw_subsequence_path(
    subseq, longseq, be=None, global_constraint=None, sakoe_chiba_radius=None
):
    r"""Compute sub-sequence Dynamic Time Warping (DTW) similarity measure
    between a (possibly multidimensional) query and a long time series and
    return both the path and the similarity.

    DTW is computed as the Euclidean distance between aligned time series,
    i.e., if :math:`\pi` is the alignment path:

    .. math::

        DTW(X, Y) = \sqrt{\sum_{(i, j) \in \pi} \|X_{i} - Y_{j}\|^2}

    Compared to traditional DTW, here, border constraints on admissible paths
    :math:`\pi` are relaxed such that :math:`\pi_0 = (0, ?)` and
    :math:`\pi_L = (N-1, ?)` where :math:`L` is the length of the considered
    path and :math:`N` is the length of the subsequence time series.

    It is not required that both time series share the same size, but they must
    be the same dimension. This implementation finds the best matching starting
    and ending positions for `subseq` inside `longseq`.

    Parameters
    ----------
    subseq : array-like, shape=(sz1, d) or (sz1,)
        A query time series.
        If shape is (sz1,), the time series is assumed to be univariate.
    longseq : array-like, shape=(sz2, d) or (sz2,)
        A reference (supposed to be longer than `subseq`) time series.
        If shape is (sz2,), the time series is assumed to be univariate.
    be : Backend object or string or None
        Backend. If `be` is an instance of the class `NumPyBackend` or the string `"numpy"`,
        the NumPy backend is used.
        If `be` is an instance of the class `PyTorchBackend` or the string `"pytorch"`,
        the PyTorch backend is used.
        If `be` is `None`, the backend is determined by the input arrays.
        See our :ref:`dedicated user-guide page <backend>` for more information.
    global_constraint : {"sakoe_chiba"} or None (default: None)
        Global constraint to restrict admissible paths. If "sakoe_chiba", the
        band is measured from the position where the match starts: if a path
        starts at column `s` of `longseq`, only the cells `(i, j)` with
        `|j - s - i| <= sakoe_chiba_radius` can be used. This keeps the
        matched window close to the length of `subseq`.
        "itakura" is not supported for subsequence matching.
    sakoe_chiba_radius : int or None (default: None)
        Radius to be used for the Sakoe-Chiba band. If None and
        `global_constraint` is set to "sakoe_chiba", a radius of 1 is used.
        Ignored if `global_constraint` is None.

    Returns
    -------
    list of integer pairs
        Matching path represented as a list of index pairs. In each pair, the
        first index corresponds to `subseq` and the second one corresponds to
        `longseq`.
    float
        Similarity score

    Raises
    ------
    ValueError
        If a global constraint is given and no admissible path exists (for
        instance if `sakoe_chiba_radius` is too small for `longseq` to be
        shorter than `subseq`).

    Examples
    --------
    >>> path, dist = dtw_subsequence_path([2., 3.], [1., 2., 2., 3., 4.])
    >>> path
    [(0, 2), (1, 3)]
    >>> float(dist)
    0.0

    With a Sakoe-Chiba band measured from the start of the match, the matched
    window cannot stretch much more than the query:

    >>> query = [0., 0., 0., 1., 2.]
    >>> series = [5., 0., 1., 2., 5., 5., 5.]
    >>> _, dist = dtw_subsequence_path(query, series)
    >>> float(dist)
    0.0
    >>> _, dist = dtw_subsequence_path(query, series, global_constraint="sakoe_chiba",
    ...                                sakoe_chiba_radius=0)
    >>> round(float(dist), 3)
    5.477
    >>> _, dist = dtw_subsequence_path(query, series, global_constraint="sakoe_chiba",
    ...                                sakoe_chiba_radius=2)
    >>> float(dist)
    0.0

    See Also
    --------
    dtw : Get the similarity score for DTW
    subsequence_cost_matrix: Calculate the required cost matrix
    subsequence_path: Calculate a matching path manually
    """
    be = instantiate_backend(be, subseq, longseq)
    subseq = to_time_series(subseq, be=be)
    longseq = to_time_series(longseq, be=be)
    radius = _sakoe_chiba_start_radius(global_constraint, sakoe_chiba_radius)
    if radius is not None:
        subseq = to_time_series(subseq, remove_nans=True, be=be)
        longseq = to_time_series(longseq, remove_nans=True, be=be)
        acc_cost_mat, starts = _band_cost_matrix_and_starts(
            subseq, longseq, radius, be
        )
        last_row = acc_cost_mat[-1, :]
        end = int(be.argmin(last_row))
        if not bool(last_row[end] < be.inf):
            raise ValueError(
                "No admissible path for this global constraint: increase "
                "sakoe_chiba_radius."
            )
        path = _band_path(subseq, longseq, radius, starts[end], end, be)
        return path, be.sqrt(last_row[end])
    acc_cost_mat = subsequence_cost_matrix(subseq=subseq, longseq=longseq, be=be)
    global_optimal_match = be.argmin(acc_cost_mat[-1, :])
    path = subsequence_path(acc_cost_mat, global_optimal_match, be=be)
    return path, be.sqrt(acc_cost_mat[-1, :][global_optimal_match])


def lb_keogh(ts_query, ts_candidate=None, radius=1, envelope_candidate=None):
    r"""Compute LB_Keogh.

    LB_Keogh was originally presented in [1]_.

    Parameters
    ----------
    ts_query : array-like, shape=(sz1, 1) or (sz1,)
        Univariate query time series to compare to the envelope of the candidate.
    ts_candidate : None or array-like, shape=(sz2, 1) or (sz2,) (default: None)
        Univariate candidate time series. None means the envelope is provided via
        `envelope_candidate` parameter and hence does not
        need to be computed again.
    radius : int (default: 1)
        Radius to be used for the envelope generation (the envelope at time
        index i will be generated based on
        all observations from the candidate time series at indices comprised
        between i-radius and i+radius). Not used
        if `ts_candidate` is None.
    envelope_candidate: pair of array-like (envelope_down, envelope_up) or None
    (default: None)
        Pre-computed envelope of the candidate time series. If set to None, it
        is computed based on `ts_candidate`.

    Notes
    -----
        This method requires a `ts_query` and `ts_candidate` (or
        `envelope_candidate`, depending on the call) to be of equal size.

    Returns
    -------
    float
        Distance between the query time series and the envelope of the
        candidate time series.

    Examples
    --------
    >>> ts1 = [1, 2, 3, 2, 1]
    >>> ts2 = [0, 0, 0, 0, 0]
    >>> env_low, env_up = lb_envelope(ts1, radius=1)
    >>> float(lb_keogh(ts_query=ts2,
    ...                envelope_candidate=(env_low, env_up)))  # doctest: +ELLIPSIS
    2.8284...
    >>> float(lb_keogh(ts_query=ts2,
    ...                ts_candidate=ts1,
    ...                radius=1))  # doctest: +ELLIPSIS
    2.8284...

    See also
    --------
    lb_envelope : Compute LB_Keogh-related envelope

    References
    ----------
    .. [1] Keogh, E. Exact indexing of dynamic time warping. In International
       Conference on Very Large Data Bases, 2002. pp 406-417.
    """
    if ts_candidate is None:
        envelope_down, envelope_up = envelope_candidate
    else:
        ts_candidate = to_time_series(ts_candidate)
        assert (
            ts_candidate.shape[1] == 1
        ), "LB_Keogh is available only for univariate time series"
        envelope_down, envelope_up = lb_envelope(ts_candidate, radius)
    ts_query = to_time_series(ts_query)
    assert (
        ts_query.shape[1] == 1
    ), "LB_Keogh is available only for univariate time series"
    indices_up = ts_query[:, 0] > envelope_up[:, 0]
    indices_down = ts_query[:, 0] < envelope_down[:, 0]
    return numpy.sqrt(
        numpy.linalg.norm(ts_query[indices_up, 0] - envelope_up[indices_up, 0]) ** 2
        + numpy.linalg.norm(ts_query[indices_down, 0] - envelope_down[indices_down, 0])
        ** 2
    )


@njit()
def _njit_lb_envelope(time_series, radius):
    """Compute time series envelope as required by LB_Keogh.

    Parameters
    ----------
    time_series : array-like, shape=(sz, d)
        Time series for which the envelope should be computed.
    radius : int
        Radius to be used for the envelope generation (the envelope at time
        index i will be generated based on all observations from the time series
        at indices comprised between i-radius and i+radius).

    Returns
    -------
    envelope_down : array-like, shape=(sz, d)
        Lower-side of the envelope.
    envelope_up : array-like, shape=(sz, d)
        Upper-side of the envelope.
    """
    sz, d = time_series.shape
    envelope_up = numpy.empty((sz, d))
    envelope_down = numpy.empty((sz, d))

    for i in prange(sz):
        min_idx = i - radius
        max_idx = i + radius + 1
        if min_idx < 0:
            min_idx = 0
        if max_idx > sz:
            max_idx = sz
        for di in prange(d):
            envelope_down[i, di] = numpy.min(time_series[min_idx:max_idx, di])
            envelope_up[i, di] = numpy.max(time_series[min_idx:max_idx, di])

    return envelope_down, envelope_up


def _lb_envelope(time_series, radius, be=None):
    """Compute time series envelope as required by LB_Keogh.

    Parameters
    ----------
    time_series : array-like, shape=(sz, d)
        Time series for which the envelope should be computed.
    radius : int
        Radius to be used for the envelope generation (the envelope at time
        index i will be generated based on all observations from the time series
        at indices comprised between i-radius and i+radius).
    be : Backend object or string or None
        Backend. If `be` is an instance of the class `NumPyBackend` or the string `"numpy"`,
        the NumPy backend is used.
        If `be` is an instance of the class `PyTorchBackend` or the string `"pytorch"`,
        the PyTorch backend is used.
        If `be` is `None`, the backend is determined by the input arrays.
        See our :ref:`dedicated user-guide page <backend>` for more information.

    Returns
    -------
    envelope_down : array-like, shape=(sz, d)
        Lower-side of the envelope.
    envelope_up : array-like, shape=(sz, d)
        Upper-side of the envelope.
    """
    be = instantiate_backend(be, time_series)
    time_series = be.array(time_series)
    sz, d = be.shape(time_series)
    envelope_up = be.empty((sz, d))
    envelope_down = be.empty((sz, d))

    for i in range(sz):
        min_idx = i - radius
        max_idx = i + radius + 1
        if min_idx < 0:
            min_idx = 0
        if max_idx > sz:
            max_idx = sz
        for di in range(d):
            envelope_down[i, di] = be.min(time_series[min_idx:max_idx, di])
            envelope_up[i, di] = be.max(time_series[min_idx:max_idx, di])

    return envelope_down, envelope_up


def lb_envelope(ts, radius=1, be=None):
    r"""Compute time series envelope as required by LB_Keogh.

    LB_Keogh was originally presented in [1]_.

    Parameters
    ----------
    ts : array-like, shape=(sz, d) or (sz,)
        Time series for which the envelope should be computed.
        If shape is (sz,), the time series is assumed to be univariate.
    radius : int (default: 1)
        Radius to be used for the envelope generation (the envelope at time
        index i will be generated based on all observations from the time series
        at indices comprised between i-radius and i+radius).
    be : Backend object or string or None
        Backend. If `be` is an instance of the class `NumPyBackend` or the string `"numpy"`,
        the NumPy backend is used.
        If `be` is an instance of the class `PyTorchBackend` or the string `"pytorch"`,
        the PyTorch backend is used.
        If `be` is `None`, the backend is determined by the input arrays.
        See our :ref:`dedicated user-guide page <backend>` for more information.

    Returns
    -------
    envelope_down : array-like, shape=(sz, d)
        Lower-side of the envelope.
    envelope_up : array-like, shape=(sz, d)
        Upper-side of the envelope.

    Examples
    --------
    >>> ts1 = [1, 2, 3, 2, 1]
    >>> env_low, env_up = lb_envelope(ts1, radius=1)
    >>> env_low
    array([[1.],
           [1.],
           [2.],
           [1.],
           [1.]])
    >>> env_up
    array([[2.],
           [3.],
           [3.],
           [3.],
           [2.]])

    See also
    --------
    lb_keogh : Compute LB_Keogh similarity

    References
    ----------
    .. [1] Keogh, E. Exact indexing of dynamic time warping. In International
       Conference on Very Large Data Bases, 2002. pp 406-417.
    """
    be = instantiate_backend(be, ts)
    ts = to_time_series(ts, be=be)
    if be.is_numpy:
        return _njit_lb_envelope(ts, radius=radius)
    return _lb_envelope(ts, radius=radius, be=be)
