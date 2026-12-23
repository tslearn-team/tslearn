import random

import numpy as np

import pytest

from scipy.spatial.distance import cdist

from tslearn.backend.backend import Backend, cast, instantiate_backend
import tslearn.clustering
import tslearn.metrics
from tslearn.utils.utils import to_time_series


__author__ = "Romain Tavenard romain.tavenard[at]univ-rennes2.fr"

try:
    import torch
    backends = [Backend("numpy"), Backend("pytorch"), None]
    array_types = ["numpy", "pytorch", "list"]
except ImportError:
    backends = [Backend("numpy")]
    array_types = ["numpy", "list"]


def test_dtw_accumulated_matrix():
    for be in backends:
        for array_type in array_types:
            backend = instantiate_backend(be, array_type)
            s1 = cast([1, 2, 3], array_type)
            s2 = cast([1.0, 2.0, 2.0, 3.0], array_type)
            mask = tslearn.metrics.compute_mask(s1, s2, be=be)
            matrix = tslearn.metrics.dtw_accumulated_matrix(s1, s2, mask,  be=be)
            expected = backend.array([[0.0, 1.0, 2.0, 6.0], [1.0, 0.0, 0.0, 1.0], [5.0, 1.0, 1.0, 0.0]])
            assert backend.belongs_to_backend(matrix)
            np.testing.assert_array_equal(matrix, expected)


def test_dtw():
    for be in backends:
        for array_type in array_types:
            backend = instantiate_backend(be, array_type)

            # dtw_path
            path, dist = tslearn.metrics.dtw_path(
                cast([1, 2, 3], array_type),
                cast([1.0, 2.0, 2.0, 3.0], array_type),
                be=be
            )
            np.testing.assert_equal(path, [(0, 0), (1, 1), (1, 2), (2, 3)])
            np.testing.assert_allclose(dist, [0.0])
            if not backend.is_numpy:
                assert backend.belongs_to_backend(dist)

            path, dist = tslearn.metrics.dtw_path(
                cast([1, 2, 3], array_type),
                cast([1.0, 2.0, 2.0, 3.0, 4.0], array_type),
                be=be
            )
            np.testing.assert_allclose(dist, [1.0])
            if not backend.is_numpy:
                assert backend.belongs_to_backend(dist)

            with pytest.raises(ValueError):
                tslearn.metrics.dtw_path([], [], be=be)
            with pytest.raises(ValueError):
                tslearn.metrics.dtw_path([1], [[1, 2]], be=be)

            # dtw
            n1, n2, d = 15, 10, 3
            x = cast(np.random.randn(n1, d), array_type)
            y = cast(np.random.randn(n2, d), array_type)
            np.testing.assert_allclose(
                tslearn.metrics.dtw(x, y, be=be),
                tslearn.metrics.dtw_path(x, y, be=be)[1]
            )
            with pytest.raises(ValueError):
                nan_y = cast([np.nan] * 5, array_type)
                tslearn.metrics.dtw(x, nan_y, be=be)
            with pytest.raises(ValueError):
                wrong_feature_size_y = cast(np.random.randn(n2, 2), array_type)
                tslearn.metrics.dtw(x, wrong_feature_size_y, be=be)

            with pytest.raises(ValueError):
                tslearn.metrics.dtw([], [], be=be)
            with pytest.raises(ValueError):
                tslearn.metrics.dtw([1], [[1, 2]], be=be)

            # cdist_dtw
            dists = tslearn.metrics.cdist_dtw(
                cast([[1, 2, 2, 3], [1.0, 2.0, 3.0, 4.0]], array_type),
                be=be
            )
            np.testing.assert_allclose(dists, cast([[0.0, 1.0], [1.0, 0.0]], array_type))
            assert backend.belongs_to_backend(dists)

            dists = tslearn.metrics.cdist_dtw(
                cast([[1, 2, 2, 3], [1.0, 2.0, 3.0, 4.0]], array_type),
                [[1, 2, 3], [2, 3, 4, 5]],  # The second dataset can not be cast to array because of its shape
                be=be
            )
            np.testing.assert_allclose(dists, [[0.0, 2.44949], [1.0, 1.414214]], atol=1e-5)
            assert backend.belongs_to_backend(dists)

            parallel_dists = tslearn.metrics.cdist_dtw(
                cast([[1, 2, 2, 3], [1.0, 2.0, 3.0, 4.0]], array_type),
                [[1, 2, 3], [2, 3, 4, 5]],  # The second dataset can not be cast to array because of its shape
                n_jobs=2,
                be=be
            )
            np.testing.assert_array_equal(dists, parallel_dists)
            assert backend.belongs_to_backend(parallel_dists)


def test_ctw():
    for be in backends:
        for array_type in array_types:
            backend = instantiate_backend(be, array_type)
            # ctw_path
            path, cca, dist = tslearn.metrics.ctw_path(
                cast([1, 2, 3], array_type), cast([1.0, 2.0, 2.0, 3.0], array_type), be=be
            )
            np.testing.assert_equal(path, [(0, 0), (1, 1), (1, 2), (2, 3)])
            np.testing.assert_allclose(dist, 0.0)
            if not backend.is_numpy:
                assert backend.belongs_to_backend(dist)

            path, cca, dist = tslearn.metrics.ctw_path(
                cast([1, 2, 3], array_type), cast([1.0, 2.0, 2.0, 3.0, 4.0], array_type), be=be
            )
            np.testing.assert_allclose(dist, 1.0)
            if not backend.is_numpy:
                assert backend.belongs_to_backend(dist)

            # dtw
            n1, n2, d1, d2 = 15, 10, 3, 1
            rng = np.random.RandomState(0)
            x = cast(rng.randn(n1, d1), array_type)
            y = cast(rng.randn(n2, d2), array_type)
            np.testing.assert_allclose(
                tslearn.metrics.ctw(x, y, be=be), tslearn.metrics.ctw(y, x, be=be)
            )
            np.testing.assert_allclose(
                tslearn.metrics.ctw(x, y, be=be), tslearn.metrics.ctw_path(x, y, be=be)[-1]
            )

            # cdist_dtw
            dists = tslearn.metrics.cdist_ctw(cast([[1, 2, 2, 3], [1.0, 2.0, 3.0, 4.0]], array_type), be=be)
            np.testing.assert_allclose(dists, [[0.0, 1.0], [1.0, 0.0]])
            assert backend.belongs_to_backend(dists)

            dists = tslearn.metrics.cdist_ctw(
                cast([[1, 2, 2, 3], [1.0, 2.0, 3.0, 4.0]], array_type),
                [[1, 2, 3], [2, 3, 4, 5]], be=be  # The second dataset can not be cast to array because of its shape
            )
            np.testing.assert_allclose(
                dists, [[0.0, 2.44949], [1.0, 1.414214]], atol=1e-5
            )
            assert backend.belongs_to_backend(dists)


def test_ldtw():
    for be in backends:
        for array_type in array_types:
            n1, n2, d = 15, 10, 3
            rng = np.random.RandomState(0)
            x = cast(rng.randn(n1, d), array_type)
            y = cast(rng.randn(n2, d), array_type)

            ldtw_n1_plus_2 = tslearn.metrics.dtw_limited_warping_length(x, y, n1 + 2, be=be)

            # LDTW >= DTW
            np.testing.assert_allclose(
                tslearn.metrics.dtw(x, y, be=be),
                ldtw_n1_plus_2,
            )
            backend = instantiate_backend(be, array_type)
            assert backend.belongs_to_backend(ldtw_n1_plus_2)

            # if path is too short, LDTW raises a ValueError
            np.testing.assert_raises(
                ValueError,
                tslearn.metrics.dtw_limited_warping_length,
                x,
                y,
                max(n1, n2) - 1,
                be,
            )

            # if max_length is smaller than length of optimal DTW path, LDTW > DTW
            path, cost = tslearn.metrics.dtw_path(x, y, be=be)
            np.testing.assert_array_less(
                cost, tslearn.metrics.dtw_limited_warping_length(x, y, len(path) - 1, be=be)
            )

            # if max_length is geq than length of optimal DTW path, LDTW = DTW
            np.testing.assert_allclose(
                cost, tslearn.metrics.dtw_limited_warping_length(x, y, len(path))
            )
            np.testing.assert_allclose(
                cost, tslearn.metrics.dtw_limited_warping_length(x, y, len(path) + 1, be=be)
            )
            path, cost = tslearn.metrics.dtw_path_limited_warping_length(
                x, y, n1 + 2, be=be
            )
            np.testing.assert_allclose(
                cost, ldtw_n1_plus_2
            )
            assert len(path) <= n1 + 2


def test_lcss():
    for be in backends:
        for array_type in array_types:

            with pytest.raises(ValueError):
                tslearn.metrics.lcss([], [], be=be)
            with pytest.raises(ValueError):
                tslearn.metrics.lcss([1], [[1, 2]], be=be)

            sim = tslearn.metrics.lcss(cast([1, 2, 3], array_type),
                                       cast([1.0, 2.0, 2.0, 3.0], array_type),
                                       be=be)
            np.testing.assert_equal(sim, 1.0)
            assert isinstance(sim, float)

            sim = tslearn.metrics.lcss([1, 2, 3], [1.0, 2.0, 2.0, 4.0], be=be)
            np.testing.assert_equal(sim, 1.0)

            sim = tslearn.metrics.lcss([1, 2, 3], [-2.0, 5.0, 7.0], eps=3, be=be)
            np.testing.assert_equal(round(sim, 2), 0.67)

            sim = tslearn.metrics.lcss([1, 2, 3], [1.0, 2.0, 2.0, 2.0, 3.0], eps=0, be=be)
            np.testing.assert_equal(sim, 1.0)

            sim = tslearn.metrics.lcss(
                [[1, 1], [2, 2], [3, 3]],
                [[1.0, 1.0], [2.0, 2.0], [2.0, 2.0], [2.0, 2.0], [3.0, 3.0]],
                eps=0,
                be=be)
            np.testing.assert_equal(sim, 1.0)


def test_lcss_sakoe_chiba_constraint():
    s1 = [2.0, 0.0, 2.0, 0.0]
    s2 = [0.0, 0.0, 0.0, 6.0]

    for be in backends:
        sim = tslearn.metrics.lcss(s1, s2, eps=0, be=be)
        np.testing.assert_equal(sim, 0.5)

        kwargs = {"eps": 0, "global_constraint": "sakoe_chiba", "sakoe_chiba_radius": 0, "be": be}
        sim = tslearn.metrics.lcss(s1, s2, **kwargs)
        np.testing.assert_equal(sim, 0.25)
        for path, sim in [
            tslearn.metrics.lcss_path(s1, s2, **kwargs),
            tslearn.metrics.lcss_path_from_metric(s1, s2, **kwargs),
        ]:
            np.testing.assert_equal(sim, 0.25)
            np.testing.assert_equal(
                path, [(1, 1)]
            )

        kwargs["sakoe_chiba_radius"] = 1
        sim = tslearn.metrics.lcss(s1, s2, **kwargs)
        np.testing.assert_equal(sim, 0.5)
        for path, sim in [
            tslearn.metrics.lcss_path(s1, s2, **kwargs),
            tslearn.metrics.lcss_path_from_metric(s1, s2, **kwargs),
        ]:
            np.testing.assert_equal(sim, 0.5)
            np.testing.assert_equal(
                path, [(1, 1), (3, 2)]
            )

        # Path length and score are related
        path, sim = tslearn.metrics.lcss_path(np.random.random((10, 3)),
                                              np.random.random((8, 3)),
                                              eps=0.5,
                                              be=be,
                                              global_constraint="sakoe_chiba",
                                              sakoe_chiba_radius=1)
        pytest.approx(len(path), sim * 8)
        path, sim = tslearn.metrics.lcss_path_from_metric(np.random.random((10, 3)),
                                                          np.random.random((8, 3)),
                                                          eps=0.5,
                                                          be=be,
                                                          global_constraint="sakoe_chiba",
                                                          sakoe_chiba_radius=1)
        pytest.approx(len(path), sim * 8)


def test_lcss_itakura_constraint():
    # The Itakura parallelogram narrows to a single cell at each corner. The
    # band only restricts which pairs may be matched, so a mismatch between the
    # last samples must not discard the five matches found before them.
    s1 = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    s2 = [0.0, 1.0, 2.0, 3.0, 4.0, 9.0]
    kwargs = {"eps": 1, "global_constraint": "itakura"}
    for be in backends:

        sim = tslearn.metrics.lcss(s1, s2, be=be, **kwargs)
        np.testing.assert_equal(sim, 5 / 6)

        for path, sim in [
            tslearn.metrics.lcss_path(s1, s2, be=be, **kwargs),
            tslearn.metrics.lcss_path_from_metric(s1, s2, be=be, **kwargs),
        ]:
            np.testing.assert_equal(sim, 5 / 6)
            np.testing.assert_equal(
                path, [(0, 0), (1, 1), (2, 2), (3, 3), (4, 4)]
            )

        # Path length and score are related
        path, sim = tslearn.metrics.lcss_path(np.random.random((10, 3)),
                                                          np.random.random((8, 3)),
                                                          be=be,
                                                          **kwargs)
        pytest.approx(len(path), sim * 8)
        path, sim = tslearn.metrics.lcss_path_from_metric(np.random.random((10, 3)),
                                                          np.random.random((8, 3)),
                                                          be=be,
                                                          **kwargs)
        pytest.approx(len(path), sim * 8)


def test_lcss_path():
    for be in backends:
        for array_type in array_types:

            with pytest.raises(ValueError):
                tslearn.metrics.lcss_path([], [], be=be)
            with pytest.raises(ValueError):
                tslearn.metrics.lcss_path([1], [[1, 2]], be=be)

            path, sim = tslearn.metrics.lcss_path(
                cast([1.0, 2.0, 3.0], array_type), cast([1.0, 2.0, 2.0, 3.0], array_type), be=be
            )
            np.testing.assert_equal(sim, 1.0)
            assert isinstance(sim, float)
            np.testing.assert_equal(path, [(0, 1), (1, 2), (2, 3)])
            assert isinstance(path, list)

            path, sim = tslearn.metrics.lcss_path(
                cast([1.0, 2.0, 3.0], array_type), cast([1.0, 2.0, 2.0, 4.0], array_type), be=be
            )
            np.testing.assert_equal(sim, 1.0)
            np.testing.assert_equal(path, [(0, 1), (1, 2), (2, 3)])

            path, sim = tslearn.metrics.lcss_path(
                cast([1.0, 2.0, 3.0], array_type), cast([-2.0, 5.0, 7.0], array_type), eps=3, be=be
            )
            np.testing.assert_equal(round(sim, 2), 0.67)
            np.testing.assert_equal(path, [(0, 0), (2, 1)])

            path, sim = tslearn.metrics.lcss_path(
                cast([1.0, 2.0, 3.0], array_type), cast([1.0, 2.0, 2.0, 2.0, 3.0], array_type), eps=0, be=be
            )
            np.testing.assert_equal(sim, 1.0)
            np.testing.assert_equal(path, [(0, 0), (1, 3), (2, 4)])

            # Path length and score are related
            path, sim = tslearn.metrics.lcss_path(np.random.random((10, 3)), np.random.random((8, 3)), be=be)
            pytest.approx(len(path), sim * 8)


def test_lcss_path_from_metric():
    for be in backends:
        for array_type in array_types:
            for d in np.arange(1, 5):
                rng = np.random.RandomState(0)
                s1 = cast(rng.randn(10, d), array_type)
                s2 = cast(rng.randn(30, d), array_type)

                # Use lcss_path as a reference
                path_ref, sim_ref = tslearn.metrics.lcss_path(s1, s2, be=be)

                # Test of using a scipy distance function
                path, sim = tslearn.metrics.lcss_path_from_metric(
                    s1, s2, metric="sqeuclidean", be=be
                )

                np.testing.assert_equal(path, path_ref)
                assert isinstance(path, list)
                np.testing.assert_equal(sim, sim_ref)
                assert isinstance(sim, float)

                # Test of defining a custom function
                def sqeuclidean(x, y):
                    return sum((x - y) ** 2)

                path, sim = tslearn.metrics.lcss_path_from_metric(
                    s1, s2, metric=sqeuclidean, be=be
                )
                np.testing.assert_equal(path, path_ref)
                np.testing.assert_equal(sim, sim_ref)

                # Test of precomputing the distance matrix
                dist_matrix = cdist(s1, s2, metric="sqeuclidean")
                path, sim = tslearn.metrics.lcss_path_from_metric(
                    dist_matrix, metric="precomputed", be=be
                )
                np.testing.assert_equal(path, path_ref)
                np.testing.assert_equal(sim, sim_ref)

            # Path length and score are related
            path, sim = tslearn.metrics.lcss_path_from_metric(np.random.random((10, 3)),
                                                              np.random.random((8, 3)),
                                                              be=be)
            pytest.approx(len(path), sim * 8)


def test_constrained_paths():
    for be in backends:
        for array_type in array_types:
            n, d = 10, 3
            rng = np.random.RandomState(0)
            x = cast(rng.randn(n, d), array_type)
            y = cast(rng.randn(n, d), array_type)

            backend = instantiate_backend(be, array_type)

            # DTW
            dtw_sakoe = tslearn.metrics.dtw(
                x, y, global_constraint="sakoe_chiba", sakoe_chiba_radius=0, be=be
            )
            dtw_itak = tslearn.metrics.dtw(
                x, y, global_constraint="itakura", itakura_max_slope=1.0, be=be
            )
            euc_dist = backend.linalg.norm(backend.array(x) - backend.array(y))
            np.testing.assert_allclose(dtw_sakoe, euc_dist, atol=1e-5)
            np.testing.assert_allclose(dtw_itak, euc_dist, atol=1e-5)
            assert backend.is_float(dtw_sakoe)
            assert backend.is_float(dtw_itak)

            # SOFT DTW
            dtw_sakoe = tslearn.metrics.soft_dtw(
                x, y, gamma=1, global_constraint="sakoe_chiba", sakoe_chiba_radius=0, be=be
            )
            dtw_itak = tslearn.metrics.soft_dtw(
                x, y, gamma=1, global_constraint="itakura", itakura_max_slope=1.0, be=be
            )
            np.testing.assert_allclose(dtw_sakoe, euc_dist ** 2, atol=1e-5)
            np.testing.assert_allclose(dtw_itak, euc_dist ** 2, atol=1e-5)
            backend = instantiate_backend(be, array_type)
            assert backend.is_float(dtw_sakoe)
            assert backend.is_float(dtw_itak)

            z = cast(rng.randn(3 * n, d), array_type)
            np.testing.assert_raises(
                RuntimeWarning,
                tslearn.metrics.dtw,
                x,
                z,
                global_constraint="itakura",
                itakura_max_slope=2.0,
                be=be,
            )
            np.testing.assert_raises(
                RuntimeWarning,
                tslearn.metrics.dtw,
                z,
                x,
                global_constraint="itakura",
                itakura_max_slope=2.0,
                be=be,
            )


def test_dtw_subseq():
    for be in backends:
        for array_type in array_types:
            path, dist = tslearn.metrics.dtw_subsequence_path(
                cast([2, 3], array_type), cast([1.0, 2.0, 2.0, 3.0, 4.0], array_type), be=be
            )
            np.testing.assert_allclose(path, [(0, 2), (1, 3)])
            np.testing.assert_allclose(dist, 0.0)
            backend = instantiate_backend(be, array_type)
            backend.belongs_to_backend(dist)

            path, dist = tslearn.metrics.dtw_subsequence_path(
                cast([1, 4], array_type), cast([1.0, 2.0, 2.0, 3.0, 4.0], array_type), be=be
            )
            np.testing.assert_allclose(path, [(0, 2), (1, 3)])
            np.testing.assert_allclose(dist, np.sqrt(2.0))
            assert backend.belongs_to_backend(dist)


def test_dtw_subseq_path():
    for be in backends:
        for array_type in array_types:
            backend = instantiate_backend(be, array_type)
            # subseq, longseq = [1, 4], [1.0, 2.0, 2.0, 3.0, 4.0]
            subseq = cast([1, 4], array_type)
            longseq = cast([1.0, 2.0, 2.0, 3.0, 4.0], array_type)
            subseq = to_time_series(subseq)
            longseq = to_time_series(longseq)
            cost_matrix = tslearn.metrics.subsequence_cost_matrix(subseq, longseq, be=be)
            assert backend.belongs_to_backend(cost_matrix)

            path = tslearn.metrics.subsequence_path(cost_matrix, 3, be=be)
            np.testing.assert_equal(path, [(0, 2), (1, 3)])
            assert isinstance(path, list)

            path = tslearn.metrics.subsequence_path(cost_matrix, 1, be=be)
            np.testing.assert_equal(path, [(0, 0), (1, 1)])
            assert isinstance(path, list)


def _brute_force_banded_subsequence(subseq, longseq, radius):
    """Reference implementation: for each start `s`, run a plain DP restricted to
    the cells (i, j) with |j - s - i| <= radius. Returns the best accumulated
    cost for each end position (inf if none), and the best start."""
    subseq = np.asarray(subseq, dtype=float).reshape(len(subseq), -1)
    longseq = np.asarray(longseq, dtype=float).reshape(len(longseq), -1)
    l1, l2 = len(subseq), len(longseq)
    best = np.full(l2, np.inf)
    best_start = np.full(l2, -1)
    for s in range(l2):
        acc = {(0, s): float(np.sum((subseq[0] - longseq[s]) ** 2))}
        for i in range(1, l1):
            for j in range(s, l2):
                if abs(j - s - i) > radius:
                    continue
                prev = [
                    acc.get((i - 1, j - 1), np.inf),
                    acc.get((i - 1, j), np.inf),
                    acc.get((i, j - 1), np.inf),
                ]
                m = min(prev)
                if m < np.inf:
                    acc[(i, j)] = m + float(np.sum((subseq[i] - longseq[j]) ** 2))
        for j in range(s, l2):
            c = acc.get((l1 - 1, j), np.inf)
            if c < best[j]:
                best[j] = c
                best_start[j] = s
    return best, best_start


def _path_cost_and_check(path, subseq, longseq, radius):
    subseq = np.asarray(subseq, dtype=float).reshape(len(subseq), -1)
    longseq = np.asarray(longseq, dtype=float).reshape(len(longseq), -1)
    assert path[0][0] == 0 and path[-1][0] == len(subseq) - 1
    start = path[0][1]
    for (i, j), (i2, j2) in zip(path[:-1], path[1:]):
        assert (i2 - i, j2 - j) in [(1, 0), (1, 1), (0, 1)]
    for i, j in path:
        assert abs(j - start - i) <= radius
    return sum(float(np.sum((subseq[i] - longseq[j]) ** 2)) for i, j in path)


def test_dtw_subseq_sakoe_chiba_from_start():
    rng = np.random.RandomState(0)
    for be in backends:
        for trial in range(30):
            d = 1 + trial % 2
            l1 = rng.randint(2, 6)
            l2 = rng.randint(l1, 14)
            subseq = rng.randn(l1, d)
            longseq = rng.randn(l2, d)
            for radius in [0, 1, 2, 5]:
                ref, _ = _brute_force_banded_subsequence(subseq, longseq, radius)
                cost_matrix = tslearn.metrics.subsequence_cost_matrix(
                    subseq,
                    longseq,
                    be=be,
                    global_constraint="sakoe_chiba",
                    sakoe_chiba_radius=radius,
                )
                np.testing.assert_allclose(
                    np.asarray(cost_matrix[-1]), ref, rtol=1e-6, atol=1e-6
                )
                path, dist = tslearn.metrics.dtw_subsequence_path(
                    subseq,
                    longseq,
                    be=be,
                    global_constraint="sakoe_chiba",
                    sakoe_chiba_radius=radius,
                )
                np.testing.assert_allclose(
                    float(dist) ** 2, ref.min(), rtol=1e-6, atol=1e-6
                )
                cost = _path_cost_and_check(path, subseq, longseq, radius)
                np.testing.assert_allclose(cost, ref.min(), rtol=1e-6, atol=1e-6)


def test_dtw_subseq_sakoe_chiba_changes_the_match():
    # Without a constraint the query is stretched over the five 0s.
    query = [0.0, 1.0, 2.0]
    series = [5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 5.0]
    path, dist = tslearn.metrics.dtw_subsequence_path(query, series)
    assert path[0][0] == 0 and path[0][1] == 5
    path, dist = tslearn.metrics.dtw_subsequence_path(
        query, series, global_constraint="sakoe_chiba", sakoe_chiba_radius=0
    )
    assert path == [(0, 5), (1, 6), (2, 7)]
    np.testing.assert_allclose(dist, 0.0)
    # A stretched query is only found when the radius allows it.
    query = [0.0, 0.0, 0.0, 1.0, 2.0]
    series = [5.0, 0.0, 1.0, 2.0, 5.0, 5.0, 5.0]
    _, free_dist = tslearn.metrics.dtw_subsequence_path(query, series)
    _, band_dist = tslearn.metrics.dtw_subsequence_path(
        query, series, global_constraint="sakoe_chiba", sakoe_chiba_radius=0
    )
    _, wide_dist = tslearn.metrics.dtw_subsequence_path(
        query, series, global_constraint="sakoe_chiba", sakoe_chiba_radius=2
    )
    np.testing.assert_allclose(free_dist, 0.0)
    assert float(band_dist) > 0.0
    np.testing.assert_allclose(wide_dist, 0.0)


def test_dtw_subseq_sakoe_chiba_defaults_and_errors():
    query = [0.0, 1.0, 2.0]
    series = [5.0, 0.0, 1.0, 2.0, 5.0]
    # Default radius is 1 and None means no constraint.
    p1, d1 = tslearn.metrics.dtw_subsequence_path(
        query, series, global_constraint="sakoe_chiba"
    )
    p2, d2 = tslearn.metrics.dtw_subsequence_path(
        query, series, global_constraint="sakoe_chiba", sakoe_chiba_radius=1
    )
    assert p1 == p2
    np.testing.assert_allclose(d1, d2)
    # A very large radius gives the unconstrained result.
    path, dist = tslearn.metrics.dtw_subsequence_path(
        query, series, global_constraint="sakoe_chiba", sakoe_chiba_radius=10**9
    )
    path0, dist0 = tslearn.metrics.dtw_subsequence_path(query, series)
    np.testing.assert_allclose(dist, dist0)
    with pytest.raises(ValueError):
        tslearn.metrics.dtw_subsequence_path(query, series, global_constraint="itakura")
    with pytest.raises(ValueError):
        tslearn.metrics.subsequence_cost_matrix(
            query, series, global_constraint="sakoe_chiba", sakoe_chiba_radius=-1
        )
    # No admissible path: the query is longer than the series and the band too narrow.
    with pytest.raises(ValueError):
        tslearn.metrics.dtw_subsequence_path(
            [0.0, 1.0, 2.0, 3.0],
            [0.0, 1.0],
            global_constraint="sakoe_chiba",
            sakoe_chiba_radius=0,
        )


def test_masks():
    for be in backends:
        for array_type in array_types:
            backend = instantiate_backend(be)

            sk_mask = tslearn.metrics.sakoe_chiba_mask(4, 4, 1, be=be)
            reference_mask = np.array(
                [
                    [True, True, False, False],
                    [True, True, True, False],
                    [False, True, True, True],
                    [False, False, True, True],
                ]
            )
            np.testing.assert_allclose(sk_mask, reference_mask)
            assert backend.belongs_to_backend(sk_mask)

            sk_mask = tslearn.metrics.sakoe_chiba_mask(7, 3, 1, be=be)
            reference_mask = np.array(
                [
                    [True, True, False],
                    [True, True, True],
                    [True, True, True],
                    [True, True, True],
                    [True, True, True],
                    [True, True, True],
                    [False, True, True],
                ]
            )
            np.testing.assert_allclose(sk_mask, reference_mask)
            assert backend.belongs_to_backend(sk_mask)

            i_mask = tslearn.metrics.itakura_mask(6, 6, be=be)
            reference_mask = np.array(
                [
                    [True, False, False, False, False, False],
                    [False, True, True, False, False, False],
                    [False, True, True, True, False, False],
                    [False, False, True, True, True, False],
                    [False, False, False, True, True, False],
                    [False, False, False, False, False, True],
                ]
            )
            np.testing.assert_allclose(i_mask, reference_mask)
            assert backend.belongs_to_backend(i_mask)

            backend = instantiate_backend(be, array_type)

            # Test masks for different combinations of global_constraints /
            # sakoe_chiba_radius / itakura_max_slope
            sz = 10
            mask_no_constraint = tslearn.metrics.compute_mask(sz, sz, be=be)
            np.testing.assert_array_equal(mask_no_constraint, np.full((sz, sz), True))

            ts0 = cast(np.empty((sz, 1)), array_type)
            ts1 = cast(np.empty((sz, 1)), array_type)
            mask_no_constraint = tslearn.metrics.compute_mask(
                ts0, ts1, global_constraint=0, be=be
            )
            np.testing.assert_array_equal(mask_no_constraint, np.full((sz, sz), True))
            assert backend.belongs_to_backend(mask_no_constraint)

            mask_itakura = tslearn.metrics.compute_mask(
                ts0, ts1, global_constraint=1, be=be
            )
            mask_itakura_bis = tslearn.metrics.compute_mask(
                ts0, ts1, itakura_max_slope=2.0, be=be
            )
            np.testing.assert_allclose(mask_itakura, mask_itakura_bis)
            assert backend.belongs_to_backend(mask_itakura)

            mask_sakoe = tslearn.metrics.compute_mask(
                ts0, ts1, global_constraint=2, be=be
            )
            mask_sakoe_bis = tslearn.metrics.compute_mask(
                ts0, ts1, sakoe_chiba_radius=1, be=be
            )
            np.testing.assert_allclose(mask_sakoe, mask_sakoe_bis)
            assert backend.belongs_to_backend(mask_sakoe)

            np.testing.assert_raises(
                RuntimeWarning,
                tslearn.metrics.compute_mask,
                ts0,
                ts1,
                sakoe_chiba_radius=1,
                itakura_max_slope=2.0,
                be=be,
            )

            # Tests for estimators that can set masks through metric_params
            n, sz, d = 15, 10, 3
            rng = np.random.RandomState(0)
            time_series = rng.randn(n, sz, d)
            time_series = cast(time_series, array_type)
            estimator1 = tslearn.clustering.TimeSeriesKMeans(
                metric="dtw",
                metric_params={"itakura_max_slope": 1.0},
                max_iter=5,
                random_state=0,
                init="random"
            )
            estimator2 = tslearn.clustering.TimeSeriesKMeans(
                metric="euclidean",
                max_iter=5,
                random_state=0,
                init="random"
            )
            estimator3 = tslearn.clustering.TimeSeriesKMeans(
                metric="dtw",
                metric_params={"sakoe_chiba_radius": 0},
                max_iter=5,
                random_state=0,
                init="random"
            )
            np.testing.assert_allclose(
                estimator1.fit(time_series).labels_, estimator2.fit(time_series).labels_
            )
            np.testing.assert_allclose(
                estimator1.fit(time_series).labels_, estimator3.fit(time_series).labels_
            )

            estimator1.set_params(metric="softdtw")
            estimator3.set_params(metric="softdtw")
            np.testing.assert_allclose(
                estimator1.fit(time_series).labels_, estimator2.labels_
            )
            np.testing.assert_allclose(
                estimator3.fit(time_series).labels_, estimator2.labels_
            )


def test_gak_log_and_linear_recursions_agree():
    # The log-space recursion is only used when the linear one overflows, so
    # check that both give the same answer on inputs where both are valid.
    from tslearn.metrics._gak import (
        _njit_gak_from_gram_matrix,
        _njit_log_gak_from_gram_matrix,
    )

    rng = np.random.RandomState(0)
    for sz1, sz2 in [(1, 1), (1, 7), (7, 1), (5, 5), (30, 20)]:
        log_gram = -np.abs(rng.randn(sz1, sz2))
        np.testing.assert_allclose(
            _njit_log_gak_from_gram_matrix(log_gram),
            np.log(_njit_gak_from_gram_matrix(np.exp(log_gram))),
            rtol=1e-10,
        )


def test_gak_long_time_series():
    # Non-regression test for
    # https://github.com/tslearn-team/tslearn/issues/450
    # The unnormalized GAK recursion sums over every alignment path, so it
    # grows like the central Delannoy numbers and leaves the range of a
    # 64-bit float for time series longer than about 405 samples. The
    # normalization used to be computed from those overflowed values, which
    # turned every GAK value into NaN past that length.
    sz = 500
    rng = np.random.RandomState(0)
    s1 = np.zeros((sz, 1))
    s2 = rng.randn(sz, 1) * 0.01

    # The unnormalized kernel really is beyond float64 range here, so this
    # test does exercise the overflow.
    assert np.isinf(tslearn.metrics.unnormalized_gak(s1, s1, sigma=2.0))

    # The normalized kernel, however, is perfectly well defined.
    np.testing.assert_allclose(tslearn.metrics.gak(s1, s1, sigma=2.0), 1.0)
    np.testing.assert_allclose(tslearn.metrics.gak(s2, s2, sigma=2.0), 1.0)

    value = tslearn.metrics.gak(s1, s2, sigma=2.0)
    assert np.isfinite(value)
    assert 0.0 < value <= 1.0

    dataset = np.stack([s1, s2])
    matrix = tslearn.metrics.cdist_gak(dataset, sigma=2.0)
    assert np.isfinite(matrix).all()
    np.testing.assert_allclose(np.diag(matrix), 1.0)
    np.testing.assert_allclose(matrix, matrix.T)

    # The one-dataset and two-dataset code paths must agree.
    np.testing.assert_allclose(
        matrix, tslearn.metrics.cdist_gak(dataset, dataset, sigma=2.0)
    )


def test_gak():

    with pytest.raises(ZeroDivisionError):
        tslearn.metrics.gak([1, 2, 2, 3], [1.0, 2.0, 3.0, 4.0], sigma=0)

    with pytest.raises(ZeroDivisionError):
        tslearn.metrics.unnormalized_gak([1, 2, 2, 3], [1.0, 2.0, 3.0, 4.0], sigma=0)

    with pytest.raises(ZeroDivisionError):
        tslearn.metrics.cdist_gak([[1, 2, 2, 3], [1.0, 2.0, 3.0, 4.0]], sigma=0)

    for be in backends:
        for array_type in array_types:
            backend = instantiate_backend(be, array_type)

            # Sigma
            dataset = cast([[1, 2, 2, 3], [1.0, 2.0, 3.0, 4.0]], array_type)
            s = tslearn.metrics.sigma_gak(
                dataset,
                n_samples=200,
                random_state=0,
                be=be
            )
            np.testing.assert_allclose(s, 2.0, atol=1e-5)

            # GAK
            s1, s2 = cast([1, 2, 2, 3], array_type), cast([1.0, 2.0, 3.0, 4.0], array_type)
            g = tslearn.metrics.gak(s1, s2, sigma=2, be=be)
            np.testing.assert_allclose(g, 0.656297, atol=1e-5)

            g = tslearn.metrics.unnormalized_gak(s1, s2, be=be)
            np.testing.assert_allclose(g, 3.745675, atol=1e-5)

            g = tslearn.metrics.cdist_gak(
                dataset, sigma=2.0, be=be
            )
            np.testing.assert_allclose(
                g, np.array([[1.0, 0.656297], [0.656297, 1.0]]), atol=1e-5
            )
            assert backend.belongs_to_backend(g)

            g = tslearn.metrics.cdist_gak(
                [[1, 2, 2], [1.0, 2.0, 3.0, 4.0]],  # Can not be cast to array because of its shape
                cast([[1, 2, 2, 3], [1.0, 2.0, 3.0, 4.0]], array_type),
                sigma=2.0,
                be=be,
            )
            np.testing.assert_allclose(
                g, np.array([[0.710595, 0.297229], [0.656297, 1.0]]), atol=1e-5
            )
            assert backend.belongs_to_backend(g)

            # soft-DTW
            d = tslearn.metrics.cdist_soft_dtw(
                cast([[1, 2, 2, 3], [1.0, 2.0, 3.0, 4.0]], array_type), gamma=0.01, be=be
            )
            np.testing.assert_allclose(
                d, np.array([[-0.010986, 1.0], [1.0, 0.0]]), atol=1e-5
            )
            assert backend.belongs_to_backend(d)

            d = tslearn.metrics.cdist_soft_dtw(
                cast([[1, 2, 2, 3], [1.0, 2.0, 3.0, 4.0]], array_type),
                cast([[1, 2, 2, 3], [1.0, 2.0, 3.0, 4.0]], array_type),
                gamma=0.01,
                be=be,
            )
            np.testing.assert_allclose(
                d, np.array([[-0.010986, 1.0], [1.0, 0.0]]), atol=1e-5
            )
            assert backend.belongs_to_backend(d)

            n, sz, d = 15, 10, 3
            rng = np.random.RandomState(0)
            time_series = rng.randn(n, sz, d)
            time_series = cast(time_series, array_type)
            dists = tslearn.metrics.cdist_soft_dtw_normalized(time_series, be=be)
            assert backend.all(dists >= 0)
            assert backend.belongs_to_backend(dists)

            v1 = rng.randn(n, 1)
            v2 = rng.randn(n, 1)
            sqeuc = tslearn.metrics.SquaredEuclidean(
                cast(np.array(v1.flat), array_type),
                cast(np.array(v2.flat), array_type), be=be)
            c_dist = cdist(v1, v2, metric="sqeuclidean")
            sqeuc_compute = sqeuc.compute()
            np.testing.assert_allclose(sqeuc_compute, c_dist, atol=1e-5)
            assert backend.belongs_to_backend(sqeuc_compute)


def test_gamma_soft_dtw():
    for be in backends:
        for array_type in array_types:
            dataset = cast([[1, 2, 2, 3], [1.0, 2.0, 3.0, 4.0]], array_type)
            gamma = tslearn.metrics.gamma_soft_dtw(
                dataset=dataset, n_samples=200, random_state=0, be=be
            )
            np.testing.assert_allclose(gamma, 8.0)
            backend = instantiate_backend(be, array_type)
            assert backend.belongs_to_backend(gamma)


def test_symmetric_cdist():
    for be in backends:
        for array_type in array_types:
            backend = instantiate_backend(be, array_type)
            rng = np.random.RandomState(0)
            dataset = rng.randn(5, 10, 2)
            dataset = cast(dataset, array_type)
            c_dist_dtw = tslearn.metrics.cdist_dtw(dataset, be=be)
            np.testing.assert_allclose(
                c_dist_dtw,
                tslearn.metrics.cdist_dtw(dataset, dataset, be=be),
            )
            assert backend.belongs_to_backend(c_dist_dtw)
            c_dist_gak = tslearn.metrics.cdist_gak(dataset, be=be)
            np.testing.assert_allclose(
                c_dist_gak,
                tslearn.metrics.cdist_gak(dataset, dataset, be=be),
                atol=1e-5,
            )
            assert backend.belongs_to_backend(c_dist_gak)
            c_dist_soft_dtw = tslearn.metrics.cdist_soft_dtw(dataset, be=be)
            np.testing.assert_allclose(
                c_dist_soft_dtw,
                tslearn.metrics.cdist_soft_dtw(dataset, dataset, be=be),
            )
            assert backend.belongs_to_backend(c_dist_soft_dtw)
            c_dist_soft_dtw_normalized = tslearn.metrics.cdist_soft_dtw_normalized(dataset, be=be)
            np.testing.assert_allclose(
                c_dist_soft_dtw_normalized,
                tslearn.metrics.cdist_soft_dtw_normalized(dataset, dataset, be=be),
            )
            assert backend.belongs_to_backend(c_dist_soft_dtw_normalized)


def test_lb_keogh():
    for be in backends:
        for array_type in array_types:
            ts1 = cast([1, 2, 3, 2, 1], array_type)
            env_low, env_up = tslearn.metrics.lb_envelope(ts1, radius=1, be=be)
            np.testing.assert_allclose(
                env_low, np.array([[1.0], [1.0], [2.0], [1.0], [1.0]])
            )
            np.testing.assert_allclose(
                env_up, np.array([[2.0], [3.0], [3.0], [3.0], [2.0]])
            )
            backend = instantiate_backend(be, array_type)
            assert backend.belongs_to_backend(env_low)
            assert backend.belongs_to_backend(env_up)


def test_dtw_path_from_metric():
    for be in backends:
        for array_type in array_types:
            backend = instantiate_backend(be, array_type)
            rng = np.random.RandomState(0)
            s1 = cast(rng.rand(10, 2), array_type)
            s2 = cast(rng.rand(30, 2), array_type)

            # Use dtw_path as a reference
            path_ref, dist_ref = tslearn.metrics.dtw_path(s1, s2, be=be)

            # Test of using a scipy distance function
            path, dist = tslearn.metrics.dtw_path_from_metric(
                s1, s2, metric="sqeuclidean", be=be
            )
            np.testing.assert_equal(path, path_ref)
            assert isinstance(path, list)
            np.testing.assert_allclose(backend.sqrt(dist), dist_ref)
            assert backend.belongs_to_backend(dist)

            # Test of defining a custom function
            def sqeuclidean(x, y):
                return backend.sum((x - y) ** 2)

            path, dist = tslearn.metrics.dtw_path_from_metric(
                s1, s2, metric=sqeuclidean, be=be
            )
            np.testing.assert_equal(path, path_ref)
            assert isinstance(path, list)
            np.testing.assert_allclose(backend.sqrt(dist), dist_ref)
            assert backend.belongs_to_backend(dist)

            # Test of precomputing the distance matrix
            dist_matrix = cdist(s1, s2, metric="sqeuclidean")
            dist_matrix = cast(dist_matrix, array_type)
            path, dist = tslearn.metrics.dtw_path_from_metric(
                dist_matrix, metric="precomputed", be=be
            )
            np.testing.assert_equal(path, path_ref)
            assert isinstance(path, list)
            np.testing.assert_allclose(backend.sqrt(dist), dist_ref)
            assert backend.belongs_to_backend(dist)


def test_softdtw():
    for be in backends:
        for array_type in array_types:

            rng = np.random.RandomState(0)
            backend = instantiate_backend(be, array_type)

            with pytest.raises(ValueError):
                tslearn.metrics.soft_dtw(backend.array([]), rng.rand(10, 1))
            with pytest.raises(ValueError):
                tslearn.metrics.soft_dtw_normalized(rng.rand(10, 2), backend.array([]))
            with pytest.raises(ValueError):
                tslearn.metrics.soft_dtw_alignment(backend.array([]), backend.array([]))

            with pytest.raises(ValueError):
                tslearn.metrics.soft_dtw(rng.rand(10, 2), rng.rand(10, 1))
            with pytest.raises(ValueError):
                tslearn.metrics.soft_dtw_normalized(rng.rand(10, 2), rng.rand(10, 1))
            with pytest.raises(ValueError):
                tslearn.metrics.soft_dtw_alignment(rng.rand(10, 2), rng.rand(10, 1))

            s1 = cast(rng.rand(10, 2), array_type)
            s2 = cast(rng.rand(30, 2), array_type)

            # Use dtw_path as a reference
            path_ref, dist_ref = tslearn.metrics.dtw_path(s1, s2, be=be)
            assert isinstance(path_ref, list)
            if not backend.is_numpy:
                assert backend.belongs_to_backend(dist_ref)
            mat_path_ref = backend.zeros((10, 30))
            for i, j in path_ref:
                mat_path_ref[i, j] = 1.0

            # Test of using a scipy distance function
            matrix_path, dist = tslearn.metrics.soft_dtw_alignment(s1, s2, gamma=0.0, be=be)
            assert backend.belongs_to_backend(matrix_path)
            if not backend.is_numpy:
                assert backend.belongs_to_backend(dist_ref)

            backend.testing.assert_equal(dist, dist_ref**2)
            backend.testing.assert_allclose(matrix_path, mat_path_ref)

            dist = tslearn.metrics.soft_dtw_normalized(s1, s1, gamma=random.random(), be=be)
            assert dist == 0

            dist = tslearn.metrics.soft_dtw_normalized(s1, s2, gamma=0.0, be=be)
            backend.testing.assert_equal(dist, dist_ref ** 2)

            dist = tslearn.metrics.soft_dtw(s1, s2, gamma=0.0, be=be)
            backend.testing.assert_equal(dist, dist_ref ** 2)

            ts1 = cast([[0.0]], array_type)
            ts2 = cast([[1.0]], array_type)
            sim = tslearn.metrics.soft_dtw(s1=ts1, s2=ts2, gamma=1.0, be=be)
            assert sim == 1.0

            masked_sim = tslearn.metrics.soft_dtw(s1=ts1, s2=ts2, gamma=1.0, global_constraint="itakura", be=be)
            assert masked_sim == sim
            masked_sim = tslearn.metrics.soft_dtw(s1=ts1, s2=ts2, gamma=1.0, global_constraint="sakoe_chiba", be=be)
            assert masked_sim == sim


def test_cdist_soft_dtw():
    rng = np.random.RandomState(0)
    dataset1 = rng.rand(2, 10, 2)
    dataset2 = rng.rand(2, 10, 2)

    # Gamma = 0, squared DTW
    res1 = tslearn.metrics.cdist_dtw(dataset1, dataset2) ** 2
    res2 = tslearn.metrics.cdist_soft_dtw(dataset1, dataset2, gamma=0)
    res3 = tslearn.metrics.cdist_soft_dtw_normalized(dataset1, dataset2, gamma=0)
    np.testing.assert_array_equal(res1, res2)
    np.testing.assert_array_equal(res1, res3)

    # Parallel computation
    np.testing.assert_array_equal(
        tslearn.metrics.cdist_soft_dtw(dataset1, dataset2),
        tslearn.metrics.cdist_soft_dtw(dataset1, dataset2, n_jobs=2)
    )
    np.testing.assert_array_equal(
        tslearn.metrics.cdist_soft_dtw_normalized(dataset1, dataset2),
        tslearn.metrics.cdist_soft_dtw_normalized(dataset1, dataset2, n_jobs=2)
    )


def test_dtw_path_with_empty_or_nan_inputs():
    for be in backends:
        for array_type in array_types:
            s1 = cast(np.zeros((3, 10)), array_type)
            s2_empty = cast(np.zeros((0, 10)), array_type)
            with pytest.raises(ValueError) as excinfo:
                tslearn.metrics.dtw_path(s1, s2_empty, be=be)
            assert (
                str(excinfo.value)
                == "One of the input time series contains only nans or has zero length."
            )

            s2_nan = cast(np.full((3, 10), np.nan), array_type)
            with pytest.raises(ValueError) as excinfo:
                tslearn.metrics.dtw_path(s1, s2_nan, be=be)
            assert (
                str(excinfo.value)
                == "One of the input time series contains only nans or has zero length."
            )


def test_frechet():

    with pytest.raises(ValueError):
        tslearn.metrics.frechet(
            [],
            np.random.randn(3, 2)
        )

    with pytest.raises(ValueError):
        tslearn.metrics.frechet(
            np.random.randn(3, 1),
            np.random.randn(3, 2)
        )

    with pytest.raises(ValueError):
        tslearn.metrics.frechet_path(
            [],
            np.random.randn(3, 2)
        )

    with pytest.raises(ValueError):
        tslearn.metrics.frechet_path(
            np.random.randn(3, 1),
            np.random.randn(3, 2)
        )

    np.random.seed(42)
    s1 = np.random.randn(10, 4)
    s2 = np.random.randn(10, 4)

    for be in backends:
        for array_type in array_types:
            backend = instantiate_backend(be, array_type)

            path, dist = tslearn.metrics.frechet_path(
                cast([1., 2, 3], array_type),
                cast([1.0, 2.0, 2.0, 3.0], array_type),
                be=be
            )
            if not backend.is_numpy:
                assert backend.belongs_to_backend(dist)

            np.testing.assert_allclose(dist, [0.])
            assert isinstance(path, list)
            assert path == [(0, 0), (1, 1), (1, 2), (2, 3)]

            path, dist = tslearn.metrics.frechet_path([1., 2, 3], [1.0, 0., 2.0, 4.0], be=be)
            np.testing.assert_allclose(dist, [1.])
            assert path == [(0, 0), (0, 1), (1, 2), (2, 3)]

            path, dist = tslearn.metrics.frechet_path([1., 2, 3], [-2.0, 5.0, 7.0], be=be)
            np.testing.assert_allclose(dist, [4.])
            assert path == [(0, 0), (1, 1), (2, 2)]

            path, dist = tslearn.metrics.frechet_path(
                [1, 1, 1, 2, 3],
                [1, 2, 2, 2, 3],
                global_constraint="sakoe_chiba",
                sakoe_chiba_radius=1,
                be=be
            )
            np.testing.assert_allclose(dist, 1)
            assert path == [(0, 0), (1, 1), (2, 2), (3, 3), (4, 4)]

            path, dist = tslearn.metrics.frechet_path(s1, s2, be=be)
            np.testing.assert_allclose(dist, [3.092], rtol=1e-03)
            assert path == [
                (0, 0), (0, 1), (1, 2), (1, 3), (2, 4), (3, 5),
                (4, 5), (5, 5), (6, 6), (6, 7), (7, 8), (8, 9), (9, 9)
            ]

            dist = tslearn.metrics.frechet(s1, s2, be=be)
            np.testing.assert_allclose(dist, [3.092], rtol=1e-03)

            path, dist = tslearn.metrics.frechet_path_from_metric(s1, s2, metric="euclidean", be=be)
            np.testing.assert_allclose(dist, [3.092], rtol=1e-03)

            dist_matrix = cast(cdist(s1, s2, metric="sqeuclidean"), array_type)
            path, dist = tslearn.metrics.frechet_path_from_metric(dist_matrix, be=be)
            np.testing.assert_allclose(dist, [9.560], rtol=1e-03)

            path, dist = tslearn.metrics.frechet_path_from_metric(s1, s2, metric="sqeuclidean", be=be)
            np.testing.assert_allclose(dist, [9.560], rtol=1e-03)

            path, dist = tslearn.metrics.frechet_path(
                [[1, 1], [2, 2], [3, 3]],
                [[1, 1], [2, 2], [3, 3], [2, 2], [3, 3]],
                be=be
            )
            np.testing.assert_allclose(dist, [1.414], rtol=1e-03)
            assert path == [(0, 0), (1, 1), (1, 2), (1, 3), (2, 4)]

            path, dist = tslearn.metrics.frechet_path_from_metric(
                [[1, 1], [2, 2], [3, 3]],
                [[1, 1], [2, 2], [3, 3], [2, 2], [3, 3]],
                metric="euclidean",
                be=be
            )
            np.testing.assert_allclose(dist, [1.414], rtol=1e-03)
            assert path == [(0, 0), (1, 1), (1, 2), (1, 3), (2, 4)]

            path, dist = tslearn.metrics.frechet_path_from_metric(
                [[1, 1], [2, 2], [3, 3]],
                [[1, 1], [2, 2], [3, 3], [2, 2], [3, 3]],
                metric="sqeuclidean",
                be=be
            )
            np.testing.assert_allclose(dist, [2], rtol=1e-07)
            assert path == [(0, 0), (1, 1), (1, 2), (1, 3), (2, 4)]

            path, dist = tslearn.metrics.frechet_path_from_metric(
                [[1, 1], [2, 2], [3, 3]],
                [[1, 1], [2, 2], [3, 3], [2, 2], [3, 3]],
                metric=lambda x, y: sum((x - y) ** 2),
                be=be
            )
            np.testing.assert_allclose(dist, [2], rtol=1e-07)
            assert path == [(0, 0), (1, 1), (1, 2), (1, 3), (2, 4)]

            dists = tslearn.metrics.cdist_frechet(
                [[1, 2, 2, 3], [1.0, 2.0, 3.0, 4.0]],
                [[1, 2, 3], [2, 3, 4, 5]],
                be=be or instantiate_backend(array_type)
            )
            np.testing.assert_allclose(dists, [[0.0, 2], [1.0, 1]], atol=1e-5)
            assert backend.belongs_to_backend(dists)


def test_frechet_accumulated_matrix():
    for be in backends:
        for array_type in array_types:
            backend = instantiate_backend(be, array_type)
            s1 = cast([1, 2, 3], array_type)
            s2 = cast([1.0, 2.0, 2.0, 3.0], array_type)
            mask = tslearn.metrics.compute_mask(s1, s2, be=be)
            matrix = tslearn.metrics.frechet_accumulated_matrix(s1, s2, mask,  be=be)
            expected = backend.array([[0.0, 1.0, 1.0, 4.0], [1.0, 0.0, 0.0, 1.0], [4.0, 1.0, 1.0, 0.0]])
            assert backend.belongs_to_backend(matrix)
            np.testing.assert_array_equal(matrix, expected)


def test_sax():

    expected = np.array([[0, 1], [1, 0]])
    dists = tslearn.metrics.cdist_sax(
        [[-1, 0, 1], [1, 0, 1]],
        [-0.5, 0., 0.5],
        3,
        dataset2=[[-1, 0, 1], [1, 0, 1]],
    )
    np.testing.assert_equal(dists, expected)


def test_soft_dtw_alignment():
    for be in backends:
        for array_type in array_types:
            backend = instantiate_backend(be, array_type)
            s1 = cast([1, 2, 3, 3, 3], array_type)
            s2 = cast([1.0, 2, 2, 2, 3], array_type)
            m = n = 5

            alignment, dist = tslearn.metrics.soft_dtw_alignment(s1, s2, global_constraint="sakoe_chiba",
                                                                 sakoe_chiba_radius=0)
            np.testing.assert_array_equal(alignment, backend.eye(m, n))
            assert dist == 2
            alignment, dist = tslearn.metrics.soft_dtw_alignment(s1, s2, global_constraint="itakura",
                                                                 itakura_max_slope=1)
            np.testing.assert_array_equal(alignment, backend.eye(m, n))
            assert dist == 2

            alignment, dist = tslearn.metrics.soft_dtw_alignment(s1, s2, global_constraint="sakoe_chiba",
                                                                 sakoe_chiba_radius=1)
            np.testing.assert_array_almost_equal(
                alignment,
                backend.array([
                    [1., 0.28475467, 0., 0., 0.],
                    [0.21504583, 0.86822574, 0.57606858, 0., 0.],
                    [0., 0.17745379, 0.65508576, 0.50110876, 0.],
                    [0., 0., 0.21572603, 0.66813014, 0.54997981],
                    [0., 0., 0., 0.16785627, 1.]
                ])
            )
            np.testing.assert_almost_equal(dist, -1.65, decimal=2)
            alignment, dist = tslearn.metrics.soft_dtw_alignment(s1, s2, global_constraint="itakura",
                                                                 itakura_max_slope=2)
            np.testing.assert_almost_equal(dist, 0.299, decimal=2)
            np.testing.assert_array_almost_equal(
                alignment,
                backend.array([
                    [1., 0., 0., 0., 0.],
                    [0., 1., 0.49941315, 0. , 0.],
                    [0., 0.18372383, 0.75029342, 0.34156849, 0.],
                    [0., 0., 0.2261748 , 1., 0.],
                    [0., 0., 0., 0., 1.]])
            )


def test_softdtw_migration():

    from tslearn.metrics import _soft_dtw as new
    from tslearn.metrics import softdtw_variants as old

    rng = np.random.default_rng(0)
    s1 = rng.random((10, 2))
    s2 = rng.random((8, 2))
    X = rng.random((2, 10, 2))
    Y = rng.random((3, 11, 2))
    X[1, -1, :] = np.nan
    Y[-1, -3:, :] = np.nan

    random.seed(0)
    gamma = random.random()

    for array_type in array_types:
        s1 = cast(s1, array_type)
        s2 = cast(s2, array_type)
        X = cast(X, array_type)
        Y = cast(Y, array_type)

        # Soft-dtw
        new_dist = new.soft_dtw(s1, s2, gamma)
        with pytest.deprecated_call():
            old_dist = old.soft_dtw(s1, s2, gamma, compute_with_backend=True)
        np.testing.assert_allclose(new_dist, old_dist)

        # soft-dtw alignment
        new_alignment, new_dist = new.soft_dtw_alignment(s1, s2, gamma)
        with pytest.deprecated_call():
            old_alignment, old_dist = old.soft_dtw_alignment(s1, s2, gamma, compute_with_backend=True)
        np.testing.assert_allclose(new_dist, old_dist)
        np.testing.assert_allclose(new_alignment, new_alignment)

        new_alignment, new_dist = new.soft_dtw_alignment(s1, s2, 0)
        with pytest.deprecated_call():
            old_alignment, old_dist = old.soft_dtw_alignment(s1, s2, 0)
        np.testing.assert_allclose(new_dist, old_dist)
        np.testing.assert_allclose(new_alignment, new_alignment)

        # Cdist (warning old cdist with pytorch uses float32, may induce small differences )

        # Cdist X Y
        with pytest.deprecated_call():
            old_cdist = old.cdist_soft_dtw(X, Y, gamma, compute_with_backend=True)
        np.testing.assert_allclose(
            new.cdist_soft_dtw(X, Y, gamma),
            old_cdist,
            rtol=1e-06
        )

        # Cdist normalized X Y
        with pytest.deprecated_call():
            old_cdist_normalized = old.cdist_soft_dtw_normalized(X, Y, gamma, compute_with_backend=True)
        np.testing.assert_allclose(
            new.cdist_soft_dtw_normalized(X, Y, gamma),
            old_cdist_normalized,
            rtol=1e-06
        )

        # Cdist X
        with pytest.deprecated_call():
            old_cdist = old.cdist_soft_dtw(X, gamma=gamma, compute_with_backend=True)
        np.testing.assert_allclose(
            new.cdist_soft_dtw(X, gamma=gamma),
            old_cdist,
            rtol=1e-06
        )

        # Cdist normalized X
        with pytest.deprecated_call():
            old_cdist_normalized = old.cdist_soft_dtw_normalized(X, gamma=gamma, compute_with_backend=True)
        np.testing.assert_allclose(
            new.cdist_soft_dtw_normalized(X, gamma=gamma),
            old_cdist_normalized,
            rtol=1e-06
        )


def test_cdist_frechet_honours_global_constraint():
    # `cdist_frechet` must apply the constraint the same way scalar `frechet` does.
    rng = np.random.RandomState(0)
    dataset1 = rng.randn(3, 10, 1)
    dataset2 = rng.randn(2, 10, 1)

    expected = np.array([[
        tslearn.metrics.frechet(ts1, ts2, global_constraint="sakoe_chiba",
                                sakoe_chiba_radius=1)
        for ts2 in dataset2
    ] for ts1 in dataset1])
    actual = tslearn.metrics.cdist_frechet(dataset1, dataset2,
                                           global_constraint="sakoe_chiba",
                                           sakoe_chiba_radius=1)

    np.testing.assert_allclose(actual, expected)


@pytest.mark.parametrize(
    'func',
    [tslearn.metrics.cdist_dtw,
     tslearn.metrics.cdist_soft_dtw,
     tslearn.metrics.cdist_soft_dtw_normalized,
     tslearn.metrics.cdist_gak,
     tslearn.metrics.cdist_frechet
     ]
)
def test_cdist_feature_size_mismatch(func):
    rng = np.random.RandomState(0)
    dataset1 = rng.randn(3, 5, 2)
    dataset2 = rng.randn(2, 6, 3)

    with pytest.raises(ValueError, match="same feature size"):
        func(dataset1, dataset2)
