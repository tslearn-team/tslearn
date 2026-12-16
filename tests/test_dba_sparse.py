import numpy as np
import pytest
import scipy.sparse as sp
from sklearn.utils import check_random_state

from tslearn.barycenters import (
    dtw_barycenter_averaging,
    dtw_barycenter_averaging_petitjean,
    dtw_barycenter_averaging_subgradient,
)
from tslearn.barycenters.dba import (
    _mm_assignment,
    _mm_update_barycenter,
    _mm_valence_warping,
    _subgradient_update_barycenter,
    _subgradient_valence_warping,
    dtw_barycenter_averaging_one_init,
)
from tslearn.utils import to_time_series_dataset


def _dense_mm_update_ref(X, list_p_k, barycenter_size, weights):
    diag_sum_v_k = np.zeros(barycenter_size, dtype=float)
    sum_w_x = np.zeros((barycenter_size, X.shape[2]), dtype=float)
    for k, (p_k, x_k) in enumerate(zip(list_p_k, X)):
        sz_k = p_k[-1][1] + 1
        w_k = np.zeros((barycenter_size, sz_k), dtype=float)
        for i, j in p_k:
            w_k[i, j] = weights[k]
        diag_sum_v_k += w_k.sum(axis=1)
        sum_w_x += w_k.dot(x_k[:sz_k])
    return np.diag(1.0 / diag_sum_v_k).dot(sum_w_x)


def _dense_subgradient_update_ref(
    X, list_p_k, barycenter_size, weights, weights_sum, barycenter, eta
):
    bary = barycenter.copy()
    delta_bar = np.zeros_like(bary)
    for k, (p_k, x_k) in enumerate(zip(list_p_k, X)):
        sz_k = p_k[-1][1] + 1
        w_k = np.zeros((barycenter_size, sz_k), dtype=float)
        for i, j in p_k:
            w_k[i, j] = weights[k]
        v_k = w_k.sum(axis=1)
        delta_bar += v_k.reshape((-1, 1)) * bary
        delta_bar -= w_k.dot(x_k[:sz_k])
    bary -= (2.0 * eta / weights_sum) * delta_bar
    return bary


def _dense_subgradient_dba_ref(
    X, init_bary, max_iter, weights, random_state, initial_step=0.05,
    final_step=0.005
):
    rng = check_random_state(random_state)
    bary = init_bary.copy()
    best_bary = bary.copy()
    best_cost = np.inf
    eta = initial_step
    n = X.shape[0]
    barycenter_size = bary.shape[0]
    for it in range(max_iter):
        for idx in rng.permutation(n):
            wi = weights[idx:idx + 1]
            if wi[0]:
                xi = X[idx:idx + 1]
                list_p_k, _ = _mm_assignment(xi, bary, np.ones(1))
                bary = _dense_subgradient_update_ref(
                    xi,
                    list_p_k,
                    barycenter_size,
                    wi,
                    weights.sum() / n,
                    bary,
                    eta,
                )
                if it == 0:
                    eta -= (initial_step - final_step) * wi[0] / weights.sum()
        _, cost = _mm_assignment(X, bary, weights)
        if cost < best_cost:
            best_bary = bary.copy()
            best_cost = cost
    return best_bary


def _retained_path_array_bytes(list_w_k):
    seen = set()
    total = 0
    for rows, cols, _ in list_w_k:
        for arr in (rows, cols):
            base = arr.base if isinstance(arr.base, np.ndarray) else arr
            if id(base) not in seen:
                seen.add(id(base))
                total += int(base.nbytes)
    return total


@pytest.mark.parametrize("d", [1, 3])
@pytest.mark.parametrize("barycenter_size", [12, 20])
def test_dba_sparse_warping_parity_variable_length_weighted(
    d, barycenter_size
):
    rng = np.random.RandomState(123)
    lengths = [11, 19, 14, 20, 9, 17]
    X = to_time_series_dataset([rng.randn(sz, d) for sz in lengths])
    weights = np.array([1.5, 0.0, 0.75, 2.25, 0.5, 1.0])
    init_bary = rng.randn(barycenter_size, d)

    # Single-step update parity against dense Schultz & Jain equations
    list_p_k, _ = _mm_assignment(X, init_bary, weights)
    diag_sum_v_k, list_w_k = _mm_valence_warping(
        list_p_k, barycenter_size, weights
    )
    mm_actual = _mm_update_barycenter(X, diag_sum_v_k, list_w_k)
    mm_expected = _dense_mm_update_ref(X, list_p_k, barycenter_size, weights)
    np.testing.assert_allclose(mm_actual, mm_expected, rtol=1e-12, atol=1e-12)

    list_v_k, list_w_k_sg = _subgradient_valence_warping(
        list_p_k, barycenter_size, weights
    )
    sg_actual = _subgradient_update_barycenter(
        X, list_v_k, list_w_k_sg, weights.sum(), init_bary.copy(), 0.05
    )
    sg_expected = _dense_subgradient_update_ref(
        X, list_p_k, barycenter_size, weights, weights.sum(), init_bary, 0.05
    )
    np.testing.assert_allclose(sg_actual, sg_expected, rtol=1e-12, atol=1e-12)

    # End-to-end MM DBA parity with Petitjean reference on variable-length data
    bar_mm = dtw_barycenter_averaging(
        X, init_barycenter=init_bary, max_iter=6, tol=0.0, weights=weights
    )
    bar_pj = dtw_barycenter_averaging_petitjean(
        X, init_barycenter=init_bary, max_iter=6, tol=0.0, weights=weights
    )
    np.testing.assert_allclose(bar_mm, bar_pj, rtol=1e-12, atol=1e-12)

    # End-to-end subgradient DBA parity with dense reference implementation
    bar_sg = dtw_barycenter_averaging_subgradient(
        X,
        init_barycenter=init_bary,
        max_iter=6,
        tol=0.0,
        weights=weights,
        random_state=123,
    )
    bar_sg_ref = _dense_subgradient_dba_ref(
        X, init_bary, max_iter=6, weights=weights, random_state=123
    )
    np.testing.assert_allclose(bar_sg, bar_sg_ref, rtol=1e-12, atol=1e-12)


def test_dba_sparse_warping_storage_bound():
    rng = np.random.RandomState(123)
    n, sz, d = 20, 300, 1
    X = rng.randn(n, sz, d)
    bary = X.mean(axis=0)
    weights = np.ones(n)

    list_p_k, _ = _mm_assignment(X, bary, weights)
    _, list_w_k = _mm_valence_warping(list_p_k, sz, weights)

    dense_bytes = n * sz * sz * np.dtype(float).itemsize
    retained_bytes = _retained_path_array_bytes(list_w_k)
    assert retained_bytes < 0.05 * dense_bytes


def _sparse_csr_mm_update_ref(X, list_p_k, barycenter_size, weights):
    diag_sum_v_k = np.zeros(barycenter_size, dtype=float)
    sum_w_x = np.zeros((barycenter_size, X.shape[2]), dtype=float)
    for k, (p_k, x_k) in enumerate(zip(list_p_k, X)):
        sz_k = p_k[-1][1] + 1
        rows = np.array([i for i, _ in p_k], dtype=np.intp)
        cols = np.array([j for _, j in p_k], dtype=np.intp)
        vals = np.full(len(p_k), weights[k], dtype=float)
        w_k = sp.csr_matrix((vals, (rows, cols)), shape=(barycenter_size, sz_k))
        diag_sum_v_k += np.asarray(w_k.sum(axis=1)).ravel()
        sum_w_x += w_k.dot(x_k[:sz_k])
    return sum_w_x / diag_sum_v_k[:, None]


def _sparse_csr_subgradient_update_ref(
    X, list_p_k, barycenter_size, weights, weights_sum, barycenter, eta
):
    bary = barycenter.copy()
    delta_bar = np.zeros_like(bary)
    for k, (p_k, x_k) in enumerate(zip(list_p_k, X)):
        sz_k = p_k[-1][1] + 1
        rows = np.array([i for i, _ in p_k], dtype=np.intp)
        cols = np.array([j for _, j in p_k], dtype=np.intp)
        vals = np.full(len(p_k), weights[k], dtype=float)
        w_k = sp.csr_matrix((vals, (rows, cols)), shape=(barycenter_size, sz_k))
        v_k = np.asarray(w_k.sum(axis=1)).ravel()
        delta_bar += v_k.reshape((-1, 1)) * bary
        delta_bar -= w_k.dot(x_k[:sz_k])
    bary -= (2.0 * eta / weights_sum) * delta_bar
    return bary


def test_dba_sparse_petitjean_and_csr_edge_parity():
    # Pre-multiplying wk avoids intermediate overflow on representable sums
    X_big = np.array([[[1e308, 4.0], [1e308, 4.0]]])
    init_big = np.array([[1e308, 0.0]])
    weights_big = np.array([0.5])

    bar_mm = dtw_barycenter_averaging(
        X_big, init_barycenter=init_big, max_iter=1, weights=weights_big
    )
    assert np.all(np.isfinite(bar_mm))
    np.testing.assert_allclose(bar_mm, np.array([[1e308, 4.0]]), rtol=1e-12, atol=0.0)

    bar_sg = dtw_barycenter_averaging_subgradient(
        X_big,
        init_barycenter=init_big,
        max_iter=1,
        weights=weights_big,
        random_state=0,
    )
    assert np.all(np.isfinite(bar_sg))
    np.testing.assert_allclose(bar_sg, np.array([[1e308, 0.8]]), rtol=1e-12, atol=0.0)

    # Cross-row overflow and subnormal weights match dtw_barycenter_averaging_petitjean
    X_cross = np.array([[[1e308, 4.0], [1.0, 4.0]], [[1e308, 4.0], [1.0, 4.0]]])
    init_cross = np.array([[1e308, 4.0], [1.0, 4.0]])
    w_cross = np.array([1.0, 1.0])
    np.testing.assert_allclose(
        dtw_barycenter_averaging(
            X_cross, init_barycenter=init_cross, max_iter=1, weights=w_cross
        ),
        dtw_barycenter_averaging_petitjean(
            X_cross, init_barycenter=init_cross, max_iter=1, weights=w_cross
        ),
        equal_nan=True,
    )

    X_sub = np.array([[[1.0], [2.0]]])
    init_sub = np.array([[1.0], [2.0]])
    w_sub = np.array([1e-310])
    np.testing.assert_allclose(
        dtw_barycenter_averaging(
            X_sub, init_barycenter=init_sub, max_iter=1, weights=w_sub
        ),
        dtw_barycenter_averaging_petitjean(
            X_sub, init_barycenter=init_sub, max_iter=1, weights=w_sub
        ),
    )

    # Interior non-finite values match scipy.sparse.csr_matrix.dot and Petitjean without poisoning unaligned rows
    for nonfinite in (np.inf, -np.inf, np.nan):
        X_nf = np.array(
            [
                [[1.0, 10.0], [nonfinite, 20.0], [3.0, 30.0]],
                [[1.0, 2.0], [2.0, 4.0], [3.0, 6.0]],
            ]
        )
        init_nf = np.array([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])
        for w_vals in ([1.0, 1.0], [0.0, 1.0]):
            w = np.array(w_vals)
            list_p_k, _ = _mm_assignment(X_nf, init_nf, w)
            diag_v, list_w_mm = _mm_valence_warping(list_p_k, 3, w)
            mm_actual = _mm_update_barycenter(X_nf, diag_v, list_w_mm)
            mm_csr = _sparse_csr_mm_update_ref(X_nf, list_p_k, 3, w)
            np.testing.assert_allclose(mm_actual, mm_csr, equal_nan=True)

            list_v, list_w_sg = _subgradient_valence_warping(list_p_k, 3, w)
            sg_actual = _subgradient_update_barycenter(
                X_nf, list_v, list_w_sg, w.sum(), init_nf.copy(), 0.05
            )
            sg_csr = _sparse_csr_subgradient_update_ref(
                X_nf, list_p_k, 3, w, w.sum(), init_nf, 0.05
            )
            np.testing.assert_allclose(sg_actual, sg_csr, equal_nan=True)

        w_pos = np.array([1.0, 1.0])
        if np.isinf(nonfinite):
            bar_mm_inf, _ = dtw_barycenter_averaging_one_init(
                X_nf, init_barycenter=init_nf, max_iter=1, weights=w_pos
            )
            np.testing.assert_allclose(
                bar_mm_inf,
                dtw_barycenter_averaging_petitjean(
                    X_nf, init_barycenter=init_nf, max_iter=1, weights=w_pos
                ),
                equal_nan=True,
            )

    # Trailing NaN padding from variable lengths produces finite results matching Petitjean
    X_var = to_time_series_dataset(
        [np.array([[1.0], [2.0]]), np.array([[3.0], [4.0], [5.0]])]
    )
    bar_mm_var = dtw_barycenter_averaging(X_var, max_iter=2)
    bar_pj_var = dtw_barycenter_averaging_petitjean(X_var, max_iter=2)
    assert np.all(np.isfinite(bar_mm_var))
    np.testing.assert_allclose(bar_mm_var, bar_pj_var, rtol=1e-12, atol=1e-12)
