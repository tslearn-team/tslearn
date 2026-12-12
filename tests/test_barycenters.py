import numpy as np
import pytest

import pytest

import tslearn.barycenters
from tslearn.utils import to_time_series, to_time_series_dataset


__author__ = 'Romain Tavenard romain.tavenard[at]univ-rennes2.fr'



def test_set_weights():
    w = tslearn.barycenters._set_weights(None, 3)
    np.testing.assert_allclose(w, np.ones((3, )))

    w = tslearn.barycenters._set_weights([.5, .25, .25], 3)
    np.testing.assert_allclose(w, [.5, .25, .25])

    w = tslearn.barycenters._set_weights([.5, .25, .25], 2)
    np.testing.assert_allclose(w, np.ones((2, )))


def test_euclidean_barycenter():
    n, sz, d = 15, 10, 3
    rng = np.random.RandomState(0)
    time_series = rng.randn(n, sz, d)
    bar = tslearn.barycenters.euclidean_barycenter(time_series)
    np.testing.assert_allclose(bar, time_series.mean(axis=0))

    weights = rng.rand(n, )
    weights /= np.sum(weights)
    bar = tslearn.barycenters.euclidean_barycenter(time_series,
                                                   weights=weights)
    np.testing.assert_allclose(bar, np.average(time_series,
                                               axis=0, weights=weights))


def test_dba():
    n, sz, d = 15, 10, 3
    rng = np.random.RandomState(0)
    time_series = rng.randn(n, sz, d)

    # Equal length, 0 iterations -> Euclidean
    euc_bar = tslearn.barycenters.euclidean_barycenter(time_series)
    dba_bar = tslearn.barycenters.dtw_barycenter_averaging_petitjean(
        time_series,
        max_iter=0)
    np.testing.assert_allclose(euc_bar, dba_bar)

    # Equal length, >0 iterations
    dba_bar = tslearn.barycenters.dtw_barycenter_averaging_petitjean(
        time_series,
        max_iter=5)
    ref = np.array([[0.33447722, 0.0418787, -0.03953774],
                    [-0.75757987, -0.26841384, -0.22418874],
                    [-0.0473153, 0.41030073, 0.06069343],
                    [0.36250957, -0.79033572, 0.02300398],
                    [0.02783764, -0.05039364, -0.79595523],
                    [0.38139685, 0.37661911, 0.09506468],
                    [0.48628337, 0.17192078, -1.16404917],
                    [-0.40263459, 0.59364783, -0.6843561],
                    [0.67493146, -0.37714421, 0.16604165],
                    [-0.32249566, 0.09109832, 0.55489214]])
    np.testing.assert_allclose(dba_bar, ref, atol=1e-6)

    # With n_jobs
    dba_bar = tslearn.barycenters.dtw_barycenter_averaging_petitjean(
        time_series,
        max_iter=5,
        n_jobs=-1
    )
    np.testing.assert_allclose(dba_bar, ref, atol=1e-6)

    dba_bar_mm = tslearn.barycenters.dtw_barycenter_averaging(
        time_series,
        max_iter=5)
    np.testing.assert_allclose(dba_bar, dba_bar_mm)

    # With n_jobs
    dba_bar_mm = tslearn.barycenters.dtw_barycenter_averaging(
        time_series,
        max_iter=5,
        n_jobs=-1
    )
    np.testing.assert_allclose(dba_bar, dba_bar_mm)

    weights = rng.rand(n)
    dba_bar = tslearn.barycenters.dtw_barycenter_averaging_petitjean(
        time_series,
        weights=weights,
        max_iter=5)
    dba_bar_mm = tslearn.barycenters.dtw_barycenter_averaging(
        time_series,
        weights=weights,
        max_iter=5)
    np.testing.assert_allclose(dba_bar, dba_bar_mm)

    # With an init of different size
    init_barycenter = rng.randn(sz-1, d)
    ref = np.array([[0.421127, 0.054492, -0.124027],
                    [-0.498396, -0.200649, 0.029864],
                    [0.431492, -0.397721, -0.585897],
                    [-0.906793, 0.021529, -0.514742],
                    [0.629140, -0.152363, -0.434802],
                    [0.609915, 0.348230, 0.447403],
                    [-0.041696, 0.760246, -0.361783],
                    [-0.042272, -0.642698, -0.662480],
                    [0.261962, 0.111322, 0.389292]])
    dba_bar = tslearn.barycenters.dtw_barycenter_averaging_petitjean(
        time_series,
        init_barycenter=init_barycenter,
        max_iter=5,
        verbose=1
    )
    dba_bar_mm = tslearn.barycenters.dtw_barycenter_averaging(
        time_series,
        init_barycenter=init_barycenter,
        max_iter=5,
        verbose=1
    )
    np.testing.assert_allclose(dba_bar, ref, atol=1e-6)
    np.testing.assert_allclose(dba_bar_mm, ref, atol=1e-6)

    # Subgradient averaging, 0 iter -> init
    init_barycenter = [0]
    np.testing.assert_array_equal(
        tslearn.barycenters.dtw_barycenter_averaging_subgradient(
            time_series,
            init_barycenter=init_barycenter,
            max_iter=0
        ),
        to_time_series(init_barycenter)
    )

    # Subgradient averaging with a single input returns it
    time_series = rng.randn(1, sz, d)
    np.testing.assert_array_equal(
        tslearn.barycenters.dtw_barycenter_averaging_subgradient(
            time_series
        ),
        time_series.reshape(sz, d)
    )


@pytest.mark.parametrize(
    'metric_params',
    [{"global_constraint": "sakoe_chiba",
      "sakoe_chiba_radius": 0,},
     {"sakoe_chiba_radius": 0}
    ]
)
def test_dba_global_constraint(metric_params):
    x = np.array([
        [[0.], [0.], [0.], [1.], [0.]],
        [[0.], [1.], [0.], [0.], [0.]],
    ])
    actual = tslearn.barycenters.dtw_barycenter_averaging_petitjean(
        x,
        init_barycenter=x[0],
        metric_params=metric_params,
    )
    np.testing.assert_allclose(actual, x.mean(axis=0))
    actual = tslearn.barycenters.dtw_barycenter_averaging(
        x,
        init_barycenter=x[0],
        metric_params=metric_params
    )
    np.testing.assert_allclose(actual, x.mean(axis=0))
    actual = tslearn.barycenters.dtw_barycenter_averaging_subgradient(
        x,
        init_barycenter=x[0],
        metric_params=metric_params,
        initial_step_size=0.25,
        final_step_size=0.25,
        random_state=1
    )
    np.testing.assert_allclose(actual, x.mean(axis=0))
    actual = tslearn.barycenters.dtw_barycenter_averaging_petitjean(
        x,
        init_barycenter=x[0],
        metric_params=metric_params,
    )
    np.testing.assert_allclose(actual, x.mean(axis=0))
    actual = tslearn.barycenters.dtw_barycenter_averaging(
        x,
        init_barycenter=x[0],
        metric_params=metric_params,
    )
    np.testing.assert_allclose(actual, x.mean(axis=0))
    actual = tslearn.barycenters.dtw_barycenter_averaging_subgradient(
        x,
        init_barycenter=x[0],
        metric_params=metric_params,
        initial_step_size=0.25,
        final_step_size=0.25,
        random_state=1
    )
    np.testing.assert_allclose(actual, x.mean(axis=0))


@pytest.mark.parametrize(
    "dba_function",
    [
        tslearn.barycenters.dtw_barycenter_averaging,
        tslearn.barycenters.dtw_barycenter_averaging_petitjean,
        tslearn.barycenters.dtw_barycenter_averaging_subgradient,
    ]
)
def test_dba_init_barycenter_padded_with_nans(dba_function):
    # A series taken from a variable length dataset is padded with NaNs: the
    # padding is not part of the initial barycenter
    rng = np.random.RandomState(1)
    time_series = to_time_series_dataset(
        [rng.randn(sz, 1) + 5 for sz in (11, 6, 9, 11, 7, 11)]
    )
    padded_init = time_series[1]
    assert padded_init.shape[0] == 11 and np.isnan(padded_init[-1]).all()
    init = padded_init[:6]

    kwargs = {"max_iter": 5}
    if dba_function.__name__.endswith("subgradient"):
        kwargs["random_state"] = 0

    expected = dba_function(time_series, init_barycenter=init, **kwargs)
    actual = dba_function(time_series, init_barycenter=padded_init, **kwargs)
    assert actual.shape == (6, 1)
    np.testing.assert_allclose(actual, expected)


def test_dba_init_barycenter_list():
    time_series = [[1, 2, 3, 4], [1, 2, 4, 5]]
    init = [[1.], [2.], [3.], [4.]]
    actual = tslearn.barycenters.dtw_barycenter_averaging(
        time_series, init_barycenter=init
    )
    expected = tslearn.barycenters.dtw_barycenter_averaging(
        time_series, init_barycenter=np.array(init)
    )
    np.testing.assert_allclose(actual, expected)


def test_dba_subgradient_weights():
    # Two groups of series around 0 and around 1: the weighted barycenter
    # should move towards the group with the larger weights, as with
    # dtw_barycenter_averaging
    rng = np.random.RandomState(0)
    time_series = np.concatenate(
        [np.zeros((3, 10, 1)), np.ones((3, 10, 1))]
    ) + rng.normal(0, 0.01, (6, 10, 1))
    for weights in ([10, 10, 10, 1, 1, 1], [1, 1, 1, 10, 10, 10]):
        weights = np.array(weights, dtype=float)
        bar = tslearn.barycenters.dtw_barycenter_averaging_subgradient(
            time_series, weights=weights, max_iter=50, random_state=0
        )
        bar_mm = tslearn.barycenters.dtw_barycenter_averaging(
            time_series, weights=weights, max_iter=50
        )
        np.testing.assert_allclose(bar.mean(), bar_mm.mean(), atol=0.05)

    # A zero weight does not make the barycenter NaN
    bar = tslearn.barycenters.dtw_barycenter_averaging_subgradient(
        time_series, weights=np.array([1, 0, 1, 1, 1, 1.]), random_state=0,
        verbose=True
    )
    assert np.all(np.isfinite(bar))


def test_dba_subgradient_returns_best_barycenter():
    # With a large, barely-decreasing step size the subgradient cost becomes
    # non-monotonic: it reaches a good barycenter and then the later iterations
    # diverge. Since the best barycenter is from before the divergence, running
    # more (diverging) iterations must not change the returned barycenter.
    # Comparing two runs on the same machine avoids any platform-dependent
    # floating-point differences in the exact barycenter.
    rng = np.random.RandomState(1)
    time_series = rng.randn(8, 20, 1)
    kwargs = dict(initial_step_size=1.0, final_step_size=0.9, tol=0,
                  random_state=1)
    bar_short = tslearn.barycenters.dtw_barycenter_averaging_subgradient(
        time_series, max_iter=60, **kwargs
    )
    bar_long = tslearn.barycenters.dtw_barycenter_averaging_subgradient(
        time_series, max_iter=80, **kwargs
    )
    np.testing.assert_allclose(bar_short, bar_long)


def test_softdtw_barycenter():
    n, sz, d = 15, 10, 3
    rng = np.random.RandomState(0)
    time_series = rng.randn(n, sz, d)

    # Equal length, 0 iterations -> Euclidean
    euc_bar = tslearn.barycenters.euclidean_barycenter(time_series)
    sdtw_bar = tslearn.barycenters.softdtw_barycenter(time_series, max_iter=0)
    np.testing.assert_allclose(euc_bar, sdtw_bar)

    # gamma == 0 -> dba
    dtw_bar = tslearn.barycenters.dtw_barycenter_averaging_petitjean(time_series, max_iter=5)
    sdtw_bar = tslearn.barycenters.softdtw_barycenter(time_series, gamma=0, max_iter=5)
    np.testing.assert_allclose(sdtw_bar, dtw_bar)

    # Equal length, >0 iterations
    sdtw_bar = tslearn.barycenters.softdtw_barycenter(time_series, max_iter=5)
    ref = np.array([[0.28049395, -0.01190817, -0.06228361],
                    [-0.67097059, -0.10737132, -0.33867808],
                    [0.29380813, 0.0474172, 0.32718516],
                    [0.14438242, -0.56877605, -0.14563386],
                    [0.15620728, -0.04473494, -0.63912905],
                    [0.35989018, 0.42118863, -0.2127066],
                    [0.16831249, 0.65420655, -0.53587191],
                    [-0.20737107, 0.15301328, -0.74052802],
                    [0.53149515, -0.24839857, -0.03430969],
                    [-0.17690603, 0.07217633, 0.58071408]])
    np.testing.assert_allclose(sdtw_bar, ref, atol=1e-6)

    # N_jobs
    sdtw_bar = tslearn.barycenters.softdtw_barycenter(time_series, max_iter=5, n_jobs=-1)
    np.testing.assert_allclose(sdtw_bar, ref, atol=1e-6)

    # Variable length
    time_series[-1, -2:, :] = np.nan
    sdtw_bar = tslearn.barycenters.softdtw_barycenter(time_series, max_iter=5)
    assert sdtw_bar.shape == (sz, d)


@pytest.mark.parametrize(
    "time_series",
    [
        np.array([[[1 + 2j], [3 + 4j]], [[2 + 5j], [4 + 7j]]]),
        np.array([[[1 + 0j], [3 + 0j]], [[2 + 0j], [4 + 0j]]]),
        [[[1 + 2j], [3 + 4j]], [[2 + 5j], [4 + 7j]]],
    ],
    ids=["array", "zero-imag-array", "list"],
)
@pytest.mark.parametrize("max_iter", [0, 1])
def test_softdtw_barycenter_rejects_complex_input(time_series, max_iter):
    with pytest.raises(ValueError, match="Complex-valued"):
        tslearn.barycenters.softdtw_barycenter(time_series, max_iter=max_iter)


@pytest.mark.parametrize(
    "init",
    [
        np.array([[1 + 2j], [3 + 4j]]),
        np.array([[1 + 0j], [3 + 0j]]),
        [[1 + 2j], [3 + 4j]],
    ],
    ids=["array", "zero-imag-array", "list"],
)
@pytest.mark.parametrize("max_iter", [0, 1])
def test_softdtw_barycenter_rejects_complex_init(init, max_iter):
    time_series = np.array([[[1.], [3.]], [[2.], [4.]]])
    with pytest.raises(ValueError, match="Complex-valued"):
        tslearn.barycenters.softdtw_barycenter(
            time_series, init=init, max_iter=max_iter
        )


def test_softdtw_barycenter_preserves_real_ragged_input():
    time_series = [[0., 1.], [0., 1., 2.]]
    barycenter = tslearn.barycenters.softdtw_barycenter(
        time_series, max_iter=0
    )
    np.testing.assert_allclose(barycenter, [[0.], [0.75], [1.5]])


def test_softdtw_barycenter_rejects_complex_object_array():
    time_series = np.empty(2, dtype=object)
    time_series[:] = [
        np.array([[1 + 2j], [3 + 4j]]),
        np.array([[2 + 5j], [4 + 7j]]),
    ]

    with pytest.raises(ValueError, match="Complex-valued"):
        tslearn.barycenters.softdtw_barycenter(time_series, max_iter=0)


def test_softdtw_barycenter_accepts_real_ragged_object_array():
    time_series = np.empty(2, dtype=object)
    time_series[:] = [np.array([0., 1.]), np.array([0., 1., 2.])]

    barycenter = tslearn.barycenters.softdtw_barycenter(
        time_series, max_iter=0
    )
    np.testing.assert_allclose(barycenter, [[0.], [0.75], [1.5]])


def test_softdtw_barycenter_rejects_complex_torch_input_and_init():
    torch = pytest.importorskip("torch")
    time_series = torch.tensor([[[1.], [3.]], [[2.], [4.]]])

    with pytest.raises(ValueError, match="Complex-valued"):
        tslearn.barycenters.softdtw_barycenter(
            time_series.to(torch.complex64), max_iter=0
        )

    with pytest.raises(ValueError, match="Complex-valued"):
        tslearn.barycenters.softdtw_barycenter(
            time_series,
            init=torch.tensor([[1 + 0j], [3 + 0j]]),
            max_iter=0,
        )


def test_softdtw_barycenter_accepts_real_torch_input_and_init():
    torch = pytest.importorskip("torch")
    time_series = torch.tensor([[[1.], [3.]], [[2.], [4.]]])
    init = torch.tensor([[1.], [3.]])

    barycenter = tslearn.barycenters.softdtw_barycenter(
        time_series, init=init, max_iter=0
    )
    torch.testing.assert_close(barycenter, init)
