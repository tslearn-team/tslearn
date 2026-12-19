import numpy as np

import pytest

from sklearn.model_selection import cross_validate

from tslearn.utils import to_time_series_dataset
from tslearn.utils.utils import _to_time_series

__author__ = 'Romain Tavenard romain.tavenard[at]univ-rennes2.fr'


def test_shapelets():
    shapelets = pytest.importorskip('tslearn.shapelets', exc_type=ImportError)
    from keras.optimizers import Adam

    n, sz, d = 15, 10, 2
    rng = np.random.RandomState(0)
    time_series = rng.randn(n, sz, d)
    y = rng.randint(2, size=n)
    clf = shapelets.LearningShapelets(n_shapelets_per_size={2: 5},
                            max_iter=1,
                            verbose=0,
                            optimizer="sgd",
                            random_state=0)

    cross_validate(clf, time_series, y, cv=2)

    clf = shapelets.LearningShapelets(n_shapelets_per_size={2: 5},
                            max_iter=1,
                            verbose=0,
                            optimizer=Adam(learning_rate=.1),
                            random_state=0)
    cross_validate(clf, time_series, y, cv=2)

    model = shapelets.LearningShapelets(n_shapelets_per_size={3: 2, 4: 1}, max_iter=1)
    model.fit(time_series, y)
    for shp, shp_bis in zip(model.shapelets_,
                            model.shapelets_as_time_series_):
        np.testing.assert_allclose(shp,
                                   _to_time_series(shp_bis, remove_nans=True))
    model = shapelets.LearningShapelets(n_shapelets_per_size={4: 1, 3: 2}, max_iter=1)
    model.fit(time_series, y)
    for shp, shp_bis in zip(model.shapelets_,
                            model.shapelets_as_time_series_):
        np.testing.assert_allclose(shp,
                                   _to_time_series(shp_bis, remove_nans=True))

    # Test set_weights / get_weights
    clf = shapelets.LearningShapelets(n_shapelets_per_size={2: 5},
                            max_iter=1,
                            verbose=0,
                            random_state=0)
    clf.fit(time_series, y)
    preds_before = clf.predict_proba(time_series)
    weights = clf.get_weights()
    # Change number of iterations, then refit, then set weights
    clf.max_iter *= 2
    clf.fit(time_series, y)
    clf.set_weights(weights)
    np.testing.assert_allclose(preds_before,
                               clf.predict_proba(time_series))

    clf = shapelets.LearningShapelets(max_iter=1,
                            verbose=0,
                            random_state=0)
    clf.fit(time_series, y)
    assert clf.shapelets_.shape == (6,)
    assert clf.shapelets_as_time_series_.shape == (6, 3, 2)


@pytest.mark.parametrize(
    "y, minority_label, class_weight",
    [
        (["common"] * 6 + ["rare"] * 2, "rare", {"rare": 4}),
        (["common"] * 6 + ["rare"] * 2, "rare", "balanced"),
        ([10] * 6 + [20] * 3 + [30] * 2, 30, {30: 4}),
    ],
)
def test_shapelet_class_weight(y, minority_label, class_weight):
    shapelets = pytest.importorskip("tslearn.shapelets", exc_type=ImportError)

    # Identical series isolate the effect of the labels on the training loss.
    X = np.tile([0, 1, 2, 1, 0], (len(y), 1))
    params = dict(
        n_shapelets_per_size={3: 1},
        max_iter=1,
        random_state=0,
        scale=True,
    )
    clf = shapelets.LearningShapelets(**params).fit(X, y)
    minority_index = np.where(clf.classes_ == minority_label)[0][0]
    unweighted_probability = clf.predict_proba(X[:1])[0, minority_index]

    weighted = shapelets.LearningShapelets(class_weight=class_weight, **params)
    weighted.fit(X, y)
    weighted_probability = weighted.predict_proba(X[:1])[0, minority_index]

    assert weighted_probability > unweighted_probability


def test_shapelet_lengths():
    shapelets = pytest.importorskip('tslearn.shapelets', exc_type=ImportError)

    # Test variable-length
    y = [0, 1]
    time_series = to_time_series_dataset([[1, 2, 3, 4, 5], [3, 2, 1]])
    clf = shapelets.LearningShapelets(
        n_shapelets_per_size={3: 1},
        max_iter=1,
        verbose=0,
        random_state=0
    )
    clf.fit(time_series, y)

    weights_shapelet = [np.array([[[1], [2], [3]]])]
    clf.set_weights(weights_shapelet, layer_name="shapelets_0")
    tr = clf.transform(time_series)
    np.testing.assert_allclose(tr, np.array([[0.], [8. / 3]]))

    # too long
    for method in (clf.transform, clf.locate, clf.predict, clf.predict_proba):
        with pytest.raises(ValueError, match="Sizes in X do not match maximum allowed size"):
            method(to_time_series_dataset([1] * (time_series.shape[1] + 1)))

    # too short
    smallest_shapelet = min(clf.n_shapelets_per_size.keys())
    for method in (clf.transform, clf.locate, clf.predict, clf.predict_proba):
        with pytest.raises(ValueError, match="Sizes in X do not match maximum shapelet size"):
            method(to_time_series_dataset([1] * (smallest_shapelet -1)))

    # Test max_size to predict longer series than those passed at fit time
    clf = shapelets.LearningShapelets(
        n_shapelets_per_size={3: 1},
        max_iter=1,
        verbose=0,
        max_size=6,
        random_state=0
    )
    clf.fit(time_series[:, :-1], y)  # Fit with size 4
    weights_shapelet = [np.array([[[1], [2], [3]]])]
    clf.set_weights(weights_shapelet, layer_name="shapelets_0")
    tr = clf.transform(time_series) # Transform with size 5
    np.testing.assert_allclose(tr, np.array([[0.], [8. / 3]]))

    for method in (clf.transform, clf.locate, clf.predict, clf.predict_proba):
        with pytest.raises(ValueError, match="Sizes in X do not match maximum allowed size"):
            method(to_time_series_dataset([1] * (clf.max_size + 1)))

    smallest_shapelet = min(clf.n_shapelets_per_size.keys())
    for method in (clf.transform, clf.locate, clf.predict, clf.predict_proba):
        with pytest.raises(ValueError, match="Sizes in X do not match maximum shapelet size"):
            method(to_time_series_dataset([1] * (smallest_shapelet -1)))

    # Fit error: too long
    with pytest.raises(ValueError, match="Sizes in X do not match maximum allowed size"):
        clf.fit(to_time_series_dataset([1] * (clf.max_size + 1)), [0])
    for method in (clf.transform, clf.locate, clf.predict, clf.predict_proba):
        with pytest.raises(ValueError, match="not fitted yet"):
            method(to_time_series_dataset([1] * (clf.max_size + 1)))

    # Fit error: too short
    smallest_shapelet = min(clf.n_shapelets_per_size.keys())
    with pytest.raises(ValueError, match="Sizes in X do not match maximum shapelet size"):
        clf.fit(to_time_series_dataset([1] * (smallest_shapelet -1)), [0])
    for method in (clf.transform, clf.locate, clf.predict, clf.predict_proba):
        with pytest.raises(ValueError, match="not fitted yet"):
            method(to_time_series_dataset([1] * (clf.max_size + 1)))


def test_series_lengths():
    shapelets = pytest.importorskip('tslearn.shapelets', exc_type=ImportError)

    # Test long shapelets
    y = [0, 1]
    time_series = to_time_series_dataset([[1, 2, 3, 4, 5], [3, 2, 1]])
    clf = shapelets.LearningShapelets(n_shapelets_per_size={8: 1},
                            max_iter=1,
                            verbose=0,
                            random_state=0)
    np.testing.assert_raises(ValueError, clf.fit, time_series, y)

    # Test small max_size
    y = [0, 1]
    time_series = to_time_series_dataset([[1, 2, 3, 4, 5], [3, 2, 1]])
    clf = shapelets.LearningShapelets(n_shapelets_per_size={3: 1},
                            max_iter=1,
                            verbose=0,
                            max_size=4,
                            random_state=0)
    np.testing.assert_raises(ValueError, clf.fit, time_series, y)


def test_locate():
    shapelets = pytest.importorskip('tslearn.shapelets', exc_type=ImportError)
    from keras.backend import backend

    y = [0, 1]
    time_series = to_time_series_dataset([[1, 2, 3, 4, 5], [3, 2, 1]])
    clf = shapelets.LearningShapelets(n_shapelets_per_size={2: 1},
                            max_iter=100,
                            verbose=0,
                            random_state=0)
    clf.fit(time_series, y)
    shapelet = clf.shapelets_[0]
    if backend() == 'torch':
        import torch
        if not torch.backends.mps.is_available():
            np.testing.assert_allclose(
                shapelet,
                np.array([[2.6348903], [2.3668802]])
            )
    elif backend() == 'tensorflow':
        np.testing.assert_allclose(
            shapelet,
            np.array([[2.4961665], [2.5056334]])
        )
    elif backend() == 'jax':
        np.testing.assert_allclose(
            shapelet,
            np.array([[2.3752568], [2.6265109]])
        )

    predicted_locations = clf.locate(time_series)
    distances = []
    for time_serie in time_series:
        distances.append([
            np.linalg.norm(time_serie[i:i + len(shapelet)] - shapelet)
            for i in range(len(time_serie) - len(shapelet))
        ])
    np.testing.assert_array_equal(predicted_locations, np.nanargmin(distances, axis=1, keepdims=True))

    # Test masking in GlobalArgMinPooling
    np.testing.assert_array_equal(
        clf.locate(to_time_series_dataset([15, 14, 13])),
        np.array([[1]])
    )


def test_multivariate_shapelet_distances():
    shapelets = pytest.importorskip('tslearn.shapelets', exc_type=ImportError)

    n, sz, d, shp_sz = 4, 8, 2, 3
    rng = np.random.RandomState(0)
    time_series = rng.randn(n, sz, d)
    y = [0, 1, 0, 1]
    clf = shapelets.LearningShapelets(n_shapelets_per_size={shp_sz: 2},
                                      max_iter=1,
                                      verbose=0,
                                      random_state=0)
    clf.fit(time_series, y)

    shp = np.array([[[1., -1.], [2., -2.], [3., -3.]],
                    [[0., 5.], [0., 5.], [0., 5.]]])
    clf.set_weights([shp], layer_name="shapelets_0")
    # The first shapelet is found at position 2 in the first time series
    time_series[0, 2:2 + shp_sz] = shp[0]

    # Mean squared distances, shape (n, n_positions, n_shapelets)
    patches = np.stack(
        [time_series[:, t:t + shp_sz] for t in range(sz - shp_sz + 1)],
        axis=1
    )
    distances = np.mean(
        np.sum((patches[:, :, None] - shp[None, None]) ** 2, axis=-1),
        axis=-1
    )

    np.testing.assert_allclose(clf.transform(time_series),
                               distances.min(axis=1),
                               atol=1e-4)
    np.testing.assert_array_equal(clf.locate(time_series),
                                  distances.argmin(axis=1))
    assert clf.locate(time_series)[0, 0] == 2


@pytest.mark.parametrize("first_length, second_length", [(20, 40), (40, 20)])
def test_refit_series_length(first_length, second_length):
    shapelets = pytest.importorskip('tslearn.shapelets', exc_type=ImportError)
    clf = shapelets.LearningShapelets(
        n_shapelets_per_size={3: 1}, max_iter=1, scale=True, random_state=0
    )
    X = np.random.RandomState(0).randn(2, max(first_length, second_length), 1)
    y = [0, 1]

    clf.fit(X[:, :first_length], y)
    assert clf._X_fit_dims[1] == first_length
    assert clf.model_.inputs[0].shape == (None, first_length, 1)
    too_long = np.zeros((2, first_length + 1, 1))
    for method in (clf.transform, clf.locate, clf.predict, clf.predict_proba):
        with pytest.raises(ValueError, match="maximum allowed size"):
            method(too_long)

    clf.fit(X[:, :second_length], y)
    assert clf._X_fit_dims[1] == second_length
    assert clf.model_.inputs[0].shape == (None, second_length, 1)
    too_long = np.zeros((2, second_length + 1, 1))
    for method in (clf.transform, clf.locate, clf.predict, clf.predict_proba):
        with pytest.raises(ValueError, match="maximum allowed size"):
            method(too_long)

