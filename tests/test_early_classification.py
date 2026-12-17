import numpy as np

import pytest

from sklearn.base import BaseEstimator, ClassifierMixin

from tslearn.early_classification import NonMyopicEarlyClassifier
from tslearn.neighbors import KNeighborsTimeSeriesClassifier
from tslearn.utils import to_time_series_dataset


def test_NonMyopicEarlyClassifier():

    dataset = to_time_series_dataset(
        [
            [1, 2, 3, 4, 5, 6],
            [1, 2, 3, 4, 5, 6],
            [1, 2, 3, 4, 5, 6],
            [1, 2, 3, 3, 2, 1],
            [1, 2, 3, 3, 2, 1],
            [1, 2, 3, 3, 2, 1],
            [3, 2, 1, 1, 2, 3],
            [3, 2, 1, 1, 2, 3],
        ]
    )

    y = [0, 0, 0, 1, 1, 1, 0, 0]
    model = NonMyopicEarlyClassifier(
        n_clusters=3,
        base_classifier=KNeighborsTimeSeriesClassifier(
            n_neighbors=1, metric="euclidean"
        ),
        min_t=2,
        lamb=1000.0,
        cost_time_parameter=0.1,
        random_state=0,
    )
    assert model.classes_ is None
    model.fit(dataset, y)
    np.testing.assert_almost_equal(model.early_classification_cost(dataset, y), 0.35)

    # Fewer timestamps than min_ts
    pred, delays = model.early_predict(dataset[:, :1])
    np.testing.assert_array_equal(pred, np.array([np.nan] * 8))
    np.testing.assert_array_equal(delays, np.array([np.nan] * 8))

    pred, delays = model.early_predict(dataset[:, :3])
    np.testing.assert_array_equal(pred, np.array([0, 0, 0, 0, 0, 0, 0, 0]))
    np.testing.assert_array_equal(delays, np.array([1, 1, 1, 1, 1, 1, 0, 0]))

    pred, delays = model.early_predict_proba(dataset[:, :3])
    np.testing.assert_array_equal(
        pred,
        np.array([[1.0, 0.0],
                  [1.0, 0.0],
                  [1.0, 0.0],
                  [1.0, 0.0],
                  [1.0, 0.0],
                  [1.0, 0.0],
                  [1.0, 0.0],
                  [1.0, 0.0]])
    )
    np.testing.assert_array_equal(delays, np.array([1, 1, 1, 1, 1, 1, 0, 0]))

    # More timestamps than trained dataset
    data = to_time_series_dataset([[1, 2, 3, 3, 2, 1, 1, 2, 3]])
    with pytest.raises(ValueError):
        model.early_predict(data)

    data = to_time_series_dataset([[1, 2, 3, 3, 2, 1]])
    gen = model.get_early_predict_generator()
    expected_preds = np.array([[np.nan], [0], [0], [1], [1], [1]])
    expected_delays = np.array([[np.nan], [2], [1], [0], [0], [0], [0]])
    for i in range(data.shape[1]):
        pred, delay = gen.send(data[:, i:i+1, :])
        np.testing.assert_array_equal(pred, expected_preds[i])
        np.testing.assert_array_equal(delay, expected_delays[i])

    data = to_time_series_dataset([[1, 2, 3, 3, 2, 1]])
    gen = model.get_early_predict_proba_generator()
    expected_preds = np.array([
        [[np.nan, np.nan]],
        [[1.0, 0.0]],
        [[1.0, 0.0]],
        [[0.0, 1.0]],
        [[0.0, 1.0]],
        [[0.0, 1.0]]
    ])
    expected_delays = np.array([[np.nan], [2], [1], [0], [0], [0], [0]])
    for i in range(data.shape[1]):
        pred, delay = gen.send(data[:, i:i+1, :])
        np.testing.assert_array_equal(pred, expected_preds[i])
        np.testing.assert_array_equal(delay, expected_delays[i])

    # Check unproperly formatted generator input
    with pytest.warns(RuntimeWarning):
        gen.send(1)

    # Check iteration raises after n_samples + 1
    with pytest.raises(ValueError):
        gen.send([[[1]]])


def test_early_probabilities_with_held_out_classes():
    # The internal split is stratified by cluster, not by label. With one
    # label per series, some classes are necessarily absent from training.
    X = np.arange(24, dtype=float).reshape(8, 3, 1)
    y = np.array(list("hgfedcba"))
    model = NonMyopicEarlyClassifier(
        n_clusters=1, min_t=2, random_state=0
    ).fit(X, y)

    labels = np.unique(y)
    np.testing.assert_array_equal(model.classes_, labels)
    # The default one-neighbor classifier assigns all mass to its prediction.
    expected = (model.predict(X)[:, None] == labels)
    np.testing.assert_array_equal(model.predict_proba(X), expected)

    prefix = X[:, :2]
    early_labels, _ = model.early_predict(prefix)
    probas, _ = model.early_predict_proba(prefix)
    np.testing.assert_array_equal(probas, early_labels[:, None] == labels)

    # Only one series has reached min_t. Both rows need the same class axis.
    gen = model.get_early_predict_proba_generator(n_ts=2)
    batch = prefix[:2].copy()
    batch[1, 1] = np.nan
    streamed, delays = gen.send(batch)
    np.testing.assert_array_equal(streamed[0], probas[0])
    assert np.isnan(streamed[1]).all()
    assert np.isnan(delays[1])


def test_early_probabilities_preserve_neighbor_weights():
    X = np.arange(24, dtype=float).reshape(8, 3, 1)
    y = np.arange(10, 90, 10)
    model = NonMyopicEarlyClassifier(
        n_clusters=1,
        min_t=2,
        random_state=0,
        base_classifier=KNeighborsTimeSeriesClassifier(
            n_neighbors=3, metric="euclidean", weights="distance"
        ),
    ).fit(X, y)

    # Offset the queries to avoid exact matches with any training series.
    prefix = X[:, :2] + 0.5
    clf = model.classifiers_[2]
    labels = np.unique(y)
    expected = np.zeros((len(prefix), len(labels)))
    expected[:, np.isin(labels, clf.classes_)] = clf.predict_proba(prefix)
    probas, _ = model.early_predict_proba(prefix)
    np.testing.assert_allclose(probas, expected)


class _AlwaysOneClassifier(ClassifierMixin, BaseEstimator):
    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        return self

    def predict(self, X):
        return np.ones(len(X), dtype=int)


def test_NonMyopicEarlyClassifier_misclassification_probabilities():
    # pyhatyck_[t, k, y, y_hat] is P(y_hat | y, c_k) for y != y_hat, so it
    # must be normalized over the predicted classes for each true class.
    dataset = to_time_series_dataset(
        [
            [1, 2, 3, 4, 5, 6],
            [1, 2, 3, 4, 5, 6],
            [1, 2, 3, 4, 5, 6],
            [1, 2, 3, 3, 2, 1],
            [1, 2, 3, 3, 2, 1],
            [1, 2, 3, 3, 2, 1],
            [3, 2, 1, 1, 2, 3],
            [3, 2, 1, 1, 2, 3],
        ]
    )
    y = [0, 0, 0, 1, 1, 1, 0, 0]
    # This classifier predicts class 1 for every series: class 0 series are
    # always misclassified and class 1 series never are.
    model = NonMyopicEarlyClassifier(
        n_clusters=1,
        base_classifier=_AlwaysOneClassifier(),
        random_state=0,
    ).fit(dataset, y)
    np.testing.assert_allclose(model.pyhatyck_[:, 0, 0, 1], 1.0)
    np.testing.assert_allclose(model.pyhatyck_[:, 0, 1], 0.0)


def test_NonMyopicEarlyClassifier_common_start():
    # All series (hence all cluster centers) share the same first
    # timestamps: no cluster should be preferred instead of producing NaN
    # cluster probabilities, which made predictions occur at min_t.
    dataset = to_time_series_dataset(
        [
            [0, 1, 2, 3, 4, 5],
            [0, 1, 2, 3, 4, 5],
            [0, 1, 2, 3, 4, 5],
            [0, 1, 2, 2, 1, 0],
            [0, 1, 2, 2, 1, 0],
            [0, 1, 2, 2, 1, 0],
            [0, -1, -2, -2, -1, 0],
            [0, -1, -2, -2, -1, 0],
        ]
    )
    y = [0, 0, 0, 1, 1, 1, 0, 0]
    model = NonMyopicEarlyClassifier(
        n_clusters=3,
        lamb=1000.0,
        cost_time_parameter=0.1,
        random_state=0,
    ).fit(dataset, y)

    np.testing.assert_allclose(
        model.get_cluster_probas(dataset[0, :1]), np.full(3, 1.0 / 3)
    )
    assert np.all(np.isfinite(model._expected_costs(dataset[0, :1])))

    preds, pred_times = model.predict_class_and_earliness(dataset)
    np.testing.assert_array_equal(preds, y)
    np.testing.assert_array_equal(pred_times, [4, 4, 4, 4, 4, 4, 2, 2])
