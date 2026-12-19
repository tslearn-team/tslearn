import json
import tempfile
import os

import numpy

import pytest

from sklearn.exceptions import NotFittedError

import tslearn
from tslearn import hdftools
from tslearn.preprocessing import TimeSeriesScalerMeanVariance
from tslearn.neighbors import (
    KNeighborsTimeSeries,
    KNeighborsTimeSeriesClassifier,
    KNeighborsTimeSeriesRegressor
)
from tslearn.clustering import KShape, TimeSeriesKMeans, \
    KernelKMeans
from tslearn.generators import random_walks
from tslearn.piecewise import PiecewiseAggregateApproximation, \
    SymbolicAggregateApproximation, OneD_SymbolicAggregateApproximation


all_formats = ['json', 'hdf5', 'pickle']


def test_hdftools(tmp_path):
    dtypes = [int, numpy.int8, numpy.int16, numpy.int32, numpy.int64,
              float, numpy.float32, numpy.float64]

    d = {}

    for dtype in dtypes:
        name = numpy.dtype(dtype).name
        d[name] = (numpy.random.rand(100, 100) * 10).astype(dtype)

    fname = os.path.join(tmp_path, 'hdf_test.hdf5')

    hdftools.save_dict(d, filename=fname, group='data')

    d2 = hdftools.load_dict(fname, 'data')

    for k in d2.keys():
        numpy.testing.assert_equal(d[k], d2[k])


def _check_not_fitted(model):
    # not serializable if not fitted
    with tempfile.TemporaryDirectory() as tmp_dir:
        for fmt in all_formats:
            with pytest.raises(NotFittedError):
                getattr(model, "to_{}".format(fmt))(
                    os.path.join(
                        tmp_dir,
                        "{}.{}".format(model.__class__.__name__, fmt)
                    )
                )


def _check_params_predict(model, X, test_methods, check_params_fun=None,
                          formats=None, exclude_hyper_params=None, ):
    if formats is None:
        formats = all_formats

    tmp_dir = tempfile.TemporaryDirectory()

    # serialize to all all_formats
    for fmt in formats:
        getattr(model, "to_{}".format(fmt))(
            os.path.join(
                tmp_dir.name,
                "{}.{}".format(model.__class__.__name__, fmt)
            )
        )

    # loaded models should have same model params
    # and provide the same predictions
    for fmt in formats:
        sm = getattr(model, "from_{}".format(fmt))(
            os.path.join(
                tmp_dir.name,
                "{}.{}".format(model.__class__.__name__, fmt)
            )
        )

        # make sure it's restored to the same class
        assert isinstance(sm, model.__class__)

        # test that predictions/transforms etc. are the same
        for method in test_methods:
            m1 = getattr(model, method)
            m2 = getattr(sm, method)
            numpy.testing.assert_equal(m1(X), m2(X))

        model_params = model._get_model_params()
        if check_params_fun is None:
            # check that the model-params are the same
            for p in model_params.keys():
                numpy.testing.assert_equal(getattr(model, p), getattr(sm, p))
        else:
            numpy.testing.assert_equal(check_params_fun(model),
                                       check_params_fun(sm))

        # check that hyper-params are the same
        exclude_hyper_params = exclude_hyper_params or []
        hyper_params = model.get_params()
        for p in hyper_params.keys():
            if p in exclude_hyper_params:
                continue
            numpy.testing.assert_equal(getattr(model, p), getattr(sm, p))

    tmp_dir.cleanup()


def _get_random_walk():
    numpy.random.seed(0)
    # Generate a random walk time series
    n_ts, sz, d = 1, 100, 1
    dataset = random_walks(n_ts=n_ts, sz=sz, d=d)
    scaler = TimeSeriesScalerMeanVariance(mu=0., std=1.)
    return scaler.fit_transform(dataset)


@pytest.mark.parametrize(
    "kernel_params",
    [None, {"sigma": "auto"}, {"sigma": 2.0}]
)
def test_serialize_global_alignment_kernel_kmeans(kernel_params):
    n, sz, d = 15, 10, 3
    rng = numpy.random.RandomState(0)
    X = rng.randn(n, sz, d)

    gak_km = KernelKMeans(
        n_clusters=3,
        verbose=False,
        kernel_params=kernel_params,
        max_iter=5)

    _check_not_fitted(gak_km)

    gak_km.fit(X)

    _check_params_predict(gak_km, X, ['predict'])


def test_deserialize_kernel_kmeans_without_centroid_norms(tmp_path):
    # Models saved by previous versions do not store the squared norms of
    # the cluster centroids: they are computed again at load time.
    X = numpy.random.RandomState(0).randn(15, 10, 3)
    gak_km = KernelKMeans(n_clusters=3, max_iter=5, random_state=0).fit(X)

    path = os.path.join(tmp_path, "KernelKMeans.json")
    gak_km.to_json(path)
    with open(path) as f:
        model = json.load(f)
    del model["model_params"]["_centroids_sq_norm"]
    with open(path, "w") as f:
        json.dump(model, f)

    loaded = KernelKMeans.from_json(path)
    numpy.testing.assert_allclose(loaded._centroids_sq_norm,
                                  gak_km._centroids_sq_norm)
    numpy.testing.assert_array_equal(loaded.predict(X), gak_km.predict(X))


def test_serialize_timeserieskmeans():
    n, sz, d = 15, 10, 3
    rng = numpy.random.RandomState(0)
    X = rng.randn(n, sz, d)

    dba_km = TimeSeriesKMeans(n_clusters=3,
                              n_init=2,
                              metric="dtw",
                              verbose=True,
                              metric_params={"global_constraint": "sakoe_chiba",
                                             "sakoe_chiba_radius": 3},
                              max_iter_barycenter=10)

    _check_not_fitted(dba_km)

    dba_km.fit(X)

    _check_params_predict(dba_km, X, ['predict'])

    sdtw_km = TimeSeriesKMeans(n_clusters=3,
                               metric="softdtw",
                               metric_params={"gamma": .01},
                               verbose=True)

    _check_not_fitted(sdtw_km)

    sdtw_km.fit(X)

    _check_params_predict(sdtw_km, X, ['predict'])


def test_serialize_kshape():
    n, sz, d = 15, 10, 3
    rng = numpy.random.RandomState(0)
    time_series = rng.randn(n, sz, d)
    X = TimeSeriesScalerMeanVariance().fit_transform(time_series)

    ks = KShape(n_clusters=3, verbose=True)

    _check_not_fitted(ks)

    ks.fit(X)

    _check_params_predict(ks, X, ['predict'])

    seed_ixs = [rng.randint(0, X.shape[0] - 1) for i in range(3)]
    seeds = numpy.array([X[i] for i in seed_ixs])

    ks_seeded = KShape(n_clusters=3, verbose=True, init=seeds)

    _check_not_fitted(ks_seeded)

    ks_seeded.fit(X)

    _check_params_predict(ks_seeded, X, ['predict'])


@pytest.mark.parametrize("params",
    [{"metric": "euclidean"},
     {"metric": "dtw",
      "metric_params": {"global_constraint": "sakoe_chiba",
                        "sakoe_chiba_radius": 2}},
     {"metric": "softdtw",
      "metric_params": {"gamma_sdtw": 0.2}},
     {"metric": "sax",
      "metric_params": {"n_segments": 5,
                        "alphabet_size_avg" :3,
                        "scale": True}}])
def test_serialize_knn(params):
    n, sz, d = 15, 10, 3
    rng = numpy.random.RandomState(0)
    X = rng.randn(n, sz, d)
    y = rng.randint(low=0, high=3, size=n)

    n_neighbors = 3

    knn = KNeighborsTimeSeries(n_neighbors=n_neighbors, **params)

    _check_not_fitted(knn)

    knn.fit(X, y)

    _check_params_predict(knn, X, ['kneighbors'])


@pytest.mark.parametrize("params",
    [{"metric": "euclidean"},
     {"metric": "dtw",
      "metric_params": {"global_constraint": "sakoe_chiba",
                        "sakoe_chiba_radius": 2}},
     {"metric": "softdtw",
      "metric_params": {"gamma": 0.2}},
     {"metric": "sax",
      "metric_params": {"n_segments": 5,
                        "alphabet_size_avg" :3,
                        "scale": True}}])
def test_serialize_knn_classifier(params):
    n, sz, d = 15, 10, 3
    rng = numpy.random.RandomState(0)
    X = rng.randn(n, sz, d)
    y = rng.randint(low=0, high=3, size=n)

    knc = KNeighborsTimeSeriesClassifier(**params)

    _check_not_fitted(knc)

    knc.fit(X, y)

    _check_params_predict(knc, X, ['predict'])


@pytest.mark.parametrize("params",
    [{"metric": "euclidean"},
     {"metric": "dtw",
      "metric_params": {"global_constraint": "sakoe_chiba",
                        "sakoe_chiba_radius": 2}},
     {"metric": "softdtw",
      "metric_params": {"gamma": 0.2}},
     {"metric": "sax",
      "metric_params": {"n_segments": 5,
                        "alphabet_size_avg" :3,
                        "scale": True}}])
def test_serialize_knn_regressor(params):
    n, sz, d = 15, 10, 3
    rng = numpy.random.RandomState(0)
    X = rng.randn(n, sz, d)
    y = rng.randint(low=0, high=3, size=n)

    knr = KNeighborsTimeSeriesRegressor(**params)

    _check_not_fitted(knr)

    knr.fit(X, y)

    _check_params_predict(knr, X, ['predict'])


def test_serialize_paa():
    X = _get_random_walk()
    # PAA transform (and inverse transform) of the data
    n_paa_segments = 10
    paa = PiecewiseAggregateApproximation(n_segments=n_paa_segments)

    _check_not_fitted(paa)

    paa.fit(X)

    _check_params_predict(paa, X, ['transform'])


def test_serialize_sax():
    n_paa_segments = 10
    n_sax_symbols = 8
    sax = SymbolicAggregateApproximation(n_segments=n_paa_segments,
                                         alphabet_size_avg=n_sax_symbols)

    _check_not_fitted(sax)

    X = _get_random_walk()

    sax.fit(X)

    _check_params_predict(sax, X, ['transform'])


def test_serialize_1dsax():

    n_paa_segments = 10
    n_sax_symbols_avg = 8
    n_sax_symbols_slope = 8

    one_d_sax = OneD_SymbolicAggregateApproximation(
        n_segments=n_paa_segments,
        alphabet_size_avg=n_sax_symbols_avg,
        alphabet_size_slope=n_sax_symbols_slope)

    _check_not_fitted(one_d_sax)

    X = _get_random_walk()
    one_d_sax.fit(X)

    _check_params_predict(one_d_sax, X, ['transform'])


def test_serialize_shapelets():
    shapelets = pytest.importorskip('tslearn.shapelets', exc_type=ImportError)
    from keras.optimizers import Adam

    def get_model_weights(model):
        return model.model_.get_weights()

    n, sz, d = 15, 10, 3
    rng = numpy.random.RandomState(0)
    X = rng.randn(n, sz, d)

    for y in [rng.randint(low=0, high=3, size=n),
              rng.choice(["one", "two", "three"], size=n)]:

        # Test with default args
        shp = shapelets.LearningShapelets(max_iter=1)
        _check_not_fitted(shp)
        shp.fit(X, y)
        _check_params_predict(shp, X, ['predict'],
                              check_params_fun=get_model_weights,
                              formats=["json", "pickle"])

        # Tests args with types differing from default
        shp = shapelets.LearningShapelets(
            n_shapelets_per_size={2: 2},
            optimizer=Adam(0.01),
            max_iter=1,
            max_size=10,
            random_state=42
        )
        _check_not_fitted(shp)
        shp.fit(X, y)
        _check_params_predict(
            shp,
            X,
            ['predict'],
            check_params_fun=get_model_weights,
            formats=["json", "pickle"],
            exclude_hyper_params=["optimizer"]
        )

        # HDF5 serialization not supported
        with pytest.raises(NotImplementedError):
            _check_params_predict(shp, X, ['predict'],
                                  check_params_fun=get_model_weights,
                                  formats=["hdf5"])


@pytest.mark.parametrize(
    "model_class",
    [tslearn.preprocessing.TimeSeriesImputer,
     tslearn.preprocessing.TimeSeriesScalerMeanVariance,
     tslearn.preprocessing.TimeSeriesScalerMinMax,
     tslearn.preprocessing.TimeSeriesResampler,
     tslearn.preprocessing.TimeSeriesFeatureSynchronizer]
)
def test_serialize_preprocessing(model_class):
    model = model_class()
    _check_not_fitted(model)

    X = _get_random_walk()
    model.fit(X)

    _check_params_predict(model, X, ['transform'])


def test_serialize_matrix_profile():
    n, sz, d = 15, 10, 1
    rng = numpy.random.RandomState(0)
    X = rng.randn(n, sz, d)

    estimator = tslearn.matrix_profile.MatrixProfile()
    _check_not_fitted(estimator)
    estimator.fit(X)
    _check_params_predict(estimator, X, ["transform"])
