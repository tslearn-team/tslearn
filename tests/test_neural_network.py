import numpy as np
import pytest
from sklearn.exceptions import ConvergenceWarning

from tslearn.neural_network import (
    TimeSeriesMLPClassifier,
    TimeSeriesMLPRegressor
)


@pytest.mark.parametrize("estimator",
                         [TimeSeriesMLPClassifier, TimeSeriesMLPRegressor])
def test_mlp_warm_start_refit(estimator):
    X = np.random.RandomState(0).randn(10, 8, 2)
    y = np.array([0, 1] * 5)
    model = estimator(warm_start=True, max_iter=2, random_state=0)

    with pytest.warns(ConvergenceWarning):
        model.fit(X, y)
        n_losses = len(model.loss_curve_)
        model.fit(X, y)

    # Training resumed from the previous solution
    assert len(model.loss_curve_) > n_losses
    assert model.n_features_in_ == 2
    assert model.predict(X).shape == (10,)


@pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")
@pytest.mark.parametrize("estimator",
                         [TimeSeriesMLPClassifier, TimeSeriesMLPRegressor])
@pytest.mark.parametrize("solver", ["adam", "lbfgs"])
def test_mlp_refit_with_other_length(estimator, solver):
    X = np.random.RandomState(0).randn(10, 8, 2)
    y = np.array([0, 1] * 5)

    model = estimator(warm_start=True, solver=solver, max_iter=2).fit(X, y)
    with pytest.raises(ValueError, match="X has 12 features"):
        model.fit(X[:, :6], y)
    assert model.n_features_in_ == 2
    assert model.predict(X).shape == (10,)

    model = estimator(solver=solver, max_iter=2).fit(X, y).fit(X[:, :6], y)
    assert model.predict(X[:, :6]).shape == (10,)


@pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")
@pytest.mark.parametrize("estimator",
                         [TimeSeriesMLPClassifier, TimeSeriesMLPRegressor])
def test_mlp_failed_refit_keeps_the_fitted_state(estimator):
    X = np.random.RandomState(0).randn(10, 8, 2)
    y = np.array([0, 1] * 5)
    model = estimator(max_iter=2).fit(X, y)

    with pytest.raises(ValueError):
        model.fit(X[:, :6], y[:-1])
    assert model.n_features_in_ == 2
    assert model.predict(X).shape == (10,)
