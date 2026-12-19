# Changelog
All notable changes to this project will be documented in this file.

The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Changelogs for this project are recorded in this file since v0.2.0.

## [Towards v0.12.0]

### Fixed

* `TimeSeriesKMeans` with `metric="softdtw"` no longer squares Soft-DTW values to compute `inertia_`.
  Soft-DTW can be negative, so squaring it made `n_init` keep the
  restart whose Soft-DTW cost was closest to zero instead of the lowest one. ([#884](https://github.com/tslearn-team/tslearn/issues/884))
* `KernelKMeans` now assigns each time series to the closest cluster centroid in the kernel
  feature space, as in kernel k-means. The squared distance ignored the squared norm of the
  centroid and assumed `k(x, x) = 1`. With `kernel="linear"`, two well separated groups were
  therefore not recovered. With normalized kernels such as `"gak"` or `"rbf"`, `inertia_` was
  overestimated and some time series were assigned to a farther centroid.
* `TimeSeriesKMeans` with `metric="dtw"` now passes `max_iter_barycenter` to DBA. Before,
  DBA always ran its default of 30 iterations, so the documented default of 100 and any
  value set by the user were ignored. ([#876](https://github.com/tslearn-team/tslearn/issues/876))
* `LearningShapelets` now computes the squared distance between a time series patch and
  a shapelet with more than one feature. The shapelet weights were flattened in a different
  order than the patches, so on multivariate time series `transform`, `locate`, `predict`
  and the training loss used a value that is not the distance to `shapelets_`. ([#874](https://github.com/tslearn-team/tslearn/issues/874))
  Univariate models are unchanged. Multivariate models fitted before this fix should be refitted.
* `KShape.fit` now accepts integer arrays as initial cluster centers. Previously,
  passing the same centers as integers instead of floats raised a Numba typing error. ([#898](https://github.com/tslearn-team/tslearn/issues/898))
* `LearningShapelets` now properly recomputes the maximum size for time series based on the training data
  on refit when the explicit parameter is not set. ([#877](https://github.com/tslearn-team/tslearn/issues/877))

## [v0.11.0]

### Fixed

* `TimeSeriesDBSCAN.components_` now preserves its three-dimensional shape when
  fitting finds no core samples. ([#861](https://github.com/tslearn-team/tslearn/issues/861))
* `PiecewiseAggregateApproximation`, `SymbolicAggregateApproximation` and
  `OneD_SymbolicAggregateApproximation` now use every time step when the length of a series
  is not a multiple of `n_segments`. Segment lengths differ by at most one. Before, the last
  `sz % n_segments` time steps were ignored, `inverse_transform` left them empty, and
  `distance_paa` could exceed the Euclidean distance it is meant to lower bound.
* `TimeSeriesSVC` and `TimeSeriesSVR` with `gamma="auto"` now properly delegate gamma computation to scikit-learn
  for kernels other than`"gak"` (such as `"rbf"`, `"poly"` and `"sigmoid"`) rather that using GAK bandwidth
  heuristic. ([#826](https://github.com/tslearn-team/tslearn/issues/826))
* Fix lcss with itakura constraint ([#843](https://github.com/tslearn-team/tslearn/issues/843))
* `KShape._shape_extraction` now checks eigenvector sign per feature instead of broadcasting across all features on multivariate time series.
* Consistent early checking of datasets feature size added in `cdist_dtw`, `cdist_soft_dtw`, `cdist_soft_dtw_normalized`, `cdist_gak` and `cdist_frechet`([#834](https://github.com/tslearn-team/tslearn/issues/834))
* `dtw_barycenter_averaging` no longer returns `NaN` rows, `None` or a barycenter of the wrong size when `init_barycenter` is a series padded with `NaN`
  (for instance a series of a variable length dataset): the padding is now ignored, as in `dtw_barycenter_averaging_subgradient`.
  `init_barycenter` can also be given as a nested list.
* Inertia of `TimeSeriesKMeans` now properly reflects the final centroid updates ([#832](https://github.com/tslearn-team/tslearn/issues/832))
* `UCR_UEA_datasets.load_dataset` no longer raises `PermissionError` on macOS and Windows when
  the dataset folder already exists (for instance with `use_cache=False` or after a failed download).
* `VARIMA` and `AutoVARIMA` now preserve the residual history of shorter series
  when forecasting a batch of unequal-length time series.
* Preserve autograd for custom distances in `SoftDTWLossPyTorch` by avoiding
  in-place edits of their pairwise distance matrices.
* `NonMyopicEarlyClassifier.get_cluster_probas` now returns uniform cluster probabilities, instead of `NaN`,
  when the incoming time series is at distance 0 from every cluster center
  (for instance when all training series start with the same values). 
  The `NaN` expected costs previously made `predict`, `predict_proba` and `early_predict` decide
  at the earliest possible time. ([#781](https://github.com/tslearn-team/tslearn/issues/781))
* `dtw_barycenter_averaging_subgradient` now returns the best (lowest-cost) barycenter found
  across iterations instead of the one from the last iteration. The best barycenter was kept by
  reference and overwritten by later in-place updates, so a non-monotonic run (e.g. with a large
  step size) could return a much worse result.
* Preserve float64 precision of costs and gradients in `SoftDTWLossPyTorch`.
* BDA computation methods now take into account explicit global constraint during centroid updates ([#803](https://github.com/tslearn-team/tslearn/issues/803))
* `MatrixProfile` with the default `implementation="numpy"` no longer returns an all-`NaN` profile
  for a time series that contains `NaN` values, such as the padding of a shorter series in a variable
  length dataset. Subsequences containing `NaN` are now treated as infinitely far away, as with
  `implementation="stump"`, so the rest of the profile matches the one of the unpadded series.
  ([#753](https://github.com/tslearn-team/tslearn/issues/753))
* `KShape` and `TimeSeriesKMeans` no longer keep the `labels_` and `cluster_centers_` of a failed attempt when every initialization leads to an empty cluster. The model is now left unfitted (these attributes are `None`, `predict` and `transform` raise `NotFittedError`) and a `ConvergenceWarning` is emitted. ([#740](https://github.com/tslearn-team/tslearn/issues/740))
* `KernelKMeans` no longer keeps the `labels_` of a failed attempt when every initialization leads to an empty cluster. The model is now left unfitted (`labels_` is `None` and `predict` raises `NotFittedError`) and a `ConvergenceWarning` is emitted. ([#788](https://github.com/tslearn-team/tslearn/issues/788))
* `KShape.fit` now z-normalizes its input, as `predict` already did, so `labels_` matches `predict`
  on the training data when that data was not z-normalized beforehand ([#806](https://github.com/tslearn-team/tslearn/issues/806))
* `cdist_soft_dtw` and `cdist_soft_dtw_normalized` with `gamma=0` now return squared DTW
  costs, as documented and as `soft_dtw` does, instead of unsquared DTW distances.
  `KNeighborsTimeSeries` and `TimeSeriesKMeans` with `metric="softdtw"` and `gamma=0`
  now also use squared DTW costs.

### Deprecated

* The `NonInvasiveFatalECGThorax1` and `NonInvasiveFatalECGThorax2` dataset names of
  `UCR_UEA_datasets` are deprecated in favor of `NonInvasiveFetalECGThorax1` and
  `NonInvasiveFetalECGThorax2`, the names used by the archive. `list_univariate_datasets`
  now lists the latter.
* `TimeSeriesSVC` probability parameter is deprecated to follow scikit-learn 1.9. 

### Removed

* Support for sklearn version 1.5 is dropped
* Support for sklearn version 1.6 is dropped
* Support for Python versions 3.10 is dropped

## [v0.10.0]

### Added

* New `tslearn.foundation` module to re-use pre-trained time series models, such as
  the ones published on the Hugging Face Hub, behind the usual tslearn API. It provides
  `ZeroShotForecaster`, `LinearProbeForecaster` and the underlying
  `TimeSeriesFoundationEmbedder` feature extractor, which allows one to choose
  the probed layer, the tokens taken into account and the pooling applied to their
  representations. With `pooling=None`, the latter acts as a time series to time series
  transform, returning one representation per token, and being a regular scikit-learn
  transformer, it composes with a `sklearn.pipeline.Pipeline` for tasks such as linear
  probing for classification. Requires PyTorch.
* soft-dtw related tools now support Itakura and Sakoe-Chiba global constraints. ([#189](https://github.com/tslearn-team/tslearn/issues/189))
* Multithreading support added to `cdist_soft_dtw` and `softdtw_barycenter`. ([#310](https://github.com/tslearn-team/tslearn/issues/310)) 
* `TimeSeriesScalerMinMax` and `TimeSeriesScalerMeanVariance` now offer an inverse_transform method 
to reverse the normalization. ([#697](https://github.com/tslearn-team/tslearn/issues/697))
* `tslearn.forecasting.ScaledForecastingPipeline` wraps a forecaster so that it is fitted on scaled data and 
its predictions are un-scaled back, using any `tslearn.preprocessing` scaler. ([#708](https://github.com/tslearn-team/tslearn/issues/708))
* Added `tslearn.clustering.silhouette_samples` to compute per-sample silhouette coefficients with time-series metrics. ([#451](https://github.com/tslearn-team/tslearn/issues/451))
* `SymbolicAggregateApproximation` and `OneD_SymbolicAggregateApproximation` can now handle variable lengths

### Removed

* Support for sklearn version 1.4 is dropped

### Changed

* soft-dtw API is now consistent with other metrics regarding parameters names and backend management.
* `tslearn` classes and functions can be used with top level import.  

### Fixed

* Correct the discrete segment center in 1d-SAX distances, preserving the
  representative average when the slope is nonzero.
* `mase` now scales each feature by its own in-sample naive forecast error, so that `multioutput="uniform_average"` and array-like `multioutput` aggregate the per-feature values returned with `multioutput="raw_values"` (a NumPy array `multioutput` previously raised `ValueError`). The NaN padding of variable length `train_data` is now ignored instead of making the result `NaN`.
* `lcss` and `lcss_path_from_metric` now respect the `global_constraint` / Sakoe-Chiba / Itakura band, which was previously ignored. ([#526](https://github.com/tslearn-team/tslearn/issues/526))
* `gak` and `cdist_gak` no longer return `NaN` for time series longer than about 405 samples. They are now normalized in log space, and the Global Alignment Kernel recursion falls back to a log-space accumulation when its value leaves the range of a 64-bit float. This also fixes `TimeSeriesSVC` / `TimeSeriesSVR` and `KernelKMeans` with `kernel="gak"` on long time series. ([#450](https://github.com/tslearn-team/tslearn/issues/450))
* Fixed double scaling in `OneD_SymbolicAggregateApproximation`. ([#722](https://github.com/tslearn-team/tslearn/issues/722))
* `cdist_frechet` now respects `global_constraint`, which was previously ignored. ([#726](https://github.com/tslearn-team/tslearn/issues/726))
* `TimeSeriesSVR` now passes `epsilon` on to the underlying `sklearn.svm.SVR`, which was previously ignored so the epsilon-tube width was always the sklearn default. ([#727](https://github.com/tslearn-team/tslearn/issues/727))
* `TimeSeriesImputer(method="linear")` no longer raises `ValueError` when a feature of a time series has no observed value. Such features are now left unchanged, as for the other imputation methods.
* `PiecewiseAggregateApproximation.distance`, `SymbolicAggregateApproximation.distance` and `OneD_SymbolicAggregateApproximation.distance` now accept two time series of different lengths, instead of failing on the ragged input. ([#738](https://github.com/tslearn-team/tslearn/issues/738))
* `VARIMA` and `AutoVARIMA` forecasts with a differencing order `d` of 2 or more are now integrated back correctly. They were previously integrated as if `d` were 1.
* `dtw_barycenter_averaging_subgradient` now takes `weights` into account (they cancelled out in each update step), no longer returns NaN when a weight is 0, and stops based on the weighted cost over the whole epoch. ([#764](https://github.com/tslearn-team/tslearn/issues/764))
* Performance metrics now check inputs shape consistency ([#771](https://github.com/tslearn-team/tslearn/issues/771))
* `VARIMA` and `AutoVARIMA` forecasts are now correct for multivariate series, which previously applied the transpose of the fitted autoregressive matrices. `ma_coeffs_[k]` is now the lag `k + 1` term, in the same order as `ar_coeffs_`. ([#762](https://github.com/tslearn-team/tslearn/issues/762))
* `NonMyopicEarlyClassifier` now normalizes the confusion matrices stored in `pyhatyck_` over the predicted classes, so that they hold the documented probabilities of predicting `y_hat` given the true class `y` and the cluster. They were previously normalized over the true classes, which gave wrong expected misclassification costs and therefore wrong prediction times. ([#778](https://github.com/tslearn-team/tslearn/issues/778))

## [v0.9.0]

### Added

* Allow parallel computation of DTW barycenters and plug it in `TimeSeriesKMeans`.
* `NonMyopicEarlyClassifier` can now be used with yet incomplete series or streamed inputs 
to retrieve optimal classification timing.
* Add mae, mse and mase performance metrics for datasets
* `TimeSeriesFeatureSynchronizer` is a new preprocessing to deal with acquisition of features 
at different sampling rates or desynchronized timestamps.
* Add `root_dir` parameter to `UCR_UEA_datasets` to allow users to specify 
  where downloaded datasets should be cached. If None, a default directory is 
  used, either in `$XDG_DATA_HOME/tslearn/UCR_UEA` if the environment variable 
  is set or `~/.tslearn/datasets` otherwise.
* Add `VARIMA` and `AutoVARIMA` forcasting estimator.

### Changed

* Fix masking issue in `LearningShapelets` with Keras 3.14
* Fix imputer crash ([#659](https://github.com/tslearn-team/tslearn/issues/659))
* `TimeSeriesScalerMinMax` and `TimeSeriesScalerMeanVariance` now scales based on fitted data characteristics
when `per_timeseries` is False. ([#280](https://github.com/tslearn-team/tslearn/issues/280))
* Fix `LearningShapelets.shapelets_` attribute computation.
* Fix `LearningShapelets` with MPS due to unsupported float64 precision
* Rework `dtw` and `frechet` computation for torch backend to speed things up. 

## [v0.8.1]

### Changed

* `TimeSeriesScalerMinMax` and `TimeSeriesScalerMeanVariance` now support variable length timeseries. 
* Bump numba dependency min version
* Fix variable-length support in Shapelets locate 

## [v0.8.0]

### Changed

* Rework `cdist_dtw` and underlying Numba jited DTW computation to speed things up for numpy Backends. 
* Masks as returned by `compute_mask`, `sakoe_chiba_mask` and `itakura_mask` now have boolean values.
* Backend attributes are now dynamic. 
* Ensure dtype is preserved in to_time_series_dataset
* Fixed centroids computations in K-shape for multivariate timeseries ([#288](https://github.com/tslearn-team/tslearn/issues/288))
* Fixed json and pickle serialization for LearningShapelet ([#387](https://github.com/tslearn-team/tslearn/issues/387))([#403](https://github.com/tslearn-team/tslearn/issues/403)) 

### Added

* DBSCAN estimator for timeseries ([#598](https://github.com/tslearn-team/tslearn/issues/598))

## [v0.7.0]

### Changed

* Explicit exception when using Global Alignment Kernel with sigma close to zero ([#440](https://github.com/tslearn-team/tslearn/issues/440))
* Fixed shifting in K-shape shape extraction process ([#385](https://github.com/tslearn-team/tslearn/issues/385))
* Support for `scikit-learn` up to 1.7 ([#549](https://github.com/tslearn-team/tslearn/issues/549))
* Fixed `LearningShapelets` with variable length timeseries ([#352](https://github.com/tslearn-team/tslearn/issues/352)) 
* The `shapelets` module now depends on Keras3+ and the underlying backend can be selected through
the KERAS_BACKEND environment variable. Defaults to the first found installed backend among `torch`,
`tensorflow` and `jax` (in that order).

### Removed

* Support for Python versions 3.8 and 3.9 is dropped

### Added

* `per_timeseries` and `per_feature` options for min-max and mean-variance scalers ([#536](https://github.com/tslearn-team/tslearn/issues/536))
* `TimeSeriesImputer`class: missing value imputer for time series ([#564](https://github.com/tslearn-team/tslearn/issues/564))
* Frechet metrics and KNeighbors integration ([#402](https://github.com/tslearn-team/tslearn/issues/402))

## [v0.6.4]

### Changed

* Support for `scikit-learn` up to 1.6

## [v0.6.3]

### Changed

* The structure of the class `Backend` has been simplified.

### Added

* Option `compute_with_backend` in functions `soft_dtw`, `soft_dtw_alignment`,
`cdist_soft_dtw` and `cdist_soft_dtw_normalized`.
`PyTorch` automatic differentiation can now be used when these functions are using the `PyTorch` backend.

### Fixed

* Fixed error in `LearningShapelets` when input parameter `n_shapelets_per_size` equals `None`.
* Fixed bug related to `SoftDTWLossPytorch` with option `normalize=True` when used on inputs of different lengths.
* Fixed error in function `from_hdf5` for array inputs.
* Fixed `readthedocs` test failing by replacing `build.image` (deprecated) with `build.os`.

## [v0.6.2]

### Fixed

* Fixed an incorrect calculation of the normalization term for `cdist_soft_dtw_normalized` when `dataset2` is provided.
* Fixed UCR/UEA datasets download link

## [v0.6.1]

### Fixed

* Fixed an import error when `torch` is not installed. This error appeared in tslearn v0.6.
`PyTorch` is now an optional dependency.

## [v0.6.0]

### Added

* Support of the `PyTorch` backend for the metrics of `tslearn`. 
In particular, the Dynamic Time Warping (DTW) metric and the Soft-DTW metric now support the `PyTorch` backend.

### Removed

* Support for Python version 3.7 is dropped
* Elements that were deprecated in v0.4 are now removed, as announced

## [v0.5.3]

### Changed

* Support for  `macOS-10.15` is replaced by support for `macOS-12`
* Support for `scikit-learn 0.23` is replaced by support for `scikit-learn 1.0`
* Specify supported `TensorFlow` version (2.9.0)

### Added

* Support for Python versions 3.9 and 3.10

### Fixed

* Fixed a bug about result of path in `lcss_path_from_metric` function
* Fixed incompatibilities between `NumPy`, `TensorFlow` and `scikit-learn` versions
* Fixed a bug preventing tslearn installation by removing the `NumPy` version constraint (<=1.19) in the file 
`pyproject.toml`

### Removed

* Cython is now replaced by Numba
* Support for Python versions 3.5 and 3.6 is dropped

## [v0.5.2]

### Changed

* In docs, change references to `master` branch to `main` branch.

## [v0.5.0]

### Changed

* Code refactoring to have all subpackages in subfolders
* Improved warnings in `datasets` loading
* `shapelets` module is now compatible with `tensorflow` 2.4

### Added

* Added canonical time warping (`ctw` and `ctw_path`)
* `soft_dtw_alignment` provides soft alignment path for soft-dtw
* `lcss` is a similarity measure based on the longest common subsequence
* `lcss_path_from_metric` allows one to pick a dedicated ground metric on top
of which the LCSS algorithm can be run

### Fixed

* numpy array hyper-parameters can now be serialized using `to_*()`
methods
* avoid `DivisionByZero` in `MinMaxScaler`
* Fixed incompatibilities with `scikit-learn` 0.24


## [v0.4.0]

### Changed

* k-means initialization function within `clustering/kmeans.py` updated
to be compatible with `scikit-learn` 0.24
* Better initialization schemes for `TimeSeriesKMeans` that lead to more
consistent clustering runs (helps avoid empty cluster situations)
* `TimeSeriesScalerMeanVariance` and `TimeSeriesScalerMinMax` are now
completely sklearn-compliant
* The `shapelets` module now requires tensorflow>=2 as dependency (was keras
tensorflow==1.* up to version 0.3)
* `GlobalAlignmentKernelKMeans` is deprecated in favor of `KernelKMeans` that
accepts various kernels (and "gak" is the default)
* `ShapeletModel` is now called `LearningShapelets` to be more explicit about
which shapelet-based classifier is implemented. `ShapeletModel` is still
available as an alias, but is now considered part of the private API

### Added

* Python 3.8 support
* `dtw_path_from_metric` allows one to pick a dedicated ground metric on top
of which the DTW algorithm can be run
* Nearest Neighbors on SAX representation (with custom distance)
* Calculate pairwise distance matrix between SAX representations
* `PiecewiseAggregateApproximation` can now handle variable lengths
* `ShapeletModel` is now serializable to JSON and pickle formats
* Multivariate datasets from the UCR/UEA archive are now available through
`UCR_UEA_datasets().load_dataset(...)`
* `ShapeletModel` now accepts variable-length time series dataset; a `max_size`
parameter has been introduced to save room at fit time for possibly longer
series to be fed to the model afterwards
* `ShapeletModel` now accepts a `scale` parameter that drives time series
pre-processing for better convergence
* `ShapeletModel` now has a public `history_` attribute that stores
loss and accuracy along fit epochs
* SAX and variants now accept a `scale` parameter that drives time series
pre-processing to fit the N(0,1) underlying hypothesis for SAX
* `TimeSeriesKMeans` now has a `transform` method that returns distances to
centroids
* A new `matrix_profile` module is added that allows `MatrixProfile` to be 
computed using the stumpy library or using a naive "numpy" implementation.
* A new `early_classification` module is added that offers early classification
estimators
* A new `neural_network` module is added that offers Multi Layer Perceptron
estimators for classification and regression

### Fixed

* Estimators that can operate on variable length time series now allow 
for test time datasets to have a different length from the one that was
passed at fit time
* Bugfix in `kneighbors()` methods.

### Removed

* Support for Python 2 is dropped


## [v0.3.1]

### Fixed

* Fixed a bug in `TimeSeriesSVC` and `TimeSeriesSVR` that caused user-input 
`gamma` to be ignored (always treated as if it were `"auto"`) for `gak` kernel


## [v0.3.0]

### Changed

* `dtw_barycenter_averaging` is made faster by using vectorized computations
* `dtw_barycenter_averaging` can be restarted several times to reach better
local optima using a parameter `n_init` set to 1 by default
* Functions `load_timeseries_txt` and `save_timeseries_txt` from the utils
module have changed their names to `load_time_series_txt` and 
`save_time_series_txt`. Old names can still be used but considered deprecated
and removed from the public API documentation for the sake of harmonization
* Default value for the maximum number of iterations to train `ShapeletModel` 
and `SerializableShapeletModel` is now set to 10,000 (used to be 100)
* `TimeSeriesScalerMeanVariance` and `TimeSeriesScalerMinMax` now ignore any
NaNs when calling their respective `transform` methods in order to better
mirror scikit-learn's handling of missing data in preprocessing.
* `KNeighborsTimeSeries` now accepts variable-length time series as inputs
when used with metrics that can deal with it (eg. DTW)
* When constrained DTW is used, if the name of the constraint is not given but 
its parameter is set, that is now considered sufficient to identify the 
constraint.

### Added

* `KNeighborsTimeSeriesRegressor` is a new regressor based on 
k-nearest-neighbors that accepts the same metrics as 
`KNeighborsTimeSeriesClassifier`
* A `set_weights` method is added to the `ShapeletModel` and  
`SerializableShapeletModel` estimators
* `subsequence_path` and `subsequence_cost_matrix` are now part of the public 
API and properly documented as such with an example use case in which more than
one path could be of interest (cf. `plot_sdtw.py`)
* `verbose` levels can be set for all functions / classes that use `joblib`
for parallel computations and `joblib` levels are used;
* conversion functions are provided in the `utils` module to interact with
other Python time series packages (`pyts`, `sktime`, `cesium`, `seglearn`, 
`tsfresh`, `stumpy`, `pyflux`)
* `dtw_barycenter_averaging_subgradient` is now available to compute DTW
barycenter based on subgradient descent
* `dtw_limited_warping_length` is provided as a way to compute DTW under upper
bound constraint on warping path length
* `BaseModelPackage` is a base class for serializing models to hdf5, json and 
pickle. h5py is added to requirements for hdf5 support.
* `BaseModelPackage` is used to add serialization functionality to the 
following models: `GlobalAlignmentKernelKMeans`, `TimeSeriesKMeans`,
`KShape`, `KNeighborsTimeSeries`, `KNeighborsTimeSeriesClassifier`,
`PiecewiseAggregateApproximation`, `SymbolicAggregateApproximation`,
and `OneD_SymbolicAggregateApproximation`

## [v0.2.4]

### Fixed

* The `tests` subdirectory is now made a python package and hence included in 
wheels

## [v0.2.2]

### Fixed

* The way version number is retrieved in `setup.py` was not working properly 
on Python 3.4 (and made the install script fail), switched back to the previous
version

## [v0.2.1]

### Added

* A `RuntimeWarning` is raised when an `'itakura'` constraint is set
that is unfeasible given the provided shapes.

### Fixed

* `'itakura'` and `'sakoe_chiba'` were swapped in `metrics.compute_mask`

## [v0.2.0]

### Added

* `tslearn` estimators are now automatically tested to match `sklearn`
requirements "as much as possible" (cf. `tslearn` needs in
terms of data format, _etc._)
* `cdist_dtw` and `cdist_gak` now have a `n_jobs` parameter to parallelize
distance computations using `joblib.Parallel`
* `n_jobs` is also available as a parameter in
`silhouette_score`, `TimeSeriesKMeans`, `KNeighborsTimeSeries`,
`KNeighborsTimeSeriesClassifier`, `TimeSeriesSVC`,
`TimeSeriesSVR` and `GlobalAlignmentKernelKMeans`

### Changed

* Faster DTW computations using `numba`
* `tslearn` estimators can be used in conjunction with `sklearn` pipelines and
cross-validation tools, even (for those concerned) with variable-length data
* doctests have been reduced to those necessary for documentation purposes, the
other tests being moved to `tests/*.py`
* The list of authors for the `tslearn` bibliographic reference has been
updated to include Johann Faouzi and Gilles Van de Wiele
* In `TimeSeriesScalerMinMax`, `min` and `max` parameters are now deprecated
in favor of `value_range`. Will be removed in v0.4
* In `TimeSeriesKMeans` and `silhouette_score`, `'gamma_sdtw'` is now
deprecated as a key for `metric_params` in favor of `gamma`. Will be removed
in v0.4

### Removed

* Barycenter methods implemented as estimators are no longer provided: use
dedicated functions from the `tslearn.barycenters` module instead
