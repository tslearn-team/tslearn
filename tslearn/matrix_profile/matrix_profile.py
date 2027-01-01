import numpy as np
from numpy.lib.stride_tricks import as_strided

from scipy.spatial.distance import pdist, squareform

from sklearn.base import TransformerMixin, BaseEstimator
from sklearn.utils.validation import check_is_fitted

from tslearn.bases import BaseModelPackage, TimeSeriesMixin
from tslearn.preprocessing import TimeSeriesScalerMeanVariance
from tslearn.utils import check_array, check_dims

stumpy_msg = ('stumpy is not installed, stumpy features will not be'
              'supported.\n Install stumpy to use stumpy features:'
              'https://stumpy.readthedocs.io/en/latest/')

try:
    import stumpy
except ImportError:
    STUMPY_INSTALLED = False
else:
    STUMPY_INSTALLED = True

__author__ = 'Romain Tavenard romain.tavenard[at]univ-rennes2.fr'


def _series_to_segments(time_series, segment_size):
    """Transforms a time series (or a set of time series) into an array of its
    segments of length segment_size.

    Examples
    --------
    >>> from tslearn.utils import to_time_series
    >>> time_series = to_time_series([1, 2, 3, 4, 5])
    >>> segments = _series_to_segments(time_series, segment_size=2)
    >>> segments.shape
    (4, 2, 1)
    >>> segments[:, :, 0]
    array([[1., 2.],
           [2., 3.],
           [3., 4.],
           [4., 5.]])
    >>> from tslearn.utils import to_time_series_dataset
    >>> dataset = to_time_series_dataset([time_series])
    >>> dataset.shape
    (1, 5, 1)
    >>> segments = _series_to_segments(dataset, segment_size=2)
    >>> segments.shape
    (4, 2, 1)
    >>> segments[:, :, 0]
    array([[1., 2.],
           [2., 3.],
           [3., 4.],
           [4., 5.]])
    """
    if time_series.ndim == 3:
        l_segments = [_series_to_segments(ts, segment_size)
                      for ts in time_series]
        return np.vstack(l_segments)
    elem_size = time_series.strides[0]
    segments = as_strided(
        time_series,
        strides=(elem_size, elem_size, time_series.strides[1]),
        shape=(time_series.shape[0] - segment_size + 1,
               segment_size, time_series.shape[1]),
        writeable=False
    )
    return segments


def _multivariate_profile(segments, band_width, scale):
    """Minimum mean distance for each subspace size, over eligible pairs."""
    n_windows, _, n_features = segments.shape
    valid = np.isfinite(segments).all(axis=1)
    # Keep a missing channel out of scaling without losing the other channels.
    missing = not valid.all()
    if missing:
        segments = np.where(valid[:, None, :], segments, 0.)
    if scale:
        # Subtract an anchor so even inexact constants like 0.1 have zero
        # variance after centering.
        segments = segments - segments[:, :1, :]
        segments = TimeSeriesScalerMeanVariance().fit_transform(segments)

    profile = np.full((n_windows, n_features), np.inf)
    # Visit each pair once, without a windows-by-windows-by-features array.
    for lag in range(band_width + 1, n_windows):
        delta = segments[:-lag] - segments[lag:]
        # Sum over time without allocating a second array of squared values.
        distances = np.sqrt(np.einsum("wtd,wtd->wd", delta, delta))
        del delta
        if missing:
            distances[~(valid[:-lag] & valid[lag:])] = np.inf
        # The best k channels must all refer to the same matching window.
        distances.sort(axis=1)
        np.cumsum(distances, axis=1, out=distances)
        np.minimum(profile[:-lag], distances, out=profile[:-lag])
        np.minimum(profile[lag:], distances, out=profile[lag:])

    return profile / np.arange(1, n_features + 1)


class MatrixProfile(TimeSeriesMixin,
                    TransformerMixin,
                    BaseEstimator,
                    BaseModelPackage):
    """Matrix Profile transformation.

    Matrix Profile was originally presented in [1]_.

    For a time series with multiple features, column ``k - 1`` gives the
    best match over all subsets of ``k`` features [3]_. For each candidate
    window, the distances in its ``k`` closest features are averaged before
    choosing the nearest window. Columns therefore represent subspace sizes,
    not individual features.

    Parameters
    ----------
    subsequence_length : int (default: 1)
        Length of the subseries (also called window size) to be used for
        subseries distance computations.

    implementation : str (default: "numpy")
        Matrix profile implementation to use.
        Defaults to "numpy" to use the pure numpy version.
        All the available implementations are ["numpy", "stump", "gpu_stump"].

        "stump" and "gpu_stump" are both implementations from the stumpy
        python library, the latter requiring a GPU.
        Stumpy is a library for efficiently computing the matrix profile which
        is optimized for speed, performance and memory.
        See [2]_ for the documentation.
        "numpy" is the default pure numpy implementation and does not require
        stumpy to be installed.
        Multivariate input is supported by "numpy" and "stump".

    scale: bool (default: True)
         Whether input data should be scaled for each feature of each time
         series to have zero mean and unit variance.
         Default for this parameter is set to `True` to match the standard
         matrix profile setup.

    Examples
    --------
    >>> time_series = [0., 1., 3., 2., 9., 1., 14., 15., 1., 2., 2., 10., 7.]
    >>> ds = [time_series]
    >>> mp = MatrixProfile(subsequence_length=4, scale=False)
    >>> mp.fit_transform(ds)[0, :, 0]  # doctest: +ELLIPSIS
    array([ 6.85...,  1.41...,  6.16...,  7.93..., 11.40...,
           13.56..., 18.  ..., 13.96...,  1.41...,  6.16...])

    References
    ----------
    .. [1] C. M. Yeh, Y. Zhu, L. Ulanova, N.Begum et al.
       Matrix Profile I: All Pairs Similarity Joins for Time Series: A
       Unifying View that Includes Motifs, Discords and Shapelets.
       ICDM 2016.

    .. [2] STUMPY documentation https://stumpy.readthedocs.io/en/latest/

    .. [3] C.-C. M. Yeh, N. Kavantzas and E. Keogh. Matrix Profile VI:
       Meaningful Multidimensional Motif Discovery. ICDM 2017.

    """

    def __init__(
        self, subsequence_length=1, implementation="numpy", scale=True
    ):
        self.subsequence_length = subsequence_length
        self.scale = scale
        self.implementation = implementation

    def _fit(self, X, y=None):
        self._X_fit_dims = X.shape
        self.n_features_in_ = X.shape[-1]
        return self

    def fit(self, X, y=None):
        """Fit a Matrix Profile representation.

        Parameters
        ----------
        X : array-like of shape (n_ts, sz, d)
            Time series dataset

        Returns
        -------
        MatrixProfile
            self
        """
        X = check_array(X, allow_nd=True, force_all_finite=False)
        X = check_dims(X)
        return self._fit(X)

    def _get_model_params(self):
        params = super()._get_model_params()
        params.update({"_X_fit_dims": np.array(self._X_fit_dims)})
        return params

    @staticmethod
    def _organize_model(cls, model):
        inst = super()._organize_model(cls, model)
        inst._X_fit_dims = tuple(inst._X_fit_dims)
        return inst

    def _transform(self, X, y=None):
        n_ts, sz, d = X.shape

        if d > 1:
            if self.implementation == "gpu_stump":
                raise NotImplementedError(
                    "Use 'numpy' or 'stump' for multivariate matrix profiles."
                )
            # Match STUMPY's input dtype and avoid overflow in raw distances.
            X = np.asarray(X, dtype=float)

        output_size = sz - self.subsequence_length + 1
        X_transformed = np.empty((n_ts, output_size, d))

        if self.implementation == "stump":
            if not STUMPY_INSTALLED:
                raise ImportError(stumpy_msg)

            for i_ts in range(n_ts):
                if d > 1:
                    profile, _ = stumpy.mstump(
                        X[i_ts].T, m=self.subsequence_length,
                        normalize=self.scale)
                    X_transformed[i_ts] = profile.T
                    continue
                result = stumpy.stump(
                    T_A=X[i_ts, :, 0].ravel(),
                    m=self.subsequence_length)
                X_transformed[i_ts, :, 0] = result[:, 0].astype(float)

        elif self.implementation == "gpu_stump":
            if not STUMPY_INSTALLED:
                raise ImportError(stumpy_msg)

            for i_ts in range(n_ts):
                result = stumpy.gpu_stump(
                    T_A=X[i_ts, :, 0].ravel(),
                    m=self.subsequence_length)
                X_transformed[i_ts, :, 0] = result[:, 0].astype(float)

        elif self.implementation == "numpy":
            scaler = TimeSeriesScalerMeanVariance()
            band_width = int(np.ceil(self.subsequence_length / 4))
            for i_ts in range(n_ts):
                segments = _series_to_segments(
                    X[i_ts], self.subsequence_length)
                if d > 1:
                    X_transformed[i_ts] = _multivariate_profile(
                        segments, band_width, self.scale)
                    continue
                if self.scale:
                    segments = scaler.fit_transform(segments)
                n_segments = segments.shape[0]
                dists = squareform(pdist(segments[:, :, 0], "euclidean"))
                band = (np.tri(n_segments, n_segments,
                               band_width, dtype=bool) &
                        ~np.tri(n_segments, n_segments,
                                -(band_width + 1), dtype=bool))
                dists[band | np.isnan(dists)] = np.inf
                X_transformed[i_ts] = dists.min(axis=1, keepdims=True)

        else:
            available_implementations = ["numpy", "stump", "gpu_stump"]
            raise ValueError(
                'This "{}" matrix profile implementation is not'
                ' recognized. Available implementations are {}.'
                .format(self.implementation,
                        available_implementations)
            )

        return X_transformed

    def transform(self, X, y=None):
        """Transform a dataset of time series into its Matrix Profile
         representation.

        Parameters
        ----------
        X : array-like of shape (n_ts, sz, d)
            Time series dataset

        Returns
        -------
        numpy.ndarray of shape (n_ts, output_size, d)
            Matrix-Profile-Transformed dataset. `output_size` is equal to
            `sz - subsequence_length + 1`. Column ``k - 1`` is the profile
            for subspaces of size ``k``.
        """
        check_is_fitted(self)
        X = check_array(X, allow_nd=True, force_all_finite=False)
        X = check_dims(X, X_fit_dims=self._X_fit_dims,
                       check_n_features_only=True)
        return self._transform(X, y)

    def fit_transform(self, X, y=None, **fit_params):
        """Transform a dataset of time series into its Matrix Profile
         representation.

        Parameters
        ----------
        X : array-like of shape (n_ts, sz, d)
            Time series dataset

        Returns
        -------
        numpy.ndarray of shape (n_ts, output_size, d)
            Matrix-Profile-Transformed dataset. `output_size` is equal to
            `sz - subsequence_length + 1`. Column ``k - 1`` is the profile
            for subspaces of size ``k``.
        """
        X = check_array(X, allow_nd=True, force_all_finite=False)
        X = check_dims(X)
        return self._fit(X)._transform(X)

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.allow_nan = True
        tags.allow_variable_length = True
        return tags
