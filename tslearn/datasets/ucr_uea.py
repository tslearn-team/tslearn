import os
import warnings
import csv
import shutil
from pathlib import Path
from urllib.request import urlretrieve

from tslearn import utils
from .datasets import in_file_string_replace, extract_from_zip_url

BASE_URL = "https://www.timeseriesclassification.com/aeon-toolkit/"

SUPPORTED_EXT = ["txt", "arff", "ts"]

# Deprecated dataset names, mapped to their current name.
DEPRECATED_NAMES = {
    "NonInvasiveFatalECGThorax1": "NonInvasiveFetalECGThorax1",
    "NonInvasiveFatalECGThorax2": "NonInvasiveFetalECGThorax2",
}


def _check_root_dir(root_dir=None):
    """Get the default root directory for caching datasets, following the XDG Base
    Directory Specification if possible.

    Returns
    -------
    str
        The path to the default root directory for caching datasets.
    """
    if root_dir is not None:
        return Path(root_dir)
    # Support for XDG Base Directory Specification for cache location,
    # with fallback to ~/.tslearn/datasets/UCR_UEA
    data_home = os.environ.get("XDG_DATA_HOME", None)
    if data_home is not None:
        return Path(data_home) / "tslearn"
    else:
        return Path.home() / ".tslearn" / "datasets"


class UCR_UEA_datasets:
    """A convenience class to access UCR/UEA time series datasets.

    When using one (or several) of these datasets in research projects, please
    cite [1]_.

    This class will attempt to recover from some known misnamed files, like the
    `StarLightCurves` dataset being provided in `StarlightCurves.zip` and
    alike.

    Parameters
    ----------
    use_cache : bool (default: True)
        Whether a cached version of the dataset should be used in
        :meth:`~load_dataset`, if one is found.
        Datasets are always cached upon loading, and this parameter only
        determines whether the cached version shall be refreshed upon loading.

    root_dir : str or None (default: None)
        Directory to be used to cache downloaded datasets.
        If None, a default directory is used:

        - If the environment variable `XDG_DATA_HOME` is set, the default
          directory is `$XDG_DATA_HOME/tslearn/UCR_UEA`.
        - Otherwise, the default directory is `~/.tslearn/datasets/UCR_UEA`.

    Notes
    -----
        Downloading dataset files can be time-consuming, it is recommended
        using `use_cache=True` (default) in order to only experience
        downloading time once per dataset and work on a cached version of the
        datasets afterward.

    See Also
    --------
    CachedDatasets : Provides pre-selected datasets for offline use.

    References
    ----------
    .. [1] A. Bagnall, J. Lines, W. Vickers and E. Keogh, The UEA & UCR Time
       Series Classification Repository, www.timeseriesclassification.com
    """
    def __init__(self, use_cache=True, root_dir=None):
        self.use_cache = use_cache
        self._data_dir = _check_root_dir(root_dir) / "UCR_UEA"
        self._data_dir.mkdir(parents=True, exist_ok=True)

        try:
            url_multivariate = BASE_URL + "Archives/summaryMultivariate.csv"
            self._list_multivariate_filename = (
                self._data_dir / Path(url_multivariate).name
            )
            urlretrieve(url_multivariate, self._list_multivariate_filename)

            url_univariate = BASE_URL + "Archives/summaryUnivariate.csv"
            self._list_univariate_filename = (
                self._data_dir / Path(url_univariate).name
            )
            urlretrieve(url_univariate, self._list_univariate_filename)

            # fix typos in that CSV to match with the name in the download link
            in_file_string_replace(self._list_univariate_filename,
                                   "CinCECGtorso", "CinCECGTorso")
            in_file_string_replace(self._list_univariate_filename,
                                   "StarlightCurves", "StarLightCurves")
            in_file_string_replace(self._list_univariate_filename,
                                   "NonInvasiveFatalECG", "NonInvasiveFetalECG")

            self._baseline_scores_filename = (
                Path(__file__).parents[1] / ".cached_datasets" /
                "singleTrainTest.csv"
            )

        except Exception:
            self._baseline_scores_filename = None

        self._ignore_list = ["Data Descriptions"]
        # File names for datasets for which it is not obvious
        # key: from timeseriesclassification.com, value: right dataset name
        self._filenames = {
            "AtrialFibrillation": "AtrialFibrilation",
            "CinCECGtorso": "CinCECGTorso",
            "MixedShapes": "MixedShapesRegularTrain",
            "StarlightCurves": "StarLightCurves"
        }

    def baseline_accuracy(self, list_datasets=None, list_methods=None):
        """Report baseline performances as provided by UEA/UCR website (for
        univariate datasets only).

        Parameters
        ----------
        list_datasets: list or None (default: None)
            A list of strings indicating for which datasets performance should
            be reported.
            If None, performance is reported for all datasets.
        list_methods: list or None (default: None)
            A list of baselines methods for which performance should be
            reported.
            If None, performance for all baseline methods is reported.

        Returns
        -------
        dict
            A dictionary in which keys are dataset names and associated values
            are themselves dictionaries that provide accuracy scores for the
            requested methods.

        Examples
        --------
        >>> uea_ucr = UCR_UEA_datasets()
        >>> dict_acc = uea_ucr.baseline_accuracy(
        ...         list_datasets=["Adiac", "ChlorineConcentration"],
        ...         list_methods=["C45"])
        >>> len(dict_acc)
        2
        >>> dict_acc["Adiac"]  # doctest: +ELLIPSIS
        {'C45': 0.542199...}
        >>> all_dict_acc = uea_ucr.baseline_accuracy()
        >>> len(all_dict_acc)
        85
        """
        warnings.warn("The method baseline_accuracy will soon be deprecated because "
                      "the data provider no longer maintains this information.",
                      category=DeprecationWarning, stacklevel=2)
        with open(self._baseline_scores_filename, "r") as f:
            d_out = dict()
            for perfs_dict in csv.DictReader(f, delimiter=";"):
                dataset_name = perfs_dict[""]
                if list_datasets is None or dataset_name in list_datasets:
                    d_out[dataset_name] = {}
                    for m in perfs_dict.keys():
                        if m != "" and (list_methods is None or m in list_methods):
                            try:
                                d_out[dataset_name][m] = float(perfs_dict[m])
                            except ValueError:  # Missing score case (score == "")
                                pass
            return d_out

    def list_univariate_datasets(self):
        """List univariate datasets in the UCR/UEA archive.

        Examples
        --------
        >>> l = UCR_UEA_datasets().list_univariate_datasets()
        >>> len(l)
        128

        Returns
        -------
        list of str:
            A list of the names of all univariate datasets.
        """
        with open(self._list_univariate_filename, "r") as f:
            return [
                infos_dict["problem"]  # get the dataset name
                for infos_dict in csv.DictReader(f, delimiter=",")
            ]

    def list_multivariate_datasets(self):
        """List multivariate datasets in the UCR/UEA archive.

        Examples
        --------
        >>> l = UCR_UEA_datasets().list_multivariate_datasets()
        >>> "PenDigits" in l
        True

        Returns
        -------
        list of str:
            A list of the names of all multivariate dataset namas.
        """
        with open(self._list_multivariate_filename, "r") as f:
            return [
                infos_dict["Problem"]  # get the dataset name
                for infos_dict in csv.DictReader(f, delimiter=",")
            ]

    def list_datasets(self):
        """List datasets (both univariate and multivariate) available in the
        UCR/UEA archive.

        Examples
        --------
        >>> l = UCR_UEA_datasets().list_datasets()
        >>> "PenDigits" in l
        True
        >>> "BeetleFly" in l
        True
        >>> "DatasetThatDoesNotExist" in l
        False

        Returns
        -------
        list of str:
            A list of names of all (univariate and multivariate) dataset names.
        """
        return (self.list_univariate_datasets()
                + self.list_multivariate_datasets())

    def list_cached_datasets(self):
        """List datasets from the UCR/UEA archive that are available in cache.

        Examples
        --------
        >>> beetlefly = UCR_UEA_datasets().load_dataset("BeetleFly")
        >>> l = UCR_UEA_datasets().list_cached_datasets()
        >>> "BeetleFly" in l
        True
        """
        return [path.name for path in self._data_dir.iterdir()
                if path.is_dir() and path.name not in self._ignore_list]

    def load_dataset(self, dataset_name):
        """Load a dataset from the UCR/UEA archive from its name.

        Files are read in the TXT, ARFF or sktime/aeon TS format, in this
        order of preference. Training and test data must be available in the
        same format. Series with missing values or of different lengths are
        padded with NaN. Labels are integers when read from TXT files and
        strings otherwise. Series with explicit time stamps (`@timeStamps
        true` in TS files) are not supported.

        On failure, `None` is returned for each of the four values and a
        `RuntimeWarning` is printed.

        Parameters
        ----------
        dataset_name : str
            Name of the dataset. Should be in the list returned by
            `list_datasets`

        Returns
        -------
        numpy.ndarray of shape (n_ts_train, sz, d) or None
            Training time series. None if unsuccessful.
        numpy.ndarray of integers or strings with shape (n_ts_train, ) or None
            Training labels. None if unsuccessful.
        numpy.ndarray of shape (n_ts_test, sz, d) or None
            Test time series. None if unsuccessful.
        numpy.ndarray of integers or strings with shape (n_ts_test, ) or None
            Test labels. None if unsuccessful.

        Examples
        --------
        >>> data_loader = UCR_UEA_datasets()
        >>> X_train, y_train, X_test, y_test = data_loader.load_dataset(
        ...         "TwoPatterns")
        >>> X_train.shape
        (1000, 128, 1)
        >>> y_train.shape
        (1000,)
        >>> X_train, y_train, X_test, y_test = data_loader.load_dataset(
        ...         "Adiac")
        >>> X_train.shape
        (390, 176, 1)
        >>> X_train, y_train, X_test, y_test = data_loader.load_dataset(
        ...         "PenDigits")
        >>> X_train.shape
        (7494, 8, 2)
        >>> assert (None, None, None, None) == data_loader.load_dataset(
        ...         "DatasetThatDoesNotExist")
        """
        if dataset_name in DEPRECATED_NAMES:
            new_name = DEPRECATED_NAMES[dataset_name]
            warnings.warn(f"Dataset name {dataset_name!r} is deprecated since "
                          f"v0.11 and will be removed in v0.13, use "
                          f"{new_name!r} instead.",
                          category=DeprecationWarning, stacklevel=2)
            dataset_name = new_name
        dataset_name = self._filenames.get(dataset_name, dataset_name)
        full_path = self._data_dir / dataset_name

        if not self._has_files(dataset_name) or not self.use_cache:
            # completely clear the target directory first, it will be created
            # by extract_from_zip_url if it does not exist
            # (unlink() on a directory raises PermissionError instead of
            # IsADirectoryError on macOS and Windows, so check the type first)
            if full_path.is_dir():
                shutil.rmtree(full_path, ignore_errors=True)
            else:
                # maybe it is a normal file (not a directory) for some obscure reason
                full_path.unlink(missing_ok=True)

            url = BASE_URL + Path(dataset_name).with_suffix(".zip").name
            success = extract_from_zip_url(url, target_dir=full_path)
            if not success:
                warnings.warn("dataset \"%s\" could not be downloaded or "
                              "extracted" % dataset_name,
                              category=RuntimeWarning, stacklevel=2)
                return None, None, None, None

        try:
            # if several formats are provided, the first one of SUPPORTED_EXT
            # is used (TXT, then ARFF, then TS)
            # both training and test data must be available in the same format
            for ext in SUPPORTED_EXT:
                if self._has_files(dataset_name, ext=ext):
                    load_fn = getattr(utils, f"_load_{ext}_uea")
                    X_train, y_train = load_fn(
                        full_path / (dataset_name + f"_TRAIN.{ext}")
                    )
                    X_test, y_test = load_fn(
                        full_path / (dataset_name + f"_TEST.{ext}")
                    )
                    break
            else:
                warnings.warn(
                    f'dataset "{dataset_name}" is not provided in supported '
                    f'formats {SUPPORTED_EXT} and thus could not be loaded'
                )
                return None, None, None, None

            return X_train, y_train, X_test, y_test

        except Exception as exception:
            warnings.warn("dataset \"%s\" could be downloaded but not "
                          "parsed: %s" % (dataset_name, str(exception)),
                          category=RuntimeWarning, stacklevel=2)
            return None, None, None, None

    def _has_files(self, dataset_name, ext=None):
        """Determines whether some downloaded and unzipped dataset provides
        both training and test data in the given format.

        Parameters
        ----------
        dataset_name : str
            the name of the dataset
        ext : str or None
            the file extension without a dot, e.g `"txt"`, `"arff"` or `"ts"`;
            if set to None (the default), `True` will be returned if files in
            any supported format are present

        Returns
        -------
        bool
            if there are both training and test files with the specified
            file extension
        """
        if ext is None:
            return any(
                self._has_files(dataset_name, ext=ext) for ext in SUPPORTED_EXT
            )
        else:
            dataset_name = self._filenames.get(dataset_name, dataset_name)
            full_path = self._data_dir / dataset_name
            return (
                (full_path / (dataset_name + f"_TRAIN.{ext}")).exists() and
                (full_path / (dataset_name + f"_TEST.{ext}")).exists()
            )

    def cache_all(self):
        """Cache all datasets from the UCR/UEA archive for later use."""
        for dataset_name in self.list_datasets():
            try:
                self.load_dataset(dataset_name)
            except Exception as exception:
                warnings.warn("Could not cache dataset \"%s\": %s"
                              % (dataset_name, str(exception)),
                              category=RuntimeWarning, stacklevel=2)
