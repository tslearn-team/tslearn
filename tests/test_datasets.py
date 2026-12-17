from pathlib import Path

import numpy as np
import pytest

from tslearn.datasets.ucr_uea import UCR_UEA_datasets
from tslearn.datasets.cached import CachedDatasets


def test_ucr_uea_datasets(require_ucr_datasets):
    data_loader = UCR_UEA_datasets()
    X_train, y_train, X_test, y_test = data_loader.load_dataset("Trace")
    assert X_train.shape == (100, 275, 1)
    assert y_train.shape == (100,)
    assert X_test.shape == (100, 275, 1)
    assert y_test.shape == (100,)


def test_cached_datasets():
    data_loader = CachedDatasets()
    cached = data_loader.list_datasets()
    assert "Trace" in cached


def test_root_dir(require_ucr_datasets, tmp_path):
    """Check that datasets are cached in the specified root directory."""
    # Make sure the Trace dataset is cached in the default location
    data_loader = UCR_UEA_datasets()
    _ = data_loader.load_dataset("Trace")

    # Check that the cached directory of a new data loader is empty when
    # using a custom location, and that loading Trace populates it
    data_loader = UCR_UEA_datasets(root_dir=tmp_path)
    cached_dir = data_loader.list_cached_datasets()
    assert len(cached_dir) == 0

    data_loader.load_dataset("Trace")
    cached_dir = data_loader.list_cached_datasets()
    assert "Trace" in cached_dir

    assert (Path(tmp_path) / "UCR_UEA" / "Trace").exists()


def test_default_data_home(require_ucr_datasets, monkeypatch, tmp_path):
    """Check that datasets are cached in the specified root directory."""
    # Make sure the Trace dataset is cached in the default location
    data_loader = UCR_UEA_datasets()
    _ = data_loader.load_dataset("Trace")

    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))

    # Check that the cached directory of a new data loader is empty when
    # using a custom location, and that loading Trace populates it
    data_loader = UCR_UEA_datasets()
    assert data_loader._data_dir == Path(tmp_path) / "tslearn" / "UCR_UEA"
    cached_dir = data_loader.list_cached_datasets()
    assert len(cached_dir) == 0


def test_deprecated_fatal_ecg_name(tmp_path):
    """Check that the misspelled NonInvasiveFatalECG names load the Fetal ones."""
    name = "NonInvasiveFetalECGThorax1"
    data_dir = tmp_path / "UCR_UEA" / name
    data_dir.mkdir(parents=True)
    for split in ["TRAIN", "TEST"]:
        np.savetxt(data_dir / f"{name}_{split}.txt", [[1, 0., 1.], [2, 1., 0.]])

    data_loader = UCR_UEA_datasets(root_dir=tmp_path)
    with pytest.warns(DeprecationWarning, match=name):
        X_train, y_train, _, _ = data_loader.load_dataset(
            "NonInvasiveFatalECGThorax1"
        )
    assert X_train.shape == (2, 2, 1)
    assert y_train.tolist() == [1, 2]


def test_fetal_ecg_name_listed(require_ucr_datasets):
    datasets = UCR_UEA_datasets().list_univariate_datasets()
    assert "NonInvasiveFetalECGThorax1" in datasets
    assert "NonInvasiveFatalECGThorax1" not in datasets


def test_load_dataset_replaces_existing_dataset_dir(tmp_path, monkeypatch):
    """A leftover dataset directory is cleared before downloading again.

    ``Path.unlink`` raises ``PermissionError`` (not ``IsADirectoryError``)
    on directories on macOS and Windows, which used to make ``load_dataset``
    crash there instead of re-downloading.
    """
    import warnings

    from tslearn.datasets import ucr_uea

    downloads = []

    def fake_extract(url, target_dir=None, verbose=False):
        downloads.append(target_dir)
        assert not Path(target_dir).exists()
        return None

    monkeypatch.setattr(ucr_uea, "extract_from_zip_url", fake_extract)
    data_loader = UCR_UEA_datasets(use_cache=False, root_dir=tmp_path)
    dataset_dir = Path(tmp_path) / "UCR_UEA" / "Trace"
    dataset_dir.mkdir(parents=True)
    (dataset_dir / "leftover.txt").write_text("partial download")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        assert data_loader.load_dataset("Trace") == (None, None, None, None)
    assert downloads == [dataset_dir]


def _write_ts(path, header, data, comments="#comment\n#another one\n"):
    path.write_text(comments + header + "@data\n" + data)
    return path


def test_load_ts_univariate_with_comments_and_trimmed_labels(tmp_path):
    from tslearn.utils import _load_ts_uea

    header = (
        "@problemName Foo\n@timeStamps false\n@missing false\n"
        "@univariate true\n@equalLength true\n@seriesLength 3\n"
        "@classLabel true class a,class b\n"
    )
    data = "1,2,3: class a \n#in the data\n\n4,5,6:class b\n"
    X, y = _load_ts_uea(_write_ts(tmp_path / "a.ts", header, data))
    assert X.shape == (2, 3, 1)
    np.testing.assert_array_equal(X[:, :, 0], [[1, 2, 3], [4, 5, 6]])
    assert y.dtype.kind == "U"
    assert list(y) == ["class a", "class b"]


def test_load_ts_multivariate_case_insensitive_header(tmp_path):
    from tslearn.utils import _load_ts_uea

    header = (
        "@PROBLEMNAME Foo\n@timestamps FALSE\n@Dimensions 2\n"
        "@CLASSLABEL True 1 2\n"
    )
    data = "1,2,3:10,20,30:1\n4,5,6:40,50,60:2\n"
    X, y = _load_ts_uea(_write_ts(tmp_path / "a.ts", header, data))
    assert X.shape == (2, 3, 2)
    np.testing.assert_array_equal(X[0], [[1, 10], [2, 20], [3, 30]])
    assert list(y) == ["1", "2"]


def test_load_ts_missing_and_unequal_lengths(tmp_path):
    from tslearn.utils import _load_ts_uea

    header = "@missing true\n@equalLength false\n@classLabel true a b\n"
    data = "1,?,3:a\n4,5:b\n"
    X, y = _load_ts_uea(_write_ts(tmp_path / "a.ts", header, data))
    assert X.shape == (2, 3, 1)
    np.testing.assert_array_equal(
        X[:, :, 0], [[1, np.nan, 3], [4, 5, np.nan]]
    )
    # dimensions of different lengths within a series are padded too
    header = "@dimensions 2\n@classLabel true a\n"
    X, _ = _load_ts_uea(
        _write_ts(tmp_path / "b.ts", header, "1,2,3:4,5:a\n")
    )
    np.testing.assert_array_equal(
        X[0], [[1, 4], [2, 5], [3, np.nan]]
    )


def test_load_ts_without_labels_and_target_label(tmp_path):
    from tslearn.utils import _load_ts_uea

    X, y = _load_ts_uea(_write_ts(
        tmp_path / "a.ts", "@classLabel false\n", "1,2\n3,4\n"
    ))
    assert X.shape == (2, 2, 1)
    assert y is None
    X, y = _load_ts_uea(_write_ts(
        tmp_path / "b.ts", "@targetLabel true\n", "1,2:0.5\n3,4:1.5\n"
    ))
    assert X.shape == (2, 2, 1)
    np.testing.assert_array_equal(y, [0.5, 1.5])


@pytest.mark.parametrize(
    "header, data, match",
    [
        ("@timeStamps true\n", "(0,1),(1,2):a\n", "time stamps"),
        ("@dimensions 2\n@classLabel true a\n", "1,2:a\n", "dimensions"),
        ("@equalLength true\n@seriesLength 3\n@classLabel true a\n",
         "1,2:a\n", "length"),
        ("@classLabel true a\n", "1,x:a\n", "Invalid value"),
        ("@classLabel maybe\n", "1,2:a\n", "Invalid value"),
        ("@classLabel true a\n", "", "No series"),
    ],
)
def test_load_ts_errors(tmp_path, header, data, match):
    from tslearn.utils import _load_ts_uea

    with pytest.raises(ValueError, match=match):
        _load_ts_uea(_write_ts(tmp_path / "a.ts", header, data))


def test_load_ts_without_data_section(tmp_path):
    from tslearn.utils import _load_ts_uea

    path = tmp_path / "a.ts"
    path.write_text("@problemName Foo\n")
    with pytest.raises(ValueError, match="@data"):
        _load_ts_uea(path)


def test_load_ts_matches_arff_and_txt():
    """The repository ships Beef in the three formats."""
    pytest.importorskip("scipy")
    from tslearn.utils import _load_arff_uea, _load_ts_uea

    folder = Path(__file__).parents[1] / "docs" / "datasets" / "Beef"
    X_arff, y_arff = _load_arff_uea(folder / "Beef_TEST.arff")
    X_ts, y_ts = _load_ts_uea(folder / "Beef_TEST.ts")
    np.testing.assert_allclose(X_ts, X_arff)
    assert X_ts.dtype == X_arff.dtype
    assert y_ts.dtype == y_arff.dtype
    np.testing.assert_array_equal(y_ts, y_arff)


def test_load_dataset_falls_back_to_ts(tmp_path):
    """A dataset provided in TS format only is loaded without download."""
    import warnings

    header = "@univariate true\n@classLabel true a b\n"
    folder = Path(tmp_path) / "UCR_UEA" / "Foo"
    folder.mkdir(parents=True)
    _write_ts(folder / "Foo_TRAIN.ts", header, "1,2,3:a\n4,5,6:b\n")
    _write_ts(folder / "Foo_TEST.ts", header, "7,8:b\n")
    data_loader = UCR_UEA_datasets(root_dir=tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        X_train, y_train, X_test, y_test = data_loader.load_dataset("Foo")
    assert X_train.shape == (2, 3, 1)
    assert list(y_train) == ["a", "b"]
    assert X_test.shape == (1, 2, 1)
    assert list(y_test) == ["b"]
