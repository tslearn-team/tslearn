import numpy
import pytest

from tslearn.backend import Backend, instantiate_backend
from tslearn.backend.pytorch_backend import HAS_TORCH, PyTorchBackend
from tslearn.backend.numpy_backend import NumPyBackend


@pytest.mark.skipif(HAS_TORCH, reason="PyTorch is installed")
def test_backend_no_torch():
    with pytest.raises(ValueError, match="Could not use the PyTorch backend"):
        Backend("torch")


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch is not installed")
def test_backend():
    backend_ = Backend("torch")
    assert backend_.is_pytorch
    assert not backend_.is_numpy
    assert isinstance(backend_.get_backend(), PyTorchBackend)

    backend_.set_backend("numpy")
    assert not backend_.is_pytorch
    assert backend_.is_numpy
    assert isinstance(backend_.get_backend(), NumPyBackend)


def test_backend_from_array_ignores_values():
    # Only the type of an array matters: formatting its values is slow
    class Unprintable(float):
        def __repr__(self):
            raise AssertionError("array values were formatted")
        __str__ = __repr__

    data = numpy.array([Unprintable(1.)], dtype=object)
    assert Backend(data).is_numpy
    assert instantiate_backend(None, data).is_numpy
