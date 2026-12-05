"""fes_ml base package."""

__version__ = "0.4.0"
__author__ = "Joao Morado"

from . import _cuda_context, provenance
from .fes import FES
from .log import config_logger
from .mts import MTS

__all__ = ["FES", "MTS", "config_logger", "provenance", "share_cuda_context"]


def share_cuda_context() -> bool:
    """
    Make the OpenMM CUDA Contexts created from now on use the device's primary context, shared with
    PyTorch, so that torch forces (ML potentials, EMLE) run faster (Linux x86-64 only).

    Setting the environment variable ``FES_ML_SHARED_CUDA_CONTEXT=1`` does this when fes-ml is
    imported. Returns whether OpenMM now uses the primary context.
    """
    return _cuda_context.share_primary_context()


if _cuda_context.enabled_by_environment():
    share_cuda_context()
