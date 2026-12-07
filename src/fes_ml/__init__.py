"""fes_ml base package."""

__version__ = "1.0.0"
__author__ = "Joao Morado"

from .alchemical.groups import Group
from .fes import FES
from .io import provenance
from .io.log import config_logger
from .sampling.mts import MTS
from .torch_forces import cuda as _cuda

__all__ = ["FES", "MTS", "Group", "config_logger", "provenance", "share_cuda_context"]


def share_cuda_context() -> bool:
    """
    Make the OpenMM CUDA Contexts created from now on share PyTorch's CUDA context (Linux x86-64).

    Torch forces (ML potentials, EMLE) then run faster: with ``torch_force="compile"``, fes-ml's
    CUDA kernel replays their CUDA graphs with no Python call. Setting the environment variable
    ``FES_ML_SHARED_CUDA_CONTEXT=1`` does this when fes-ml is imported.

    Returns
    -------
    bool
        Whether OpenMM now uses the primary context.
    """
    return _cuda.share_primary_context()


if _cuda.enabled_by_environment():
    share_cuda_context()
