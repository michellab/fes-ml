"""
Alchemical state creation strategies.

``OpenMMCreationStrategy``, ``SireCreationStrategy`` and ``OpenFFCreationStrategy`` are imported on
first access, so that Sire and OpenFF are only needed by the strategy that uses them.
"""

import importlib
from typing import Any

from .base_strategy import AlchemicalStateCreationStrategy

_LAZY = {
    "SireCreationStrategy": ".sire_strategy",
    "OpenFFCreationStrategy": ".openff_strategy",
    "OpenMMCreationStrategy": ".openmm_strategy",
}

__all__ = ["OpenFFCreationStrategy", "OpenMMCreationStrategy", "SireCreationStrategy", "AlchemicalStateCreationStrategy"]


def __getattr__(name: str) -> Any:
    """
    Import a lazy strategy class on first access.

    Parameters
    ----------
    name : str
        The name of the attribute.

    Returns
    -------
    Any
        The strategy class.

    Raises
    ------
    AttributeError
        If ``name`` is not a lazy strategy class.
    """
    if name in _LAZY:
        return getattr(importlib.import_module(_LAZY[name], __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
