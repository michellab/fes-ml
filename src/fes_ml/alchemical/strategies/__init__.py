"""
Alchemical state creation strategies.

``SireCreationStrategy`` and ``OpenFFCreationStrategy`` are imported on first access, so that
Sire and OpenFF are only needed by the strategy that uses them.
"""

import importlib
from typing import Any

from .base_strategy import AlchemicalStateCreationStrategy

_LAZY = {
    "SireCreationStrategy": ".sire_strategy",
    "OpenFFCreationStrategy": ".openff_strategy",
}

__all__ = ["OpenFFCreationStrategy", "SireCreationStrategy", "AlchemicalStateCreationStrategy"]


def __getattr__(name: str) -> Any:
    if name in _LAZY:
        return getattr(importlib.import_module(_LAZY[name], __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
