"""Optional dependencies: import them only when a feature needs them, with a clear error otherwise."""

import importlib
from types import ModuleType
from typing import Dict, Tuple

# Feature -> (modules it needs, pip extra / what to install)
FEATURES: Dict[str, Tuple[Tuple[str, ...], str]] = {
    "sire": (("sire",), "sire"),
    "openff": (("openff.toolkit", "openff.interchange"), "openff"),
    "ml": (("openmmml", "openmmtorch", "torch"), "ml"),
    "emle": (("emle", "emle.models", "openmmtorch"), "emle"),
    "viz": (("matplotlib",), "viz"),
    "analysis": (("pymbar", "pymbar.timeseries"), "analysis"),
    "protocol": (("yaml",), "protocol"),
}

_HINT = "Install it with conda (for example `conda env update -f environment.yaml`), or `pip install fes-ml[{extra}]` where pip packages exist."


def require(feature: str, module: str) -> ModuleType:
    """
    Import ``module`` for ``feature``, raising an ``ImportError`` that says what to install.

    Parameters
    ----------
    feature : str
        Name of the feature that needs the module, for the error message (e.g. ``"EMLEPotential"``).
    module : str
        Module to import.
    """
    try:
        return importlib.import_module(module)
    except ImportError as error:
        extra = next((extra for modules, extra in FEATURES.values() if module in modules), module.split(".")[0])
        raise ImportError(f"{feature} requires '{module}', which could not be imported ({error}). " + _HINT.format(extra=extra)) from error
