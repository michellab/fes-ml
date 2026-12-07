"""
Lambda schedule presets: the λ values of common transformations.

Each preset is a function of its window counts that returns the λ values of each modification.
Use them with :meth:`fes_ml.Group.preset`, or ``preset: {name: ...}`` under a group in a
protocol file.
"""

from typing import Callable, Dict, List

import numpy as np


def _linear(start: float, end: float, windows: int, name: str) -> List[float]:
    """
    Return ``windows`` values from ``start`` to ``end``, both included, rounded to 4 decimals.

    Parameters
    ----------
    start, end : float
        The first and last values.
    windows : int
        The number of values: 2 or more.
    name : str
        The name of the argument, for error messages.

    Returns
    -------
    list of float
        The values.
    """
    if not isinstance(windows, int) or isinstance(windows, bool) or windows < 2:
        raise ValueError(f"{name}: give 2 or more windows (the two ends included), not {windows!r}.")
    return [round(float(v), 4) for v in np.linspace(start, end, windows)]


def decoupling(charge_windows: int = 4, vdw_windows: int = 8) -> Dict[str, List[float]]:
    """
    Turn off the charges of the group, then its van der Waals interactions with soft-core.

    The window where the charges reach 0 is the first window of the van der Waals part, so the
    schedule has ``charge_windows + vdw_windows - 1`` windows.

    Parameters
    ----------
    charge_windows : int, optional, default=4
        The windows that turn the charges from 1 to 0, both ends included.
    vdw_windows : int, optional, default=8
        The windows that turn the van der Waals interactions from 1 to 0, both ends included.

    Returns
    -------
    dict of str to list of float
        The λ values of ChargeScaling and LJSoftCore.
    """
    charges = _linear(1.0, 0.0, charge_windows, "charge_windows")
    vdw = _linear(1.0, 0.0, vdw_windows, "vdw_windows")
    return {
        "ChargeScaling": charges + [0.0] * (vdw_windows - 1),
        "LJSoftCore": [1.0] * (charge_windows - 1) + vdw,
    }


def ml_interpolation(windows: int = 6) -> Dict[str, List[float]]:
    """
    Go from the MM to the ML/MM description of the group in equal steps.

    Parameters
    ----------
    windows : int, optional, default=6
        The number of windows, both ends included.

    Returns
    -------
    dict of str to list of float
        The λ values of MLInterpolation (0 is MM, 1 is ML/MM).
    """
    return {"MLInterpolation": _linear(0.0, 1.0, windows, "windows")}


PRESETS: Dict[str, Callable[..., Dict[str, List[float]]]] = {
    "decoupling": decoupling,
    "ml-interpolation": ml_interpolation,
}


def preset_lambdas(name: str, **arguments: int) -> Dict[str, List[float]]:
    """
    Return the λ values of a preset.

    Parameters
    ----------
    name : str
        The name of the preset: "decoupling" or "ml-interpolation".
    **arguments : int
        The window counts of the preset.

    Returns
    -------
    dict of str to list of float
        The λ values of each modification of the preset.

    Raises
    ------
    ValueError
        If the preset or one of its arguments is not known, or a window count is not valid.
    """
    if name not in PRESETS:
        raise ValueError(f"unknown preset {name!r}. Use one of {sorted(PRESETS)}.")
    try:
        return PRESETS[name](**arguments)
    except TypeError as error:
        raise ValueError(f"preset {name!r}: {error}") from error
