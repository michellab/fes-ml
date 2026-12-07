"""
Free energies from the outputs of a run.

- :mod:`~fes_ml.analysis.mbar`: the window output files, with MBAR, and the standard-state
  correction of Boresch restraints.
- :mod:`~fes_ml.analysis.legs`: two legs (transfer and binding free energies).
- :mod:`~fes_ml.analysis.neq`: the works of non-equilibrium switches, with Jarzynski and BAR.

The ``fes-ml-analyse`` command (:mod:`fes_ml.cli.analyse`) runs them from the shell.
"""

from .legs import LegsResult, combine_legs
from .mbar import (
    GAS_CONSTANT_KJ,
    KJ_PER_KCAL,
    MBARResult,
    Windows,
    analyse_windows,
    load_windows,
    mbar,
    select_samples,
    standard_state_correction,
)
from .neq import NEQResult, bar, jarzynski, neq

__all__ = [
    "GAS_CONSTANT_KJ",
    "KJ_PER_KCAL",
    "LegsResult",
    "MBARResult",
    "NEQResult",
    "Windows",
    "analyse_windows",
    "bar",
    "combine_legs",
    "jarzynski",
    "load_windows",
    "mbar",
    "neq",
    "select_samples",
    "standard_state_correction",
]
