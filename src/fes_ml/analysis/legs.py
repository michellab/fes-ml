"""
Two-leg free energies: transfer and binding.

:func:`combine_legs` gives the free energy of the first leg minus that of the second, each with
the standard-state correction of its Boresch restraints
(:func:`fes_ml.analysis.mbar.standard_state_correction`).
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Union

import numpy as np

from .mbar import KJ_PER_KCAL, MBARResult
from .neq import NEQResult


@dataclass
class LegsResult:
    """
    The free energy of a two-leg calculation, :func:`combine_legs`: the first leg minus the second.

    For a hydration free energy, decouple the solute in vacuum (first leg) and in water (second).
    For a binding free energy, decouple the ligand in solvent (first leg) and in the complex with
    a Boresch restraint (second); the standard-state correction is in the second leg.
    """

    names: List[str]
    legs: List[Union[MBARResult, NEQResult]]
    free_energy_kj_mol: float
    uncertainty_kj_mol: float

    def summary(self) -> Dict[str, Any]:
        """
        Return the result as JSON data.

        Returns
        -------
        dict of str to Any
            The free energy and its uncertainty, in kJ/mol and kcal/mol, and the summary of each leg.
        """
        return {
            "free_energy_kj_mol": self.free_energy_kj_mol,
            "uncertainty_kj_mol": self.uncertainty_kj_mol,
            "free_energy_kcal_mol": self.free_energy_kj_mol / KJ_PER_KCAL,
            "uncertainty_kcal_mol": self.uncertainty_kj_mol / KJ_PER_KCAL,
            "legs": {name: leg.summary() for name, leg in zip(self.names, self.legs)},
        }


def combine_legs(names: Sequence[str], legs: Sequence[Union[MBARResult, NEQResult]]) -> LegsResult:
    """
    Return the free energy of the first leg minus that of the second, with its uncertainty.

    Each leg's free energy is :meth:`MBARResult.leg_free_energy` (MBAR, with the standard-state
    correction) or :meth:`NEQResult.leg_free_energy` (switching). The uncertainties of the two
    legs, which are independent runs, add in quadrature.

    Parameters
    ----------
    names : sequence of str
        The names of the two legs.
    legs : sequence of MBARResult or NEQResult
        The analyses of the two legs.

    Returns
    -------
    LegsResult
        The combined free energy.

    Raises
    ------
    ValueError
        If there are not two legs.
    """
    if len(legs) != 2 or len(names) != 2:
        raise ValueError(f"Give two legs, not {len(legs)}.")
    first, second = legs
    value = first.leg_free_energy() - second.leg_free_energy()
    uncertainty = float(np.hypot(first.uncertainty(), second.uncertainty()))
    return LegsResult(names=list(names), legs=list(legs), free_energy_kj_mol=value, uncertainty_kj_mol=uncertainty)
