"""
Long-range dispersion correction with the Sire strategy.

Recent Sire releases move the dispersion correction out of the NonbondedForce into
a ``BackgroundLRCForce`` whose value lives in a *context* parameter. The reference
here is Sire's own context, evaluated at the same positions without fes-ml.
"""

import pytest

from .helpers import alchemical_state, sire_context_energy

pytestmark = [pytest.mark.slow, pytest.mark.requires_sire]


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="B33: the new Simulation drops Sire's lrc_background context parameter")
def test_fully_coupled_state_keeps_dispersion_correction(in_tmp_path, benzene_water_files, dynamics_pme):
    top, crd, ligand = benzene_water_files
    dynamics = {**dynamics_pme, "map": {"use_dispersion_correction": True}}

    state = alchemical_state(top, crd, ligand, {"ChargeScaling": [1.0], "LJSoftCore": [1.0]}, dynamics)
    energy = state.context.getState(getEnergy=True).getPotentialEnergy()._value

    # Sire's context uses mixed precision on CUDA; the LRC itself is ~-120 kJ/mol here.
    assert energy == pytest.approx(sire_context_energy(top, crd, dynamics), rel=0, abs=0.05)
