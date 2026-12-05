"""
Long-range dispersion correction with the Sire strategy.

Recent Sire releases move the dispersion correction out of the NonbondedForce into a
``BackgroundLRCForce`` (``lrc_background / v``) whose value lives in a *context* parameter.
fes-ml uses the NonbondedForce correction instead, as older Sire releases did, so that the
correction follows lambda. The references are:

- Sire's own context, for the size of the correction (no fes-ml involved);
- ``oracle.decoupling_reference_pme`` on the Sire system with the correction in the
  NonbondedForce, plus the softcore tail from ``oracle.softcore_long_range_correction``.
"""

import openmm as mm
import openmm.unit as unit
import pytest

from fes_ml import Group

from ..reference import oracle
from .helpers import alchemical_state, sire_base_system

pytestmark = [pytest.mark.slow, pytest.mark.requires_sire]

ABS_TOL = 1e-3  # kJ/mol; the correction is ~-207 kJ/mol here and its ligand part ~-4 kJ/mol


@pytest.fixture
def dynamics_lrc(dynamics_pme):
    return {**dynamics_pme, "map": {"use_dispersion_correction": True}}


def _with_nonbonded_dispersion(system: mm.System) -> mm.System:
    """The same system with the correction in the NonbondedForce, as older Sire releases built it."""
    system = oracle.copy_system(system)
    for index in reversed(range(system.getNumForces())):
        if system.getForce(index).getName() == "BackgroundLRCForce":
            system.removeForce(index)
    oracle.nonbonded_force(system).setUseDispersionCorrection(True)
    return system


def _sire_lrc(top, crd, dynamics):
    import sire as sr

    context = sr.load(top, crd, show_warnings=False).dynamics(**dynamics)._d._omm_mols
    state = context.getState(getPositions=True)
    box = state.getPeriodicBoxVectors().value_in_unit(unit.nanometer)
    volume = box[0][0] * box[1][1] * box[2][2]
    return context.getParameter("lrc_background") / volume, state.getPositions(asNumpy=True), state.getPeriodicBoxVectors()


def test_sire_background_correction_matches_nonbonded_correction(in_tmp_path, benzene_water_files, energy_platform, dynamics_lrc):
    """Using the NonbondedForce correction changes the fully coupled energy by less than 0.2 % of the correction."""
    top, crd, _ = benzene_water_files
    sire_lrc, positions, box = _sire_lrc(top, crd, dynamics_lrc)
    base = _with_nonbonded_dispersion(sire_base_system(top, crd, dynamics_lrc))

    openmm_lrc = oracle.potential_energy(base, positions, energy_platform, box) - oracle.potential_energy(
        oracle.without_dispersion_correction(base), positions, energy_platform, box
    )

    assert sire_lrc < -100.0
    assert openmm_lrc == pytest.approx(sire_lrc, rel=2e-3)


@pytest.mark.parametrize(("lambda_q", "lambda_lj"), [(1.0, 1.0), (0.0, 1.0), (0.0, 0.5), (0.0, 0.0)])
def test_dispersion_correction_follows_lambda(in_tmp_path, benzene_water_files, energy_platform, dynamics_lrc, lambda_q, lambda_lj):
    top, crd, ligand = benzene_water_files
    state = alchemical_state(top, crd, [Group("default", ligand).add("ChargeScaling", [lambda_q]).add("LJSoftCore", [lambda_lj])], dynamics_lrc)
    positions = state.context.getState(getPositions=True).getPositions(asNumpy=True)
    box = state.context.getState().getPeriodicBoxVectors()

    base = _with_nonbonded_dispersion(sire_base_system(top, crd, dynamics_lrc))
    reference = oracle.decoupling_reference_pme(base, positions, box, ligand, lambda_q, lambda_lj, energy_platform)

    assert oracle.potential_energy(state.system, positions, energy_platform, box) == pytest.approx(reference, rel=0, abs=ABS_TOL)


def test_context_keeps_dispersion_correction(in_tmp_path, benzene_water_files, energy_platform, dynamics_lrc):
    """The state's own context (not just its System) must include the correction: an earlier version lost it."""
    top, crd, ligand = benzene_water_files
    state = alchemical_state(top, crd, [Group("default", ligand).add("ChargeScaling", [1.0]).add("LJSoftCore", [1.0])], dynamics_lrc)
    positions = state.context.getState(getPositions=True).getPositions(asNumpy=True)
    box = state.context.getState().getPeriodicBoxVectors()
    context_energy = state.context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)

    base = _with_nonbonded_dispersion(sire_base_system(top, crd, dynamics_lrc))
    reference = oracle.decoupling_reference_pme(base, positions, box, ligand, 1.0, 1.0, energy_platform)

    # The context may run in mixed precision; the correction itself is ~-207 kJ/mol.
    assert context_energy == pytest.approx(reference, rel=0, abs=0.05)
