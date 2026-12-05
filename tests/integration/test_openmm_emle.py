"""EMLE in benzene in water, built with the openmm strategy (no Sire)."""

import openmm.app as app
import openmm.unit as unit
import pytest

from fes_ml import FES, Group

from ..reference import oracle

pytestmark = [pytest.mark.slow, pytest.mark.requires_ml]

MODEL = "ani2x"
SETTINGS = {"cutoff": 0.9 * unit.nanometer, "constraints": "none", "dispersion_correction": False}


def _state(top, crd, groups, platform):
    states = FES(restart=False).create_alchemical_states(
        groups=groups, strategy_name="openmm", topology_file=top, coordinates_file=crd, platform=platform, **SETTINGS
    )
    assert len(states) == 1
    return states[0]


def _base(top, crd):
    prmtop, inpcrd = app.AmberPrmtopFile(top), app.AmberInpcrdFile(crd)
    system = prmtop.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=0.9 * unit.nanometer, constraints=None, rigidWater=False)
    for force in system.getForces():
        if hasattr(force, "setUseDispersionCorrection"):
            force.setUseDispersionCorrection(False)
    system.setDefaultPeriodicBoxVectors(*inpcrd.boxVectors)
    return prmtop.topology, system


@pytest.mark.requires_emle
def test_emle_at_lambda_zero_is_the_mm_system(in_tmp_path, benzene_water_files, energy_platform):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    top, crd, ligand = benzene_water_files
    groups = [Group("default", ligand).add("EMLEPotential", [0.0], device="cuda")]
    state = _state(top, crd, groups, "CUDA")
    positions = state.context.getState(getPositions=True).getPositions(asNumpy=True)
    box = state.context.getState().getPeriodicBoxVectors()

    # The ML-ML pairs move from PME to a CustomBondForce, so allow single-precision noise
    energy = oracle.potential_energy(state.system, positions, energy_platform, box)
    assert energy == pytest.approx(oracle.potential_energy(_base(top, crd)[1], positions, energy_platform, box), abs=0.1)
    state.context.setParameter("lambda_emle", 1.0)
    state.context.setPositions(positions)
    changed = state.context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    assert abs(changed - energy) > 1.0
