"""
ML/MM states of ethanol in water (OpenFF), checked against openmm-ml.

Reference: ``openmmml.MLPotential.createMixedSystem(..., interpolate=True)`` applied to the MM
System from Interchange, at lambda_interpolate = L:

    E(L) = E_MM + L * (E_ML - E_MM(ethanol internal))

openmm-ml 1.6 to 1.8 gives a tenth of the true ANI forces (openmm/openmm-ml#177), but the right
energies, so the reference is the energy only.
"""

import os

import numpy as np
import openmm.unit as unit
import pytest

from ..reference import oracle
from .test_openff import ETHANOL, FORCEFIELDS, _ethanol, _mdconfig, _openff_state

pytestmark = [pytest.mark.slow, pytest.mark.requires_openff, pytest.mark.requires_ml]
WATERS = {"smiles_solvent": "O", "packmol_kwargs": {"number_of_copies": {"solvent": 400}}}
ABS_TOL = 0.05  # kJ/mol: float32 ANI-2x, about -4e5 kJ/mol for ethanol


def _base_system(state, box):
    from openff.interchange.components.mdconfig import MDConfig
    from openff.toolkit import ForceField, Molecule, Topology
    from openff.units import unit as offunit

    ethanol = _ethanol()
    topology = Topology.from_pdb(os.path.join(state.work_dir, "topology.pdb"), unique_molecules=[ethanol, Molecule.from_smiles("O")])
    interchange = ForceField(*FORCEFIELDS).create_interchange(topology, charge_from_molecules=[ethanol])
    config = MDConfig()
    for key, value in _mdconfig().items():
        setattr(config, key, value)
    config.apply(interchange)
    interchange.box = offunit.Quantity(np.array([[v.x, v.y, v.z] for v in box.value_in_unit(unit.nanometer)]), "nanometer")
    return interchange.to_openmm_system(combine_nonbonded_forces=True, add_constrained_forces=True)


@pytest.mark.parametrize("lam", [0.0, 0.4, 1.0])
def test_ml_interpolation_matches_openmm_ml(in_tmp_path, energy_platform, lam):
    from openmmml import MLPotential

    state = _openff_state(
        {"MLInterpolation": lam}, mdconfig_dict=_mdconfig(), modifications_kwargs={"MLPotential": {"name": "ani2x"}}, **WATERS
    )
    positions = state.context.getState(getPositions=True).getPositions(asNumpy=True)
    box = state.context.getState().getPeriodicBoxVectors()

    mixed = MLPotential("ani2x").createMixedSystem(state.topology, _base_system(state, box), ETHANOL, interpolate=True)
    reference = oracle.potential_energy(mixed, positions, energy_platform, box, parameters={"lambda_interpolate": lam})
    assert oracle.potential_energy(state.system, positions, energy_platform, box) == pytest.approx(reference, rel=1e-6, abs=ABS_TOL)

    # No CustomCVForce: the ML force and the MM terms of ethanol scale themselves
    assert "CustomCVForce" not in [type(force).__name__ for force in state.system.getForces()]
