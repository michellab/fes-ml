"""
Two alchemical groups in benzene in water: benzene and its nearest water molecule (3.9 Å away).

References:

- decoupling: ``oracle.decoupling_reference_groups_pme``, where pairs between the two groups
  use lambda_benzene * lambda_water (charges and softcore LJ);
- ML: openmm-ml ``createMixedSystem`` for each region on its own. With two regions,
  E = E_mixed(benzene, L_b) + E_mixed(water, L_w) - E_MM, since each mixed system adds
  L * (E_ML - E_MM internal) for its region only.
"""

import openmm as mm
import openmm.app as app
import pytest

from fes_ml import Group

from ..reference import oracle
from .helpers import alchemical_state, sire_base_system

pytestmark = [pytest.mark.slow, pytest.mark.requires_sire]

WATER = [2412, 2413, 2414]
ABS_TOL = 1e-3  # kJ/mol. ChargeScaling uses parameter offsets, for which OpenMM's CUDA PME differs by ~4e-4 kJ/mol
# from scaled charges (Reference: exact); CUDA itself differs from Reference by 1e-2 to 6e-2 kJ/mol here.


def _groups(ligand):
    return Group("benzene", ligand), Group("water", WATER)


@pytest.mark.parametrize(("q_b", "lj_b", "q_w", "lj_w"), [(0.0, 0.5, 1.0, 1.0), (0.5, 0.3, 0.2, 0.6)])
def test_two_group_decoupling_matches_reference(in_tmp_path, benzene_water_files, energy_platform, dynamics_pme, q_b, lj_b, q_w, lj_w):
    top, crd, ligand = benzene_water_files
    benzene, water = _groups(ligand)
    benzene.add("ChargeScaling", [q_b]).add("LJSoftCore", [lj_b])
    water.add("ChargeScaling", [q_w]).add("LJSoftCore", [lj_w])
    state = alchemical_state(top, crd, [benzene, water], dynamics_pme)
    positions = state.context.getState(getPositions=True).getPositions(asNumpy=True)
    box = state.context.getState().getPeriodicBoxVectors()

    base = sire_base_system(top, crd, dynamics_pme)
    reference = oracle.decoupling_reference_groups_pme(
        base, positions, box, {"benzene": (ligand, q_b, lj_b), "water": (WATER, q_w, lj_w)}, energy_platform
    )

    assert oracle.potential_energy(state.system, positions, energy_platform, box) == pytest.approx(reference, rel=0, abs=ABS_TOL)


@pytest.mark.requires_ml
def test_two_ml_groups_match_openmm_ml(in_tmp_path, benzene_water_files, energy_platform, dynamics_pme):
    from openmmml import MLPotential

    top, crd, ligand = benzene_water_files
    lam_b, lam_w = 0.7, 0.4
    benzene, water = _groups(ligand)
    benzene.add("MLInterpolation", [lam_b]).add("MLPotential", name="ani2x")
    water.add("MLInterpolation", [lam_w]).add("MLPotential", name="ani2x")
    state = alchemical_state(top, crd, [benzene, water], dynamics_pme)
    positions = state.context.getState(getPositions=True).getPositions(asNumpy=True)
    box = state.context.getState().getPeriodicBoxVectors()

    base = sire_base_system(top, crd, dynamics_pme)
    topology = app.AmberPrmtopFile(top).topology
    potential = MLPotential("ani2x")
    mixed = {
        region: oracle.potential_energy(
            potential.createMixedSystem(topology, base, atoms, interpolate=True),
            positions,
            energy_platform,
            box,
            parameters={"lambda_interpolate": lam},
        )
        for region, atoms, lam in (("benzene", ligand, lam_b), ("water", WATER, lam_w))
    }
    reference = mixed["benzene"] + mixed["water"] - oracle.potential_energy(base, positions, energy_platform, box)

    assert oracle.potential_energy(state.system, positions, energy_platform, box) == pytest.approx(reference, rel=1e-6, abs=1e-2)
    # Each group scales its own MM terms by (1 - lambda), with no CustomCVForce
    forces = state.system.getForces()
    names = [force.getName() for force in forces]
    for group in ("benzene", "water"):
        assert any(name.startswith(f"MLInterpolation:{group}: ") for name in names)
    assert not any(isinstance(force, mm.CustomCVForce) for force in forces)
