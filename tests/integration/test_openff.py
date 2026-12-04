"""
OpenFF strategy against references built with OpenFF Interchange alone.

- decoupling: ``oracle.decoupling_reference_pme`` on a base system that the test builds from
  the PDB fes-ml wrote, with the same force fields, charges and MDConfig;
- charges (B36): ``partial_charges_method`` must reach the system;
- hydrogen masses (B4): ``None`` leaves masses alone; a float repartitions as Interchange does.
"""

import numpy as np
import openmm as mm
import openmm.unit as unit
import pytest

from ..reference import oracle

pytestmark = [pytest.mark.slow, pytest.mark.requires_openff]

FORCEFIELDS = ["openff_unconstrained-2.0.0.offxml", "tip3p.offxml"]
ETHANOL = list(range(9))
ABS_TOL = 1e-4  # kJ/mol


def _mdconfig():
    from openff.units import unit as offunit

    return {
        "periodic": True,
        "constraints": "h-bonds",
        "vdw_method": "cutoff",
        "vdw_cutoff": offunit.Quantity(9.0, "angstrom"),
        "mixing_rule": "lorentz-berthelot",
        "switching_function": True,
        "switching_distance": offunit.Quantity(8.0, "angstrom"),
        "coul_method": "pme",
        "coul_cutoff": offunit.Quantity(9.0, "angstrom"),
    }


def _openff_state(schedule, **kwargs):
    from fes_ml import FES

    options = {
        "strategy_name": "openff",
        "smiles_ligand": "CCO",
        "alchemical_atoms": ETHANOL,
        "lambda_schedule": schedule,
        "partial_charges_method": "gasteiger",  # independent of the conformer, so the reference can repeat it
        "forcefields": FORCEFIELDS,
        "write_system_xml": False,
        **kwargs,
    }
    options["lambda_schedule"] = {name: [value] for name, value in schedule.items()}
    return FES(restart=False).create_alchemical_states(**options)[0]


def _ethanol():
    from openff.toolkit import Molecule

    molecule = Molecule.from_smiles("CCO")
    molecule.assign_partial_charges("gasteiger")
    return molecule


def _nonbonded_charges(system):
    nb = oracle.nonbonded_force(system)
    return np.array([nb.getParticleParameters(i)[0].value_in_unit(unit.elementary_charge) for i in range(nb.getNumParticles())])


@pytest.mark.parametrize(("lambda_q", "lambda_lj"), [(0.0, 0.5), (0.4, 0.7)])
def test_openff_decoupling_matches_reference(in_tmp_path, energy_platform, lambda_q, lambda_lj):
    from openff.interchange.components.mdconfig import MDConfig
    from openff.toolkit import ForceField, Molecule, Topology
    from openff.units import unit as offunit

    state = _openff_state(
        {"ChargeScaling": lambda_q, "LJSoftCore": lambda_lj},
        smiles_solvent="O",
        mdconfig_dict=_mdconfig(),
        packmol_kwargs={"number_of_copies": {"solvent": 400}},
    )
    positions = state.context.getState(getPositions=True).getPositions(asNumpy=True)
    box = state.context.getState().getPeriodicBoxVectors()

    ethanol = _ethanol()
    topology = Topology.from_pdb("tmp_fes_ml_openmm/topology.pdb", unique_molecules=[ethanol, Molecule.from_smiles("O")])
    interchange = ForceField(*FORCEFIELDS).create_interchange(topology, charge_from_molecules=[ethanol])
    config = MDConfig()
    for key, value in _mdconfig().items():
        setattr(config, key, value)
    config.apply(interchange)
    interchange.box = offunit.Quantity(np.array([[v.x, v.y, v.z] for v in box.value_in_unit(unit.nanometer)]), "nanometer")
    base = interchange.to_openmm_system(combine_nonbonded_forces=True, add_constrained_forces=True)

    reference = oracle.decoupling_reference_pme(base, positions, box, ETHANOL, lambda_q, lambda_lj, energy_platform)
    assert oracle.potential_energy(state.system, positions, energy_platform, box) == pytest.approx(reference, rel=0, abs=ABS_TOL)


def test_partial_charges_method_is_used(in_tmp_path):
    """B36: the force field used to assign its own AM1-BCC charges whatever the method."""
    state = _openff_state({"ChargeScaling": 1.0})
    np.testing.assert_allclose(_nonbonded_charges(state.system)[ETHANOL], np.asarray(_ethanol().partial_charges.m), atol=1e-6)


def test_hydrogen_mass_none_leaves_masses_unchanged(in_tmp_path):
    """B4: ``hydrogen_mass=None`` raised although the docstring says it leaves masses unchanged."""
    state = _openff_state({"ChargeScaling": 1.0}, hydrogen_mass=None)
    masses = [state.system.getParticleMass(i).value_in_unit(unit.dalton) for i in ETHANOL]
    expected = [atom.mass.m for atom in _ethanol().atoms]
    np.testing.assert_allclose(masses, expected, atol=1e-6)


def test_hydrogen_mass_float_matches_interchange(in_tmp_path):
    from openff.toolkit import ForceField

    state = _openff_state({"ChargeScaling": 1.0}, hydrogen_mass=3)
    ethanol = _ethanol()
    reference = ForceField(*FORCEFIELDS).create_interchange(ethanol.to_topology(), charge_from_molecules=[ethanol])
    reference = reference.to_openmm_system(combine_nonbonded_forces=True, add_constrained_forces=True, hydrogen_mass=3.0)
    masses = [state.system.getParticleMass(i).value_in_unit(unit.dalton) for i in ETHANOL]
    np.testing.assert_allclose(masses, [reference.getParticleMass(i).value_in_unit(unit.dalton) for i in ETHANOL], atol=1e-6)
    assert masses[3] == pytest.approx(3.0)


def test_no_nonbonded_force_gives_no_charges():
    """B20: ``_get_openmm_charges`` returned the System itself."""
    from fes_ml.alchemical.strategies.openff_strategy import OpenFFCreationStrategy

    system = mm.System()
    system.addParticle(1.0)
    assert OpenFFCreationStrategy._get_openmm_charges(system) is None
