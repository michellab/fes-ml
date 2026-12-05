"""
OpenFF strategy against references built with OpenFF Interchange alone.

- decoupling: ``oracle.decoupling_reference_pme`` on a base system that the test builds from
  the PDB fes-ml wrote, with the same force fields, charges and MDConfig;
- charges: ``partial_charges_method`` must reach the system;
- hydrogen masses: ``None`` leaves masses alone; a float repartitions as Interchange does.
"""

import os

import numpy as np
import openmm.unit as unit
import pytest

from ..reference import oracle

pytestmark = [pytest.mark.slow, pytest.mark.requires_openff]

FORCEFIELDS = ["openff_unconstrained-2.0.0.offxml", "tip3p.offxml"]
ETHANOL = list(range(9))
ABS_TOL = 1e-3  # kJ/mol. ChargeScaling uses parameter offsets, for which OpenMM's CUDA PME differs by ~4e-4 kJ/mol
# from scaled charges (Reference: exact); CUDA itself differs from Reference by 1e-2 to 6e-2 kJ/mol here.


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


def _openff_state(schedule, options=None, **kwargs):
    """
    One window of ethanol, the group "default".

    ``schedule`` gives the λ value of each modification, and ``options`` the options of each
    modification by name. A modification with options only (such as MLPotential) has no λ value.
    """
    from fes_ml import FES, Group

    options = options or {}
    ethanol = Group("default", ETHANOL)
    for name, value in schedule.items():
        ethanol.add(name, [value], **options.get(name, {}))
    for name, values in options.items():
        if name not in schedule:
            ethanol.add(name, **values)
    arguments = {
        "strategy_name": "openff",
        "smiles_ligand": "CCO",
        "partial_charges_method": "gasteiger",  # independent of the conformer, so the reference can repeat it
        "forcefields": FORCEFIELDS,
        "write_system_xml": False,
        **kwargs,
    }
    return FES(restart=False).create_alchemical_states(groups=[ethanol], **arguments)[0]


def _ethanol():
    from openff.toolkit import Molecule

    molecule = Molecule.from_smiles("CCO")
    molecule.assign_partial_charges("gasteiger")
    return molecule


def _nonbonded_charges(system):
    """Charges in the NonbondedForce, including those held in parameter offsets (ChargeScaling)."""
    nb = oracle.nonbonded_force(system)
    charges = np.array([nb.getParticleParameters(i)[0].value_in_unit(unit.elementary_charge) for i in range(nb.getNumParticles())])
    defaults = {nb.getGlobalParameterName(i): nb.getGlobalParameterDefaultValue(i) for i in range(nb.getNumGlobalParameters())}
    for k in range(nb.getNumParticleParameterOffsets()):
        parameter, index, charge_scale, _, _ = nb.getParticleParameterOffset(k)
        charges[index] += defaults[parameter] * charge_scale
    return charges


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
    topology = Topology.from_pdb(os.path.join(state.work_dir, "topology.pdb"), unique_molecules=[ethanol, Molecule.from_smiles("O")])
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
    """The force field used to assign its own AM1-BCC charges whatever the method."""
    state = _openff_state({"ChargeScaling": 1.0})
    np.testing.assert_allclose(_nonbonded_charges(state.system)[ETHANOL], np.asarray(_ethanol().partial_charges.m), atol=1e-6)


def test_hydrogen_mass_none_leaves_masses_unchanged(in_tmp_path):
    """``hydrogen_mass=None`` used to raise, although the docstring says it leaves masses unchanged."""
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
