"""
OpenFF strategy against references built with OpenFF Interchange alone.

- decoupling: ``oracle.decoupling_reference_pme`` on a base system that the test builds from
  the PDB fes-ml wrote, with the same force fields, charges and MDConfig;
- charges (B36): ``partial_charges_method`` must reach the system;
- hydrogen masses (B4): ``None`` leaves masses alone; a float repartitions as Interchange does.
"""

import os

import numpy as np
import openmm as mm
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


CT_OFFXML = """<?xml version="1.0" encoding="utf-8"?>
<SMIRNOFF version="0.3" aromaticity_model="OEAroModel_MDL">
  <vdW version="0.4" potential="Lennard-Jones-12-6" combining_rules="Lorentz-Berthelot" scale12="0.0" scale13="0.0" scale14="0.5" scale15="1.0"
       cutoff="9.0*angstrom" switch_width="1.0*angstrom" periodic_method="cutoff" nonperiodic_method="no-cutoff">
    <Atom smirks="[*:1]" epsilon="0.5*kilojoule_per_mole" id="ct-heavy" sigma="0.10*nanometer"/>
    <Atom smirks="[#1:1]" epsilon="0.2*kilojoule_per_mole" id="ct-h" sigma="0.05*nanometer"/>
  </vdW>
</SMIRNOFF>
"""


def test_charge_transfer_in_vacuum_matches_pair_sum(tmp_path, reference_platform):
    """
    B23: ChargeTransfer hard-coded a periodic cutoff, so it failed in vacuum.

    Reference: -lambda * sum over ligand-water pairs of eps_i*eps_j*exp(-r/sqrt(sigma_i*sigma_j)),
    with OpenMM's switch from 0.5 to 0.6 nm.
    """
    from openff.toolkit import ForceField, Molecule, Topology

    from fes_ml.alchemical.modifications.charge_transfer import ChargeTransferModification

    ct_file = tmp_path / "ct.offxml"
    ct_file.write_text(CT_OFFXML)
    ethanol, water = _ethanol(), Molecule.from_smiles("O")
    ethanol.generate_conformers(n_conformers=1)
    water.generate_conformers(n_conformers=1)
    water_xyz = water.conformers[0].m_as("nanometer") + ethanol.conformers[0].m_as("nanometer")[2] + np.array([0.3, 0.0, 0.0])
    topology = Topology.from_molecules([ethanol, water])
    xyz = np.vstack([ethanol.conformers[0].m_as("nanometer"), water_xyz])

    system = (
        ForceField(*FORCEFIELDS).create_interchange(topology, charge_from_molecules=[ethanol]).to_openmm_system(combine_nonbonded_forces=True)
    )
    assert not system.usesPeriodicBoundaryConditions()
    lam = 0.7
    ChargeTransferModification().apply(
        system, ETHANOL, original_offxml=FORCEFIELDS, ct_offxml=str(ct_file), topology_off=topology, lambda_value=lam
    )

    force = system.getForce(system.getNumForces() - 1)
    assert force.getName() == "ChargeTransfer"
    force.setForceGroup(31)
    context = mm.Context(system, mm.VerletIntegrator(1.0), reference_platform)
    context.setPositions(xyz)
    energy = context.getState(getEnergy=True, groups={31}).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)

    eps = np.array([0.2 if atom.atomic_number == 1 else 0.5 for atom in topology.atoms])
    sig = np.array([0.05 if atom.atomic_number == 1 else 0.10 for atom in topology.atoms])
    reference = 0.0
    for i in ETHANOL:
        for j in range(len(ETHANOL), topology.n_atoms):
            r = np.linalg.norm(xyz[i] - xyz[j])
            switch = oracle._switch(np.array([r]), 0.6, 0.5)[0]
            reference -= lam * eps[i] * eps[j] * np.exp(-r / np.sqrt(sig[i] * sig[j])) * switch
    assert abs(reference) > 1e-6  # some pairs are inside the cutoff
    assert energy == pytest.approx(reference, rel=1e-6, abs=1e-9)
