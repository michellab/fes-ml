"""
The openff strategy on small molecules, against systems that OpenFF Interchange builds without fes-ml.

Ethanol with Gasteiger charges (they do not depend on the conformer), in vacuum or with a few waters.
The full solvated systems are in tests/integration/test_openff.py.
"""

import logging
import re

import openmm as mm
import openmm.app as app
import openmm.unit as unit
import pytest

pytest.importorskip("openff.toolkit")
pytest.importorskip("openff.interchange")

from openff.interchange.components.mdconfig import MDConfig  # noqa: E402
from openff.toolkit import ForceField, Molecule, Topology  # noqa: E402
from openff.units import unit as offunit  # noqa: E402

from fes_ml.alchemical.strategies.openff_strategy import OpenFFCreationStrategy as Strategy  # noqa: E402

FORCEFIELDS = ["openff_unconstrained-2.0.0.offxml", "tip3p.offxml"]
ETHANOL = list(range(9))
ETHANOL_HYDROGENS = [3, 4, 5, 6, 7, 8]  # in the order of the SMILES "CCO"


def _ethanol():
    molecule = Molecule.from_smiles("CCO")
    molecule.assign_partial_charges("gasteiger")
    return molecule


def _interchange(molecules, forcefields=FORCEFIELDS, mdconfig=None):
    """The Interchange of ``molecules`` with the vacuum MDConfig of fes-ml, built without fes-ml."""
    interchange = ForceField(*forcefields).create_interchange(Topology.from_molecules(molecules), charge_from_molecules=molecules[:1])
    config = MDConfig()
    for key, value in (mdconfig or Strategy._MDCONFIG_DICT_VACUUM).items():
        setattr(config, key, value)
    config.apply(interchange)
    return interchange


def _reference_system(molecules, **options):
    return _interchange(molecules).to_openmm_system(combine_nonbonded_forces=True, add_constrained_forces=True, **options)


def _energy(system, positions):
    context = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
    context.setPositions(positions)
    return context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)


def _masses(system):
    return [system.getParticleMass(i).value_in_unit(unit.dalton) for i in range(system.getNumParticles())]


def _positions(state):
    return state.context.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(unit.nanometer)


def _create(**kwargs):
    arguments = {
        "alchemical_atoms": ETHANOL,
        "lambda_schedule": {"ChargeScaling": 1.0},
        "smiles_ligand": "CCO",
        "partial_charges_method": "gasteiger",
        "forcefields": FORCEFIELDS,
        "write_pdb": False,
        "write_system_xml": False,
        **kwargs,
    }
    return Strategy().create_alchemical_state(**arguments)


def test_vacuum_state_has_the_energy_of_the_interchange_system(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("FES_ML_LOG_DEVEL", "1")  # report the energy before the modifications
    caplog.set_level(logging.DEBUG, logger="fes_ml.alchemical.strategies.base_strategy")
    work_dir = tmp_path / "work"
    state = _create(alchemical_atoms=None, hydrogen_mass=None, write_pdb=True, write_system_xml=True, work_dir=str(work_dir))

    # No alchemical atoms: the whole ligand (the first chain), here all atoms
    assert state.modifications == {"ChargeScaling": 1.0}
    reference = _reference_system([_ethanol()])
    assert not state.system.usesPeriodicBoundaryConditions()
    assert not any(isinstance(force, mm.MonteCarloBarostat) for force in state.system.getForces())
    assert _masses(state.system) == pytest.approx(_masses(reference))  # hydrogen_mass=None leaves the masses alone

    positions = state.context.getState(getPositions=True).getPositions()
    expected = _energy(reference, positions)
    assert _energy(state.system, positions) == pytest.approx(expected, abs=1e-6)
    reported = [float(m) for m in re.findall(r"Total potential energy: (\S+) kJ/mol", caplog.text)]
    assert reported and reported[0] == pytest.approx(expected, abs=1e-3)

    # The files: the PDB of the topology, and the System of the state
    assert app.PDBFile(str(work_dir / "topology.pdb")).topology.getNumAtoms() == 9
    written = mm.XmlSerializer.deserialize((work_dir / "system.xml").read_text())
    assert _energy(written, positions) == pytest.approx(expected, abs=1e-6)


@pytest.mark.parametrize("hydrogen_mass", [3.0, 3.0 * unit.amu])
def test_hydrogen_mass_repartitioning_conserves_the_mass(hydrogen_mass):
    state = _create(hydrogen_mass=hydrogen_mass)
    masses, original = _masses(state.system), _masses(_reference_system([_ethanol()]))
    assert sum(masses) == pytest.approx(sum(original))
    assert [masses[i] for i in ETHANOL_HYDROGENS] == pytest.approx([3.0] * 6)
    assert masses[0] == pytest.approx(original[0] - 3 * (3.0 - original[3]))  # the CH3 carbon gives the mass of 3 hydrogens


def test_hydrogen_mass_of_a_wrong_type():
    with pytest.raises(ValueError, match="Hydrogen mass must be None, a float"):
        _create(hydrogen_mass="heavy")


@pytest.mark.filterwarnings("ignore:Preset charges were provided")
def test_hmr_with_virtual_sites_matches_interchange():
    """``_apply_hmr`` is used when Interchange cannot repartition masses with virtual sites; this Interchange can, so it is the reference."""
    ethanol = _ethanol()
    ethanol.generate_conformers(n_conformers=1)
    water = Molecule.from_mapped_smiles("[H:1][O:2][H:3]")  # bonds with the hydrogen first
    water.generate_conformers(n_conformers=1)
    interchange = _interchange([ethanol, water, water], forcefields=["openff_unconstrained-2.0.0.offxml", "tip4p_fb.offxml"])
    system = interchange.to_openmm_system(combine_nonbonded_forces=True)
    assert any(system.isVirtualSite(i) for i in range(system.getNumParticles()))
    original = _masses(system)

    repartitioned = _masses(Strategy._apply_hmr(interchange, system, 3.0 * unit.amu))
    assert repartitioned == pytest.approx(_masses(interchange.to_openmm_system(combine_nonbonded_forces=True, hydrogen_mass=3.0)))
    assert sum(repartitioned) == pytest.approx(sum(original))
    assert [repartitioned[i] for i in ETHANOL_HYDROGENS] == pytest.approx([3.0] * 6)
    assert repartitioned[9:] == pytest.approx(original[9:])  # the waters are rigid: their masses stay


def test_hmr_falls_back_when_interchange_refuses_virtual_sites(monkeypatch):
    """Older Interchange raises for HMR with virtual sites; the strategy then repartitions the masses itself."""
    from openff.interchange import Interchange
    from openff.interchange.exceptions import UnsupportedExportError

    to_openmm_system = Interchange.to_openmm_system

    def refuse_hmr(self, *args, **kwargs):
        if "hydrogen_mass" in kwargs:
            raise UnsupportedExportError("HMR with virtual sites")
        return to_openmm_system(self, *args, **kwargs)

    monkeypatch.setattr(Interchange, "to_openmm_system", refuse_hmr)
    state = _create(hydrogen_mass=3.0, alchemical_atoms={"default": ETHANOL})
    masses, original = _masses(state.system), _masses(_reference_system([_ethanol()]))
    assert sum(masses) == pytest.approx(sum(original))
    assert [masses[i] for i in ETHANOL_HYDROGENS] == pytest.approx([3.0] * 6)


def test_packed_waters_with_a_vacuum_mdconfig_have_no_barostat():
    """The barostat was added because packmol gives the topology a box, and OpenMM refused the non-periodic system."""
    state = _create(
        smiles_solvent="O",
        mdconfig_dict=Strategy._MDCONFIG_DICT_VACUUM,
        packmol_kwargs={"number_of_copies": {"solvent": 2}},
        pressure=1.0 * unit.atmosphere,
    )
    assert state.system.getNumParticles() == 9 + 2 * 3
    assert not state.system.usesPeriodicBoundaryConditions()
    assert not any(isinstance(force, mm.MonteCarloBarostat) for force in state.system.getForces())


def test_solvated_state_is_periodic_with_a_barostat():
    # A low density, so that the box is larger than twice the 12 A cutoff of the default MDConfig
    state = _create(
        smiles_solvent="[H:2][O:1][H:3]",
        packmol_kwargs={"number_of_copies": {"solvent": 3}, "target_density": 0.008 * offunit.gram / offunit.milliliter},
        pressure=1.5,
        temperature=300.0,
    )
    system = state.system
    assert system.usesPeriodicBoundaryConditions() and system.getNumParticles() == 9 + 3 * 3
    (barostat,) = [force for force in system.getForces() if isinstance(force, mm.MonteCarloBarostat)]
    assert barostat.getDefaultPressure().value_in_unit(unit.bar) == pytest.approx(1.5)
    assert barostat.getDefaultTemperature().value_in_unit(unit.kelvin) == pytest.approx(300.0)
    (nonbonded,) = [force for force in system.getForces() if isinstance(force, mm.NonbondedForce)]
    assert nonbonded.getNonbondedMethod() == mm.NonbondedForce.PME
    assert nonbonded.getCutoffDistance().value_in_unit(unit.nanometer) == pytest.approx(1.2)
    # The mapped SMILES puts the water oxygen first
    assert [atom.element.symbol for atom in state.topology.atoms()][9:12] == ["O", "H", "H"]


@pytest.fixture
def ethanol_files(tmp_path):
    """Ethanol with one conformer, as an SDF file and a PDB file."""
    ethanol = Molecule.from_smiles("CCO")
    ethanol.generate_conformers(n_conformers=1)
    files = {"sdf": str(tmp_path / "ethanol.sdf"), "pdb": str(tmp_path / "ethanol.pdb")}
    ethanol.to_file(files["sdf"], "SDF")
    ethanol.to_topology().to_file(files["pdb"])
    return ethanol, files


def test_ligand_from_an_sdf_file_keeps_its_geometry(ethanol_files):
    ethanol, files = ethanol_files
    state = _create(smiles_ligand=None, sdf_file_ligand=files["sdf"])
    # An SDF file keeps 4 decimals of the positions in A
    assert _positions(state) == pytest.approx(ethanol.conformers[0].m_as(offunit.nanometer), abs=1e-5)


def test_topology_from_a_pdb_file_keeps_its_geometry(ethanol_files):
    ethanol, files = ethanol_files
    state = _create(topology_pdb=files["pdb"])
    # A PDB keeps 3 decimals of the positions in A
    assert _positions(state) == pytest.approx(ethanol.conformers[0].m_as(offunit.nanometer), abs=1e-4)


def test_molecules_from_smiles_mapped_smiles_and_sdf(tmp_path):
    assert Strategy.is_mapped_smiles("[H:2][O:1][H:3]") and not Strategy.is_mapped_smiles("O")
    assert [atom.symbol for atom in Strategy._create_ligand_molecule(None, "[H:2][O:1][H:3]").atoms] == ["O", "H", "H"]
    assert [atom.symbol for atom in Strategy._create_ligand_molecule(None, "O").atoms] == ["O", "H", "H"]
    with pytest.raises(ValueError, match="either an SDF file or a SMARTS"):
        Strategy._create_ligand_molecule(None, None)

    sdf = tmp_path / "methanol.sdf"
    methanol = Molecule.from_smiles("CO")
    methanol.generate_conformers(n_conformers=1)
    methanol.to_file(str(sdf), "SDF")
    assert Strategy._create_solvent_molecule(str(sdf), None).is_isomorphic_with(methanol)
    assert Strategy._create_solvent_molecule(None, "[H:2][O:1][H:3]").atoms[0].symbol == "O"
    assert Strategy._create_solvent_molecule(None, "CO").is_isomorphic_with(methanol)
    assert Strategy._create_solvent_molecule(None, None) is None


def test_solvate():
    ethanol, water = Molecule.from_smiles("CCO"), Molecule.from_smiles("O")
    ethanol.generate_conformers(n_conformers=1)
    # No solvent: the ligand alone
    assert Strategy._solvate({"ligand": ethanol, "protein": None, "solvent": None}).n_molecules == 1
    # One solvent molecule: no packmol, no box
    topology = Strategy._solvate({"ligand": ethanol, "protein": None, "solvent": water}, {"number_of_copies": {"solvent": 1}})
    assert topology.n_molecules == 2 and topology.box_vectors is None


def test_solvate_with_the_default_packmol_options(monkeypatch):
    """Without packmol_kwargs, packmol packs a cube at 1 g/mL (here with 20 waters, not the default 1000)."""
    monkeypatch.setitem(Strategy._N_MOLECULES, "solvent", 20)
    ethanol, water = Molecule.from_smiles("CCO"), Molecule.from_smiles("O")
    ethanol.generate_conformers(n_conformers=1)
    topology = Strategy._solvate({"ligand": ethanol, "protein": None, "solvent": water})
    assert topology.n_molecules == 21
    box = topology.box_vectors.m_as(offunit.centimeter)
    assert box[0][0] == pytest.approx(box[1][1]) == pytest.approx(box[2][2])
    mass = sum(atom.mass.m_as(offunit.dalton) for atom in topology.atoms) / 6.02214076e23  # g
    assert mass / box[0][0] ** 3 == pytest.approx(1.0, rel=0.2)  # g/mL; packmol pads the box a little


def test_alchemical_atoms(caplog):
    topology = app.Topology()
    chain = topology.addChain()
    residue = topology.addResidue("LIG", chain)
    for _ in range(101):
        topology.addAtom("C", app.element.carbon, residue)
    other = topology.addResidue("HOH", topology.addChain())
    topology.addAtom("O", app.element.oxygen, other)

    with caplog.at_level(logging.WARNING):
        assert Strategy._get_alchemical_atoms(topology, None) == list(range(101))  # the first chain
    assert "alchemical region is 101" in caplog.text
    assert Strategy._get_alchemical_atoms(topology, [3, 1]) == [3, 1]
    with pytest.raises(TypeError, match="must be a list of int"):
        Strategy._get_alchemical_atoms(topology, (3, 1))


def test_integrator():
    langevin = Strategy._create_integrator(300.0 * unit.kelvin, 2.0 / unit.picosecond, 2.0 * unit.femtosecond)
    assert isinstance(langevin, mm.LangevinIntegrator)
    assert langevin.getTemperature().value_in_unit(unit.kelvin) == pytest.approx(300.0)
    assert langevin.getFriction().value_in_unit(unit.picosecond**-1) == pytest.approx(2.0)
    assert langevin.getStepSize().value_in_unit(unit.picosecond) == pytest.approx(0.002)
    numbers = Strategy._create_integrator(310, 1.0, 0.001)
    assert numbers.getTemperature().value_in_unit(unit.kelvin) == pytest.approx(310.0)
    verlet = Strategy._create_integrator(None, 1.0, 0.004)
    assert isinstance(verlet, mm.VerletIntegrator) and verlet.getStepSize().value_in_unit(unit.picosecond) == pytest.approx(0.004)
    for arguments, name in ((("hot", 1.0, 0.001), "Temperature"), ((300, "high", 0.001), "Friction"), ((300, 1.0, "short"), "Timestep")):
        with pytest.raises(ValueError, match=f"{name} must be a float or a Quantity"):
            Strategy._create_integrator(*arguments)


def test_barostat():
    assert Strategy._create_barostat(None, 300.0) is None
    barostat = Strategy._create_barostat(1.0 * unit.atmosphere, 300.0 * unit.kelvin, frequency=50)
    assert barostat.getDefaultPressure().value_in_unit(unit.bar) == pytest.approx(1.01325)
    assert barostat.getDefaultTemperature().value_in_unit(unit.kelvin) == pytest.approx(300.0)
    assert barostat.getFrequency() == 50
    with pytest.raises(ValueError, match="Pressure must be"):
        Strategy._create_barostat("high", 300.0)
    with pytest.raises(ValueError, match="Temperature must be"):
        Strategy._create_barostat(1.0, "hot")
