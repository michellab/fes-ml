"""The openmm strategy: systems read from topology and coordinate files with OpenMM's own readers."""

import os

import openmm as mm
import openmm.app as app
import openmm.unit as unit
import pytest

from fes_ml import FES, Group, protocol
from fes_ml.alchemical.strategies.openmm_strategy import read_files, read_topology

DATA = os.path.join(os.path.dirname(__file__), "..", "..", "test_data")
WATER = os.path.join(DATA, "benzene_gaff2_water")
GAS = os.path.join(DATA, "benzene_sage_gas")


def _energy(system, positions, platform="CPU"):
    context = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName(platform))
    context.setPositions(positions)
    return context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)


def test_fully_coupled_window_has_the_energy_of_the_amber_files(tmp_path):
    fes = FES(output_prefix=str(tmp_path / "fes"), restart=False)
    ligand = Group("ligand", atoms="0-11").add("ChargeScaling", [1.0, 0.0])
    states = fes.create_alchemical_states(
        groups=[ligand],
        strategy_name="openmm",
        topology_file=WATER + ".prm7",
        coordinates_file=WATER + ".rst7",
        cutoff=0.9 * unit.nanometer,
        pressure=1.0,
        platform="CPU",
        work_dir=str(tmp_path / "work"),
    )
    prmtop, inpcrd = app.AmberPrmtopFile(WATER + ".prm7"), app.AmberInpcrdFile(WATER + ".rst7")
    reference = prmtop.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=0.9 * unit.nanometer, constraints=app.HBonds)
    reference.setDefaultPeriodicBoxVectors(*inpcrd.getBoxVectors())
    positions = inpcrd.getPositions()

    state = states[0]
    assert any(isinstance(force, mm.MonteCarloBarostat) for force in state.system.getForces())
    # The constraints of the alchemical atoms are removed, so their bond terms come back: compare without bonds
    nonbonded = [f for f in state.system.getForces() if isinstance(f, mm.NonbondedForce)]
    assert len(nonbonded) == 1 and nonbonded[0].getUseDispersionCorrection()
    without_bonds = [mm.XmlSerializer.clone(s) for s in (state.system, reference)]
    for system in without_bonds:
        for index in reversed(range(system.getNumForces())):
            if isinstance(system.getForce(index), (mm.HarmonicBondForce, mm.MonteCarloBarostat)):
                system.removeForce(index)
    assert _energy(without_bonds[0], positions) == pytest.approx(_energy(without_bonds[1], positions), abs=1e-3)
    assert _energy(states[1].system, positions) < _energy(state.system, positions)  # the benzene charges are off


def test_vacuum_settings_and_unknown_files(tmp_path):
    make_system, topology, positions = read_files(GAS + ".prm7", GAS + ".rst7")
    system = make_system(nonbondedMethod=app.NoCutoff)
    assert system.getNumParticles() == 12 and not system.usesPeriodicBoundaryConditions()
    assert [residue.name for residue in read_topology(WATER + ".prm7").residues()][:2] == ["LIG", "HOH"]

    for arguments, message in (
        ((str(tmp_path / "x.prm7"), GAS + ".rst7"), "does not exist"),
        ((GAS + ".prm7", None), "needs a coordinates file"),
        ((GAS + ".rst7", GAS + ".rst7"), "cannot read"),
    ):
        with pytest.raises(ValueError, match=message):
            read_files(*arguments)
    pdb = tmp_path / "x.pdb"
    app.PDBFile.writeFile(topology, positions, str(pdb))
    with pytest.raises(ValueError, match="give force_fields"):
        read_files(str(pdb))


OPENMM = {
    "system": {"strategy": "openmm", "topology": WATER + ".prm7", "coordinates": WATER + ".rst7"},
    "alchemical_groups": {"ligand": {"selection": "resname LIG", "modifications": {"ChargeScaling": {"lambdas": [1.0, 0.0]}}}},
    "dynamics": {"temperature": "300 K", "pressure": "1 atm", "nonbonded": {"cutoff": "9 A"}, "platform": "CPU"},
    "sampling": {"production": {"iterations": 2, "steps_per_iteration": 2}},
}


def test_protocol_files_use_the_openmm_strategy():
    proto = protocol.check(OPENMM)
    assert proto.group_atoms("ligand") == list(range(12))
    kwargs = proto.create_kwargs()
    assert kwargs["strategy_name"] == "openmm" and kwargs["topology_file"].endswith(".prm7")
    assert kwargs["cutoff"] == 0.9 * unit.nanometer and kwargs["dispersion_correction"] is True

    def problems(**system):
        with pytest.raises(protocol.ProtocolError) as error:
            protocol.check({**OPENMM, "system": {"strategy": "openmm", **system}})
        return str(error.value)

    assert "system.topology: required by the openmm strategy" in problems(coordinates="x.rst7")
    assert "system.coordinates: required" in problems(topology="x.prm7")
    assert "a PDB or PDBx topology needs OpenMM force fields" in problems(topology="x.pdb")
    assert "only a PDB or PDBx topology uses them" in problems(topology="x.prm7", coordinates="x.rst7", force_fields=["a.xml"])
