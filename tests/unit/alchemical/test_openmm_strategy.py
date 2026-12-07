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


def test_platform_names_in_any_case():
    from fes_ml.alchemical.strategies.openmm_strategy import openmm_platform

    assert openmm_platform("reference").getName() == "Reference"
    with pytest.raises(ValueError, match="no platform 'warp'"):
        openmm_platform("warp")
    assert "dynamics.platform: use one of" in str(
        pytest.raises(protocol.ProtocolError, protocol.check, {**OPENMM, "dynamics": {**OPENMM["dynamics"], "platform": "warp"}}).value
    )
    assert protocol.check({**OPENMM, "dynamics": {**OPENMM["dynamics"], "platform": "cuda"}})


def _vacuum_energy(*arguments, **options):
    make_system, _, positions = read_files(*arguments, **options)
    return _energy(make_system(nonbondedMethod=app.NoCutoff), positions, "Reference")


@pytest.fixture
def three_waters(tmp_path):
    """Three waters of the water box, as Amber, CHARMM (with parameters) and PDB files."""
    parmed = pytest.importorskip("parmed")
    structure = parmed.load_file(WATER + ".prm7", xyz=WATER + ".rst7")[":2-4"]
    structure.box = None
    files = {name: str(tmp_path / f"w.{name}") for name in ("parm7", "rst7", "psf", "crd", "pdb", "par", "rtf")}
    structure.save(files["parm7"], format="amber")
    structure.save(files["rst7"], format="rst7")
    structure.save(files["psf"])
    structure.save(files["crd"], format="charmmcrd")
    structure.save(files["pdb"])
    parmed.charmm.CharmmParameterSet.from_structure(structure).write(par=files["par"], top=files["rtf"])
    return files


def test_charmm_files_give_the_energy_of_the_amber_files(three_waters):
    files = three_waters
    amber = _vacuum_energy(files["parm7"], files["rst7"])
    assert _vacuum_energy(files["psf"], files["crd"], parameter_files=[files["rtf"], files["par"]]) == pytest.approx(amber, abs=1e-4)
    # A PDB file keeps 3 decimals of the positions (in A)
    assert _vacuum_energy(files["psf"], files["pdb"], parameter_files=[files["rtf"], files["par"]]) == pytest.approx(amber, abs=0.1)
    with pytest.raises(ValueError, match="needs parameter_files"):
        read_files(files["psf"], files["crd"])
    assert [residue.name for residue in read_topology(files["psf"]).residues()] == ["HOH"] * 3


def test_pdb_files_take_openmm_force_fields(three_waters):
    energy = _vacuum_energy(three_waters["pdb"], force_fields=["amber14/tip3p.xml"])
    # The same TIP3P water as the Amber files; the PDB keeps 3 decimals of the positions
    assert energy == pytest.approx(_vacuum_energy(three_waters["parm7"], three_waters["rst7"]), abs=0.1)
    assert read_topology(three_waters["pdb"]).getNumAtoms() == 9


def test_gromacs_files_are_read_as_parmed_reads_them(tmp_path):
    parmed = pytest.importorskip("parmed")
    structure = parmed.load_file(GAS + ".prm7", xyz=GAS + ".rst7")
    top, gro = str(tmp_path / "b.top"), str(tmp_path / "b.gro")
    structure.save(top)
    structure.save(gro)
    reference = parmed.load_file(top, xyz=gro)
    expected = _energy(reference.createSystem(nonbondedMethod=app.NoCutoff), reference.positions, "Reference")
    assert _vacuum_energy(top, gro) == pytest.approx(expected, abs=1e-4)
    with pytest.raises(ValueError, match="from a .gro file"):
        read_files(top, GAS + ".rst7")
    assert read_topology(top).getNumAtoms() == 12


def test_charmm_coordinates_from_a_pdb_file_give_the_box(three_waters, tmp_path):
    files = three_waters
    pdb = app.PDBFile(files["pdb"])
    pdb.topology.setPeriodicBoxVectors([mm.Vec3(2.5, 0, 0), mm.Vec3(0, 2.6, 0), mm.Vec3(0, 0, 2.7)] * unit.nanometer)
    boxed = str(tmp_path / "boxed.pdb")
    app.PDBFile.writeFile(pdb.topology, pdb.positions, boxed)

    make_system, _, _ = read_files(files["psf"], boxed, parameter_files=[files["rtf"], files["par"]])
    system = make_system(nonbondedMethod=app.PME, nonbondedCutoff=1.0 * unit.nanometer)
    assert system.usesPeriodicBoundaryConditions()
    box = system.getDefaultPeriodicBoxVectors()
    assert [box[i][i].value_in_unit(unit.nanometer) for i in range(3)] == pytest.approx([2.5, 2.6, 2.7])


def test_read_topology_errors(tmp_path):
    with pytest.raises(ValueError, match="does not exist"):
        read_topology(str(tmp_path / "missing.prm7"))
    unknown = tmp_path / "x.mol2"
    unknown.write_text("")
    with pytest.raises(ValueError, match="cannot read x.mol2"):
        read_topology(str(unknown))


@pytest.mark.parametrize(
    ("option", "message"),
    [({"nonbonded_method": "ewald"}, "nonbonded_method 'ewald'"), ({"constraints": "all-bonds"}, "constraints 'all-bonds'")],
)
def test_unknown_options_are_refused(option, message):
    from fes_ml.alchemical.strategies.openmm_strategy import OpenMMCreationStrategy

    with pytest.raises(ValueError, match=message):
        OpenMMCreationStrategy().create_alchemical_state(GAS + ".prm7", GAS + ".rst7", list(range(12)), {"ChargeScaling": 1.0}, **option)


def test_vacuum_state_with_hydrogen_mass_on_a_given_platform(monkeypatch, caplog):
    import logging
    import re

    from fes_ml.alchemical.strategies.openmm_strategy import OpenMMCreationStrategy

    monkeypatch.setenv("FES_ML_LOG_DEVEL", "1")  # report the energy before the modifications
    caplog.set_level(logging.DEBUG, logger="fes_ml.alchemical.strategies.base_strategy")
    state = OpenMMCreationStrategy().create_alchemical_state(
        GAS + ".prm7",
        GAS + ".rst7",
        list(range(12)),
        {"ChargeScaling": 1.0},
        nonbonded_method="none",
        constraints="none",
        hydrogen_mass=3.0,
        temperature=300.0,
        platform="reference",
    )
    assert state.context.getPlatform().getName() == "Reference"
    assert state.integrator.getTemperature().value_in_unit(unit.kelvin) == pytest.approx(300.0)

    prmtop = app.AmberPrmtopFile(GAS + ".prm7")
    positions = app.AmberInpcrdFile(GAS + ".rst7").getPositions()
    plain = prmtop.createSystem(nonbondedMethod=app.NoCutoff)
    heavy = prmtop.createSystem(nonbondedMethod=app.NoCutoff, hydrogenMass=3.0 * unit.amu)

    def masses(system):
        return [system.getParticleMass(i).value_in_unit(unit.dalton) for i in range(system.getNumParticles())]

    assert masses(state.system) == pytest.approx(masses(heavy))
    assert sum(masses(state.system)) == pytest.approx(sum(masses(plain)))
    hydrogens = [atom.index for atom in prmtop.topology.atoms() if atom.element.symbol == "H"]
    assert [masses(state.system)[i] for i in hydrogens] == pytest.approx([3.0] * 6)

    expected = _energy(plain, positions, "Reference")
    assert _energy(state.system, positions, "Reference") == pytest.approx(expected, abs=1e-6)
    reported = [float(m) for m in re.findall(r"Total potential energy: (\S+) kJ/mol", caplog.text)]
    assert reported and reported[0] == pytest.approx(expected, abs=1e-3)
