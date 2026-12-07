"""Unit tests for protocol files (fes_ml.protocol) and the fes-ml command (fes_ml.cli)."""

import json
import os

import numpy as np
import openmm.unit as unit
import pytest

from fes_ml import FES, cli, protocol
from fes_ml.alchemical.groups import schedule_from_groups

from ..toy_systems import harmonic_pair, pair_positions, toy_alchemical_state

yaml = pytest.importorskip("yaml")  # protocol files need the protocol extra

SIRE = {
    "name": "benzene",
    "system": {"strategy": "sire", "topology": "inputs/system.prm7", "coordinates": "inputs/system.rst7"},
    "alchemical_groups": {
        "ligand": {
            "atoms": "0-11",
            "modifications": {
                "LJSoftCore": {"lambdas": [1.0, 0.5, 0.0], "include_attraction": True},
                "ChargeScaling": {"lambdas": [1.0, 0.0, 0.0]},
            },
        }
    },
    "dynamics": {
        "temperature": "300 K",
        "pressure": "1 atm",
        "timestep": "2 fs",
        "nonbonded": {"cutoff": "12 A", "dispersion_correction": True},
    },
    "sampling": {"production": {"iterations": 4, "steps_per_iteration": 3}},
}

OPENFF = {
    "system": {"ligand": {"smiles": "c1ccccc1"}, "solvent": {"smiles": "O", "count": 500}},
    "alchemical_groups": {"default": {"atoms": [0, 1, 2], "modifications": {"LJSoftCore": {"lambdas": [1.0, 0.0]}}}},
    "dynamics": {"temperature": "298.15 K"},
    "sampling": {"production": {"iterations": 2, "steps_per_iteration": 2}},
}


def _with(base, path, value):
    """A copy of ``base`` with the key at ``path`` (dotted) set to ``value``, or removed if value is ...."""
    data = json.loads(json.dumps(base))
    *parents, last = path.split(".")
    node = data
    for key in parents:
        node = node.setdefault(key, {})
    if value is ...:
        node.pop(last)
    else:
        node[last] = value
    return data


def _problems(data):
    with pytest.raises(protocol.ProtocolError) as error:
        protocol.check(data)
    return str(error.value)


def test_defaults_are_filled_in():
    data = protocol.check(OPENFF).data
    assert data["system"]["strategy"] == "openff"
    assert data["dynamics"]["timestep"] == "1 fs"
    assert data["dynamics"]["nonbonded"] == {
        "method": "pme",
        "cutoff": "10 A",
        "switching_distance": None,
        "dispersion_correction": None,
        "ewald_error_tolerance": None,
    }
    assert data["checkpoint"] == {"every": 10, "restart": True}
    assert data["execution"]["windows"] == "all"


def test_sire_protocol_gives_the_sire_arguments(tmp_path):
    proto = protocol.check(SIRE, path=str(tmp_path / "protocol.yaml"))
    kwargs = proto.create_kwargs()
    assert kwargs["strategy_name"] == "sire"
    assert kwargs["top_file"] == str(tmp_path / "inputs" / "system.prm7")
    atoms, schedule, options = schedule_from_groups(kwargs["groups"])
    assert atoms == {"ligand": list(range(12))}
    assert schedule == {"LJSoftCore:ligand": [1.0, 0.5, 0.0], "ChargeScaling:ligand": [1.0, 0.0, 0.0]}
    assert options == {"LJSoftCore:ligand": {"include_attraction": True}}
    assert kwargs["dynamics_kwargs"] == {
        "timestep": "2fs",
        "temperature": "300K",
        "integrator": "langevin_middle",
        "constraint": "h_bonds",
        "cutoff_type": "PME",
        "cutoff": "12A",
        "pressure": "1atm",
        "map": {"use_dispersion_correction": True},
    }
    integrator = kwargs["integrator"]
    assert integrator.getTemperature().value_in_unit(unit.kelvin) == pytest.approx(300.0)
    assert integrator.getStepSize().value_in_unit(unit.femtosecond) == pytest.approx(2.0)
    assert integrator.getFriction().value_in_unit(unit.picosecond**-1) == pytest.approx(1.0)


def test_openff_protocol_gives_the_openff_arguments():
    pytest.importorskip("openff.units")
    kwargs = protocol.check(OPENFF).create_kwargs()
    assert kwargs["strategy_name"] == "openff"
    assert schedule_from_groups(kwargs["groups"])[0] == {"default": [0, 1, 2]}
    assert (kwargs["smiles_ligand"], kwargs["smiles_solvent"]) == ("c1ccccc1", "O")
    assert kwargs["packmol_kwargs"] == {"number_of_copies": {"solvent": 500}}
    assert kwargs["pressure"] is None
    config = kwargs["mdconfig_dict"]
    assert config["coul_method"] == "pme" and config["constraints"] == "h-bonds"
    assert config["vdw_cutoff"].m_as("angstrom") == pytest.approx(10.0)
    assert config["switching_distance"].m_as("angstrom") == pytest.approx(9.0)
    # The run records these arguments in its provenance, as JSON
    from fes_ml import provenance

    json.dumps(provenance.jsonable(kwargs))


def test_options_go_to_the_strategy():
    data = _with(SIRE, "system.options", {"minimise_iterations": 0, "keep_tmp_files": False})
    kwargs = protocol.check(data).create_kwargs()
    assert kwargs["minimise_iterations"] == 0 and kwargs["keep_tmp_files"] is False


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        ("dynamics.temprature", "300 K", "dynamics.temprature: unknown key. Did you mean 'temperature'?"),
        ("dynamics.temperature", ..., "dynamics.temperature: required."),
        ("dynamics.temperature", "300", "dynamics.temperature: '300' is not a temperature with a unit"),
        ("dynamics.timestep", "2 s", "has the unit 's'"),
        ("alchemical_groups.ligand.modifications.ChargeScaling.lambdas", [1.0, 0.0], "different numbers of windows"),
        ("alchemical_groups.ligand.modifications.ChargeScaling.lambdas", "half", "expected a list of numbers"),
        ("alchemical_groups.ligand.modifications.LJSoftcore", {"lambdas": [1.0, 0.5, 0.0]}, "Did you mean 'LJSoftCore'?"),
        ("alchemical_groups.ligand.modifications", {"MLPotential": {"name": "ani2x"}}, "give lambdas to at least one modification"),
        ("sampling.production.method", "hremd", "'hremd' is not a production method"),
        ("sampling.seed", 0, "sampling.seed"),
        ("alchemical_groups.ligand", {"atoms": "11-0"}, "the range '11-0' goes down"),
        ("system.ligand", {"smiles": "C"}, "system.ligand: used only by the openff strategy."),
        ("system.strategy", "gromacs", "'gromacs' is not a strategy"),
        ("execution.windows", [0, 3], "the schedule has windows 0 to 2"),
        ("name", "my run", "name: use letters, digits"),
    ],
)
def test_problems_are_reported_with_their_place(path, value, message):
    assert message in _problems(_with(SIRE, path, value))


def test_openff_refuses_settings_it_cannot_apply():
    data = _with(_with(OPENFF, "dynamics.platform", "CUDA"), "dynamics.nonbonded.dispersion_correction", True)
    problems = _problems(data)
    assert "dynamics.platform" in problems and "dispersion_correction" in problems


def test_all_problems_are_reported_at_once():
    data = _with(_with(_with(SIRE, "dynamics.temprature", "1 K"), "sampling.production.iterations", 0), "checkpoint.every", -1)
    assert "3 problem(s)" in _problems(data)


def test_replica_exchange_runs_all_windows():
    data = _with(SIRE, "sampling.production.method", "replica-exchange")
    assert protocol.check(data).replica_exchange
    assert "replica exchange runs all windows together" in _problems(_with(data, "execution.windows", [0, 1]))


def test_atom_ranges():
    assert protocol.schema._atoms("0-3, 7, 10-11", "x") == [0, 1, 2, 3, 7, 10, 11]
    with pytest.raises(protocol.ProtocolError, match="more than once"):
        protocol.schema._atoms("0-3, 2", "x")


def test_the_resolved_protocol_reads_back_the_same(tmp_path):
    proto = protocol.check(SIRE)
    path = tmp_path / "resolved.yaml"
    path.write_text(proto.to_yaml())
    assert protocol.load(str(path)).data == proto.data


# ------------------------------------------------------------------------------------------
# Running, with toy states in place of a strategy
# ------------------------------------------------------------------------------------------


@pytest.fixture
def toy_run(tmp_path, monkeypatch, reference_platform):
    """A protocol whose states are toy harmonic pairs, and a log of the steps each state runs."""
    springs = [1000.0, 2000.0, 3000.0]
    states = [
        toy_alchemical_state(harmonic_pair(k), reference_platform, pair_positions(0.12), modifications={"Toy": i}, temperature=300.0)
        for i, k in enumerate(springs)
    ]
    steps = {i: 0 for i in range(3)}
    for i, state in enumerate(states):
        original = state.simulation.step

        def step(n, i=i, original=original):
            steps[i] += n
            original(n)

        state.simulation.step = step
    created = []

    def create(self, **kwargs):
        created.append(kwargs)
        self.alchemical_states = states
        self._lambda_schedule = schedule_from_groups(kwargs["groups"])[1]
        return states

    monkeypatch.setattr(FES, "create_alchemical_states", create)
    data = _with(_with(SIRE, "output", {"directory": "results"}), "sampling.minimisation.max_iterations", 5)
    data = _with(data, "checkpoint.every", 2)
    path = tmp_path / "protocol.yaml"
    path.write_text(yaml.safe_dump(data))
    return protocol.load(str(path)), steps, created


def test_run_writes_each_window_to_its_own_directory(toy_run):
    pytest.importorskip("pymbar")
    proto, steps, created = toy_run
    result = protocol.run(proto)

    assert len(created) == 1  # the states are created once
    for window in range(3):
        files = sorted(os.listdir(proto.window_dir(window)))
        assert f"benzene_window_{window}.h5" in files and "benzene_checkpoint.h5" in files
    assert steps == {0: 12, 1: 12, 2: 12}  # 4 iterations of 3 steps, no equilibration
    assert len(proto.window_files()) == 3
    with open(os.path.join(proto.output_dir, "result.json")) as handle:
        assert json.load(handle)["free_energy_kj_mol"] == pytest.approx(result.free_energy())
    resolved = protocol.load(os.path.join(proto.output_dir, "resolved.yaml"))
    assert resolved.data == proto.data


def test_rerun_skips_complete_windows_and_finishes_the_others(toy_run):
    proto, steps, _ = toy_run
    protocol.run(proto, windows=[0], analyse=False)
    assert steps == {0: 12, 1: 0, 2: 0}
    protocol.run(proto, windows=[0, 1], analyse=False)
    assert steps == {0: 12, 1: 12, 2: 0}
    assert not os.path.exists(os.path.join(proto.output_dir, "result.json"))


def test_run_restarts_a_window_from_its_checkpoint(toy_run):
    proto, steps, _ = toy_run
    from fes_ml.io import output

    protocol.run(proto, windows=[1], analyse=False)
    first = output.read_window(output.window_file(proto.window_prefix(1), 1)).u_kn
    # Make the window look as if it stopped after the checkpoint at iteration 2
    import h5py

    with h5py.File(output.window_file(proto.window_prefix(1), 1), "a") as handle:
        handle["reduced_potentials"].resize(3, axis=1)
    fes = FES(output_prefix=proto.window_prefix(1), restart=True)
    fes._U_kl, fes._iter = [list(row[:2]) for row in first], 2
    fes._save_state()

    protocol.run(proto, windows=[1], analyse=False)
    again = output.read_window(output.window_file(proto.window_prefix(1), 1)).u_kn
    assert steps[1] == 12 + 6  # two more iterations, no minimisation again
    np.testing.assert_array_equal(again[:, :2], first[:, :2])
    assert again.shape == (3, 4)


def test_run_with_replica_exchange(toy_run):
    pytest.importorskip("pymbar")
    proto, steps, created = toy_run
    proto = protocol.check(_with(proto.data, "sampling.production.method", "replica-exchange"), proto.path)
    result = protocol.run(proto)

    assert len(created) == 1
    assert steps == {0: 12, 1: 12, 2: 12}  # every window runs 4 iterations of 3 steps
    assert proto.window_files() == [os.path.join(proto.output_dir, f"benzene_window_{k}.h5") for k in range(3)]
    with open(os.path.join(proto.output_dir, "benzene_replica_exchange.json")) as handle:
        assert json.load(handle)["attempts"] == [2, 2]
    with open(os.path.join(proto.output_dir, "result.json")) as handle:
        assert json.load(handle)["free_energy_kj_mol"] == pytest.approx(result.free_energy())
    with pytest.raises(protocol.ProtocolError, match="do not select windows"):
        protocol.run(proto, windows=[1])

    # A rerun continues from the checkpoint, which is complete
    protocol.run(proto, analyse=False)
    assert steps == {0: 12, 1: 12, 2: 12}


def test_command_validates_and_runs(toy_run, capsys):
    proto, steps, _ = toy_run
    assert cli.main(["validate", proto.path]) == 0
    assert "is valid" in capsys.readouterr().out
    assert cli.main(["validate", proto.path, "--resolved"]) == 0
    assert yaml.safe_load(capsys.readouterr().out) == proto.data
    assert cli.main(["run", proto.path, "--window", "2", "--no-analysis"]) == 0
    assert steps == {0: 0, 1: 0, 2: 12}


def test_command_reports_problems(tmp_path, capsys):
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(_with(SIRE, "dynamics.temprature", "1 K")))
    assert cli.main(["validate", str(path)]) == 2
    assert "Did you mean 'temperature'?" in capsys.readouterr().err


# ------------------------------------------------------------------------------------------
# Two legs
# ------------------------------------------------------------------------------------------


def test_legs_are_the_protocol_with_their_changes():
    data = _with(SIRE, "legs", {"vacuum": {"dynamics": {"pressure": None}}, "water": None})
    proto = protocol.check(data)
    assert list(proto.legs) == ["vacuum", "water"]
    vacuum, water = proto.legs["vacuum"].data, proto.legs["water"].data
    assert vacuum["dynamics"]["pressure"] is None and water["dynamics"]["pressure"] == "1 atm"
    assert vacuum["dynamics"]["timestep"] == water["dynamics"]["timestep"] == "2 fs"
    assert proto.legs["vacuum"].output_dir.endswith(os.path.join(".", "vacuum")) or proto.legs["vacuum"].output_dir.endswith("vacuum")
    assert not proto.legs["water"].legs


@pytest.mark.parametrize(
    "legs, message",
    [
        ({"only": None}, "give two legs"),
        ({"a": None, "b": None, "c": None}, "give two legs"),
        ({"a": None, "b": {"dynamics": {"temprature": "1 K"}}}, "legs.b:"),
        ({"a": None, "b": {"legs": {"c": None, "d": None}}}, "a leg cannot have legs"),
    ],
)
def test_bad_legs_are_reported(legs, message):
    assert message in _problems(_with(SIRE, "legs", legs))


def test_run_with_legs_gives_the_first_leg_minus_the_second(toy_run, capsys):
    pytest.importorskip("pymbar")
    proto, steps, _ = toy_run
    data = yaml.safe_load(open(proto.path))
    data["legs"] = {"first": None, "second": {"sampling": {"production": {"iterations": 3}}}}
    path = os.path.join(os.path.dirname(proto.path), "legs.yaml")
    with open(path, "w") as handle:
        yaml.safe_dump(data, handle)
    legs = protocol.load(path)

    result = protocol.run(legs)
    assert steps == {0: 4 * 3 + 3 * 3, 1: 21, 2: 21}  # both legs ran every window
    first, second = (json.load(open(os.path.join(leg.output_dir, "result.json"))) for leg in legs.legs.values())
    assert first["n_samples"] == [4, 4, 4] and second["n_samples"] == [3, 3, 3]
    expected = first["leg_free_energy_kj_mol"] - second["leg_free_energy_kj_mol"]
    assert result.free_energy_kj_mol == pytest.approx(expected)
    assert result.uncertainty_kj_mol == pytest.approx(np.hypot(first["uncertainty_kj_mol"], second["uncertainty_kj_mol"]))
    with open(os.path.join(legs.output_dir, "result.json")) as handle:
        assert json.load(handle)["free_energy_kj_mol"] == pytest.approx(expected)

    # The analyse command gives the same, from the window files of the legs
    from fes_ml.cli import analyse

    files = [leg.window_files() for leg in legs.legs.values()]
    output = os.path.join(os.path.dirname(proto.path), "legs.json")
    assert analyse.main(["--leg", "first", *files[0], "--leg", "second", *files[1], "--json", output]) == 0
    assert "first minus second" in capsys.readouterr().out
    with open(output) as handle:
        assert json.load(handle)["free_energy_kj_mol"] == pytest.approx(expected, abs=1e-6)


def test_seed_sets_the_integrator_seed():
    assert protocol.check(SIRE).integrator().getRandomNumberSeed() == 0
    assert protocol.check(_with(SIRE, "sampling.seed", 42)).integrator().getRandomNumberSeed() == 42
    with pytest.raises(protocol.ProtocolError, match="sampling.seed"):
        protocol.check(_with(SIRE, "sampling.seed", 0))


def test_the_models_give_the_defaults_and_a_json_schema(capsys):
    from fes_ml.cli.main import main

    model = protocol.ProtocolModel.model_validate(SIRE)
    assert model.checkpoint.every == 10 and model.sampling.switching.directions == "both"
    assert protocol.SCHEMA["dynamics"]["nonbonded"] == {
        "method": "pme",
        "cutoff": "10 A",
        "switching_distance": None,
        "dispersion_correction": None,
        "ewald_error_tolerance": None,
    }

    schema = protocol.json_schema()
    assert schema["additionalProperties"] is False
    assert set(schema["required"]) == {"alchemical_groups", "dynamics", "sampling"}
    assert "modifications" in schema["$defs"]["AlchemicalGroup"]["properties"]
    dynamics = schema["$defs"]["Dynamics"]["properties"]
    assert dynamics["temperature"]["examples"] == ["298.15 K"] and dynamics["constraints"]["enum"] == ["none", "h-bonds"]
    assert main(["schema"]) == 0
    assert json.loads(capsys.readouterr().out)["title"] == "fes-ml protocol"


def test_unknown_keys_in_nested_sections_are_named():
    data = _with(_with(SIRE, "dynamics.nonbonded.metod", "pme"), "alchemical_groups.ligand.atom", 1)
    problems = _problems(data)
    assert "dynamics.nonbonded.metod: unknown key. Did you mean 'method'?" in problems
    assert "alchemical_groups.ligand.atom: unknown key. Did you mean 'atoms'?" in problems
    with pytest.raises(protocol.ProtocolError, match="expected a mapping"):
        protocol.check([1, 2])


def test_mts_gives_an_mts_integrator_and_puts_the_slow_forces_in_group_0(reference_platform):
    import openmm as mm
    from openmm.mtsintegrator import MTSLangevinIntegrator

    from ..toy_systems import pair_positions, toy_alchemical_state

    proto = protocol.check(_with(SIRE, "dynamics.mts", {"slow": ["LJSoftCore"], "inner_steps": 4}))
    assert proto.data["dynamics"]["mts"] == {"slow": ["LJSoftCore"], "inner_steps": 4}
    assert isinstance(proto.integrator(), MTSLangevinIntegrator)
    assert protocol.check(SIRE).data["dynamics"]["mts"] is None

    system = mm.System()
    for _ in range(2):
        system.addParticle(12.0)
    for name in ("LJSoftCore:ligand", "HarmonicBondForce"):
        force = mm.CustomBondForce("0")
        force.addBond(0, 1, [])
        force.setName(name)
        system.addForce(force)
    state = toy_alchemical_state(system, reference_platform, pair_positions(0.2))
    proto.set_force_groups([state])
    assert {f.getName(): f.getForceGroup() for f in system.getForces()} == {"LJSoftCore:ligand": 0, "HarmonicBondForce": 1}


@pytest.mark.parametrize(
    ("mts", "extra", "message"),
    [
        ({"slow": ["MLCorrection"]}, {}, "no alchemical group has the modification 'MLCorrection'"),
        ({"slow": ["LJSoftcore"]}, {}, "Did you mean 'LJSoftCore'"),
        ({"slow": []}, {}, "expected a list of modification names"),
        ({"slow": ["LJSoftCore"], "inner_steps": 0}, {}, "inner_steps"),
        ({"slow": ["LJSoftCore"]}, {"shared_context": True}, "does not work with dynamics.shared_context"),
    ],
)
def test_bad_mts_settings_are_reported(mts, extra, message):
    data = _with(SIRE, "dynamics.mts", mts)
    data["dynamics"].update(extra)
    assert message in _problems(data)


def _selecting(base, selection):
    data = json.loads(json.dumps(base))
    group = next(iter(data["alchemical_groups"].values()))
    group.pop("atoms")
    group["selection"] = selection
    return data


def test_a_group_gives_atoms_or_a_selection():
    assert "give one of atoms or selection" in _problems(_with(SIRE, "alchemical_groups.ligand.atoms", ...))
    both = _with(SIRE, "alchemical_groups.ligand.selection", "resname LIG")
    assert "give one of atoms or selection" in _problems(both)
    assert "use 'ligand' (openff)" in _problems(_selecting(SIRE, "name C1"))
    assert "'ligand' needs the openff strategy" in _problems(_selecting(SIRE, "ligand"))
    assert "'resname' reads a topology file, which openff does not have" in _problems(_selecting(OPENFF, "resname LIG"))


def test_ligand_selects_every_atom_of_the_openff_ligand():
    pytest.importorskip("openff.toolkit")
    proto = protocol.check(_selecting(OPENFF, "ligand"))
    assert proto.n_windows == 2
    assert proto.group_atoms("default") == list(range(12))  # benzene with its hydrogens
    assert ("group default", "selection 'ligand': LJSoftCore") in protocol.describe(proto)


def test_resname_selects_residues_of_an_amber_topology(tmp_path):
    from fes_ml.protocol.selection import SelectionError, select_atoms

    topology = os.path.join(os.path.dirname(__file__), "..", "..", "test_data", "benzene_gaff2_water.prm7")
    system = {"strategy": "sire", "topology": topology}
    assert select_atoms("resname LIG", system, str) == list(range(12))
    with pytest.raises(SelectionError, match="no residue"):
        select_atoms("resname XYZ", system, str)
    with pytest.raises(SelectionError, match="does not exist"):
        select_atoms("resname LIG", {**system, "topology": str(tmp_path / "missing.prm7")}, str)
    with pytest.raises(SelectionError, match="Amber topologies"):
        select_atoms("resname LIG", {**system, "topology": str(tmp_path / "x.gro")}, str)


def test_a_preset_gives_the_lambdas_of_a_group():
    data = _with(SIRE, "alchemical_groups.ligand.modifications", {"LJSoftCore": {"include_attraction": True}})
    data["alchemical_groups"]["ligand"]["preset"] = {"name": "decoupling", "charge_windows": 2, "vdw_windows": 3}
    proto = protocol.check(data)
    assert proto.lambda_schedule == {"ChargeScaling:ligand": [1.0, 0.0, 0.0, 0.0], "LJSoftCore:ligand": [1.0, 1.0, 0.5, 0.0]}
    assert proto.groups()[0].options("LJSoftCore") == {"include_attraction": True}
    resolved = yaml.safe_load(proto.to_yaml())
    assert "preset" not in resolved["alchemical_groups"]["ligand"] and protocol.check(resolved).lambda_schedule == proto.lambda_schedule

    data["alchemical_groups"]["ligand"]["modifications"]["LJSoftCore"]["lambdas"] = [1.0, 0.0]
    assert "the preset gives them" in _problems(data)
    data["alchemical_groups"]["ligand"]["preset"] = {"name": "decouple"}
    assert "with a name of ['decoupling', 'ml-interpolation']" in _problems(data)
    data["alchemical_groups"]["ligand"]["preset"] = {"name": "decoupling", "windows": 3}
    assert "preset: preset 'decoupling'" in _problems(data)


def test_hydrogen_mass_and_ewald_tolerance():
    from fes_ml.alchemical.strategies import openmm_strategy  # noqa: F401  (the strategy of these settings)

    data = _with(SIRE, "dynamics.hydrogen_mass", "3 amu")
    assert "dynamics.hydrogen_mass: not with the sire strategy" in _problems(data)
    data["system"]["strategy"] = "openmm"
    data["dynamics"]["nonbonded"].update({"ewald_error_tolerance": 1e-4, "dispersion_correction": None})
    kwargs = protocol.check(data).create_kwargs()
    assert kwargs["hydrogen_mass"] == 3 * unit.amu and kwargs["ewald_error_tolerance"] == 1e-4
    assert "only the openmm strategy sets it" in _problems(_with(OPENFF, "dynamics.nonbonded.ewald_error_tolerance", 1e-4))
    assert "expected a number above 0" in _problems(_with(OPENFF, "dynamics.nonbonded.ewald_error_tolerance", -1))
    assert "Use one of ['Da', 'amu']" in _problems(_with(OPENFF, "dynamics.hydrogen_mass", "3 kg"))


def test_openff_takes_the_hydrogen_mass_force_fields_and_no_cutoff():
    pytest.importorskip("openff.units")
    data = _with(_with(OPENFF, "dynamics.hydrogen_mass", "3 Da"), "system.force_fields", ["openff-2.2.0.offxml"])
    data = _with(_with(data, "dynamics.nonbonded.method", "none"), "dynamics.pressure", None)
    kwargs = protocol.check(data).create_kwargs()
    assert kwargs["hydrogen_mass"] == 3 * unit.dalton
    assert kwargs["forcefields"] == ["openff-2.2.0.offxml"]
    assert kwargs["mdconfig_dict"] == {"periodic": False, "constraints": "h-bonds", "vdw_method": "no-cutoff", "coul_method": "no-cutoff"}


# ------------------------------------------------------------------------------------------
# The rules of each strategy and section
# ------------------------------------------------------------------------------------------

OPENMM_PDB = _with(_with(SIRE, "system", {"strategy": "openmm", "topology": "system.pdb"}), "dynamics.nonbonded.dispersion_correction", None)


def test_openmm_force_fields_are_files_next_to_the_protocol_or_those_of_openmm(tmp_path):
    from fes_ml.alchemical.strategies import openmm_strategy  # noqa: F401  (the strategy of these settings)

    (tmp_path / "ligand.xml").write_text("<ForceField/>")
    data = _with(OPENMM_PDB, "system.force_fields", ["amber14-all.xml", "ligand.xml"])
    kwargs = protocol.check(data, path=str(tmp_path / "protocol.yaml")).create_kwargs()
    assert kwargs["force_fields"] == ["amber14-all.xml", str(tmp_path / "ligand.xml")]
    assert kwargs["topology_file"] == str(tmp_path / "system.pdb") and kwargs["coordinates_file"] is None


def test_sire_takes_the_platform():
    kwargs = protocol.check(_with(SIRE, "dynamics.platform", "CUDA")).create_kwargs()
    assert kwargs["dynamics_kwargs"]["platform"] == "CUDA"


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (
            _with(_with(OPENMM_PDB, "system.force_fields", ["a.xml"]), "system.ligand", {"smiles": "C"}),
            "system.ligand: used only by the openff strategy.",
        ),
        (_with(SIRE, "system.topology", ...), "system.topology: required by the sire strategy."),
        (_with(OPENFF, "system.topology", "system.prm7"), "system.topology: used only by the openmm and sire strategies."),
        (_with(OPENFF, "system.ligand", ...), "system.ligand: required by the openff strategy"),
        (_with(SIRE, "alchemical_groups", {}), "alchemical_groups: give at least one group"),
        (_with(SIRE, "dynamics.nonbonded.method", "none"), "dynamics.pressure: a system without periodic boundaries cannot use a barostat."),
        (_with(SIRE, "sampling.switching", {"steps": 10}), "sampling.switching.steps: used only by the switching method"),
        (
            _with(
                _with(
                    _with(_with(SIRE, "sampling.production.method", "switching"), "sampling.switching", {"steps": 10}),
                    "dynamics.shared_context",
                    True,
                ),
                "output.trajectory_every",
                100,
            ),
            "output.trajectory_every: the switching method does not write trajectories.",
        ),
        (_with(SIRE, "system.topology", 5), "system.topology: expected text."),
        (
            _with(SIRE, "alchemical_groups.ligand.atoms", "0-3, C1"),
            "alchemical_groups.ligand.atoms: 'C1' is not an atom index or a range such as '0-11'.",
        ),
        (
            _with(SIRE, "alchemical_groups.ligand.atoms", 3.5),
            "alchemical_groups.ligand.atoms: give a list of atom indices, or text such as '0-11'.",
        ),
        (_with(SIRE, "dynamics.shared_context", "yes"), "dynamics.shared_context: expected true or false."),
        (_with(SIRE, "execution.windows", "first"), "execution.windows: use 'all' or a non-empty list of window indices."),
        (_with(SIRE, "dynamics.platform", "GPU"), "dynamics.platform: use one of ['Reference', 'CPU', 'CUDA', 'OpenCL', 'HIP', 'Metal']."),
        (_with(OPENFF, "system.ligand.sdf", "benzene.sdf"), "system.ligand: give one of smiles or sdf"),
    ],
)
def test_rules_between_sections_are_reported(data, message):
    assert message in _problems(data)


def test_switching_runs_all_windows():
    data = _with(_with(SIRE, "sampling.production.method", "switching"), "sampling.switching", {"steps": 10})
    data = _with(_with(data, "dynamics.shared_context", True), "execution.windows", [0])
    assert "execution.windows: the switching method runs all windows in one job. Use 'all'." in _problems(data)
    one_window = _with(_with(data, "execution.windows", "all"), "alchemical_groups.ligand.modifications", {"LJSoftCore": {"lambdas": [1.0]}})
    assert "alchemical_groups: the switching method needs at least two windows" in _problems(one_window)


def test_the_known_keys_of_a_section():
    assert protocol.schema._known_keys(("dynamics", "nonbonded")) == [
        "method",
        "cutoff",
        "switching_distance",
        "dispersion_correction",
        "ewald_error_tolerance",
    ]
    assert "atoms" in protocol.schema._known_keys(("alchemical_groups", "ligand"))
    assert protocol.schema._known_keys(("dynamics", "temperature")) == []  # a value, not a section
    assert protocol.schema._known_keys(("dynamics", "temperature", "x")) == []


def test_the_type_of_a_field_without_its_metadata():
    from typing import Annotated, Optional

    assert protocol.schema._unwrap(Annotated[Optional[int], "metadata"]) is int
    assert protocol.schema._unwrap(Optional[Annotated[str, "metadata"]]) is str


def test_a_group_may_say_that_it_has_no_preset():
    data = _with(SIRE, "alchemical_groups.ligand.preset", None)
    assert protocol.check(data).lambda_schedule == protocol.check(SIRE).lambda_schedule


def test_a_file_that_is_not_yaml_is_refused(tmp_path):
    path = tmp_path / "broken.yaml"
    path.write_text("dynamics: {temperature: 300 K\n")
    with pytest.raises(protocol.ProtocolError, match="broken.yaml: not valid YAML"):
        protocol.load(str(path))


def test_a_selection_that_matches_nothing_is_reported_with_its_group():
    topology = os.path.join(os.path.dirname(__file__), "..", "..", "test_data", "benzene_gaff2_water.prm7")
    data = _with(_selecting(SIRE, "resname XYZ"), "system.topology", os.path.abspath(topology))
    proto = protocol.check(data)
    with pytest.raises(protocol.ProtocolError, match="alchemical_groups.ligand.selection: no residue of .* is named XYZ."):
        proto.group_atoms("ligand")


def test_mts_of_ml_potentials_covers_the_forces_of_the_model(reference_platform):
    import openmm as mm

    proto = protocol.check(_with(SIRE, "dynamics.mts", {"slow": ["MLPotential"]}))
    assert proto.data["dynamics"]["mts"] == {"slow": ["MLPotential"], "inner_steps": 2}  # the default of the guide
    system = mm.System()
    for _ in range(2):
        system.addParticle(12.0)
    for name in ("TorchForce", "HarmonicBondForce"):
        force = mm.CustomBondForce("0")
        force.addBond(0, 1, [])
        force.setName(name)
        system.addForce(force)
    proto.set_force_groups([toy_alchemical_state(system, reference_platform, pair_positions(0.2))])
    assert {f.getName(): f.getForceGroup() for f in system.getForces()} == {"TorchForce": 0, "HarmonicBondForce": 1}


def test_describe_a_protocol_with_legs():
    proto = protocol.check(_with(SIRE, "legs", {"vacuum": {"dynamics": {"pressure": None}}, "water": None}))
    rows = protocol.describe(proto)
    assert rows[:2] == [("name", "benzene"), ("legs", "vacuum minus water")]
    assert ("vacuum: windows", "3") in rows and ("water: group ligand", "12 atoms: LJSoftCore, ChargeScaling") in rows
    assert not any(key.endswith(": name") for key, _ in rows)


# ------------------------------------------------------------------------------------------
# Selections
# ------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("selection", "system", "message"),
    [
        ("ligand", {"strategy": "sire"}, "'ligand' selects the ligand of the openff strategy."),
        ("resname LIG", {"strategy": "openff"}, "'resname' reads a topology file, which openff does not have."),
        ("name C1", {"strategy": "sire"}, "'name C1' is not a selection. Use 'ligand' or 'resname' and residue names."),
        ("ligand", {"strategy": "openff", "ligand": None}, "'ligand' needs system.ligand."),
    ],
)
def test_selections_that_do_not_fit_the_strategy(selection, system, message):
    from fes_ml.protocol.selection import SelectionError, select_atoms

    with pytest.raises(SelectionError, match=message):
        select_atoms(selection, system, str)


def test_ligand_from_an_sdf_file(tmp_path):
    toolkit = pytest.importorskip("openff.toolkit")
    from fes_ml.protocol.selection import select_atoms

    molecule = toolkit.Molecule.from_smiles("CCO")
    molecule.generate_conformers(n_conformers=1)
    molecule.to_file(str(tmp_path / "ethanol.sdf"), "SDF")
    system = {"strategy": "openff", "ligand": {"sdf": "ethanol.sdf"}}
    assert select_atoms("ligand", system, lambda path: str(tmp_path / path)) == list(range(9))  # C2H6O


def test_resname_with_the_openmm_strategy(tmp_path):
    from fes_ml.protocol.selection import SelectionError, select_atoms

    topology = os.path.join(os.path.dirname(__file__), "..", "..", "test_data", "benzene_gaff2_water.prm7")
    system = {"strategy": "openmm", "topology": topology, "options": {}}
    assert select_atoms("resname LIG", system, str) == list(range(12))
    with pytest.raises(SelectionError, match="no residue of .* is named XYZ."):
        select_atoms("resname XYZ", system, str)
    with pytest.raises(SelectionError, match="does not exist"):
        select_atoms("resname LIG", {**system, "topology": str(tmp_path / "missing.prm7")}, str)


# ------------------------------------------------------------------------------------------
# Running: equilibration, trajectories, legs, and the command
# ------------------------------------------------------------------------------------------


def _dcd_frames(path):
    """The number of frames in the header of a DCD file (the int after the 'CORD' record)."""
    import struct

    with open(path, "rb") as handle:
        header = handle.read(12)
    assert header[4:8] == b"CORD"
    return struct.unpack("<i", header[8:12])[0]


def _changed(proto, *changes):
    data = proto.data
    for path, value in changes:
        data = _with(data, path, value)
    return protocol.check(data, proto.path)


def test_run_equilibrates_and_writes_trajectories(toy_run):
    proto, steps, _ = toy_run
    proto = _changed(proto, ("sampling.equilibration.steps", 5), ("output.trajectory_every", 3))
    protocol.run(proto, analyse=False)
    assert steps == {0: 17, 1: 17, 2: 17}  # 5 steps of equilibration and 4 iterations of 3 steps
    for window in range(3):
        assert _dcd_frames(os.path.join(proto.window_dir(window), "trajectory.dcd")) == 4


def test_replica_exchange_equilibrates_and_writes_trajectories(toy_run):
    proto, steps, _ = toy_run
    proto = _changed(
        proto, ("sampling.production.method", "replica-exchange"), ("sampling.equilibration.steps", 5), ("output.trajectory_every", 3)
    )
    protocol.run(proto, analyse=False)
    assert steps == {0: 17, 1: 17, 2: 17}
    for window in range(3):
        assert _dcd_frames(os.path.join(proto.window_dir(window), "trajectory.dcd")) == 4


def test_windows_outside_the_schedule_are_refused(toy_run):
    proto, steps, _ = toy_run
    with pytest.raises(protocol.ProtocolError, match=r"Windows \[3\] are not in the schedule \(0 to 2\)."):
        protocol.run(proto, windows=[0, 3])
    assert steps == {0: 0, 1: 0, 2: 0}


def test_legs_run_without_analysis_and_are_analysed_later(toy_run):
    pytest.importorskip("pymbar")
    proto, _, _ = toy_run
    legs = _changed(proto, ("legs", {"first": None, "second": {"sampling": {"production": {"iterations": 3}}}}))
    assert protocol.run(legs, analyse=False) is None
    assert not os.path.exists(os.path.join(legs.output_dir, "result.json"))

    result = protocol.analyse_protocol(legs)
    first, second = (json.load(open(os.path.join(leg.output_dir, "result.json"))) for leg in legs.legs.values())
    assert result.free_energy_kj_mol == pytest.approx(first["leg_free_energy_kj_mol"] - second["leg_free_energy_kj_mol"])
    with open(os.path.join(legs.output_dir, "result.json")) as handle:
        assert json.load(handle)["free_energy_kj_mol"] == pytest.approx(result.free_energy_kj_mol)


def test_command_runs_and_analyses_a_protocol(toy_run, capsys):
    pytest.importorskip("pymbar")
    proto, _, _ = toy_run
    assert cli.main(["run", proto.path]) == 0
    printed = capsys.readouterr().out
    assert "f(last state) - f(first state)" in printed
    with open(os.path.join(proto.output_dir, "result.json")) as handle:
        expected = json.load(handle)["free_energy_kj_mol"]

    assert cli.main(["analyse", proto.path]) == 0
    assert f"= {expected:.3f} +-" in capsys.readouterr().out
    # Window files, and the options of fes-ml-analyse after them
    assert cli.main(["analyse", *proto.window_files(), "--discard", "1", "--json", os.path.join(proto.output_dir, "files.json")]) == 0
    with open(os.path.join(proto.output_dir, "files.json")) as handle:
        assert json.load(handle)["n_samples"] == [3, 3, 3]


def test_command_refuses_unknown_options(capsys):
    with pytest.raises(SystemExit) as error:
        cli.main(["validate", "protocol.yaml", "--bogus"])
    assert error.value.code == 2
    assert "unrecognised arguments: --bogus" in capsys.readouterr().err


def test_the_command_module_runs_as_a_script(monkeypatch, capsys):
    import runpy
    import sys
    import warnings

    monkeypatch.setattr(sys, "argv", ["fes-ml", "schema"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # the module is already imported
        with pytest.raises(SystemExit) as error:
            runpy.run_module("fes_ml.cli.main", run_name="__main__")
    assert error.value.code == 0
    assert json.loads(capsys.readouterr().out)["title"] == "fes-ml protocol"


def test_a_mass_without_a_unit_gives_an_example():
    from fes_ml.protocol import schema

    with pytest.raises(ValueError, match="for example '3 amu'"):
        schema.quantity("3", "mass")


def test_switching_distance_is_set_and_checked():
    pytest.importorskip("openff.units")
    data = _with(OPENFF, "dynamics.nonbonded.switching_distance", "8 A")
    config = protocol.check(data).create_kwargs()["mdconfig_dict"]
    assert config["switching_distance"].m_as("angstrom") == pytest.approx(8.0)
    assert "dynamics.nonbonded.switching_distance: must be above 0 and below the cutoff." in _problems(
        _with(OPENFF, "dynamics.nonbonded.switching_distance", "12 A")
    )
    assert "dynamics.nonbonded.switching_distance: only the openff strategy sets it. Remove the key." in _problems(
        _with(SIRE, "dynamics.nonbonded.switching_distance", "8 A")
    )


def test_minimisation_tolerance_reaches_minimize(monkeypatch):
    from fes_ml.protocol import runner

    calls = []

    class FakeFES:
        def minimize(self, **kwargs):
            calls.append(kwargs)

    sampling = {"minimisation": {"max_iterations": 5, "tolerance": 2.0}, "equilibration": {"steps": 0}}
    runner._prepare(FakeFES(), sampling, window=1)
    assert calls[0]["max_iterations"] == 5 and calls[0]["window"] == 1
    assert calls[0]["tolerance"].value_in_unit(calls[0]["tolerance"].unit) == pytest.approx(2.0)


def test_the_output_directory_is_named_after_the_protocol_by_default(tmp_path):
    data = {key: value for key, value in SIRE.items() if key != "output"}
    proto = protocol.check({**data, "name": "benzene"}, str(tmp_path / "p.yaml"))
    assert proto.data["output"]["directory"] == "results_benzene"
    assert proto.output_dir == str(tmp_path / "results_benzene")
    assert protocol.check(_with(data, "output.directory", "here"), str(tmp_path / "p.yaml")).output_dir == str(tmp_path / "here")


def test_a_window_file_that_another_job_is_writing_is_not_complete(tmp_path, monkeypatch):
    import fes_ml.io.output as output
    from fes_ml.protocol import runner

    proto = protocol.check(SIRE, str(tmp_path / "p.yaml"))
    path = output.window_file(proto.window_prefix(0), 0)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, "w").close()

    def locked(path):
        raise OSError("unable to lock file")

    monkeypatch.setattr(output, "read_window", locked)
    assert runner._window_complete(proto, 0) is False
