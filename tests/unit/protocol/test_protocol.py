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
    assert data["dynamics"]["nonbonded"] == {"method": "pme", "cutoff": "10 A", "dispersion_correction": None}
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
        ("sampling.production.method", "hremd", "'hremd' is not supported yet"),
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


def test_protocol_files_of_fes_ml_0_4_are_refused_with_a_pointer():
    old = {key: value for key, value in SIRE.items() if key != "alchemical_groups"}
    old["alchemical_groups"] = {"ligand": {"atoms": "0-11"}}
    old["lambda_schedule"] = {"LJSoftCore:ligand": [1.0, 0.0]}
    assert "lambda_schedule: not in protocol files since fes-ml 1.0" in _problems(old)
    with pytest.raises(protocol.ProtocolError, match="reads version 2, not 1"):
        protocol.check({**old, "schema_version": 1})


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


def test_newer_schema_is_refused():
    with pytest.raises(protocol.ProtocolError, match="reads version 2, not 3"):
        protocol.check(_with(SIRE, "schema_version", 3))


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
        assert f"benzene_window_{window}.h5" in files and "benzene.pickle" in files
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
    assert protocol.SCHEMA["dynamics"]["nonbonded"] == {"method": "pme", "cutoff": "10 A", "dispersion_correction": None}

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
