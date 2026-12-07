"""
Unit tests for fes_ml.FES using toy states with closed-form energies.

The toy states are two harmonic bonds with force constants k_0 and k_1 and the
same equilibrium length. The reduced potential of a sample with bond length r
at state l is u_l = 0.5 * k_l * (r - r0)^2 / (R T), so for every sample
u_1 / u_0 = k_1 / k_0, whichever state it was sampled at.
"""

import json

import numpy as np
import openmm as mm
import openmm.unit as unit
import pytest

from fes_ml import FES, Group
from fes_ml.alchemical import alchemical_factory
from fes_ml.io.checkpoint import Checkpoint

from .toy_systems import distance, harmonic_pair, harmonic_pair_energy, kT, pair_positions, toy_alchemical_state

K = [1000.0, 3000.0]
T = 300.0


def _groups(lambdas, **options):
    """One group, "default", of atom 0 with one modification (the strategy is replaced in these tests)."""
    return [Group("default", [0]).add("LJSoftCore", lambdas, **options)]


@pytest.fixture
def states(reference_platform):
    return [
        toy_alchemical_state(harmonic_pair(k), reference_platform, pair_positions(0.12), modifications={"Toy": i}, temperature=T)
        for i, k in enumerate(K)
    ]


def _new_fes(tmp_path, states, **kwargs):
    fes = FES(output_prefix=str(tmp_path / "fes"), restart=False, **kwargs)
    fes.alchemical_states = states
    return fes


def test_reduced_potentials_match_closed_form(tmp_path, states):
    fes = _new_fes(tmp_path, states, checkpoint_frequency=100)

    u_kln = np.asarray(fes.run_production_batch(niterations=4, nsteps=5), dtype=float)

    assert u_kln.shape == (2, 2, 4)
    # Every sample, from either state, obeys u_1 / u_0 = k_1 / k_0.
    np.testing.assert_allclose(u_kln[:, 1, :] / u_kln[:, 0, :], K[1] / K[0], rtol=1e-6)
    # The last sample matches the closed form exactly.
    r = distance(fes._positions)
    np.testing.assert_allclose(u_kln[-1, :, -1], [harmonic_pair_energy(k, r) / kT(T) for k in K], rtol=1e-6)


def test_checkpoint_frequency(tmp_path, states, monkeypatch):
    fes = _new_fes(tmp_path, states, checkpoint_frequency=3)
    saved_at = []
    monkeypatch.setattr(fes, "_save_state", lambda: saved_at.append(fes._iter))

    fes.run_single_state(niterations=6, nsteps=1, window=0)

    assert saved_at == [3, 6]


def test_checkpoint_frequency_one(tmp_path, states):
    fes = _new_fes(tmp_path, states, checkpoint_frequency=1)
    fes.run_single_state(niterations=2, nsteps=1, window=0)


def test_restart_after_crash_completes_all_samples(tmp_path, states):
    niterations = 6
    fes = _new_fes(tmp_path, states, checkpoint_frequency=3)

    # Make the second state crash during its 5th iteration.
    original_step = states[1].simulation.step
    calls = {"n": 0}

    def crashing_step(nsteps):
        calls["n"] += 1
        if calls["n"] == 5:
            raise RuntimeError("simulated crash")
        original_step(nsteps)

    states[1].simulation.step = crashing_step
    with pytest.raises(RuntimeError, match="simulated crash"):
        fes.run_production_batch(niterations=niterations, nsteps=2)
    states[1].simulation.step = original_step
    # The OpenMM state of the window is inside the checkpoint: there is no second file to disagree with it
    assert Checkpoint.load(str(tmp_path / "fes_checkpoint.h5")).openmm_state.startswith("<?xml")
    assert not list(tmp_path.glob("*.chk"))

    restarted = FES(output_prefix=str(tmp_path / "fes"), checkpoint_frequency=3, restart=True)
    restarted.alchemical_states = states
    u_kln = np.asarray(restarted.run_production_batch(niterations=niterations, nsteps=2), dtype=float)

    assert u_kln.shape == (2, 2, niterations)
    np.testing.assert_allclose(u_kln[:, 1, :] / u_kln[:, 0, :], K[1] / K[0], rtol=1e-6)


def test_recreate_uses_original_strategy_and_kwargs(tmp_path, states, monkeypatch):
    calls = []

    def fake_create(strategy_name="sire", *args, **kwargs):
        calls.append({"strategy_name": strategy_name, "modifications_kwargs": kwargs.get("modifications_kwargs")})
        return states[len(calls) % len(states) - 1]

    monkeypatch.setattr(alchemical_factory, "create_alchemical_state", fake_create)

    fes = FES(output_prefix=str(tmp_path / "fes"), restart=False)
    fes.create_alchemical_states(groups=_groups([0.0, 1.0], opt=1), strategy_name="openff")
    fes._positions = states[0].context.getState(getPositions=True).getPositions()
    fes._pbc = states[0].context.getState().getPeriodicBoxVectors()
    fes._save_state()
    original_calls = list(calls)
    calls.clear()

    FES(output_prefix=str(tmp_path / "fes"), restart=True, recreate_alchemical_states=True)

    assert calls == original_calls


def test_lambda_schedule_lengths_must_match(tmp_path):
    fes = FES(output_prefix=str(tmp_path / "fes"), restart=False)
    with pytest.raises(ValueError):
        fes.create_alchemical_states(groups=[Group("default", [0]).add("LJSoftCore", [0.0, 1.0]).add("ChargeScaling", [1.0])])


def _velocities(state):
    return np.asarray(state.context.getState(getVelocities=True).getVelocities()._value)


def test_set_velocities_single_window(states, tmp_path):
    fes = _new_fes(tmp_path, states)
    before = _velocities(states[0])

    fes.set_velocities(T, window=1)

    np.testing.assert_array_equal(_velocities(states[0]), before)


def test_set_velocities_window_zero_only_touches_window_zero(states, tmp_path):
    fes = _new_fes(tmp_path, states)
    before = _velocities(states[1])

    fes.set_velocities(T, window=0)

    np.testing.assert_array_equal(_velocities(states[1]), before)


def test_set_velocities_accepts_int_temperature(states, tmp_path):
    _new_fes(tmp_path, states).set_velocities(300)


def test_extra_positional_arguments_are_rejected(tmp_path):
    with pytest.raises(TypeError, match="positional argument"):
        FES(output_prefix=str(tmp_path / "fes"), restart=False).create_alchemical_states(_groups([1.0]), "sire", "extra")


@pytest.mark.parametrize(
    ("schedule", "message"),
    [
        ({}, "No modification has λ values"),
        ({"LJSoftCore": []}, "one λ value"),
        ({"LJSoftCore": [1.0, "a"]}, "one λ value"),
        ({"LJSoftCore": [1.0, float("nan")]}, "not a finite number"),
        ({"LJSoftCore": [True]}, "one λ value"),
        ({"LJSoftCore": [1.0, None], "ChargeScaling": [0.5, None]}, "Window 1 has no"),
    ],
)
def test_invalid_lambda_schedules_are_rejected_before_building_states(tmp_path, schedule, message, monkeypatch):
    monkeypatch.setattr(alchemical_factory, "create_alchemical_state", lambda *a, **k: pytest.fail("state built"))
    with pytest.raises(ValueError, match=message):
        group = Group("default", [0])
        for name, values in schedule.items():
            group.add(name, values)
        FES(output_prefix=str(tmp_path / "fes"), restart=False).create_alchemical_states(groups=[group])


def test_lambda_outside_unit_interval_warns(tmp_path, states, monkeypatch):
    monkeypatch.setattr(alchemical_factory, "create_alchemical_state", lambda *a, **k: states[0])
    with pytest.warns(UserWarning, match="outside"):
        FES(output_prefix=str(tmp_path / "fes"), restart=False).create_alchemical_states(groups=_groups([1.2]))


def test_checkpoint_holds_plain_data(tmp_path, states):
    """Checkpoints store arrays and counters, not the FES object or OpenMM objects."""

    fes = FES(output_prefix=str(tmp_path / "fes"), restart=False)
    fes.alchemical_states = states
    fes._lambda_schedule, fes._alchemical_atoms = {"Toy": [0.0, 1.0]}, [0]
    fes._positions = states[0].context.getState(getPositions=True).getPositions()
    fes._pbc = states[0].context.getState().getPeriodicBoxVectors()
    fes._iter, fes._U_kl = 3, [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]
    fes._save_state()

    import h5py

    assert fes.checkpoint_file.endswith("_checkpoint.h5")
    with h5py.File(fes.checkpoint_file, "r") as handle:
        assert handle.attrs["format"] == 3
        stored = json.loads(handle["checkpoint"].asstr()[()])
    assert stored["iteration"] == 3 and stored["u_kl"] == fes._U_kl and "alchemical_states" not in stored
    data = {"positions_nm": Checkpoint.load(fes.checkpoint_file).positions_nm}
    assert data["positions_nm"].shape == (len(fes._positions), 3)

    restored = FES(output_prefix=str(tmp_path / "fes"), restart=True)
    np.testing.assert_allclose(restored._positions, data["positions_nm"])
    assert restored._iter == 3 and restored._U_kl == fes._U_kl and restored._lambda_schedule == {"Toy": [0.0, 1.0]}


def test_a_file_that_is_not_a_checkpoint_is_refused(tmp_path):
    (tmp_path / "fes_checkpoint.h5").write_text("not a checkpoint")
    with pytest.raises(ValueError, match="is not a checkpoint of this fes-ml"):
        FES(output_prefix=str(tmp_path / "fes"), restart=True)


def test_default_strategy_is_openff(tmp_path, states, monkeypatch):
    used = []

    def fake_create(strategy_name, *args, **kwargs):
        used.append(strategy_name)
        return states[0]

    monkeypatch.setattr(alchemical_factory, "create_alchemical_state", fake_create)
    FES(output_prefix=str(tmp_path / "fes"), restart=False).create_alchemical_states(groups=_groups([1.0]))
    assert used == ["openff"]


@pytest.mark.parametrize("given", [{"top_file": "a.prm7"}, {"crd_file": "a.rst7"}, {"top_file": "a.prm7", "crd_file": "a.rst7"}])
def test_sire_files_without_strategy_name_ask_for_sire(tmp_path, monkeypatch, given):
    """Amber files without strategy_name are for the Sire strategy: say so, do not send them to OpenFF."""
    monkeypatch.setattr(alchemical_factory, "create_alchemical_state", lambda *a, **k: pytest.fail("no state may be built"))
    with pytest.raises(ValueError, match="strategy_name='sire'"):
        FES(output_prefix=str(tmp_path / "fes"), restart=False).create_alchemical_states(groups=_groups([1.0]), **given)


class _RecordingReporter:
    """An OpenMM reporter that records the Simulation of each report."""

    def __init__(self, interval=1):
        self.interval = interval
        self.simulations = []

    def describeNextReport(self, simulation):
        steps = self.interval - simulation.currentStep % self.interval
        return {"steps": steps, "periodic": None, "include": []}

    def report(self, simulation, state):
        self.simulations.append(simulation)


def test_reporters_function_gives_each_window_its_own_reporters(tmp_path, states):
    """Issue #11: in a batch run, each window gets the reporters made for it."""
    fes = _new_fes(tmp_path, states, checkpoint_frequency=0)
    made = {}

    def reporters(window):
        made[window] = _RecordingReporter()
        return [made[window]]

    fes.equilibrate(4, reporters=reporters)
    assert sorted(made) == [0, 1]
    for window, reporter in made.items():
        assert len(reporter.simulations) == 4
        assert all(simulation is states[window].simulation for simulation in reporter.simulations)

    fes.run_production_batch(niterations=2, nsteps=3, reporters=reporters)
    for window, reporter in made.items():
        assert len(reporter.simulations) == 6
        assert all(simulation is states[window].simulation for simulation in reporter.simulations)


def test_reporters_are_removed_when_a_window_finishes(tmp_path, states):
    """A reporter list goes to each window in turn, and no Simulation keeps it."""
    fes = _new_fes(tmp_path, states, checkpoint_frequency=0)
    reporter = _RecordingReporter()
    fes.run_production_batch(niterations=2, nsteps=3, reporters=[reporter])
    assert [s is states[0].simulation for s in reporter.simulations] == [True] * 6 + [False] * 6
    assert all(reporter not in state.simulation.reporters for state in states)


def test_reporters_function_needs_a_state_of_the_fes(tmp_path, states, reference_platform):
    fes = _new_fes(tmp_path, states)
    other = toy_alchemical_state(harmonic_pair(K[0]), reference_platform, pair_positions(0.12), modifications={"Toy": 0}, temperature=T)
    with pytest.raises(ValueError, match="reporters function"):
        fes.equilibrate(2, alchemical_state=other, reporters=lambda window: [])


def test_each_window_gets_its_own_seed(tmp_path, states, monkeypatch):
    seeds = []

    def fake_create(strategy_name="sire", *args, **kwargs):
        seeds.append(kwargs["integrator"].getRandomNumberSeed())
        return states[0]

    monkeypatch.setattr(alchemical_factory, "create_alchemical_state", fake_create)
    integrator = mm.LangevinMiddleIntegrator(300, 1, 0.002)
    fes = FES(output_prefix=str(tmp_path / "fes"), restart=False)
    fes.create_alchemical_states(groups=_groups([0.0, 0.5, 1.0]), integrator=integrator)
    assert seeds == [0, 0, 0]  # no seed: OpenMM chooses one for each Context
    integrator.setRandomNumberSeed(7)
    seeds.clear()
    fes.create_alchemical_states(groups=_groups([0.0, 0.5, 1.0]), integrator=integrator)
    assert seeds == [7, 8, 9] and integrator.getRandomNumberSeed() == 7


def test_velocities_from_a_temperature_with_a_unit(tmp_path, reference_platform):
    """Equipartition: N free particles at temperature T have a kinetic energy close to (3N - 3) kT / 2."""
    n = 5000
    system = mm.System()
    for _ in range(n):
        system.addParticle(12.0)
    positions = mm.unit.Quantity(np.zeros((n, 3)), mm.unit.nanometer)
    state = toy_alchemical_state(system, reference_platform, positions, temperature=10.0)
    fes = _new_fes(tmp_path, [state])

    fes.set_velocities(400.0 * mm.unit.kelvin, window=0)

    kinetic = state.context.getState(getEnergy=True).getKineticEnergy().value_in_unit(mm.unit.kilojoule_per_mole)
    assert kinetic == pytest.approx(0.5 * (3 * n - 3) * kT(400.0), rel=0.05)
    with pytest.raises(ValueError, match="The temperature must be a number or a Quantity"):
        fes.set_velocities("400 K")


def test_one_window_is_minimised_by_its_index(tmp_path, states):
    fes = _new_fes(tmp_path, states)
    fes.minimize(tolerance=1e-6 * mm.unit.kilojoule_per_mole / mm.unit.nanometer, window=1)
    # The minimum of the harmonic bond is at r0 = 0.1 nm; window 0 is not touched
    assert distance(states[1].context.getState(getPositions=True).getPositions()) == pytest.approx(0.1, abs=1e-5)
    assert distance(states[0].context.getState(getPositions=True).getPositions()) == pytest.approx(0.12)


def test_one_window_is_equilibrated_by_its_index(tmp_path, states):
    fes = _new_fes(tmp_path, states)
    steps = []
    states[1].simulation.step = steps.append
    fes.equilibrate(7, window=1)
    assert steps == [7]


def test_runs_need_alchemical_states(tmp_path):
    fes = FES(output_prefix=str(tmp_path / "fes"), restart=False)
    message = r"The alchemical states have not been created. Run `create_alchemical_states` first."
    with pytest.raises(RuntimeError, match=message):
        fes.minimize()
    with pytest.raises(RuntimeError, match=message):
        fes.equilibrate(1)
    with pytest.raises(RuntimeError, match=message):
        fes.run_production_batch(1, 1)
    with pytest.raises(RuntimeError, match=message):
        fes.run_replica_exchange(1, 1)
    with pytest.raises(RuntimeError, match=message):
        fes.run_switching(1, 1, 0)


def test_a_window_or_a_state_is_needed_and_must_be_a_state(tmp_path, states):
    fes = _new_fes(tmp_path, states)
    with pytest.raises(ValueError, match="Either alchemical_state or window must be provided."):
        fes.run_single_state(1, 1)
    for run in (fes.minimize, lambda alchemical_state: fes.equilibrate(1, alchemical_state=alchemical_state)):
        with pytest.raises(TypeError, match="alchemical_state must be an AlchemicalState object."):
            run(alchemical_state="window 0")
    with pytest.raises(TypeError, match="alchemical_state must be an AlchemicalState object."):
        fes.run_single_state(1, 1, alchemical_state="window 0")


@pytest.mark.parametrize(
    ("nswitches", "nsteps", "steps_between", "lambda_interval"),
    [(0, 1, 0, 1), (1, 0, 0, 1), (1, 1, -1, 1), (1, 1, 0, 0)],
)
def test_switching_numbers_must_be_valid(tmp_path, states, nswitches, nsteps, steps_between, lambda_interval):
    fes = _new_fes(tmp_path, states)
    with pytest.raises(ValueError, match="nswitches, nsteps and lambda_interval must be 1 or more, and steps_between 0 or more."):
        fes.run_switching(nswitches, nsteps, steps_between, lambda_interval=lambda_interval)


def test_resumed_switching_runs_only_the_direction_with_missing_switches(tmp_path, reference_platform):
    from fes_ml.io import output

    from .sampling.test_switching import _oscillator_states

    fes = FES(output_prefix=str(tmp_path / "osc"), restart=False)
    fes.alchemical_states = _oscillator_states(reference_platform)
    fes._lambda_schedule = {"Spring": [0.0, 1.0]}
    forward = fes.run_switching(nswitches=2, nsteps=3, steps_between=2, directions=["forward"])
    both = fes.run_switching(nswitches=2, nsteps=3, steps_between=2, resume=True)

    assert both["forward"] == forward["forward"] and len(both["reverse"]) == 2
    data = output.read_switching(output.switching_file(fes.output_prefix))
    np.testing.assert_array_equal(data.forward_work, forward["forward"])
    np.testing.assert_array_equal(data.reverse_work, both["reverse"])


@pytest.mark.parametrize(
    ("schedule", "message"),
    [
        ({}, "The λ schedule is empty."),
        ({"LJSoftCore": []}, "The λ schedule has no windows."),
        ({"LJSoftCore": [1.0, 0.0], "ChargeScaling": [1.0]}, "All λ parameters must have the same number of λ values"),
    ],
)
def test_schedules_of_checkpoints_are_checked(schedule, message):
    """A checkpoint gives its schedule straight to the states, without fes_ml.Group to check it."""
    with pytest.raises(ValueError, match=message):
        FES._check_lambda_schedule(schedule)


def test_recreating_the_states_needs_the_schedule_and_states(tmp_path, states, monkeypatch):
    fes = FES(output_prefix=str(tmp_path / "fes"), restart=False)
    with pytest.raises(ValueError, match="The checkpoint has no lambda schedule: create the alchemical states again."):
        fes._recreate_alchemical_states()

    monkeypatch.setattr(alchemical_factory, "create_alchemical_state", lambda *args, **kwargs: "not a state")
    fes._lambda_schedule, fes._alchemical_atoms = {"LJSoftCore:default": [1.0, 0.0]}, {"default": [0]}
    with pytest.raises(TypeError, match="alchemical_state must be an AlchemicalState object."):
        fes._recreate_alchemical_states()


def test_a_pickled_fes_keeps_its_settings_but_not_its_states(tmp_path, states, monkeypatch):
    import pickle

    fes = _new_fes(tmp_path, states, checkpoint_frequency=7)
    fes._lambda_schedule, fes._alchemical_atoms, fes._strategy_name = {"LJSoftCore:default": [1.0, 0.0]}, {"default": [0]}, "openmm"
    data = pickle.dumps(fes)

    copy = pickle.loads(data)
    assert (copy.output_prefix, copy.checkpoint_frequency, copy._strategy_name) == (fes.output_prefix, 7, "openmm")
    assert copy.alchemical_states == []

    made = []
    monkeypatch.setattr(
        alchemical_factory,
        "create_alchemical_state",
        lambda strategy_name, **kwargs: made.append(strategy_name) or states[len(made) - 1],
    )
    copy._recreate_alchemical_states()
    assert made == ["openmm", "openmm"] and copy.alchemical_states == states


def test_scoring_a_sample_keeps_the_configuration_of_the_other_windows(states):
    from fes_ml.sampling.shared_context import reduced_potentials, thermal_energy

    states[1].context.setPositions(pair_positions(0.2))
    source = states[0].context.getState(getPositions=True)
    reduced_potentials(states, source.getPositions(), source.getPeriodicBoxVectors(), thermal_energy(states[0]))
    kept = states[1].context.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    np.testing.assert_allclose(kept, pair_positions(0.2).value_in_unit(unit.nanometer))


def test_windows_at_different_temperatures_are_refused(tmp_path, states, reference_platform):
    states[1] = toy_alchemical_state(harmonic_pair(K[1]), reference_platform, pair_positions(0.12), modifications={"Toy": 1}, temperature=2 * T)
    with pytest.raises(ValueError, match="same temperature"):
        _new_fes(tmp_path, states).run_production_batch(niterations=1, nsteps=1)


def test_a_finished_batch_returns_its_samples_again(tmp_path, states):
    fes = _new_fes(tmp_path, states)
    first = fes.run_production_batch(niterations=2, nsteps=2)
    assert fes.run_production_batch(niterations=2, nsteps=2) == first


def test_a_restart_with_other_modifications_is_refused(tmp_path, states):
    fes = _new_fes(tmp_path, states, checkpoint_frequency=1)
    fes._modifications_kwargs = {"Toy:default": {"option": 1}}
    fes.run_single_state(1, 1, window=0)

    restarted = FES(output_prefix=str(tmp_path / "fes"), restart=False)
    restarted.alchemical_states = states
    restarted._provenance = fes.provenance
    restarted._modifications_kwargs = {"Toy:default": {"option": 2}}
    with pytest.raises(ValueError, match="mix two Hamiltonians"):
        restarted.run_single_state(1, 1, window=0)
