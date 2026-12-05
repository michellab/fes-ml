"""
Unit tests for fes_ml.FES using toy states with closed-form energies.

The toy states are two harmonic bonds with force constants k_0 and k_1 and the
same equilibrium length. The reduced potential of a sample with bond length r
at state l is u_l = 0.5 * k_l * (r - r0)^2 / (R T), so for every sample
u_1 / u_0 = k_1 / k_0, whichever state it was sampled at.
"""

import numpy as np
import openmm as mm
import pytest

import fes_ml.fes as fes_module
from fes_ml import FES

from .toy_systems import distance, harmonic_pair, harmonic_pair_energy, kT, pair_positions, toy_alchemical_state

K = [1000.0, 3000.0]
T = 300.0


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

    monkeypatch.setattr(fes_module.alchemical_factory, "create_alchemical_state", fake_create)

    fes = FES(output_prefix=str(tmp_path / "fes"), restart=False)
    fes.create_alchemical_states(
        lambda_schedule={"Toy": [0.0, 1.0]},
        alchemical_atoms=[0],
        modifications_kwargs={"Toy": {"opt": 1}},
        strategy_name="openff",
    )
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
        fes.create_alchemical_states(lambda_schedule={"A": [0.0, 1.0], "B": [1.0]}, alchemical_atoms=[0])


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


def test_emle_kwargs_is_passed_to_emle_with_a_deprecation_warning(tmp_path, states, monkeypatch):
    """``emle_kwargs`` (documented in the README) used to be ignored."""
    calls = []

    def fake_create(strategy_name="sire", *args, **kwargs):
        calls.append(kwargs)
        return states[0]

    monkeypatch.setattr(fes_module.alchemical_factory, "create_alchemical_state", fake_create)
    given = {"EMLEPotential": {"device": "cpu"}}

    with pytest.warns(DeprecationWarning, match="emle_kwargs"):
        FES(output_prefix=str(tmp_path / "fes"), restart=False).create_alchemical_states(
            lambda_schedule={"Toy": [1.0]},
            alchemical_atoms=[0],
            modifications_kwargs=given,
            emle_kwargs={"method": "mechanical", "device": "cuda"},
        )

    assert calls[0]["modifications_kwargs"]["EMLEPotential"] == {"method": "mechanical", "device": "cpu"}  # explicit kwargs win
    assert "emle_kwargs" not in calls[0]
    assert given == {"EMLEPotential": {"device": "cpu"}}  # caller's dictionary unchanged


def test_extra_positional_arguments_are_rejected(tmp_path):
    """Positional extras were passed after keyword arguments ("multiple values")."""
    with pytest.raises(TypeError, match="keyword arguments only"):
        FES(output_prefix=str(tmp_path / "fes"), restart=False).create_alchemical_states({"Toy": [1.0]}, [0], None, "sire", "extra")


@pytest.mark.parametrize(
    ("schedule", "message"),
    [
        ({}, "empty"),
        ({"Toy": []}, "no windows"),
        ({"Toy": [1.0, "a"]}, "not a finite number"),
        ({"Toy": [1.0, float("nan")]}, "not a finite number"),
        ({"Toy": [True]}, "not a finite number"),
        ({"Toy": [1.0, None], "Other": [0.5, None]}, "Window 1 has no"),
    ],
)
def test_invalid_lambda_schedules_are_rejected_before_building_states(tmp_path, schedule, message, monkeypatch):
    monkeypatch.setattr(fes_module.alchemical_factory, "create_alchemical_state", lambda *a, **k: pytest.fail("state built"))
    with pytest.raises(ValueError, match=message):
        FES(output_prefix=str(tmp_path / "fes"), restart=False).create_alchemical_states(lambda_schedule=schedule, alchemical_atoms=[0])


def test_lambda_outside_unit_interval_warns(tmp_path, states, monkeypatch):
    monkeypatch.setattr(fes_module.alchemical_factory, "create_alchemical_state", lambda *a, **k: states[0])
    with pytest.warns(UserWarning, match="outside"):
        FES(output_prefix=str(tmp_path / "fes"), restart=False).create_alchemical_states(lambda_schedule={"Toy": [1.2]}, alchemical_atoms=[0])


def test_checkpoint_holds_plain_data(tmp_path, states):
    """Checkpoints store arrays and counters, not the FES object or OpenMM objects."""
    import pickle

    fes = FES(output_prefix=str(tmp_path / "fes"), restart=False)
    fes.alchemical_states = states
    fes._lambda_schedule, fes._alchemical_atoms = {"Toy": [0.0, 1.0]}, [0]
    fes._positions = states[0].context.getState(getPositions=True).getPositions()
    fes._pbc = states[0].context.getState().getPeriodicBoxVectors()
    fes._iter, fes._U_kl = 3, [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]
    fes._save_state()

    with open(fes.checkpoint_file, "rb") as handle:
        data = pickle.load(handle)
    assert data["format"] == 2 and data["iteration"] == 3 and data["u_kl"] == fes._U_kl
    assert isinstance(data["positions_nm"], np.ndarray) and data["positions_nm"].shape == (len(fes._positions), 3)
    assert isinstance(data["box_nm"], np.ndarray) and data["box_nm"].shape == (3, 3)
    assert "alchemical_states" not in data

    restored = FES(output_prefix=str(tmp_path / "fes"), restart=True)
    np.testing.assert_allclose(restored._positions, data["positions_nm"])
    assert restored._iter == 3 and restored._U_kl == fes._U_kl and restored._lambda_schedule == {"Toy": [0.0, 1.0]}


def test_checkpoint_from_an_older_version_is_read(tmp_path, states):
    """Older checkpoints pickled FES.__dict__ (attribute names); they must still restart."""
    import pickle

    import openmm.unit as unit

    positions = states[0].context.getState(getPositions=True).getPositions()
    legacy = {
        "output_prefix": str(tmp_path / "fes"),
        "checkpoint_frequency": 5,
        "_iter": 2,
        "_alc_id": 1,
        "_pos": positions,  # older name of the attribute
        "_pbc": states[0].context.getState().getPeriodicBoxVectors(),
        "_U_kl": [[1.0, 2.0], [3.0, 4.0]],
        "_U_kln": [[[0.0], [0.0]]],
        "_lambda_schedule": {"Toy": [0.0, 1.0]},
        "_alchemical_atoms": [0],
        "_create_alchemical_states_args": (),
        "_create_alchemical_states_kwargs": {},
    }
    with open(tmp_path / "fes.pickle", "wb") as handle:
        pickle.dump(legacy, handle)

    fes = FES(output_prefix=str(tmp_path / "fes"), restart=True)
    assert (fes._iter, fes._alc_id, fes.checkpoint_frequency, fes._strategy_name) == (2, 1, 5, "sire")
    assert fes._U_kl == legacy["_U_kl"] and fes._U_kln == legacy["_U_kln"]
    np.testing.assert_allclose(fes._positions, np.array(positions.value_in_unit(unit.nanometer)))


def test_default_strategy_is_openff(tmp_path, states, monkeypatch):
    """Since 0.3.0 the default creation strategy is OpenFF."""
    used = []

    def fake_create(strategy_name, *args, **kwargs):
        used.append(strategy_name)
        return states[0]

    monkeypatch.setattr(fes_module.alchemical_factory, "create_alchemical_state", fake_create)
    FES(output_prefix=str(tmp_path / "fes"), restart=False).create_alchemical_states(lambda_schedule={"Toy": [1.0]}, alchemical_atoms=[0])
    assert used == ["openff"]


@pytest.mark.parametrize("given", [{"top_file": "a.prm7"}, {"crd_file": "a.rst7"}, {"top_file": "a.prm7", "crd_file": "a.rst7"}])
def test_sire_files_without_strategy_name_ask_for_sire(tmp_path, monkeypatch, given):
    """Amber files without strategy_name were the Sire default before 0.3.0: say so, do not send them to OpenFF."""
    monkeypatch.setattr(fes_module.alchemical_factory, "create_alchemical_state", lambda *a, **k: pytest.fail("no state may be built"))
    with pytest.raises(ValueError, match="strategy_name='sire'"):
        FES(output_prefix=str(tmp_path / "fes"), restart=False).create_alchemical_states(
            lambda_schedule={"Toy": [1.0]}, alchemical_atoms=[0], **given
        )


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

    monkeypatch.setattr(fes_module.alchemical_factory, "create_alchemical_state", fake_create)
    integrator = mm.LangevinMiddleIntegrator(300, 1, 0.002)
    fes = FES(output_prefix=str(tmp_path / "fes"), restart=False)
    fes.create_alchemical_states(lambda_schedule={"Toy": [0.0, 0.5, 1.0]}, alchemical_atoms=[0], integrator=integrator)
    assert seeds == [0, 0, 0]  # no seed: OpenMM chooses one for each Context
    integrator.setRandomNumberSeed(7)
    seeds.clear()
    fes.create_alchemical_states(lambda_schedule={"Toy": [0.0, 0.5, 1.0]}, alchemical_atoms=[0], integrator=integrator)
    assert seeds == [7, 8, 9] and integrator.getRandomNumberSeed() == 7
