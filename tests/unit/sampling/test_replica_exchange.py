"""
Hamiltonian replica exchange: FES.run_replica_exchange.

The toy system is N particles, each in a 3D harmonic well, U = 0.5 * k(λ) * sum_i |r_i - r0_i|^2,
with k(λ) = k_0 + λ (k_1 - k_0) in a global parameter of a CustomExternalForce. The configurational
partition function is Z(k) = (2π kT / k)^(3N/2), so the exact reduced free energy difference
between windows a and b is f_b - f_a = -ln(Z_b / Z_a) = (3N / 2) ln(k_b / k_a), and in each window
the reduced potential u = U / kT has the mean 3N / 2 (equipartition).
"""

import json
import math

import numpy as np
import openmm as mm
import openmm.unit as unit
import pytest

from fes_ml import FES
from fes_ml.alchemical import AlchemicalState
from fes_ml.io import output
from fes_ml.io.checkpoint import Checkpoint
from fes_ml.sampling.replica_exchange import exchange_probability
from fes_ml.sampling.shared_context import SharedContext

from ..toy_systems import toy_alchemical_state

T = 300.0
N_PARTICLES = 4
K0, K1 = 200.0, 800.0  # kJ/mol/nm^2
# Force constants in a geometric series, so that neighbour windows overlap evenly
SPRINGS = [K0 * 2.0 ** (i / 2) for i in range(5)]
LAMBDAS = [(k - K0) / (K1 - K0) for k in SPRINGS]


def _wells():
    return [mm.Vec3(float(i), 0.0, 0.0) for i in range(N_PARTICLES)]


def _oscillators(k=None):
    """N particles in harmonic wells: k is a constant, or k(lambda_k) if None."""
    system = mm.System()
    if k is None:
        force = mm.CustomExternalForce("0.5*(k0 + lambda_k*(k1 - k0))*((x-x0)^2 + (y-y0)^2 + (z-z0)^2)")
        force.addGlobalParameter("lambda_k", 0.0)
        force.addGlobalParameter("k0", K0)
        force.addGlobalParameter("k1", K1)
    else:
        force = mm.CustomExternalForce(f"0.5*{k}*((x-x0)^2 + (y-y0)^2 + (z-z0)^2)")
    for name in ("x0", "y0", "z0"):
        force.addPerParticleParameter(name)
    for i, well in enumerate(_wells()):
        system.addParticle(1.0)
        force.addParticle(i, list(well))
    system.addForce(force)
    return system


def _positions():
    return [well + mm.Vec3(0.05, -0.03, 0.02) for well in _wells()] * unit.nanometer


def _langevin(seed=2026):
    integrator = mm.LangevinMiddleIntegrator(T * unit.kelvin, 10.0 / unit.picosecond, 0.002 * unit.picoseconds)
    integrator.setRandomNumberSeed(seed)
    return integrator


def _verlet():
    """A deterministic integrator; fes-ml reads its temperature from the ``temperature`` attribute."""
    integrator = mm.VerletIntegrator(0.002 * unit.picoseconds)
    integrator.temperature = T * unit.kelvin
    return integrator


def _shared_states(platform, integrator):
    """One System and Context, one window per lambda_k."""
    base = toy_alchemical_state(_oscillators(), platform, _positions(), temperature=T, integrator=integrator)
    shared = SharedContext(base.context)
    states = [
        AlchemicalState(
            system=base.system,
            integrator=base.integrator,
            context=base.context,
            simulation=base.simulation,
            topology=base.topology,
            modifications={"Toy": value},
            parameters={"lambda_k": value},
            shared=shared,
        )
        for value in LAMBDAS
    ]
    shared.activate(states[0])
    return states


def _separate_states(platform):
    """One System and Context per window, with k built in."""
    return [
        toy_alchemical_state(_oscillators(k), platform, _positions(), modifications={"Toy": i}, temperature=T, integrator=_langevin(2026 + i))
        for i, k in enumerate(SPRINGS)
    ]


def _new_fes(tmp_path, states, **kwargs):
    fes = FES(output_prefix=str(tmp_path / "fes"), restart=False, **kwargs)
    fes.alchemical_states = states
    return fes


def _window_files(tmp_path, n=len(SPRINGS)):
    return [output.window_file(str(tmp_path / "fes"), k) for k in range(n)]


# --------------------------------------------------------------------------------------------
# Metropolis acceptance
# --------------------------------------------------------------------------------------------


def test_exchange_probability_on_hand_made_potentials():
    # u[k][l]: configuration of window k in state l
    downhill = [[1.0, 3.0], [2.0, 5.0]]  # delta = 3 + 2 - 1 - 5 = -1
    uphill = [[1.0, 4.0], [2.0, 1.0]]  # delta = 4 + 2 - 1 - 1 = 4
    assert exchange_probability(downhill, 0, 1) == 1.0
    assert exchange_probability(uphill, 0, 1) == pytest.approx(math.exp(-4.0), rel=1e-15)
    assert exchange_probability(uphill, 1, 0) == pytest.approx(math.exp(-4.0), rel=1e-15)
    assert exchange_probability([[0.0, math.inf], [0.0, 0.0]], 0, 1) == 0.0
    assert exchange_probability([[0.0, math.nan], [0.0, 0.0]], 0, 1) == 0.0
    # Three windows: only the two windows of the pair count
    three = [[0.0, 9.0, 1.0], [7.0, 7.0, 7.0], [2.0, 9.0, 0.5]]  # pair (0, 2): delta = 1 + 2 - 0 - 0.5
    assert exchange_probability(three, 0, 2) == pytest.approx(math.exp(-2.5), rel=1e-15)


def test_exchange_probability_obeys_detailed_balance():
    # After a swap, the rows of the two windows are exchanged. Detailed balance:
    # p(x) p(accept x -> x') = p(x') p(accept x' -> x), with p(x) proportional to exp(-u_00 - u_11).
    rng = np.random.default_rng(3)
    for _ in range(100):
        u = rng.normal(0.0, 3.0, (2, 2))
        swapped = u[::-1]
        weight, weight_swapped = math.exp(-u[0, 0] - u[1, 1]), math.exp(-swapped[0, 0] - swapped[1, 1])
        assert weight * exchange_probability(u, 0, 1) == pytest.approx(weight_swapped * exchange_probability(swapped, 0, 1), rel=1e-12)


# --------------------------------------------------------------------------------------------
# Runs
# --------------------------------------------------------------------------------------------


def test_free_energy_matches_the_exact_value(tmp_path, reference_platform):
    pytest.importorskip("pymbar")
    from fes_ml import analysis

    states = _shared_states(reference_platform, _langevin())
    fes = _new_fes(tmp_path, states, checkpoint_frequency=0)
    niterations = 500

    u_kln = np.asarray(fes.run_replica_exchange(niterations=niterations, nsteps=10, seed=11))

    assert u_kln.shape == (5, 5, niterations)
    # Every sample, in every state, is the closed-form energy of its own configuration: u_l / u_k = k_l / k_k
    np.testing.assert_allclose(u_kln[:, -1, :] / u_kln[:, 0, :], SPRINGS[-1] / SPRINGS[0], rtol=1e-9)
    # Equipartition in each window: the mean of u_kk is 3N/2
    for k in range(5):
        u_kk = u_kln[k, k, 50:]
        assert abs(u_kk.mean() - 1.5 * N_PARTICLES) < 1.0, k  # accepting every swap gives up to +3

    rates = fes.acceptance_rates
    assert len(rates) == 4 and all(0.0 < rate < 1.0 for rate in rates)
    assert sorted(fes._replicas) == list(range(5)) and fes._replicas != list(range(5))

    result = analysis.mbar(analysis.load_windows(_window_files(tmp_path)), discard=50, decorrelate=True)
    exact = 1.5 * N_PARTICLES * math.log(SPRINGS[-1] / SPRINGS[0])
    estimate, error = result.free_energy(unit="kT"), result.uncertainty(unit="kT")
    assert abs(estimate - exact) < 4.0 * error + 0.05, (estimate, error, exact)


def test_separate_contexts_swap_configurations(tmp_path, reference_platform):
    states = _separate_states(reference_platform)
    fes = _new_fes(tmp_path, states, checkpoint_frequency=0)

    u_kln = np.asarray(fes.run_replica_exchange(niterations=40, nsteps=10, seed=5))

    # Each window has k built in: u_l / u_k = k_l / k_k for every sample of every window
    for k in range(5):
        np.testing.assert_allclose(u_kln[k] / u_kln[k, 0], np.outer(SPRINGS, np.ones(40)) / SPRINGS[0], rtol=1e-9)
    assert sum(fes._exchange_accepted) > 0
    assert all(0.0 <= rate <= 1.0 for rate in fes.acceptance_rates)
    # Each Context holds the configuration of its window at the end
    for alc, (positions, _, _) in zip(states, fes._configurations):
        np.testing.assert_array_equal(
            alc.context.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(unit.nanometer), positions
        )


def test_acceptance_rates_are_written(tmp_path, reference_platform, capsys):
    fes = _new_fes(tmp_path, _shared_states(reference_platform, _langevin()), checkpoint_frequency=4)
    fes.run_replica_exchange(niterations=10, nsteps=5, seed=1)

    with open(fes.replica_exchange_file) as handle:
        statistics = json.load(handle)
    # Pairs (0, 1) and (2, 3) at the 5 even iterations, (1, 2) and (3, 4) at the 5 odd ones
    assert statistics["iterations"] == 10
    assert statistics["pairs"] == [[0, 1], [1, 2], [2, 3], [3, 4]]
    assert statistics["attempts"] == [5, 5, 5, 5]
    assert statistics["acceptance_rates"] == [a / 5 for a in statistics["accepted"]]
    assert all(0.0 <= rate <= 1.0 for rate in statistics["acceptance_rates"])
    assert sorted(statistics["replicas"]) == list(range(5))
    for path in _window_files(tmp_path):
        assert output.read_window(path).u_kn.shape == (5, 10)
    checkpoint = Checkpoint.load(fes.checkpoint_file)
    assert checkpoint.exchange_attempts == [5, 5, 5, 5] and checkpoint.replica_positions_nm.shape == (5, N_PARTICLES, 3)

    # The analysis finds the statistics next to the window files
    files = _window_files(tmp_path)
    assert output.read_exchange_statistics(files) == statistics
    assert output.read_exchange_statistics(files[:1] + [str(tmp_path / "other_window_1.h5")]) is None
    pytest.importorskip("pymbar")
    from fes_ml.cli.analyse import main

    main(files)
    rates = " ".join(f"{rate:.2f}" for rate in statistics["acceptance_rates"])
    assert f"Accepted swaps between neighbouring windows: {rates}" in capsys.readouterr().out


def test_restart_continues_identically(tmp_path, reference_platform):
    niterations = 9
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    straight = _new_fes(tmp_path / "a", _shared_states(reference_platform, _verlet()), checkpoint_frequency=3)
    straight.run_replica_exchange(niterations=niterations, nsteps=5, seed=7)
    assert 0 < sum(straight._exchange_accepted) < sum(straight._exchange_attempts)

    # The same run crashes in iteration 8, after the checkpoint at iteration 6
    states = _shared_states(reference_platform, _verlet())
    crashed = _new_fes(tmp_path / "b", states, checkpoint_frequency=3)
    original_step = states[0].simulation.step
    calls = {"n": 0}

    def crashing_step(nsteps):
        calls["n"] += 1
        if calls["n"] == 5 * 7 + 2:  # the shared Simulation steps each of the 5 windows in turn
            raise RuntimeError("simulated crash")
        original_step(nsteps)

    states[0].simulation.step = crashing_step
    with pytest.raises(RuntimeError, match="simulated crash"):
        crashed.run_replica_exchange(niterations=niterations, nsteps=5, seed=7)

    # A new run, with new states, continues from the checkpoint at iteration 6
    restarted = FES(output_prefix=str(tmp_path / "b" / "fes"), checkpoint_frequency=3, restart=True)
    assert restarted._iter == 6
    restarted.alchemical_states = _shared_states(reference_platform, _verlet())
    restarted.run_replica_exchange(niterations=niterations, nsteps=5, seed=12345)  # the seed of the checkpoint is kept

    for k in range(5):
        expected = output.read_window(output.window_file(str(tmp_path / "a" / "fes"), k)).u_kn
        found = output.read_window(output.window_file(str(tmp_path / "b" / "fes"), k)).u_kn
        assert found.shape == (5, niterations)
        np.testing.assert_allclose(found, expected, rtol=1e-12, atol=1e-12)
    assert restarted._exchange_accepted == straight._exchange_accepted
    assert restarted._replicas == straight._replicas


def test_checkpoints_of_the_two_samplers_do_not_mix(tmp_path, reference_platform):
    states = _shared_states(reference_platform, _langevin())
    fes = _new_fes(tmp_path, states, checkpoint_frequency=0)
    fes.run_replica_exchange(niterations=2, nsteps=2)
    with pytest.raises(RuntimeError, match="continue it with run_replica_exchange"):
        fes.run_production_batch(niterations=2, nsteps=2)

    (tmp_path / "other").mkdir()
    other = _new_fes(tmp_path / "other", states)
    other.run_production_batch(niterations=1, nsteps=2)
    with pytest.raises(RuntimeError, match="continue it with run_production_batch"):
        other.run_replica_exchange(niterations=1, nsteps=2)


def test_windows_need_one_temperature(tmp_path, reference_platform):
    states = _separate_states(reference_platform)
    states[2].integrator.setTemperature(310.0 * unit.kelvin)
    with pytest.raises(ValueError, match="same temperature"):
        _new_fes(tmp_path, states).run_replica_exchange(niterations=1, nsteps=1)
