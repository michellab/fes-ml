"""
Unit tests for the window output files (fes_ml.io.output) and the MBAR analysis (fes_ml.analysis).

The MBAR reference is analytic: for 1D harmonic oscillators u_i(x) = k_i x^2 / (2 kT), the reduced
free energy is f_i = -ln Z_i = -0.5 ln(2 pi kT / k_i), so f_j - f_i = 0.5 ln(k_j / k_i). The samples
are drawn from the exact Boltzmann distributions with NumPy.
"""

import json

import numpy as np
import pytest

from fes_ml import FES, analysis
from fes_ml.cli import analyse as analyse_command
from fes_ml.io import output

from ..toy_systems import harmonic_pair, pair_positions, toy_alchemical_state

K_TOY = [1000.0, 3000.0]
T = 300.0
SPRINGS = np.array([1.0, 1.5, 2.2, 3.3, 5.0])  # spring constants in kT / length^2


@pytest.fixture
def states(reference_platform):
    return [
        toy_alchemical_state(harmonic_pair(k), reference_platform, pair_positions(0.12), modifications={"Toy": i}, temperature=T)
        for i, k in enumerate(K_TOY)
    ]


def _harmonic_windows(tmp_path, n_samples=4000, seed=7, temperatures=None, labels=None):
    """Write one window file for each spring constant, with exact Boltzmann samples."""
    rng = np.random.default_rng(seed)
    paths = []
    for k, spring in enumerate(SPRINGS):
        x = rng.normal(0.0, 1.0 / np.sqrt(spring), n_samples)
        u_kn = 0.5 * SPRINGS[:, None] * x[None, :] ** 2
        path = str(tmp_path / f"run_window_{k}.h5")
        temperature = T if temperatures is None else temperatures[k]
        with output.WindowWriter(path, k, temperature, labels or [f"k={s}" for s in SPRINGS], {"Spring": SPRINGS.tolist()}) as writer:
            for sample in u_kn.T:
                writer.add_sample(sample)
        paths.append(path)
    return paths


def test_window_files_hold_the_reduced_potentials_of_the_run(tmp_path, states):
    fes = FES(output_prefix=str(tmp_path / "fes"), restart=False, checkpoint_frequency=0)
    fes.alchemical_states = states
    u_kln = np.asarray(fes.run_production_batch(niterations=3, nsteps=2))

    for window in range(2):
        data = output.read_window(output.window_file(fes.output_prefix, window))
        assert data.window == window
        assert data.temperature_K == pytest.approx(T)
        assert data.state_labels == [str(state) for state in states]
        np.testing.assert_array_equal(data.u_kn, u_kln[window])
        assert [record["settings"]["window"] for record in data.provenance] == [window]


def test_restart_continues_the_window_file_from_the_checkpoint(tmp_path, states):
    """Samples after the last checkpoint are made again, so the file must not keep the old ones."""
    fes = FES(output_prefix=str(tmp_path / "fes"), restart=False, checkpoint_frequency=2)
    fes.alchemical_states = states
    original_step = states[0].simulation.step
    calls = {"n": 0}

    def crashing_step(nsteps):
        calls["n"] += 1
        if calls["n"] == 4:  # after the checkpoint at iteration 2 and one more sample
            raise RuntimeError("simulated crash")
        original_step(nsteps)

    states[0].simulation.step = crashing_step
    with pytest.raises(RuntimeError, match="simulated crash"):
        fes.run_single_state(niterations=5, nsteps=2, window=0)
    states[0].simulation.step = original_step
    assert output.read_window(output.window_file(fes.output_prefix, 0)).u_kn.shape == (2, 3)

    restarted = FES(output_prefix=str(tmp_path / "fes"), checkpoint_frequency=2, restart=True)
    restarted.alchemical_states = states
    u_kl = np.asarray(restarted.run_single_state(niterations=5, nsteps=2, window=0))

    data = output.read_window(output.window_file(fes.output_prefix, 0))
    assert data.u_kn.shape == (2, 5)
    np.testing.assert_array_equal(data.u_kn, u_kl)
    assert len(data.provenance) == 2  # the start and the restart


def test_restart_from_a_checkpoint_without_window_file(tmp_path, states):
    fes = FES(output_prefix=str(tmp_path / "fes"), restart=False, checkpoint_frequency=1, write_window_files=False)
    fes.alchemical_states = states
    fes.run_single_state(niterations=2, nsteps=2, window=0)
    fes._U_kl, fes._iter = [[1.0, 2.0], [3.0, 4.0]], 2  # a checkpoint with two samples, as from fes-ml 0.3
    fes._save_state()

    restarted = FES(output_prefix=str(tmp_path / "fes"), checkpoint_frequency=1, restart=True)
    restarted.alchemical_states = states
    u_kl = np.asarray(restarted.run_single_state(niterations=3, nsteps=2, window=0))

    data = output.read_window(output.window_file(fes.output_prefix, 0))
    np.testing.assert_array_equal(data.u_kn, u_kl)
    np.testing.assert_array_equal(data.u_kn[:, :2], [[1.0, 2.0], [3.0, 4.0]])


def test_no_window_files_when_turned_off(tmp_path, states):
    fes = FES(output_prefix=str(tmp_path / "fes"), restart=False, checkpoint_frequency=0, write_window_files=False)
    fes.alchemical_states = states
    fes.run_production_batch(niterations=1, nsteps=2)
    assert not list(tmp_path.glob("*.h5"))


def test_mbar_matches_the_analytic_free_energies(tmp_path):
    pytest.importorskip("pymbar")
    result = analysis.mbar(analysis.load_windows(_harmonic_windows(tmp_path)))
    expected = 0.5 * np.log(SPRINGS / SPRINGS[0])
    np.testing.assert_allclose(result.delta_f[0], expected, atol=0.05)
    assert np.all(np.abs(result.delta_f[0, 1:] - expected[1:]) < 5 * result.d_delta_f[0, 1:])
    kT = analysis.GAS_CONSTANT_KJ * T
    assert result.free_energy() == pytest.approx(result.delta_f[0, -1] * kT)
    assert result.free_energy(unit="kcal/mol") == pytest.approx(result.delta_f[0, -1] * kT / 4.184)


def test_mbar_reads_npy_files_of_earlier_versions(tmp_path):
    pytest.importorskip("pymbar")
    paths = _harmonic_windows(tmp_path)
    u_kln = np.stack([output.read_window(path).u_kn for path in paths])
    np.save(tmp_path / "u_kln.npy", u_kln)
    for k, u_kn in enumerate(u_kln):
        np.save(tmp_path / f"window_{k}.npy", u_kn)

    reference = analysis.mbar(analysis.load_windows(paths)).delta_f
    one_file = analysis.mbar(analysis.load_windows([str(tmp_path / "u_kln.npy")], temperature_K=T)).delta_f
    per_window = analysis.mbar(analysis.load_windows([str(tmp_path / f"window_{k}.npy") for k in range(5)], temperature_K=T)).delta_f
    np.testing.assert_allclose(one_file, reference, atol=1e-8)
    np.testing.assert_allclose(per_window, reference, atol=1e-8)
    with pytest.raises(ValueError, match="temperature"):
        analysis.load_windows([str(tmp_path / "u_kln.npy")])


def test_discard_and_stride_select_the_samples(tmp_path):
    windows = analysis.load_windows(_harmonic_windows(tmp_path, n_samples=10))
    selected = analysis.select_samples(windows, discard=4, stride=3)
    for u, all_samples in zip(selected, windows.u_kn):
        np.testing.assert_array_equal(u, all_samples[:, [4, 7]])


def test_windows_that_do_not_belong_together_are_rejected(tmp_path):
    paths = _harmonic_windows(tmp_path, n_samples=5)
    with pytest.raises(ValueError, match=r"No file for windows \[2\]"):
        analysis.load_windows(paths[:2] + paths[3:])
    with pytest.raises(ValueError, match="More than one file"):
        analysis.load_windows(paths + paths[:1])

    other = tmp_path / "other"
    other.mkdir()
    hot = _harmonic_windows(other, n_samples=5, temperatures=[T, T, 310.0, T, T])
    with pytest.raises(ValueError, match="310"):
        analysis.load_windows(hot)


def test_windows_from_another_setup_need_allow_mixed(tmp_path, states):
    paths = _harmonic_windows(tmp_path, n_samples=5)
    record = {"packages": {"openmm": "8.5.2"}}
    for k, path in enumerate(paths):
        with output.WindowWriter(path, k, T, [f"k={s}" for s in SPRINGS], {"Spring": SPRINGS.tolist()}, keep_samples=5) as writer:
            writer.add_provenance({"packages": {"openmm": "8.4.0"}} if k == 3 else record)

    with pytest.raises(ValueError, match="openmm"):
        analysis.load_windows(paths)
    with pytest.warns(UserWarning, match="openmm"):
        analysis.load_windows(paths, strict=False)


def test_command_prints_and_writes_the_result(tmp_path, capsys):
    pytest.importorskip("pymbar")
    paths = _harmonic_windows(tmp_path, n_samples=500)
    assert analyse_command.main([*paths, "--no-decorrelate", "--json", str(tmp_path / "result.json")]) == 0
    printed = capsys.readouterr().out
    assert "kJ/mol" in printed and "kcal/mol" in printed
    with open(tmp_path / "result.json") as handle:
        result = json.load(handle)
    assert result["temperature_K"] == T and result["n_samples"] == [500] * 5


def test_newer_file_format_is_refused(tmp_path):
    import h5py

    path = _harmonic_windows(tmp_path, n_samples=2)[0]
    with h5py.File(path, "a") as handle:
        handle.attrs["format"] = output.FORMAT + 1
    with pytest.raises(ValueError, match="update fes-ml"):
        output.read_window(path)


def test_switching_result_adds_the_standard_state_correction_to_the_leg(monkeypatch):
    import sys

    from fes_ml.analysis import neq

    # The module, not the function of the same name that fes_ml.analysis exports
    neq_module = sys.modules["fes_ml.analysis.neq"]
    monkeypatch.setattr(neq_module, "restraint_correction", lambda provenance, temperature_K: 2.0 if provenance else 0.0)
    works = [1.0, 1.2, 0.8, 1.1]
    plain = neq(works, None, 300.0)
    restrained = neq(works, None, 300.0, provenance=[{"boresch_restraints": [{}]}])
    assert plain.standard_state_correction == 0.0
    assert restrained.leg_free_energy(unit="kT") == pytest.approx(plain.leg_free_energy(unit="kT") + 2.0)
    assert restrained.free_energy() == pytest.approx(plain.free_energy())
