"""
The checks of the MBAR analysis (fes_ml.analysis.mbar) on bad input, and its options.

The samples are those of 1D harmonic oscillators u_i(x) = k_i x^2 / 2 (in kT), whose free
energies are f_j - f_i = 0.5 ln(k_j / k_i), drawn from the exact Boltzmann distributions.
"""

import numpy as np
import pytest

from fes_ml import analysis
from fes_ml.io import output

SPRINGS = np.array([1.0, 2.0, 4.0])
T = 300.0


def _u_kn(n_samples=2000, seed=11):
    """One (states, samples) array for each window, with exact Boltzmann samples."""
    rng = np.random.default_rng(seed)
    windows = []
    for spring in SPRINGS:
        x = rng.normal(0.0, 1.0 / np.sqrt(spring), n_samples)
        windows.append(0.5 * SPRINGS[:, None] * x[None, :] ** 2)
    return windows


def _write(tmp_path, u_kn, labels=None, schedules=None, name="run"):
    paths = []
    for k, u in enumerate(u_kn):
        path = str(tmp_path / f"{name}_window_{k}.h5")
        label = labels[k] if labels else [f"k={s}" for s in SPRINGS]
        schedule = schedules[k] if schedules else {"Spring": SPRINGS.tolist()}
        with output.WindowWriter(path, k, T, label, schedule) as writer:
            for sample in u.T:
                writer.add_sample(sample)
        paths.append(path)
    return paths


def _result(delta_f_kT=1.0):
    delta_f = np.array([[0.0, delta_f_kT], [-delta_f_kT, 0.0]])
    return analysis.MBARResult(delta_f, np.full((2, 2), 0.1), np.eye(2), T, [10, 10])


def test_units_of_the_result():
    result = _result(2.0)
    kT = 0.008314462618 * T  # kJ/mol, CODATA 2018
    assert result.free_energy(unit="kT") == pytest.approx(2.0)
    assert result.free_energy() == pytest.approx(2.0 * kT, rel=1e-9)
    assert result.uncertainty(unit="kcal/mol") == pytest.approx(0.1 * kT / 4.184, rel=1e-9)
    with pytest.raises(ValueError, match=r"unit must be one of \['kJ/mol', 'kT', 'kcal/mol'\], not 'eV'"):
        result.free_energy(unit="eV")


def test_the_summary_has_the_acceptance_rates_of_replica_exchange():
    result = _result()
    assert "acceptance_rates" not in result.summary()
    result.acceptance_rates = [0.4]
    assert result.summary()["acceptance_rates"] == [0.4]


def test_windows_know_their_states_and_samples():
    windows = analysis.Windows(u_kn=[np.zeros((3, 4)), np.zeros((3, 5)), np.zeros((3, 6))], temperature_K=T)
    assert windows.n_states == 3 and windows.n_samples == [4, 5, 6]


def test_no_window_files_is_refused():
    with pytest.raises(ValueError, match="No window files given."):
        analysis.load_windows([])


@pytest.mark.parametrize(
    ("u_kn", "message"),
    [
        ([np.zeros((3, 4))] * 2, "There are 2 windows and 3 states: MBAR needs a window for each state."),
        ([np.zeros((2, 4)), np.zeros((3, 4))], r"1 has shape \(3, 4\): expected \(2, samples\)."),
        ([np.zeros((2, 4)), np.zeros((2, 0))], "1 has no samples."),
        ([np.zeros((2, 4)), np.array([[0.0, np.inf], [0.0, 0.0]])], "1 has reduced potentials that are not finite."),
    ],
)
def test_samples_that_mbar_cannot_use_are_refused(u_kn, message):
    import sys

    mbar_module = sys.modules["fes_ml.analysis.mbar"]  # the module, not the function of the same name
    with pytest.raises(ValueError, match=message):
        mbar_module._check_shapes(u_kn, [str(k) for k in range(len(u_kn))])


def test_windows_with_other_states_or_schedules_are_refused(tmp_path):
    u_kn = _u_kn(5)
    labels = [[f"k={s}" for s in SPRINGS]] * 2 + [["a", "b", "c"]]
    with pytest.raises(ValueError, match="run_window_2.h5 and .*run_window_0.h5 have different states."):
        analysis.load_windows(_write(tmp_path, u_kn, labels=labels))
    schedules = [{"Spring": SPRINGS.tolist()}] * 2 + [{"Spring": [0.0, 0.5, 1.0]}]
    with pytest.raises(ValueError, match="have different lambda schedules."):
        analysis.load_windows(_write(tmp_path, u_kn, schedules=schedules, name="other"))


def test_the_temperature_given_must_be_that_of_the_files(tmp_path):
    paths = _write(tmp_path, _u_kn(5))
    assert analysis.load_windows(paths, temperature_K=T).temperature_K == T
    with pytest.raises(ValueError, match="temperature_K is 310.0 K, but the windows are at 300.0 K."):
        analysis.load_windows(paths, temperature_K=310.0)


@pytest.mark.parametrize(("discard", "stride"), [(-1, 1), (0, 0)])
def test_bad_discard_or_stride_is_refused(discard, stride):
    windows = analysis.Windows(u_kn=_u_kn(5), temperature_K=T)
    with pytest.raises(ValueError, match="discard must be 0 or more, and stride 1 or more."):
        analysis.select_samples(windows, discard, stride)


def test_discarding_every_sample_is_refused():
    windows = analysis.Windows(u_kn=_u_kn(5), temperature_K=T)
    with pytest.raises(ValueError, match="Window 0 has no samples left after discard=5 and stride=1."):
        analysis.select_samples(windows, discard=5)


def test_decorrelate_keeps_the_samples_that_pymbar_timeseries_chooses():
    timeseries = pytest.importorskip("pymbar.timeseries")
    rng = np.random.default_rng(3)
    u_kn = []
    for k, spring in enumerate(SPRINGS):
        # A correlated chain, x_n = 0.9 x_(n-1) + noise, with the Boltzmann distribution of window k
        x = np.empty(1000)
        x[0] = 5.0  # far from equilibrium at the start
        for n in range(1, x.size):
            x[n] = 0.9 * x[n - 1] + rng.normal(0.0, np.sqrt(1 - 0.81) / np.sqrt(spring))
        u_kn.append(0.5 * SPRINGS[:, None] * x[None, :] ** 2)
    windows = analysis.Windows(u_kn=u_kn, temperature_K=T)

    selected = analysis.select_samples(windows, decorrelate=True)
    for k, (u, kept) in enumerate(zip(u_kn, selected)):
        t0, g, _ = timeseries.detect_equilibration(u[k])
        indices = timeseries.subsample_correlated_data(u[k, t0:], g=g)
        np.testing.assert_array_equal(kept, u[:, t0:][:, indices])
        assert kept.shape[1] < u.shape[1] / 2  # correlated samples are left out


def test_mbar_gives_nan_uncertainties_when_pymbar_cannot_compute_them(monkeypatch, caplog):
    pymbar = pytest.importorskip("pymbar")
    original = pymbar.MBAR.compute_free_energy_differences

    def failing(self, compute_uncertainty=True, **kwargs):
        if compute_uncertainty:
            raise np.linalg.LinAlgError("singular matrix")
        return original(self, compute_uncertainty=False, **kwargs)

    monkeypatch.setattr(pymbar.MBAR, "compute_free_energy_differences", failing)
    result = analysis.mbar(analysis.Windows(u_kn=_u_kn(), temperature_K=T))
    np.testing.assert_allclose(result.delta_f[0], 0.5 * np.log(SPRINGS / SPRINGS[0]), atol=0.08)
    assert np.all(np.isnan(result.d_delta_f))
    assert "MBAR could not compute the uncertainty: singular matrix" in caplog.text


def test_a_restart_with_other_modifications_in_one_window_file_is_refused(tmp_path):
    paths = _write(tmp_path, _u_kn(n_samples=50))
    record = {"settings": {"window": 1, "modifications_kwargs": {"Spring:default": {"k": 1}}}}
    restart = {"settings": {"window": 1, "modifications_kwargs": {"Spring:default": {"k": 2}}}}
    with output.WindowWriter(paths[1], 1, T, [f"k={s}" for s in SPRINGS], {"Spring": SPRINGS.tolist()}, keep_samples=50) as writer:
        writer.add_provenance(record)
        writer.add_provenance(restart)
    with pytest.raises(ValueError, match="A restart of .* ran with a different setup"):
        analysis.load_windows(paths)
    assert len(analysis.load_windows(paths, strict=False).u_kn) == len(paths)
