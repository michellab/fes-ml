"""
The ``fes-ml-analyse`` command (fes_ml.cli.analyse): its checks, switching files, and its warnings.

The window files hold exact Boltzmann samples of 1D harmonic oscillators u_i(x) = k_i x^2 / 2 (in
kT), whose free energies are f_j - f_i = 0.5 ln(k_j / k_i). The switching works are Gaussian and
satisfy Crooks' relation, so the free energy is dF = <W_F> - sigma^2 / 2.
"""

import json
import runpy
import sys
import warnings

import numpy as np
import pytest

from fes_ml import analysis
from fes_ml.cli import analyse
from fes_ml.io import output

T = 300.0
KT = 0.008314462618 * T  # kJ/mol


def _windows(tmp_path, springs, n_samples=500, seed=5):
    rng = np.random.default_rng(seed)
    springs = np.asarray(springs, dtype=float)
    paths = []
    for k, spring in enumerate(springs):
        x = rng.normal(0.0, 1.0 / np.sqrt(spring), n_samples)
        path = str(tmp_path / f"run_window_{k}.h5")
        with output.WindowWriter(path, k, T, [f"k={s}" for s in springs]) as writer:
            for sample in (0.5 * springs[:, None] * x[None, :] ** 2).T:
                writer.add_sample(sample)
        paths.append(path)
    return paths


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        ([], "give either window files or two --leg options"),
        (["a.h5", "--leg", "x", "b.h5", "--leg", "y", "c.h5"], "give either window files or two --leg options"),
        (["--leg", "x", "a.h5"], "give two --leg options, each with a name and window files"),
        (["--leg", "x", "a.h5", "--leg", "y"], "give two --leg options, each with a name and window files"),
    ],
)
def test_bad_arguments_are_refused(argv, message, capsys):
    with pytest.raises(SystemExit) as error:
        analyse.main(argv)
    assert error.value.code == 2
    assert message in capsys.readouterr().err


def test_a_switching_file_gives_the_free_energy_from_the_works(tmp_path, capsys):
    pytest.importorskip("pymbar")
    delta_f, sigma, n = 2.0, 1.0, 2000
    rng = np.random.default_rng(1)
    path = output.switching_file(str(tmp_path / "run"))
    with output.SwitchingWriter(path, T, ["a", "b"], nsteps=25) as writer:
        for work in rng.normal(delta_f + sigma**2 / 2, sigma, n):
            writer.add_work("forward", work)
        for work in rng.normal(-delta_f + sigma**2 / 2, sigma, n):
            writer.add_work("reverse", work)

    assert analyse.main([path, "--json", str(tmp_path / "result.json")]) == 0
    printed = capsys.readouterr().out
    assert f"{n} forward and {n} reverse switches of 25 steps at 300 K" in printed
    assert "bar" in printed and "jarzynski" in printed.lower()
    with open(tmp_path / "result.json") as handle:
        summary = json.load(handle)
    assert summary["free_energy_kj_mol"] == pytest.approx(delta_f * KT, abs=0.1 * KT)


def test_low_overlap_is_reported(tmp_path, capsys):
    pytest.importorskip("pymbar")
    assert analyse.main(_windows(tmp_path, [1.0, 1.0e4])) == 0
    printed = capsys.readouterr().out
    assert "The overlap is low: add states between the neighbours with low overlap." in printed


def test_swaps_of_a_replica_exchange_run_are_reported(tmp_path, capsys):
    pytest.importorskip("pymbar")
    paths = _windows(tmp_path, [1.0, 1.2, 1.4])
    with open(output.replica_exchange_file(str(tmp_path / "run")), "w") as handle:
        json.dump({"acceptance_rates": [0.05, None]}, handle)

    assert analyse.main([*paths, "--json", str(tmp_path / "result.json")]) == 0
    printed = capsys.readouterr().out
    assert "Accepted swaps between neighbouring windows: 0.05 -" in printed
    assert "Few swaps are accepted between some neighbours: add states between them." in printed
    with open(tmp_path / "result.json") as handle:
        assert json.load(handle)["acceptance_rates"] == [0.05, None]


def test_the_standard_state_correction_is_printed(capsys):
    delta_f = np.array([[0.0, 3.0], [-3.0, 0.0]])
    result = analysis.MBARResult(delta_f, np.full((2, 2), 0.2), np.eye(2), T, [10, 10], standard_state_correction=-1.0)
    analyse.print_result(result)
    printed = capsys.readouterr().out
    assert f"Standard-state correction of the Boresch restraint: {-KT:.3f} kJ/mol" in printed
    assert f"Free energy of the leg, with the correction: {2.0 * KT:.3f} +- {0.2 * KT:.3f} kJ/mol" in printed


def test_the_module_runs_as_a_script(tmp_path, monkeypatch, capsys):
    pytest.importorskip("pymbar")
    monkeypatch.setattr(sys, "argv", ["fes-ml-analyse", *_windows(tmp_path, [1.0, 2.0])])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # the module is already imported
        with pytest.raises(SystemExit) as error:
            runpy.run_module("fes_ml.cli.analyse", run_name="__main__")
    assert error.value.code == 0
    assert "f(last state) - f(first state)" in capsys.readouterr().out
