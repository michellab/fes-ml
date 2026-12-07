"""Logging set-up (fes_ml.io.log), and the parts of the provenance records that a toy run does not reach."""

import logging
import shutil
import subprocess
import sys

import numpy as np
import openmm as mm
import openmm.unit as unit
import pytest

import fes_ml
from fes_ml import provenance
from fes_ml.io import log

from ..toy_systems import harmonic_pair, make_context, pair_positions


@pytest.fixture
def root_logger():
    """Give the root logger back as it was: config_logger replaces its handlers."""
    root = logging.getLogger()
    handlers, level = list(root.handlers), root.level
    yield root
    root.handlers[:] = handlers
    root.setLevel(level)


def test_config_logger_prints_fes_ml_messages_without_coloredlogs(root_logger, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "coloredlogs", None)  # the import fails
    monkeypatch.setenv("FES_ML_LOG_LEVEL", "warning")
    log.config_logger(banner=False)
    assert root_logger.level == logging.WARNING
    logging.getLogger("fes_ml.test").warning("shown")
    logging.getLogger("fes_ml.test").info("too low")
    logging.getLogger("other").warning("from another package")
    out = capsys.readouterr().out
    assert "shown" in out and "from another package" in out and "too low" not in out


def test_by_default_all_fes_ml_messages_and_the_info_of_other_packages_are_shown(root_logger, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "coloredlogs", None)
    monkeypatch.delenv("FES_ML_LOG_LEVEL", raising=False)
    log.config_logger(banner=False)
    logging.getLogger("fes_ml.test").debug("fes-ml debug")
    logging.getLogger("other").info("other info")
    logging.getLogger("other").debug("other debug")
    out = capsys.readouterr().out
    assert "fes-ml debug" in out and "other info" in out and "other debug" not in out


def test_an_unknown_log_level_is_refused(root_logger, monkeypatch):
    monkeypatch.setenv("FES_ML_LOG_LEVEL", "loud")
    with pytest.raises(ValueError, match="FES_ML_LOG_LEVEL=LOUD is not a log level"):
        log.config_logger(banner=False)


def test_config_logger_can_hide_other_packages(root_logger, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "coloredlogs", None)
    monkeypatch.setenv("FES_ML_FILTER_LOGGERS", "1")
    log.config_logger(banner=True)
    logging.getLogger("fes_ml.test").info("kept")
    logging.getLogger("other").info("hidden")
    out = capsys.readouterr().out
    assert "kept" in out and "hidden" not in out
    assert f"version: {fes_ml.__version__}" in out  # the banner


def test_block_filter_keeps_only_fes_ml_records():
    record = logging.LogRecord("fes_ml.sampling", logging.INFO, __file__, 1, "x", None, None)
    other = logging.LogRecord("openmm", logging.INFO, __file__, 1, "x", None, None)
    assert log.BlockFilter().filter(record) and not log.BlockFilter().filter(other)


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_git_commit_of_a_checkout_and_of_a_plain_directory(tmp_path):
    plain = tmp_path / "plain"
    plain.mkdir()
    assert provenance.git_commit(str(plain)) is None

    repo = tmp_path / "repo"
    repo.mkdir()

    def git(*args):
        command = ["git", "-c", "user.name=test", "-c", "user.email=test@example.com", *args]
        return subprocess.run(command, cwd=repo, check=True, capture_output=True, text=True).stdout.strip()

    git("init", "-q")
    (repo / "file.txt").write_text("one")
    git("add", "file.txt")
    git("commit", "-q", "-m", "first")
    head = git("rev-parse", "HEAD")
    assert provenance.git_commit(str(repo)) == head
    (repo / "file.txt").write_text("two")
    assert provenance.git_commit(str(repo)) == head + "+dirty"


def test_barostat_summary():
    barostat = mm.MonteCarloBarostat(1.5 * unit.atmosphere, 300.0 * unit.kelvin, 50)
    summary = provenance.force_summary(barostat)
    assert summary["pressure_bar"] == pytest.approx(1.5 * 1.01325)
    assert summary["frequency"] == 50


def test_quantities_are_converted_and_none_is_kept():
    assert provenance._quantity(None, unit.nanometer) is None
    assert provenance._quantity(1.2 * unit.angstrom, unit.nanometer) == pytest.approx(0.12)
    assert provenance._quantity(3, unit.nanometer) == 3.0


def test_platform_summary_has_the_properties_of_the_context():
    platform = mm.Platform.getPlatformByName("CPU")
    context, _ = make_context(harmonic_pair(1000.0), platform, pair_positions(0.12))
    summary = provenance.platform_summary(context)
    assert summary["name"] == "CPU"
    assert summary["properties"]["Threads"] == platform.getPropertyValue(context, "Threads")


def test_platform_summary_leaves_out_properties_without_a_value():
    class Platform:
        def getName(self):
            return "Fake"

        def getPropertyNames(self):
            return ["Set", "Unset"]

        def getPropertyValue(self, context, name):
            if name == "Unset":
                raise mm.OpenMMException("no value for this Context")
            return "1"

    class Context:
        def getPlatform(self):
            return Platform()

    assert provenance.platform_summary(Context()) == {"name": "Fake", "properties": {"Set": "1"}}


def _record(commit="abc", platform="CPU", seed=1, timestep=0.002):
    return {
        "packages": {"openmm": "8.0"},
        "fes_ml_git_commit": commit,
        "states": [
            {
                "platform": {"name": platform, "properties": {"Threads": "4", "DeviceIndex": "0"}},
                "integrator": {"type": "LangevinMiddleIntegrator", "random_seed": seed, "step_size_ps": timestep},
            }
        ],
    }


def test_differences_name_the_commit_platform_and_integrator():
    old = _record()
    assert provenance.differences(old, _record(seed=2)) == {}
    device = _record()
    device["states"][0]["platform"]["properties"]["DeviceIndex"] = "1"  # another GPU of the same kind
    assert provenance.differences(old, device) == {}

    changed = provenance.differences(old, _record(commit="def", platform="CUDA", timestep=0.004))
    assert changed["fes_ml_git_commit"] == ["abc", "def"]
    assert [p["name"] for p in changed["platform"]] == ["CPU", "CUDA"]
    assert [i["step_size_ps"] for i in changed["integrator"]] == [0.002, 0.004]
    assert all("random_seed" not in i for i in changed["integrator"])


def test_differences_compare_values_that_are_not_summaries():
    old, new = _record(), _record()
    old["states"][0]["platform"], new["states"][0]["platform"] = "CPU", "CUDA"
    assert provenance.differences(old, new) == {"platform": ["CPU", "CUDA"]}


def test_checkpoint_stores_quantities_openmm_objects_and_marks_other_objects(tmp_path):
    import openmm as mm
    import openmm.unit as unit

    from fes_ml.io.checkpoint import Checkpoint, Unsupported, unsupported_values

    integrator = mm.LangevinMiddleIntegrator(300 * unit.kelvin, 1 / unit.picosecond, 0.001 * unit.picoseconds)
    create = {"temperature": 298.15 * unit.kelvin, "integrator": integrator, "k": 10 * unit.kilojoule_per_mole / unit.nanometer**2}
    create["forcefield"] = object()
    path = str(tmp_path / "run_checkpoint.h5")
    with pytest.warns(UserWarning, match=r"cannot store create_kwargs\.forcefield"):
        Checkpoint(iteration=4, create_kwargs=create, positions_nm=np.zeros((2, 3)), exchange_rng={"state": {"state": 2**100}}).save(path)

    loaded = Checkpoint.load(path)
    assert loaded.iteration == 4 and loaded.exchange_rng == {"state": {"state": 2**100}}
    assert loaded.positions_nm.shape == (2, 3)
    assert loaded.create_kwargs["temperature"] == 298.15 * unit.kelvin
    assert loaded.create_kwargs["k"].value_in_unit(unit.kilojoule_per_mole / unit.nanometer**2) == 10
    assert loaded.create_kwargs["integrator"].getStepSize() == 0.001 * unit.picoseconds
    assert isinstance(loaded.create_kwargs["forcefield"], Unsupported)
    assert unsupported_values(loaded.create_kwargs) == ["create_kwargs.forcefield (object)"]


def test_differences_name_the_settings_and_system_that_change_the_hamiltonian():
    def record(window, attraction, lam):
        force = {"type": "CustomNonbondedForce", "energy": "a" if attraction else "b", "global_parameters": {"lambda_sterics": lam}}
        options = {"LJSoftCore:ligand": {"include_attraction": attraction}}
        settings = {"window": window, "run": {"niterations": 10}, "modifications_kwargs": options}
        return {"settings": settings, "states": [{"system": {"particles": 3, "forces": [force]}}]}

    # Another window: other λ values, same setup
    assert provenance.differences(record(0, True, 1.0), record(1, True, 0.5)) == {}
    changed = provenance.differences(record(0, True, 1.0), record(0, False, 1.0))
    assert set(changed) == {"modifications_kwargs", "system"}
    # The System is compared only within one window
    assert set(provenance.differences(record(0, True, 1.0), record(1, False, 0.5))) == {"modifications_kwargs"}
