"""Unit tests for fes_ml.io.provenance. Each expected value comes from the object that the test builds."""

import json
from importlib import metadata

import openmm as mm
import openmm.unit as unit
import pytest

from fes_ml import FES, provenance

from ..toy_systems import harmonic_pair, pair_positions, toy_alchemical_state


@pytest.fixture
def states(reference_platform):
    return [
        toy_alchemical_state(harmonic_pair(k), reference_platform, pair_positions(0.12), modifications={"Toy": i}, temperature=300.0)
        for i, k in enumerate([1000.0, 3000.0])
    ]


def test_package_versions_match_the_installed_packages():
    versions = provenance.package_versions(("numpy", "a-package-that-does-not-exist"))
    assert versions["numpy"] == metadata.version("numpy")
    assert versions["openmm"] == mm.version.full_version
    assert "a-package-that-does-not-exist" not in versions


def test_fes_ml_version_is_the_running_code(monkeypatch):
    """An editable install keeps the metadata of the version it was installed at."""
    import types

    import fes_ml

    monkeypatch.setitem(__import__("sys").modules, "sire", types.SimpleNamespace(__version__="2026.1.0"))
    versions = provenance.package_versions(("fes-ml", "sire"))
    assert versions["fes-ml"] == fes_ml.__version__
    assert versions["sire"] == "2026.1.0"


def test_nonbonded_summary_has_the_settings_that_change_energies():
    """The dispersion correction is recorded: recent Sire releases dropped it without a message."""
    force = mm.NonbondedForce()
    force.setNonbondedMethod(mm.NonbondedForce.PME)
    force.setCutoffDistance(1.2 * unit.nanometer)
    force.setUseDispersionCorrection(False)
    force.setUseSwitchingFunction(True)
    force.setSwitchingDistance(1.1 * unit.nanometer)
    force.setEwaldErrorTolerance(5e-4)
    force.addGlobalParameter("lambda_electrostatics", 0.25)
    force.setName("NonbondedForce")

    summary = provenance.force_summary(force)

    assert summary["type"] == "NonbondedForce"
    assert summary["method"] == mm.NonbondedForce.PME
    assert summary["cutoff_nm"] == pytest.approx(1.2)
    assert summary["dispersion_correction"] is False
    assert summary["switching_distance_nm"] == pytest.approx(1.1)
    assert summary["ewald_error_tolerance"] == pytest.approx(5e-4)
    assert summary["global_parameters"] == {"lambda_electrostatics": 0.25}


def test_integrator_summary_has_the_seed():
    integrator = mm.LangevinMiddleIntegrator(310 * unit.kelvin, 2.0 / unit.picosecond, 0.002 * unit.picoseconds)
    integrator.setRandomNumberSeed(1234)
    assert provenance.integrator_summary(integrator) == {
        "type": "LangevinMiddleIntegrator",
        "step_size_ps": pytest.approx(0.002),
        "temperature_K": pytest.approx(310.0),
        "friction_per_ps": pytest.approx(2.0),
        "random_seed": 1234,
    }


def test_jsonable_keeps_units_and_does_not_fail_on_objects():
    data = provenance.jsonable({"t": 300 * unit.kelvin, "atoms": (1, 2), "integrator": mm.VerletIntegrator(0.001)})
    assert data["t"] == {"value": 300, "unit": "kelvin"}
    assert data["atoms"] == [1, 2]
    assert isinstance(data["integrator"], str)
    json.dumps(data)


def test_jsonable_reads_pint_quantities():
    """The OpenFF strategy takes pint quantities, for example in mdconfig_dict."""
    offunit = pytest.importorskip("openff.units").unit
    data = provenance.jsonable({"vdw_cutoff": offunit.Quantity(9.0, "angstrom")})
    assert data == {"vdw_cutoff": {"value": 9.0, "unit": "angstrom"}}


def test_jsonable_survives_objects_whose_tolist_fails():
    class Odd:
        def tolist(self):
            raise AttributeError("no")

    assert isinstance(provenance.jsonable(Odd()), str)


def test_collect_records_each_state(states):
    record = provenance.collect(states[:1], {"lambda_schedule": {"Toy": [0.0, 1.0]}})
    json.dumps(record)
    (state,) = record["states"]
    assert state["platform"]["name"] == "Reference"
    assert state["system"]["particles"] == 2
    assert [force["type"] for force in state["system"]["forces"]] == ["HarmonicBondForce"]
    assert state["integrator"]["random_seed"] == states[0].integrator.getRandomNumberSeed()
    assert record["settings"] == {"lambda_schedule": {"Toy": [0.0, 1.0]}}


def test_differences_ignore_hosts_dates_and_seeds(states):
    old = provenance.collect(states[:1])
    new = json.loads(json.dumps(old))
    new["host"], new["created"] = "elsewhere", "2030-01-01T00:00:00+00:00"
    new["states"][0]["integrator"]["random_seed"] += 1
    assert provenance.differences(old, new) == {}

    new["packages"]["openmm"] = "0.0.1"
    assert provenance.differences(old, new) == {"openmm": [old["packages"]["openmm"], "0.0.1"]}


def test_fes_writes_one_record_for_each_window(tmp_path, states):
    fes = FES(output_prefix=str(tmp_path / "fes"), restart=False, checkpoint_frequency=0)
    fes.alchemical_states = states
    fes.run_production_batch(niterations=2, nsteps=2)

    with open(fes.provenance_file) as handle:
        records = json.load(handle)
    assert [record["settings"]["window"] for record in records] == [0, 1]
    assert records[0]["settings"]["run"] == {"niterations": 2, "nsteps": 2, "first_iteration": 0}
    assert records == fes.provenance


def test_restart_keeps_the_records_and_warns_when_the_setup_changed(tmp_path, states, monkeypatch, caplog):
    fes = FES(output_prefix=str(tmp_path / "fes"), restart=False, checkpoint_frequency=1)
    fes.alchemical_states = states
    fes.run_single_state(niterations=1, nsteps=2, window=0)
    fes._U_kl = [[0.0], [0.0]]  # stop the window part way, as a crash does
    fes._iter = 1
    fes._save_state()

    real_versions = provenance.package_versions
    monkeypatch.setattr(provenance, "package_versions", lambda: {**real_versions(), "openmm": "0.0.1"})
    restarted = FES(output_prefix=str(tmp_path / "fes"), checkpoint_frequency=1, restart=True)
    restarted.alchemical_states = states
    with caplog.at_level("WARNING", logger="fes_ml"):
        restarted.run_single_state(niterations=2, nsteps=2, window=0)

    assert len(restarted.provenance) == 2
    assert restarted.provenance[1]["settings"]["run"]["first_iteration"] == 1
    assert "openmm" in caplog.text
