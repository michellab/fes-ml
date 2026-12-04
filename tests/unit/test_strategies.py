"""Strategy helpers that need no system: working directories (B19) and energy reports (B12)."""

import os

import pytest

from fes_ml.alchemical.strategies import base_strategy
from fes_ml.alchemical.strategies.base_strategy import AlchemicalStateCreationStrategy as Strategy


def test_each_state_gets_its_own_work_dir(tmp_path, monkeypatch):
    """B19: all states shared one fixed directory, so parallel windows overwrote or deleted each other's files."""
    monkeypatch.chdir(tmp_path)
    first, created_first = Strategy._make_work_dir(None, "tmp_fes_ml_test_")
    second, created_second = Strategy._make_work_dir(None, "tmp_fes_ml_test_")
    assert first != second and created_first and created_second
    assert os.path.dirname(first) == str(tmp_path)


def test_created_work_dir_is_removed_unless_kept(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    kept, created = Strategy._make_work_dir(None, "tmp_fes_ml_test_")
    assert Strategy._remove_work_dir(kept, created, keep_tmp_files=True) == kept and os.path.isdir(kept)
    assert Strategy._remove_work_dir(kept, created, keep_tmp_files=False) is None and not os.path.exists(kept)


def test_given_work_dir_is_used_and_never_removed(tmp_path):
    given = tmp_path / "mine"
    work_dir, created = Strategy._make_work_dir(str(given), "tmp_fes_ml_test_")
    assert work_dir == str(given) and not created and given.is_dir()
    (given / "user_file").write_text("keep me")
    assert Strategy._remove_work_dir(work_dir, created, keep_tmp_files=False) == work_dir
    assert (given / "user_file").read_text() == "keep me"


@pytest.mark.parametrize(("value", "reported"), [(None, False), ("0", False), ("1", True)])
def test_energy_decomposition_only_with_log_devel(monkeypatch, value, reported):
    """B12: the Sire strategy always computed the (expensive) energy decomposition."""
    calls = []
    monkeypatch.setattr(base_strategy, "energy_decomposition", lambda system, context: calls.append(1) or {})
    if value is None:
        monkeypatch.delenv("FES_ML_LOG_DEVEL", raising=False)
    else:
        monkeypatch.setenv("FES_ML_LOG_DEVEL", value)

    class _Context:
        def getState(self, **kwargs):
            class _State:
                def getPotentialEnergy(self):
                    return 0.0

            return _State()

    Strategy._report_energy_decomposition(_Context(), object())
    assert bool(calls) == reported


def test_planned_modifications_get_only_the_inputs_they_declare(monkeypatch):
    """R1: strategies provide inputs by name; each modification takes what it declares, once per group."""
    from fes_ml.alchemical.alchemist import Alchemist
    from fes_ml.alchemical.modifications.base_modification import BaseModification, Phase

    class Wants(BaseModification):
        NAME = "Wants"
        phase = Phase.PARAMETERS
        inputs = ("topology", "mols", "not_provided")

        def apply(self, system, *args, **kwargs):
            return system

    class Plain(Wants):
        NAME = "Plain"
        inputs = ()

    monkeypatch.setattr(Alchemist, "_modification_factories", dict(Alchemist._modification_factories))
    Alchemist.register_modification("Wants", Wants)  # R5: a class, no factory
    Alchemist.register_modification("Plain", Plain)
    calls = []

    def provider(name):
        return lambda group, atoms: calls.append((name, group)) or f"{name}-{group}"

    kwargs = {"Wants": {"opt": 1}}
    groups = {"a": [0], "b": [1]}
    Strategy._provide_inputs(
        ["Wants:a", "Wants:b", "Plain:a"], kwargs, {"topology": provider("topology"), "mols": provider("mols")}, groups, [0, 1]
    )

    assert kwargs["Wants:a"] == {"opt": 1, "topology": "topology-a", "mols": "mols-a"}  # keeps the Name-level options
    assert kwargs["Wants:b"] == {"opt": 1, "topology": "topology-b", "mols": "mols-b"}
    assert "Plain:a" not in kwargs and "Plain" not in kwargs
    assert sorted(calls) == [("mols", "a"), ("mols", "b"), ("topology", "a"), ("topology", "b")]


def test_integrator_without_temperature_is_rejected_before_the_modifications(monkeypatch):
    """Sire gives a VerletIntegrator when dynamics_kwargs has no temperature. The reduced potentials need kT."""
    import openmm as mm

    class Base:
        integrator = mm.VerletIntegrator(0.001)
        alchemical_atoms = [0]

    monkeypatch.setattr(Strategy, "_run_alchemist", lambda *a, **k: pytest.fail("the modifications must not run"))
    with pytest.raises(ValueError, match="'temperature'"):
        Strategy._finish_state(None, Base(), {"Toy": 1.0}, None, remove_constraints=False, integrator=None, keep_tmp_files=True)
