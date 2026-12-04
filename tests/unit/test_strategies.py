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
