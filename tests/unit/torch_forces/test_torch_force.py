"""
Unit tests for running a torch module as an OpenMM force (TorchForce or PythonTorchForce).

The reference is the analytic energy and forces of a harmonic well.
"""

import copy

import numpy as np
import openmm as mm
import openmm.unit as unit
import pytest

torch = pytest.importorskip("torch")
openmmtorch = pytest.importorskip("openmmtorch")

from fes_ml._torch.force import make_torch_force  # noqa: E402

needs_python_force = pytest.mark.skipif(not hasattr(openmmtorch, "PythonTorchForce"), reason="needs openmm-torch with PythonTorchForce")
POSITIONS = np.array([[0.1, 0.2, 0.3], [-0.4, 0.5, 0.0]])
BOX = 3.0


class Harmonic(torch.nn.Module):
    """k * lambda * sum(x^2), with the box only checked for its shape."""

    def forward(self, positions: torch.Tensor, boxvectors: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        assert boxvectors.shape == (3, 3)
        return k * (positions**2).sum()


class NotScriptable(Harmonic):
    def forward(self, positions, boxvectors, k):  # no annotations, and a construct TorchScript rejects
        return k * sum(float(x) for x in [1.0]) * (positions**2).sum(**{})


def _energy_and_forces(force, ks=(None,)):
    system = mm.System()
    for _ in POSITIONS:
        system.addParticle(1.0)
    system.setDefaultPeriodicBoxVectors(*(mm.Vec3(*(BOX if i == j else 0.0 for j in range(3))) for i in range(3)))
    system.addForce(force)
    context = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
    context.setPositions(POSITIONS * unit.nanometer)
    results = []
    for k in ks:
        if k is not None:
            context.setParameter("k", k)
        state = context.getState(getEnergy=True, getForces=True)
        energy = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
        results.append((energy, state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer)))
    return results if len(ks) > 1 else results[0]


@pytest.mark.parametrize("torch_force", ["torchscript", pytest.param("compile", marks=needs_python_force)])
def test_energy_forces_and_parameter(torch_force):
    force = make_torch_force(Harmonic(), True, [("k", 2.0)], torch_force)
    for expected_k, (energy, forces) in zip((2.0, 5.0), _energy_and_forces(force, (None, 5.0))):
        assert energy == pytest.approx(expected_k * (POSITIONS**2).sum())
        assert np.allclose(forces, -2.0 * expected_k * POSITIONS)


@needs_python_force
def test_auto_uses_python_force_with_torch_compile():
    force = make_torch_force(NotScriptable(), True, [("k", 2.0)], "auto")
    assert isinstance(force, openmmtorch.PythonTorchForce)
    assert _energy_and_forces(force)[0] == pytest.approx(2.0 * (POSITIONS**2).sum())


@needs_python_force
def test_python_force_takes_modules_that_torchscript_rejects():
    force = make_torch_force(NotScriptable(), True, [("k", 2.0)], "compile")
    assert _energy_and_forces(force)[0] == pytest.approx(2.0 * (POSITIONS**2).sum())


def test_torchscript_does_not_fall_back():
    with pytest.raises(RuntimeError, match="(?s)TorchScript cannot compile the ML force.*PythonTorchForce"):
        make_torch_force(NotScriptable(), True, [("k", 2.0)], "torchscript")


def test_torchscript_hides_the_deprecation_warning_and_says_why_once(monkeypatch, caplog):
    import warnings

    import fes_ml._torch.force as force_module

    monkeypatch.setattr(force_module, "has_python_torch_force", lambda: False)  # as with openmm-torch 1.5.1
    monkeypatch.setattr(force_module, "_told_about_torchscript", False)
    with caplog.at_level("INFO", logger="fes_ml._torch.force"), warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        for _ in range(2):
            assert isinstance(make_torch_force(Harmonic(), True, [("k", 2.0)], "auto"), openmmtorch.TorchForce)
    assert sum("which PyTorch deprecates" in record.message for record in caplog.records) == 1


@needs_python_force
def test_python_force_copies_and_serialises():
    force = make_torch_force(Harmonic(), True, [("k", 2.0)], "compile")
    copied = copy.deepcopy(force)
    assert _energy_and_forces(copied)[0] == pytest.approx(2.0 * (POSITIONS**2).sum())
    xml = mm.XmlSerializer.serialize(force)
    assert _energy_and_forces(mm.XmlSerializer.deserialize(xml))[0] == pytest.approx(2.0 * (POSITIONS**2).sum())


def test_unknown_torch_force():
    with pytest.raises(ValueError, match="torch_force"):
        make_torch_force(Harmonic(), True, [], "jax")


def test_dense_features_on_a_large_ml_region_warn(caplog):
    from fes_ml._torch.force import check_dense_aev

    with caplog.at_level("WARNING", logger="fes_ml._torch.force"):
        check_dense_aev(True, 22)
        check_dense_aev(False, 300)
        assert not caplog.records
        check_dense_aev(True, 300)
    assert "300 atoms" in caplog.text
