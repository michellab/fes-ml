"""
Unit tests for running a torch module as an OpenMM force (TorchForce or PythonTorchForce).

The reference is the analytic energy and forces of a harmonic well.
"""

import copy
from typing import List

import numpy as np
import openmm as mm
import openmm.unit as unit
import pytest

torch = pytest.importorskip("torch")
openmmtorch = pytest.importorskip("openmmtorch")

from fes_ml.torch_forces.force import make_torch_force  # noqa: E402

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

    import fes_ml.torch_forces.force as force_module

    monkeypatch.setattr(force_module, "has_python_torch_force", lambda: False)  # as with openmm-torch 1.5.1
    monkeypatch.setattr(force_module, "_told_about_torchscript", False)
    with caplog.at_level("INFO", logger="fes_ml.torch_forces.force"), warnings.catch_warnings():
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
    from fes_ml.torch_forces.force import check_dense_aev

    with caplog.at_level("WARNING", logger="fes_ml.torch_forces.force"):
        check_dense_aev(True, 22)
        check_dense_aev(False, 300)
        assert not caplog.records
        check_dense_aev(True, 300)
    assert "300 atoms" in caplog.text


class _NoParameters:
    """What PythonComputation reads from an OpenMM State, for a non-periodic module without parameters."""

    def getParameters(self):
        return {}


class FromHost(torch.nn.Module):
    """scale * sum(x^2), times a number read back from the GPU: a CUDA graph cannot capture it, compiled or not."""

    scale: torch.Tensor

    def __init__(self, device: str = "cpu") -> None:
        super().__init__()
        self.register_buffer("scale", torch.ones((), device=device))  # the module's device, as a model's weights

    def forward(self, positions: torch.Tensor) -> torch.Tensor:
        waits = 1.0 + 0.0 * float(positions.sum())  # the CPU waits for the GPU
        return self.scale * (positions**2).sum() * waits


class ChecksUnlessCaptured(FromHost):
    """FromHost, but it reads from the GPU only when no CUDA graph is being captured, as emle-engine's element check."""

    def forward(self, positions: torch.Tensor) -> torch.Tensor:
        if torch.cuda.is_current_stream_capturing():
            return self.scale * (positions**2).sum()
        return super().forward(positions)


class Unsafe(torch.nn.Module):
    compile_safe = False

    def forward(self, positions: torch.Tensor) -> torch.Tensor:
        return (positions**2).sum()


def test_modules_that_compile_wrongly_are_not_compiled():
    from fes_ml.torch_forces.force import PythonComputation, compile_safe

    wrapper = torch.nn.Sequential(Unsafe())
    assert not compile_safe(wrapper) and compile_safe(torch.nn.Sequential(FromHost()))
    assert not PythonComputation(wrapper, False, [], cuda_graph=True).compile
    assert PythonComputation(FromHost(), False, [], cuda_graph=True).compile


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_a_model_that_a_cuda_graph_cannot_capture_warns_and_stays_compiled(caplog):
    from fes_ml.torch_forces.force import PythonComputation

    computation = PythonComputation(FromHost("cuda"), False, [], cuda_graph=True)
    positions = torch.tensor(POSITIONS, device="cuda", dtype=torch.float32)
    with caplog.at_level("WARNING", logger="fes_ml.torch_forces.force"):
        results = [computation(_NoParameters(), positions) for _ in range(computation.warmup + 3)]
    assert "cannot run in a CUDA graph" in caplog.text and not computation.cuda_graph
    assert computation._compiled is not None  # the calls after the failed capture still run compiled
    for energy, forces in results:
        assert float(energy) == pytest.approx((POSITIONS**2).sum(), rel=1e-6)
        assert np.allclose(forces.cpu().numpy(), -2.0 * POSITIONS, atol=1e-6)


class Gathered(torch.nn.Module):
    """sum(x^2) of the atoms in ``ml``, as the ML forces of fes-ml take them."""

    ml: torch.Tensor

    def __init__(self, inner: torch.nn.Module, device: str) -> None:
        super().__init__()
        self.inner = inner
        self.register_buffer("ml", torch.tensor([0, 1], device=device))

    def forward(self, positions: torch.Tensor) -> torch.Tensor:
        return self.inner(positions[self.ml])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_torchscript_runs_without_a_cuda_graph_that_cannot_be_captured(caplog):
    from fes_ml.torch_forces.force import _capturable

    with caplog.at_level("WARNING", logger="fes_ml.torch_forces.force"):
        assert _capturable(Gathered(Unsafe(), "cuda").cuda(), False, 0)
        assert not caplog.records
        assert not _capturable(Gathered(FromHost("cuda"), "cuda"), False, 0)
    assert "cannot run in a CUDA graph" in caplog.text
    assert _capturable(Harmonic(), True, 1)  # no ML atoms: not checked


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_a_compiled_model_that_checks_for_a_capture_is_captured(caplog):
    from fes_ml.torch_forces.force import PythonComputation

    computation = PythonComputation(ChecksUnlessCaptured("cuda"), False, [], cuda_graph=True)
    positions = torch.tensor(POSITIONS, device="cuda", dtype=torch.float32)
    with caplog.at_level("WARNING", logger="fes_ml.torch_forces.force"):
        results = [computation(_NoParameters(), positions * factor) for factor in (1.0,) * computation.warmup + (1.0, 2.0)]
    assert "cannot run in a CUDA graph" not in caplog.text and computation._graph is not None
    for (energy, forces), factor in zip(results, (1.0,) * computation.warmup + (1.0, 2.0)):
        assert float(energy) == pytest.approx(factor**2 * (POSITIONS**2).sum(), rel=1e-6)
        assert np.allclose(forces.cpu().numpy(), -2.0 * factor * POSITIONS, atol=1e-5)


class SetsUpOnFirstCall(torch.nn.Module):
    """sum(x^2), recording if each run of forward is traced by torch.compile."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("scale", torch.ones((), device="cuda"))
        self.compiling: List[bool] = []

    def forward(self, positions: torch.Tensor) -> torch.Tensor:
        self.compiling.append(torch.compiler.is_compiling())
        return self.scale * (positions**2).sum()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_the_first_call_runs_before_torch_compile_traces_the_model():
    from fes_ml.torch_forces.force import PythonComputation

    module = SetsUpOnFirstCall()
    computation = PythonComputation(module, False, [], cuda_graph=True)
    positions = torch.tensor(POSITIONS, device="cuda", dtype=torch.float32)
    for _ in range(computation.warmup + 2):
        energy, _ = computation(_NoParameters(), positions)
        assert float(energy) == pytest.approx((POSITIONS**2).sum(), rel=1e-6)
    assert module.compiling[0] is False and True in module.compiling[1:]
