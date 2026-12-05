"""
EMLE and ANI torch forces on CUDA, with and without a CUDA graph.

The reference is the same force without a CUDA graph. The reads follow fes-ml's sampling: an
integration step (forces only), then the energy at several lambda values (energy only). The last
test reads forces and energy together after an energy-only read, the pattern of
openmm/openmm-torch#181.
"""

import numpy as np
import openmm as mm
import openmm.unit as unit
import pytest

torch = pytest.importorskip("torch")
openmmtorch = pytest.importorskip("openmmtorch")
pytest.importorskip("emle.models")

from fes_ml.alchemical.modifications.emle_potential import EMLEPotentialModification  # noqa: E402

from ..unit.test_emle_force import ML, POSITIONS_NM, _system  # noqa: E402

pytestmark = [pytest.mark.slow, pytest.mark.requires_emle]
NOISE = 5e-3  # kJ/mol: float32 on CUDA
_PYTHON_FORCE = pytest.mark.skipif(not hasattr(openmmtorch, "PythonTorchForce"), reason="needs PythonTorchForce")
BACKENDS = ["torchscript", pytest.param("python", marks=_PYTHON_FORCE), pytest.param("compile", marks=_PYTHON_FORCE)]


@pytest.fixture(autouse=True)
def _no_fallback():
    """A torch.compile failure would only warn, and fall back: here it is an error."""
    import warnings

    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="torch.compile failed")
        yield


@pytest.fixture(autouse=True)
def _cuda():
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")


def _context(torch_force, cuda_graph):
    system, topology = _system()
    EMLEPotentialModification().apply(
        system, ML, 1.0, topology=topology, device="cuda", pme_cutoff=8.0, torch_force=torch_force, cuda_graph=cuda_graph
    )
    context = mm.Context(system, mm.VerletIntegrator(0.0005), mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
    context.setPositions(POSITIONS_NM * unit.nanometer)
    return context


def _energy(context):
    return context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)


def _positions(seed):
    return POSITIONS_NM + np.random.default_rng(seed).normal(0.0, 0.005, POSITIONS_NM.shape)


@pytest.mark.parametrize("torch_force", BACKENDS)
def test_sampling_reads_match_without_graph(torch_force):
    graph, plain = _context(torch_force, True), _context(torch_force, False)
    for seed in range(8):
        for context in (graph, plain):
            context.setPositions(_positions(seed) * unit.nanometer)
            context.setParameter("lambda_emle", 1.0)
            context.getIntegrator().step(1)
        assert np.allclose(*(c.getState(getPositions=True).getPositions(asNumpy=True)._value for c in (graph, plain)), atol=1e-5)
        for lam in (0.0, 0.5, 1.0):
            for context in (graph, plain):
                context.setParameter("lambda_emle", lam)
            assert _energy(graph) == pytest.approx(_energy(plain), abs=NOISE)


@pytest.mark.parametrize("torch_force", BACKENDS)
def test_forces_and_energy_after_an_energy_only_read(torch_force):
    graph, plain = _context(torch_force, True), _context(torch_force, False)
    stale = []
    for seed in range(8):
        for context in (graph, plain):
            context.setPositions(_positions(seed) * unit.nanometer)
            _energy(context)
            context.setPositions(_positions(seed + 100) * unit.nanometer)
        both = [c.getState(getEnergy=True, getForces=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole) for c in (graph, plain)]
        stale.append(abs(both[0] - both[1]) > NOISE)
    if any(stale) and torch_force == "torchscript":
        pytest.xfail(f"openmm/openmm-torch#181: stale energy in {sum(stale)} of {len(stale)} reads")
    assert not any(stale)


def _fused_available():
    from fes_ml.alchemical.modifications._torch_force import fused_ops_available

    return fused_ops_available(torch.device("cuda"))


@pytest.mark.parametrize("electrostatics", ["pme", "cutoff"])
def test_fused_operators_match_the_dense_ones(electrostatics):
    """emle-engine's fused CUDA operators and its dense implementation are independent."""
    if not _fused_available():
        pytest.skip("emle-engine's fused operators do not build here")
    results = []
    for fused in (True, False):
        system, topology = _system()
        options = {"cutoff": 9.0} if electrostatics == "cutoff" else {"pme_cutoff": 8.0}
        EMLEPotentialModification().apply(
            system, ML, 1.0, topology=topology, device="cuda", electrostatics=electrostatics, fused_ops=fused, **options
        )
        context = mm.Context(system, mm.VerletIntegrator(0.0005), mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
        context.setPositions(POSITIONS_NM * unit.nanometer)
        state = context.getState(getEnergy=True, getForces=True)
        results.append((state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole), state.getForces(asNumpy=True)._value))
    assert results[0][0] == pytest.approx(results[1][0], abs=NOISE)
    assert np.allclose(results[0][1], results[1][1], atol=0.05)
