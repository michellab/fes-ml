"""
Unit tests for the ML potentials that fes-ml runs as a TorchForce (TorchANI).

The reference is TorchANI evaluated directly, with forces from autograd.
"""

import numpy as np
import openmm.unit as unit
import pytest

torch = pytest.importorskip("torch")
torchani = pytest.importorskip("torchani")
openmmtorch = pytest.importorskip("openmmtorch")

from fes_ml.alchemical.modifications import ml_potential  # noqa: E402
from fes_ml.alchemical.modifications.ml_potential import MLPotentialModification  # noqa: E402
from fes_ml.torch_forces.models import whole  # noqa: E402

# emle-engine's ANI-2x sums in another order than TorchANI's: float32 energies of about -2e5 kJ/mol
ENERGY_TOLERANCE = 0.05  # kJ/mol
FORCE_TOLERANCE = 0.05  # kJ/mol/nm

from .test_emle_force import BOX_NM, ML, POSITIONS_NM, _context, _energy, _forces, _system  # noqa: E402

HARTREE_TO_KJ_MOL = 2625.4996394798254  # CODATA 2018


def _reference(positions_nm, model_index=None):
    model = torchani.models.ANI2x(periodic_table_index=True)
    if model_index is not None:
        model = model[model_index]
    xyz = torch.tensor(positions_nm[ML] * 10.0, dtype=torch.float32, requires_grad=True)
    energy = model((torch.tensor([[8, 1, 1]]), xyz.unsqueeze(0))).energies.sum().double() * HARTREE_TO_KJ_MOL
    (gradient,) = torch.autograd.grad(energy, xyz)
    forces = np.zeros_like(positions_nm)
    forces[ML] = -gradient.numpy() * 10.0
    return energy.item(), forces


def _ani_context(periodic=True, positions=POSITIONS_NM, **options):
    system, topology = _system(periodic)
    MLPotentialModification().apply(system, ML, topology, name="ani2x", forceGroup=1, device="cpu", **options)
    context = _context(system)
    context.setPositions(positions * unit.nanometer)
    return context, system


@pytest.fixture(params=["emle", "torchani"])
def implementation(request, monkeypatch):
    """ANI-2x from emle-engine (if installed) or from TorchANI."""
    if request.param == "emle":
        pytest.importorskip("emle.models")
    else:
        monkeypatch.setattr(ml_potential, "_has_module", lambda name: False)
    return request.param


@pytest.mark.parametrize("torch_force", ["torchscript", "compile"])
@pytest.mark.parametrize("periodic", [True, False])
def test_ani2x_matches_torchani(periodic, torch_force, implementation):
    if torch_force == "compile" and not hasattr(openmmtorch, "PythonTorchForce"):
        pytest.skip("needs openmm-torch with PythonTorchForce")
    context, system = _ani_context(periodic, torch_force=torch_force)
    energy, forces = _reference(POSITIONS_NM)
    assert _energy(context, {1}) == pytest.approx(energy, abs=ENERGY_TOLERANCE)
    assert np.allclose(_forces(context, {1}), forces, atol=FORCE_TOLERANCE)
    assert "TorchForce" in [f.getName() for f in system.getForces()]  # openmm-ml's name, for MLInterpolation


def test_ani2x_forces_are_not_scaled(implementation):
    """openmm-ml 1.6 to 1.8 gives a tenth of these forces (openmm/openmm-ml#177)."""
    context, _ = _ani_context()
    _, forces = _reference(POSITIONS_NM)
    assert np.abs(forces).max() > 100.0
    assert np.allclose(_forces(context, {1}), forces, rtol=1e-3, atol=FORCE_TOLERANCE)


def test_model_index(implementation):
    context, _ = _ani_context(modelIndex=3)
    assert _energy(context, {1}) == pytest.approx(_reference(POSITIONS_NM, 3)[0], abs=ENERGY_TOLERANCE)


def test_molecule_split_by_the_box_is_made_whole(implementation):
    positions = POSITIONS_NM.copy()
    positions[1] += [BOX_NM, 0.0, 0.0]  # one hydrogen in the next periodic image
    context, _ = _ani_context(positions=positions)
    assert _energy(context, {1}) == pytest.approx(_reference(POSITIONS_NM)[0], abs=ENERGY_TOLERANCE)


def test_whole_with_a_triclinic_box():
    cell = torch.tensor([[20.0, 0.0, 0.0], [5.0, 18.0, 0.0], [-4.0, 6.0, 17.0]])
    xyz = torch.tensor([[1.0, 1.0, 1.0], [1.5, 1.2, 0.8], [0.4, 1.7, 1.1]])
    shifted = xyz + torch.tensor([[0.0, 0.0, 0.0], [1.0, -1.0, 0.0], [0.0, 1.0, 1.0]]) @ cell
    assert torch.allclose(whole(shifted, cell), xyz, atol=1e-5)


# Alanine dipeptide (ACE-ALA-NME), with H, C, N and O, in Angstrom
ALA2_NUMBERS = [1, 6, 1, 1, 6, 8, 7, 1, 6, 1, 6, 1, 1, 1, 6, 8, 7, 1, 6, 1, 1, 1]
ALA2_ANGSTROM = [
    [2.000, 1.000, -0.000],
    [2.000, 2.090, 0.000],
    [1.486, 2.454, 0.890],
    [1.486, 2.454, -0.890],
    [3.427, 2.641, -0.000],
    [4.391, 1.877, -0.000],
    [3.555, 3.970, -0.000],
    [2.733, 4.556, -0.000],
    [4.853, 4.614, -0.000],
    [5.408, 4.316, 0.890],
    [5.661, 4.221, -1.232],
    [5.123, 4.521, -2.131],
    [6.630, 4.719, -1.206],
    [5.809, 3.141, -1.241],
    [4.713, 6.129, 0.000],
    [3.601, 6.653, -0.000],
    [5.846, 6.835, 0.000],
    [6.737, 6.359, -0.000],
    [5.846, 8.284, 0.000],
    [4.819, 8.648, 0.000],
    [6.360, 8.648, 0.890],
    [6.360, 8.648, -0.890],
]


@pytest.mark.parametrize("model_index", [None, 3])
def test_ani_networks_match_torchani(model_index):
    """fes-ml's per-element networks in emle-engine's ANI2xEMLE give TorchANI's energy and forces."""
    emle_models = pytest.importorskip("emle.models")
    from fes_ml.torch_forces.models import ANINetworks

    model = emle_models.ANI2xEMLE(model_index=model_index, device=torch.device("cpu"), dense_aev=True)
    ANINetworks.install(model, ALA2_NUMBERS)
    assert isinstance(model._networks, ANINetworks)

    reference = torchani.models.ANI2x(periodic_table_index=True)
    if model_index is not None:
        reference = reference[model_index]

    def energy_and_gradient(function):
        xyz = torch.tensor(ALA2_ANGSTROM, dtype=torch.float32, requires_grad=True)
        energy = function(xyz).double() * HARTREE_TO_KJ_MOL
        (gradient,) = torch.autograd.grad(energy, xyz)
        return energy.item(), gradient.numpy()

    numbers = torch.tensor(ALA2_NUMBERS)
    energy, gradient = energy_and_gradient(lambda xyz: model(numbers, torch.zeros(0), xyz, torch.zeros((0, 3)))[0].sum())
    expected, expected_gradient = energy_and_gradient(lambda xyz: reference((numbers.unsqueeze(0), xyz.unsqueeze(0))).energies.sum())
    assert energy == pytest.approx(expected, abs=ENERGY_TOLERANCE)
    assert np.abs(gradient - expected_gradient).max() * 10.0 < FORCE_TOLERANCE
