"""
Unit tests for the EMLE embedding force (TorchForce, PME by default).

The references are independent of the force:

- the EMLE energy and forces against emle-engine's model evaluated directly (PME, cutoff, vacuum);
- the MM part at any lambda against an MM System built by hand with the ML charges set to
  (1 - lambda) q, and lambda = 0 against the unmodified MM System.
"""

import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as unit
import pytest

torch = pytest.importorskip("torch")
emle_models = pytest.importorskip("emle.models")
openmmtorch = pytest.importorskip("openmmtorch")

from fes_ml.alchemical.modifications.emle_potential import EMLEPotentialModification, _angstrom  # noqa: E402

ML = [0, 1, 2]
ML_CHARGES = [-0.834, 0.417, 0.417]
MM_CHARGES = [0.5, -0.5, 0.3, -0.3, 0.2]
BOX_NM = 2.0
PME_CUTOFF_A = 8.0
# A water molecule (ML) and five MM charges, one of them close only through a periodic image
POSITIONS_NM = np.array(
    [
        [0.0, 0.0, 0.0],
        [0.0957, 0.0, 0.0],
        [-0.024, 0.0927, 0.0],
        [0.4, 0.1, 0.0],
        [-0.3, 0.35, 0.1],
        [0.0, -0.6, 0.55],
        [0.0, 1.0, 0.0],
        [1.75, 0.0, 0.0],
    ]
)

HARTREE_TO_KJ_MOL = 2625.4996394798254  # CODATA 2018
OPTIONS = {"device": "cpu", "pme_cutoff": PME_CUTOFF_A, "forceGroup": 1}


def _skip_without(torch_force):
    if torch_force == "compile" and not hasattr(openmmtorch, "PythonTorchForce"):
        pytest.skip("needs openmm-torch from GitHub (PythonTorchForce)")


def _system(periodic=True, ml_charge_scale=1.0):
    """The MM System: the water's own pairs are exclusions, as in a force field."""
    system, topology = mm.System(), app.Topology()
    chain = topology.addChain()
    nonbonded = mm.NonbondedForce()
    water = topology.addResidue("WAT", chain)
    for symbol, charge in zip("OHH", ML_CHARGES):
        system.addParticle(1.0)
        nonbonded.addParticle(charge * ml_charge_scale, 0.3, 0.5)
        topology.addAtom(symbol, app.element.Element.getBySymbol(symbol), water)
    ions = topology.addResidue("ION", chain)
    for charge in MM_CHARGES:
        system.addParticle(1.0)
        nonbonded.addParticle(charge, 0.3, 0.5)
        topology.addAtom("Na", app.element.sodium, ions)
    for i, j in [(0, 1), (0, 2), (1, 2)]:
        nonbonded.addException(i, j, 0.0, 0.1, 0.0)
    if periodic:
        nonbonded.setNonbondedMethod(mm.NonbondedForce.PME)
        nonbonded.setCutoffDistance(0.9)
        system.setDefaultPeriodicBoxVectors(*(mm.Vec3(*(BOX_NM if i == j else 0.0 for j in range(3))) for i in range(3)))
    system.addForce(nonbonded)
    bonds, angles = mm.HarmonicBondForce(), mm.HarmonicAngleForce()
    bonds.addBond(0, 1, 0.0957, 4.6e5)
    bonds.addBond(0, 2, 0.0957, 4.6e5)
    angles.addAngle(1, 0, 2, 1.824, 836.8)
    system.addForce(bonds)
    system.addForce(angles)
    return system, topology


def _context(system):
    context = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
    context.setPositions(POSITIONS_NM * unit.nanometer)
    return context


def _energy(context, groups=-1):
    return context.getState(getEnergy=True, groups=groups).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)


def _forces(context, groups=-1):
    return context.getState(getForces=True, groups=groups).getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer)


def _emle_context(lam, periodic=True, **options):
    system, topology = _system(periodic)
    EMLEPotentialModification().apply(system, ML, lam, topology=topology, **{**OPTIONS, **options})
    return _context(system)


def _reference(lam, periodic=True, **model_options):
    """lambda * E_EMLE and its forces in kJ/mol and kJ/mol/nm, from emle-engine's model directly."""
    model = emle_models.EMLE(mm_charges=np.array(ML_CHARGES), device=torch.device("cpu"), dense_aev=True, **model_options)
    xyz = torch.tensor(POSITIONS_NM * 10.0, dtype=torch.float32, requires_grad=True)
    cell = torch.eye(3) * BOX_NM * 10.0 if periodic else None
    preprocess = model_options.get("electrostatics") == "cutoff" and periodic
    energies = model(
        torch.tensor([8, 1, 1]),
        torch.tensor(MM_CHARGES, dtype=torch.float32),
        xyz[: len(ML)],
        xyz[len(ML) :],
        cell=cell,
        preprocess=preprocess,
        use_switching_function=preprocess,
    )
    energy = lam * energies.sum() * HARTREE_TO_KJ_MOL
    (gradient,) = torch.autograd.grad(energy, xyz)
    return energy.item(), -gradient.numpy() * 10.0


def test_lambda_zero_is_the_mm_system():
    reference = _context(_system()[0])
    context = _emle_context(0.0)
    assert _energy(context) == pytest.approx(_energy(reference), abs=1e-9)
    assert np.allclose(_forces(context), _forces(reference), atol=1e-6)


@pytest.mark.parametrize("lam", [0.3, 1.0])
def test_mm_part_scales_the_ml_charges(lam):
    """Without the EMLE force, the System is the MM System with ML charges (1 - lambda) q."""
    reference = _context(_system(ml_charge_scale=1.0 - lam)[0])
    context = _emle_context(lam)
    assert _energy(context, {0}) == pytest.approx(_energy(reference), abs=1e-6)


@pytest.mark.parametrize("torch_force", ["torchscript", "compile"])
@pytest.mark.parametrize("lam", [0.4, 1.0])
def test_pme_embedding_matches_the_emle_model(lam, torch_force):
    _skip_without(torch_force)
    context = _emle_context(lam, torch_force=torch_force)
    energy, forces = _reference(lam, electrostatics="pme", pme_cutoff=PME_CUTOFF_A)
    assert _energy(context, {1}) == pytest.approx(energy, rel=1e-5, abs=1e-6)
    assert np.allclose(_forces(context, {1}), forces, rtol=1e-4, atol=1e-4)
    assert abs(energy) > 0.1


@pytest.mark.parametrize("torch_force", ["torchscript", "compile"])
def test_cutoff_embedding_matches_the_emle_model(torch_force):
    _skip_without(torch_force)
    context = _emle_context(1.0, electrostatics="cutoff", cutoff=9.0, torch_force=torch_force)
    energy, forces = _reference(1.0, electrostatics="cutoff", cutoff=9.0)
    assert _energy(context, {1}) == pytest.approx(energy, rel=1e-5, abs=1e-6)
    assert np.allclose(_forces(context, {1}), forces, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("torch_force", ["torchscript", "compile"])
def test_vacuum_embedding_uses_all_mm_atoms(torch_force):
    _skip_without(torch_force)
    context = _emle_context(1.0, periodic=False, torch_force=torch_force)
    energy, forces = _reference(1.0, periodic=False)
    assert _energy(context, {1}) == pytest.approx(energy, rel=1e-5, abs=1e-6)
    assert np.allclose(_forces(context, {1}), forces, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("torch_force", ["torchscript", "compile"])
def test_lambda_is_a_global_parameter(torch_force):
    _skip_without(torch_force)
    context = _emle_context(0.0, torch_force=torch_force)
    context.setParameter("lambda_emle", 1.0)
    energy, _ = _reference(1.0, electrostatics="pme", pme_cutoff=PME_CUTOFF_A)
    assert _energy(context, {1}) == pytest.approx(energy, rel=1e-5)
    reference = _context(_system(ml_charge_scale=0.0)[0])
    assert _energy(context, {0}) == pytest.approx(_energy(reference), abs=1e-6)


def test_minimisation_runs():
    # The first step of the minimiser stretches the water to a radius of about 2.4 A, so the PME
    # cutoff leaves room for it in the 20 A box (emle-engine refuses cutoff + radius > 10 A)
    context = _emle_context(1.0, pme_cutoff=6.0)
    before = _energy(context)
    mm.LocalEnergyMinimizer.minimize(context, 10.0, 20)
    assert _energy(context) < before


def test_charge_scaling_on_the_ml_atoms_is_refused():
    system, topology = _system()
    nonbonded = system.getForce(0)
    nonbonded.addGlobalParameter("lambda_electrostatics", 1.0)
    nonbonded.addParticleParameterOffset("lambda_electrostatics", 0, 0.834, 0.0, 0.0)
    with pytest.raises(ValueError, match="ChargeScaling"):
        EMLEPotentialModification().apply(system, ML, 1.0, topology=topology, **OPTIONS)


def test_pme_without_periodic_boundaries_is_refused():
    system, topology = _system(periodic=False)
    with pytest.raises(ValueError, match="periodic"):
        EMLEPotentialModification().apply(system, ML, 1.0, topology=topology, electrostatics="pme", device="cpu")


def test_unknown_options_warn():
    system, topology = _system()
    with pytest.warns(UserWarning, match="mesh_spacing"):
        EMLEPotentialModification().apply(system, ML, 1.0, topology=topology, **OPTIONS, mesh_spacing=1.0)


@pytest.mark.parametrize("lam", [0.0, 0.5, 1.0])
def test_decoupled_lambda_zero(lam):
    """With lambda_zero="decoupled" the ML atoms have no MM charges at any lambda, and the EMLE
    force is lambda * E_EMLE: lambda = 0 has no ML-MM electrostatics."""
    context = _emle_context(lam, lambda_zero="decoupled")
    system, _ = _system()
    nonbonded = next(f for f in system.getForces() if isinstance(f, mm.NonbondedForce))
    for index in ML:
        _, sigma, epsilon = nonbonded.getParticleParameters(index)
        nonbonded.setParticleParameters(index, 0.0, sigma, epsilon)
    energy, forces = _reference(lam, electrostatics="pme", pme_cutoff=PME_CUTOFF_A)
    assert _energy(context, {1}) == pytest.approx(energy, rel=1e-5, abs=1e-6)
    assert np.allclose(_forces(context, {1}), forces, rtol=1e-4, atol=1e-4)
    assert _energy(context, {0}) == pytest.approx(_energy(_context(system), {0}), rel=1e-6, abs=1e-6)


def test_lambda_zero_is_checked():
    system, topology = _system()
    with pytest.raises(ValueError, match="lambda_zero"):
        EMLEPotentialModification().apply(system, ML, 1.0, topology=topology, **OPTIONS, lambda_zero="off")


def test_model_kwargs_go_to_the_model():
    """model_kwargs reach the emle-engine model: the energy is that of the model built with them."""
    energy = _energy(_emle_context(1.0, model_kwargs={"qm_images": True}), {1})
    reference, _ = _reference(1.0, electrostatics="pme", pme_cutoff=PME_CUTOFF_A, qm_images=True)
    without, _ = _reference(1.0, electrostatics="pme", pme_cutoff=PME_CUTOFF_A)
    assert energy == pytest.approx(reference, rel=1e-5, abs=1e-6)
    assert reference != pytest.approx(without, rel=1e-5, abs=1e-6)


def test_model_kwargs_cannot_override_options():
    system, topology = _system()
    with pytest.raises(ValueError, match="device"):
        EMLEPotentialModification().apply(system, ML, 1.0, topology=topology, **OPTIONS, model_kwargs={"device": "cpu"})


def test_cutoff_text():
    assert _angstrom("12A") == 12.0 and _angstrom("1.2nm") == pytest.approx(12.0) and _angstrom(9) == 9.0
    with pytest.raises(ValueError):
        _angstrom("12 parsecs")
