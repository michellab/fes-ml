"""
ML/MM states of benzene in water, checked against openmm-ml.

Reference: ``openmmml.MLPotential.createMixedSystem(..., interpolate=True)`` applied to
the unmodified MM system of the strategy (openmm or sire). Its energy at lambda_interpolate = L is

    E(L) = E_MM - E_MM(ligand internal) + L * E_ML + (1 - L) * E_MM(ligand internal)
         = E_MM + L * (E_ML - E_MM(ligand internal))

which is the definition of both MLInterpolation(L) and MLCorrection(L).
"""

import openmm as mm
import openmm.app as app
import pytest

from fes_ml import Group

from ..reference import oracle

pytestmark = [pytest.mark.slow, pytest.mark.requires_ml]

MODEL = "ani2x"


def _reference(top, base, ligand, positions, box, lam, platform, model=MODEL, **options):
    from openmmml import MLPotential

    topology = app.AmberPrmtopFile(top).topology
    mixed = MLPotential(model).createMixedSystem(topology, base, ligand, interpolate=True, **options)
    return oracle.potential_energy(mixed, positions, platform, box, parameters={"lambda_interpolate": lam})


def _ml_groups(ligand, modification, lam):
    return [Group("default", ligand).add(modification, [lam]).add("MLPotential", name=MODEL)]


def _energy_and_reference(top, crd, ligand, modification, lam, platform, build):
    state = build.state(top, crd, _ml_groups(ligand, modification, lam))
    positions = state.context.getState(getPositions=True).getPositions(asNumpy=True)
    box = state.context.getState().getPeriodicBoxVectors()
    energy = oracle.potential_energy(state.system, positions, platform, box)
    reference = _reference(top, build.base(top, crd), ligand, positions, box, lam, platform)
    return energy, reference


@pytest.mark.parametrize("lam", [0.0, 0.5, 1.0])
def test_ml_interpolation_matches_openmm_ml(in_tmp_path, benzene_water_files, energy_platform, build, lam):
    top, crd, ligand = benzene_water_files

    energy, reference = _energy_and_reference(top, crd, ligand, "MLInterpolation", lam, energy_platform, build)

    assert energy == pytest.approx(reference, rel=1e-6, abs=1e-2)


@pytest.mark.parametrize("lam", [0.5, 1.0])
def test_ml_correction_matches_openmm_ml(in_tmp_path, benzene_water_files, energy_platform, build, lam):
    top, crd, ligand = benzene_water_files

    energy, reference = _energy_and_reference(top, crd, ligand, "MLCorrection", lam, energy_platform, build)

    assert energy == pytest.approx(reference, rel=1e-6, abs=1e-2)


def test_ml_correction_runs_the_ml_model_without_a_custom_cv_force(in_tmp_path, benzene_water_files, build):
    """The torch force scales itself by lambda, and copies scaled by -lambda take off the MM bonded terms."""
    top, crd, ligand = benzene_water_files
    state = build.state(top, crd, _ml_groups(ligand, "MLCorrection", 0.5))
    forces = state.system.getForces()
    assert not any(isinstance(force, mm.CustomCVForce) for force in forces)
    assert any(force.getName() == "TorchForce" for force in forces)
    scaled = [force.getName() for force in forces if force.getName().startswith("MLCorrection")]
    assert scaled and all(name.endswith("(scaled by lambda)") for name in scaled)


def test_ml_interpolation_at_zero_is_pure_mm(in_tmp_path, benzene_water_files, energy_platform, build):
    """Physical check that does not depend on openmm-ml: lambda = 0 is the original MM system."""
    top, crd, ligand = benzene_water_files
    state = build.state(top, crd, _ml_groups(ligand, "MLInterpolation", 0.0))
    positions = state.context.getState(getPositions=True).getPositions(asNumpy=True)
    box = state.context.getState().getPeriodicBoxVectors()

    base = build.base(top, crd)

    assert oracle.potential_energy(state.system, positions, energy_platform, box) == pytest.approx(
        oracle.potential_energy(base, positions, energy_platform, box), rel=1e-6, abs=1e-2
    )


def _interpolation_matches_openmm_ml(top, crd, ligand, model, lam, platform, build, rel=1e-6, abs=1e-2, **options):
    groups = [Group("default", ligand).add("MLInterpolation", [lam]).add("MLPotential", name=model)]
    state = build.state(top, crd, groups)
    positions = state.context.getState(getPositions=True).getPositions(asNumpy=True)
    box = state.context.getState().getPeriodicBoxVectors()
    reference = _reference(top, build.base(top, crd), ligand, positions, box, lam, platform, model, **options)
    assert oracle.potential_energy(state.system, positions, platform, box) == pytest.approx(reference, rel=rel, abs=abs)
    return state


@pytest.fixture
def without_torch_compile():
    """
    Run torch.compile calls as plain PyTorch, before PyTorch 2.13.

    openmm-ml compiles AceFF with Inductor, which adds a constant 0.2037 eV to its energy with
    PyTorch 2.10 to 2.12. The reference is the model as it is. From 2.13 the compiled model is right,
    and torchmd-net 3.1 needs torch.compile (it compiles with fullgraph=True).
    """
    pytest.importorskip("torch")
    import torch._dynamo

    from fes_ml.torch_forces.models import TorchMDNetEnergy

    if TorchMDNetEnergy.compile_safe:
        yield
        return
    with torch._dynamo.config.patch(disable=True):
        yield


@pytest.mark.parametrize("model", ["ani1ccx", "mace-off23-small"])
def test_other_models_match_openmm_ml(in_tmp_path, benzene_water_files, energy_platform, sire_platform, model):
    """
    ANI-1ccx (run by fes-ml with TorchANI) and MACE-OFF (with emle-engine).

    AceFF is in test_aceff_keeps_a_coulomb_cutoff_that_is_asked_for: openmm-ml has no periodic AceFF
    without the Coulomb cutoff, which fes-ml leaves out by default.
    """
    if model.startswith("mace"):
        pytest.importorskip("mace")
        pytest.importorskip("emle.models")
    from .helpers import Builder

    top, crd, ligand = benzene_water_files
    # fes-ml runs MACE in float32, openmm-ml in float64
    tolerance = {"rel": 1e-6, "abs": 0.05} if model.startswith("mace") else {}
    _interpolation_matches_openmm_ml(top, crd, ligand, model, 0.5, energy_platform, Builder("openmm", sire_platform), **tolerance)


def test_aceff_runs_as_a_torch_force(in_tmp_path, benzene_water_files, sire_platform):
    """fes-ml runs the TorchMD-Net model that openmm-ml loads, as its own torch force: no PythonForce, no CustomCVForce."""
    pytest.importorskip("torchmdnet")
    from fes_ml.alchemical.modifications.ml_potential import torch_implementation

    from .helpers import Builder

    assert torch_implementation("aceff-2.0", {}) == "torchmdnet" and torch_implementation("aceff-1.1", {}) == "torchmdnet"
    top, crd, ligand = benzene_water_files
    groups = [Group("default", ligand).add("MLInterpolation", [0.5]).add("MLPotential", name="aceff-2.0")]
    state = Builder("openmm", sire_platform).state(top, crd, groups)
    kinds = [type(force).__name__ for force in state.system.getForces()]
    assert "PythonForce" not in kinds and "CustomCVForce" not in kinds
    assert any(force.getName() == "TorchForce" for force in state.system.getForces())


def test_aceff_runs_with_openmm_ml_without_python_torch_force(in_tmp_path, benzene_water_files, sire_platform, monkeypatch, caplog):
    """With openmm-torch 1.5 (no PythonTorchForce), TorchScript cannot compile AceFF: openmm-ml runs it, with a warning."""
    pytest.importorskip("torchmdnet")
    from fes_ml.alchemical.modifications import ml_potential

    from .helpers import Builder

    monkeypatch.setattr(ml_potential, "_python_torch_force", lambda: False)
    monkeypatch.setattr(ml_potential, "_told_about_openmm_ml", False)
    with caplog.at_level("WARNING", logger=ml_potential.__name__):
        assert ml_potential.torch_implementation("aceff-2.0", {}) is None
        assert ml_potential.torch_implementation("aceff-2.0", {}) is None
    assert caplog.text.count("PythonTorchForce") == 1  # once
    top, crd, ligand = benzene_water_files
    groups = [Group("default", ligand).add("MLInterpolation", [0.5]).add("MLPotential", name="aceff-2.0")]
    state = Builder("openmm", sire_platform).state(top, crd, groups)
    assert any(isinstance(force, mm.CustomCVForce) for force in state.system.getForces())  # openmm-ml's force, in the CV


def test_aceff_keeps_a_coulomb_cutoff_that_is_asked_for(
    in_tmp_path, benzene_water_files, energy_platform, sire_platform, without_torch_compile
):
    """Options that fes-ml does not read go to openmm-ml: here the periodic Coulomb cutoff with its reaction field."""
    pytest.importorskip("torchmdnet")
    from .helpers import Builder

    top, crd, ligand = benzene_water_files
    groups = [Group("default", ligand).add("MLInterpolation", [0.5]).add("MLPotential", name="aceff-2.0", useCoulombCutoff=True)]
    build = Builder("openmm", sire_platform)
    state = build.state(top, crd, groups)
    positions = state.context.getState(getPositions=True).getPositions(asNumpy=True)
    box = state.context.getState().getPeriodicBoxVectors()
    reference = _reference(top, build.base(top, crd), ligand, positions, box, 0.5, energy_platform, "aceff-2.0", useCoulombCutoff=True)
    assert oracle.potential_energy(state.system, positions, energy_platform, box) == pytest.approx(reference, rel=1e-6, abs=0.05)


def test_models_that_openmm_ml_runs_go_in_a_custom_cv_force(in_tmp_path, benzene_water_files, energy_platform, sire_platform, monkeypatch):
    """A model that fes-ml does not run itself (here MACE-OFF, as without emle-engine) runs through openmm-ml."""
    import openmm as mm

    pytest.importorskip("mace")
    from fes_ml.alchemical.modifications import ml_potential

    from .helpers import Builder

    monkeypatch.setattr(ml_potential, "torch_implementation", lambda name, options: None)
    top, crd, ligand = benzene_water_files
    state = _interpolation_matches_openmm_ml(
        top, crd, ligand, "mace-off23-small", 0.5, energy_platform, Builder("openmm", sire_platform), abs=0.05
    )
    assert any(isinstance(force, mm.CustomCVForce) for force in state.system.getForces())
