"""
Unit tests for the combined ML and EMLE force (ANI2xEMLE in one TorchForce).

The reference is the same schedule with ``combine_ml=False``: the ANI-2x force inside
MLInterpolation, and the EMLE embedding force on its own.
"""

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("emle.models")
pytest.importorskip("openmmtorch")
pytest.importorskip("torchani")

from fes_ml.alchemical import Alchemist  # noqa: E402
from fes_ml.alchemical.modifications.base_modification import AlchemicalContext, GroupModification, ModificationName  # noqa: E402
from fes_ml.alchemical.modifications.emle_potential import combined_model  # noqa: E402

from .test_emle_force import ML, _context, _energy, _forces, _system  # noqa: E402

EMLE = {"device": "cpu", "pme_cutoff": 8.0}
# float32 ANI-2x: the energy of a water molecule is about -2e5 kJ/mol
ENERGY_TOLERANCE = 0.05  # kJ/mol
FORCE_TOLERANCE = 0.5  # kJ/mol/nm


def _apply(schedule, combine_ml, additional=None):
    system, topology = _system()
    kwargs = {"EMLEPotential": {**EMLE, "combine_ml": combine_ml}, "MLPotential": {"name": "ani2x", "device": "cpu"}}
    alchemist = Alchemist()
    alchemist.create_alchemical_graph(schedule, additional_modifications=additional, modifications_kwargs=kwargs)
    alchemist.apply_modifications(system, ML, kwargs, topology=topology)
    return system


def _names(system):
    return [system.getForce(i).getName() for i in range(system.getNumForces())]


def _cv_expression(system):
    """The CustomCVForce of MLInterpolation, which holds the ML force when it does not scale itself."""
    names = _names(system)
    return system.getForce(names.index("MLInterpolation:default")).getEnergyFunction() if "MLInterpolation:default" in names else ""


@pytest.mark.parametrize(
    "schedule",
    [
        {"MLInterpolation": 1.0, "EMLEPotential": 1.0},
        {"MLInterpolation": 0.5, "EMLEPotential": 0.3},
        {"MLInterpolation": 0.0, "EMLEPotential": 0.0},
        {"MLInterpolation": 0.7},  # EMLE takes lambda_interpolate
    ],
)
def test_combined_force_matches_separate_forces(schedule):
    additional = None if "EMLEPotential" in schedule else ["EMLEPotential"]
    systems = [_apply(schedule, flag, additional) for flag in (True, False)]
    assert ["TorchForce" in _names(system) for system in systems] == [False, True]
    combined, separate = (_context(system) for system in systems)
    assert _energy(combined) == pytest.approx(_energy(separate), abs=ENERGY_TOLERANCE)
    assert np.allclose(_forces(combined), _forces(separate), atol=FORCE_TOLERANCE)


def test_combined_force_without_interpolation_has_the_full_ml_energy():
    systems = [_apply({"EMLEPotential": 0.6}, flag, ["MLPotential"]) for flag in (True, False)]
    assert "TorchForce" not in _names(systems[0]) and "TorchForce" in _names(systems[1])
    combined, separate = (_context(system) for system in systems)
    assert _energy(combined) == pytest.approx(_energy(separate), abs=ENERGY_TOLERANCE)
    assert np.allclose(_forces(combined), _forces(separate), atol=FORCE_TOLERANCE)


def test_combined_force_follows_both_lambdas():
    schedule = {"MLInterpolation": 1.0, "EMLEPotential": 1.0}
    combined, separate = (_context(_apply(schedule, flag)) for flag in (True, False))
    for lambda_interpolate, lambda_emle in [(0.2, 0.9), (0.8, 0.1)]:
        for context in (combined, separate):
            context.setParameter("lambda_interpolate", lambda_interpolate)
            context.setParameter("lambda_emle", lambda_emle)
        assert _energy(combined) == pytest.approx(_energy(separate), abs=ENERGY_TOLERANCE)


def test_one_force_holds_the_ml_energy():
    system = _apply({"MLInterpolation": 1.0, "EMLEPotential": 1.0}, True)
    names = _names(system)
    assert "TorchForce" not in names and "PythonForce" not in names
    assert names.count("EMLEPotential:default") == 1
    assert _cv_expression(system) == ""  # no CustomCVForce: the MM terms scale themselves
    scaled = [system.getForce(i) for i, name in enumerate(names) if name.startswith("MLInterpolation:default: ")]
    assert len(scaled) == 2  # the water's bonds and angle
    assert scaled and all(force.getEnergyFunction().startswith("(1-lambda_interpolate)") for force in scaled)


def _group_context(**extra):
    atoms = tuple(ML)
    mods = [
        GroupModification(ModificationName("EMLEPotential"), 1.0, atoms, extra.pop("emle", {})),
        GroupModification(ModificationName("MLPotential"), None, extra.pop("ml_atoms", atoms), extra.pop("ml", {"name": "ani2x"})),
    ]
    mods += [GroupModification(ModificationName(name), 1.0, atoms) for name in extra.pop("others", [])]
    return AlchemicalContext(tuple(mods))


def test_when_the_models_are_combined():
    assert combined_model(_group_context(), "default") == "ani2x"
    assert combined_model(_group_context(ml={"name": "mace-off23-small"}), "default") == "mace-off23-small"
    assert combined_model(_group_context(), "other") is None
    assert combined_model(_group_context(emle={"combine_ml": False}), "default") is None
    assert combined_model(_group_context(ml={"name": "aimnet2"}), "default") is None
    assert combined_model(_group_context(ml={"name": "ani2x", "modelIndex": 0}), "default") is None
    assert combined_model(_group_context(ml_atoms=(0, 1)), "default") is None
    assert combined_model(_group_context(others=["MLCorrection"]), "default") is None
    assert combined_model(None, "default") is None
