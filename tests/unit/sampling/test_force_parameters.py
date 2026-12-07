"""
The global parameters of torch, Python and CV forces, as the shared Context and the switches read them.

The reference energies are those of the same Context, evaluated window by window with all force groups.
"""

import sys
from types import SimpleNamespace

import numpy as np
import openmm as mm
import openmm.unit as unit
import pytest

from fes_ml.sampling import SharedContext, reduced_potentials
from fes_ml.sampling.shared_context import _torch_force_parameters
from fes_ml.sampling.switching import dependent_groups, switching_path

KT = 2.494 * unit.kilojoule_per_mole
POSITIONS = np.array([[0.0, 0.0, 0.0], [0.13, 0.02, -0.01]])


def _torch_force(name, parameters, group):
    """A TorchForce whose energy is parameter * 10 * sum(x^2), or 10 * sum(x^2) without a parameter."""
    torch = pytest.importorskip("torch")
    openmmtorch = pytest.importorskip("openmmtorch")

    if parameters:

        class Scaled(torch.nn.Module):
            def forward(self, positions, scale):
                return scale * 10.0 * torch.sum(positions**2)

        module = torch.jit.script(Scaled())
    else:

        class Plain(torch.nn.Module):
            def forward(self, positions):
                return 10.0 * torch.sum(positions**2)

        module = torch.jit.script(Plain())
    force = openmmtorch.TorchForce(module)
    for parameter in parameters:
        force.addGlobalParameter(parameter, 1.0)
    force.setName(name)
    force.setForceGroup(group)
    return force


def _shared(force, parameter, windows):
    system = mm.System()
    for _ in range(2):
        system.addParticle(12.0)
    bond = mm.HarmonicBondForce()
    bond.addBond(0, 1, 0.1, 1000.0)
    system.addForce(bond)
    system.addForce(force)
    context = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
    context.setPositions(POSITIONS * unit.nanometer)
    shared = SharedContext(context)
    states = [SimpleNamespace(context=context, shared=shared, parameters={parameter: lam} if parameter else {}) for lam in windows]
    shared.active = states[0]
    return shared, states


def _one_by_one(states):
    energies = []
    for state in states:
        for name, value in state.parameters.items():
            state.context.setParameter(name, value)
        energies.append(state.context.getState(getEnergy=True).getPotentialEnergy() / KT)
    return energies


def test_a_torch_force_linear_in_lambda_interpolate_is_evaluated_once_per_parameter():
    windows = [0.0, 0.25, 0.5, 1.0]
    shared, states = _shared(_torch_force("TorchForce:ligand", ["lambda_interpolate"], 1), "lambda_interpolate", windows)
    assert shared.reuse is not None
    assert (shared.reuse.groups, shared.reuse.others, shared.reuse.parameters) == ({1}, {0}, ("lambda_interpolate",))

    energies = reduced_potentials(states, POSITIONS * unit.nanometer, shared.context.getState().getPeriodicBoxVectors(), KT)
    assert energies == pytest.approx(_one_by_one(states), rel=1e-9, abs=1e-9)
    # By hand: 0.5 k (r - r0)^2 + lambda * 10 * sum(x^2)
    r = np.linalg.norm(POSITIONS[1] - POSITIONS[0])
    by_hand = [(0.5 * 1000.0 * (r - 0.1) ** 2 + lam * 10.0 * np.sum(POSITIONS**2)) / 2.494 for lam in windows]
    assert energies == pytest.approx(by_hand, rel=1e-6)


def test_a_torch_force_without_parameters_is_constant():
    shared, states = _shared(_torch_force("TorchForce:ligand", [], 1), None, [0, 1])
    assert shared.reuse is not None and shared.reuse.parameters == ()
    energies = reduced_potentials(states, POSITIONS * unit.nanometer, shared.context.getState().getPeriodicBoxVectors(), KT)
    assert energies == pytest.approx(_one_by_one(states), rel=1e-9)


def test_a_torch_force_that_may_not_be_linear_is_not_reused():
    # fes-ml makes TorchForces linear only in lambda_interpolate
    shared, _ = _shared(_torch_force("TorchForce:ligand", ["lambda_ml"], 1), "lambda_ml", [0.0, 1.0])
    assert shared.reuse is None


def test_python_forces_give_their_global_parameters():
    def computation(state):
        return 0.0, np.zeros((2, 3))

    assert _torch_force_parameters(mm.PythonForce(computation, {"lambda_interpolate": 1.0})) == ["lambda_interpolate"]
    assert _torch_force_parameters(mm.PythonForce(computation)) == []
    assert _torch_force_parameters(mm.HarmonicBondForce()) is None


def test_forces_are_read_without_openmm_torch(monkeypatch):
    monkeypatch.setitem(sys.modules, "openmmtorch", None)  # the import fails

    def computation(state):
        return 0.0, np.zeros((2, 3))

    assert _torch_force_parameters(mm.HarmonicBondForce()) is None
    assert _torch_force_parameters(mm.PythonForce(computation, {"lambda_emle": 1.0})) == ["lambda_emle"]


def test_a_switch_needs_two_windows():
    with pytest.raises(ValueError, match="A switch needs at least two windows: the two end states."):
        switching_path([SimpleNamespace(shared=None, parameters={})])


def test_groups_that_depend_on_a_lambda_include_torch_and_cv_forces():
    system = mm.System()
    for _ in range(2):
        system.addParticle(12.0)
    bond = mm.HarmonicBondForce()
    bond.addBond(0, 1, 0.1, 1000.0)
    system.addForce(bond)
    system.addForce(_torch_force("TorchForce:ligand", ["lambda_interpolate"], 1))
    variable = mm.CustomBondForce("lambda_cv * r")
    variable.addGlobalParameter("lambda_cv", 1.0)
    variable.addBond(0, 1, [])
    cv = mm.CustomCVForce("2 * d")
    cv.addCollectiveVariable("d", variable)
    cv.setForceGroup(2)
    system.addForce(cv)

    def path(name):
        return [{"lambda_interpolate": 1.0, "lambda_cv": 1.0}, {"lambda_interpolate": 1.0, "lambda_cv": 1.0, name: 0.0}]

    assert dependent_groups(system, path("lambda_interpolate")) == {1}
    assert dependent_groups(system, path("lambda_cv")) == {2}


def test_groups_that_depend_on_a_lambda_include_the_reciprocal_space_group():
    system = mm.System()
    for _ in range(2):
        system.addParticle(12.0)
    nonbonded = mm.NonbondedForce()
    nonbonded.setNonbondedMethod(mm.NonbondedForce.PME)
    nonbonded.addGlobalParameter("lambda_electrostatics", 1.0)
    for _ in range(2):
        nonbonded.addParticle(0.0, 0.3, 0.0)
    nonbonded.setReciprocalSpaceForceGroup(2)
    system.addForce(nonbonded)
    bond = mm.HarmonicBondForce()
    bond.addBond(0, 1, 0.1, 1000.0)
    bond.setForceGroup(1)
    system.addForce(bond)

    path = [{"lambda_electrostatics": 1.0}, {"lambda_electrostatics": 0.0}]
    assert dependent_groups(system, path) == {0, 2}
