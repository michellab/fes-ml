"""
Unit tests for the bonded terms that MLInterpolation scales by (1 - lambda) without a CustomCVForce.

The reference for each force type is the same force built by hand with only the terms between
the chosen atoms, times (1 - lambda).
"""

import math

import numpy as np
import openmm as mm
import openmm.unit as unit
import pytest

from fes_ml.alchemical.modifications.ml_interpolation import NotScalable, is_scaled_copy, scaled_copies, scaled_copy

ATOMS = [0, 1, 2, 3]  # the "ML" atoms; atom 4 is MM
POSITIONS = np.array([[0.0, 0.0, 0.0], [0.15, 0.02, 0.0], [0.2, 0.16, 0.03], [0.35, 0.18, 0.11], [0.4, 0.33, 0.2]])
LAMBDA = 0.3


def _energy(*forces, parameter=None):
    system = mm.System()
    for _ in POSITIONS:
        system.addParticle(1.0)
    for force in forces:
        system.addForce(force)
    context = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
    context.setPositions(POSITIONS * unit.nanometer)
    if parameter is not None:
        context.setParameter(*parameter)
    return context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)


def _bonds(only_ml):
    force = mm.HarmonicBondForce()
    for i, j, k in [(0, 1, 3e5), (1, 2, 2e5), (2, 3, 2.5e5), (3, 4, 3e5)]:
        if not only_ml or j in ATOMS:
            force.addBond(i, j, 0.12, k)
    return force


def _angles(only_ml):
    force = mm.HarmonicAngleForce()
    for i, j, k in [(0, 1, 2), (1, 2, 3), (2, 3, 4)]:
        if not only_ml or k in ATOMS:
            force.addAngle(i, j, k, 1.9, 400.0)
    return force


def _torsions(only_ml):
    force = mm.PeriodicTorsionForce()
    force.addTorsion(0, 1, 2, 3, 3, 0.2, 5.0)
    force.addTorsion(0, 1, 2, 3, 1, 1.0, 2.0)
    if not only_ml:
        force.addTorsion(1, 2, 3, 4, 2, 0.0, 4.0)
    return force


def _rb(only_ml):
    force = mm.RBTorsionForce()
    force.addTorsion(0, 1, 2, 3, 1.0, -2.0, 0.5, 3.0, -1.0, 0.2)
    if not only_ml:
        force.addTorsion(1, 2, 3, 4, 2.0, 1.0, 0.0, 0.0, 0.0, 0.0)
    return force


def _custom_bond(only_ml):
    # An expression with its own definitions and a global parameter
    force = mm.CustomBondForce("a*q/r + b*(r-r0)^2; b=k*scale")
    force.addPerBondParameter("q")
    force.addPerBondParameter("r0")
    force.addPerBondParameter("k")
    force.addGlobalParameter("a", 138.9)
    force.addGlobalParameter("scale", 0.5)
    for i, j in [(0, 2), (0, 3), (1, 3), (2, 4)]:
        if not only_ml or j in ATOMS:
            force.addBond(i, j, [0.1 * (i + 1), 0.2, 1000.0])
    return force


def _custom_angle(only_ml):
    force = mm.CustomAngleForce("k*(theta-theta0)^2")
    force.addPerAngleParameter("theta0")
    force.addPerAngleParameter("k")
    for i, j, k in [(0, 1, 2), (2, 3, 4)]:
        if not only_ml or k in ATOMS:
            force.addAngle(i, j, k, [2.0, 100.0])
    return force


def _custom_torsion(only_ml):
    force = mm.CustomTorsionForce("k*(1-cos(theta-t0))")
    force.addPerTorsionParameter("t0")
    force.addPerTorsionParameter("k")
    force.addTorsion(0, 1, 2, 3, [0.4, 3.0])
    if not only_ml:
        force.addTorsion(1, 2, 3, 4, [0.0, 2.0])
    return force


@pytest.mark.parametrize("build", [_bonds, _angles, _torsions, _rb, _custom_bond, _custom_angle, _custom_torsion])
def test_scaled_copy_is_the_ml_terms_times_one_minus_lambda(build):
    copy = scaled_copy(build(False), ATOMS, "(1-lambda_interpolate)", "lambda_interpolate", LAMBDA)
    reference = _energy(build(True))
    assert abs(reference) > 1e-3
    assert _energy(copy) == pytest.approx((1 - LAMBDA) * reference, rel=1e-9, abs=1e-9)
    copy = scaled_copy(build(False), ATOMS, "(1-lambda_interpolate)", "lambda_interpolate", LAMBDA)
    assert _energy(copy, parameter=("lambda_interpolate", 1.0)) == pytest.approx(0.0, abs=1e-12)


def test_no_terms_between_the_atoms_gives_no_copy():
    assert scaled_copy(_bonds(False), [0, 4], "(1-l)", "l", 0.0) is None


def test_cmap_is_not_scalable():
    with pytest.raises(NotScalable):
        scaled_copy(mm.CMAPTorsionForce(), ATOMS, "(1-l)", "l", 0.0)


def test_scaled_copies_of_a_system():
    system = mm.System()
    for _ in POSITIONS:
        system.addParticle(1.0)
    for force in (mm.NonbondedForce(), _bonds(False), mm.CMAPTorsionForce(), _rb(False)):
        system.addForce(force)
    copies, unscalable = scaled_copies(system, ATOMS, "(1-l)", "l", 0.0)
    assert unscalable == [2]
    assert len(copies) == 2 and all(is_scaled_copy(copy) for copy in copies)
    assert all(copy.getForceGroup() == 0 for copy in copies)


def test_rb_convention():
    """OpenMM's RB torsion uses psi = theta - 180 degrees: check at one angle by hand."""
    force = mm.RBTorsionForce()
    force.addTorsion(0, 1, 2, 3, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0)  # E = cos(psi)
    copy = scaled_copy(force, ATOMS, "1", "l", 0.0)
    b1, b2, b3 = POSITIONS[1] - POSITIONS[0], POSITIONS[2] - POSITIONS[1], POSITIONS[3] - POSITIONS[2]
    n1, n2 = np.cross(b1, b2), np.cross(b2, b3)
    theta = math.atan2(np.dot(np.cross(n1, n2), b2 / np.linalg.norm(b2)), np.dot(n1, n2))
    assert _energy(copy) == pytest.approx(math.cos(theta - math.pi), abs=1e-9)
