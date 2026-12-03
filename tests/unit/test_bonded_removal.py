"""
IntraMolecularBondedRemoval on every common bonded force type.

Specification (class docstring): bonded terms whose atoms all lie in the alchemical
region are removed; all other terms are unchanged.

Reference: the energy of a copy of each force that only contains the terms that
should survive, built here with plain OpenMM.
"""

import numpy as np
import openmm as mm
import openmm.unit as unit
import pytest

from fes_ml.alchemical.modifications.intramolecular import IntraMolecularBondedRemovalModification

REGION = [0, 1, 2, 3]
N = 8
POSITIONS = np.array(
    [
        [0.0, 0.0, 0.0],
        [0.15, 0.0, 0.0],
        [0.2, 0.14, 0.0],
        [0.35, 0.15, 0.05],
        [0.45, 0.2, 0.1],
        [0.55, 0.32, 0.12],
        [0.62, 0.45, 0.2],
        [0.75, 0.5, 0.25],
    ]
)
# Terms fully inside the region, and terms that touch the environment.
BONDS = [(0, 1), (1, 2), (3, 4), (4, 5)]
ANGLES = [(0, 1, 2), (1, 2, 3), (2, 3, 4), (4, 5, 6)]
TORSIONS = [(0, 1, 2, 3), (1, 2, 3, 4), (4, 5, 6, 7)]


def _inside(term):
    return all(a in REGION for a in term)


def _make(kind, terms):
    """Build one bonded force of the given kind containing ``terms``."""
    if kind == "HarmonicBondForce":
        f = mm.HarmonicBondForce()
        for t in terms:
            f.addBond(*t, 0.12, 3e5)
    elif kind == "CustomBondForce":
        f = mm.CustomBondForce("0.5*k*(r-r0)^2")
        f.addPerBondParameter("k")
        f.addPerBondParameter("r0")
        for t in terms:
            f.addBond(*t, [3e5, 0.12])
    elif kind == "HarmonicAngleForce":
        f = mm.HarmonicAngleForce()
        for t in terms:
            f.addAngle(*t, 1.9, 400.0)
    elif kind == "CustomAngleForce":
        f = mm.CustomAngleForce("0.5*k*(theta-theta0)^2")
        f.addPerAngleParameter("k")
        f.addPerAngleParameter("theta0")
        for t in terms:
            f.addAngle(*t, [400.0, 1.9])
    elif kind == "PeriodicTorsionForce":
        f = mm.PeriodicTorsionForce()
        for t in terms:
            f.addTorsion(*t, 3, 0.3, 5.0)
    elif kind == "RBTorsionForce":
        f = mm.RBTorsionForce()
        for t in terms:
            f.addTorsion(*t, 1.0, 2.0, -1.5, 0.7, 0.2, 0.1)
    elif kind == "CustomTorsionForce":
        f = mm.CustomTorsionForce("k*(1+cos(3*theta-0.3))")
        f.addPerTorsionParameter("k")
        for t in terms:
            f.addTorsion(*t, [5.0])
    else:
        raise ValueError(kind)
    return f


KINDS = {
    "HarmonicBondForce": BONDS,
    "CustomBondForce": BONDS,
    "HarmonicAngleForce": ANGLES,
    "PeriodicTorsionForce": TORSIONS,
    "CustomAngleForce": ANGLES,
    "RBTorsionForce": TORSIONS,
    "CustomTorsionForce": TORSIONS,
}
KNOWN_BROKEN = {"CustomAngleForce", "RBTorsionForce", "CustomTorsionForce"}


def _energy(force, platform):
    system = mm.System()
    for _ in range(N):
        system.addParticle(12.0)
    system.addForce(force)
    context = mm.Context(system, mm.VerletIntegrator(0.001), platform)
    context.setPositions(POSITIONS * unit.nanometer)
    return context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)


@pytest.mark.parametrize(
    "kind",
    [
        pytest.param(k, marks=pytest.mark.xfail(strict=True, raises=ValueError, reason="B3: unsupported parameter layout"))
        if k in KNOWN_BROKEN
        else k
        for k in KINDS
    ],
)
def test_terms_inside_region_are_removed(kind, reference_platform):
    terms = KINDS[kind]
    system = mm.System()
    for _ in range(N):
        system.addParticle(12.0)
    system.addForce(_make(kind, terms))

    IntraMolecularBondedRemovalModification(modification_name="IntraMolecularBondedRemoval:default").apply(
        system, REGION, remove_constraints=False
    )

    expected = _energy(_make(kind, [t for t in terms if not _inside(t)]), reference_platform)
    actual = _energy(mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(system.getForce(0))), reference_platform)
    assert actual == pytest.approx(expected, rel=1e-6, abs=1e-6)
    assert expected != 0.0  # the surviving terms really contribute


def test_constraints_inside_region_are_removed():
    system = mm.System()
    for _ in range(N):
        system.addParticle(12.0)
    for i, j in [(0, 1), (2, 3), (3, 4), (5, 6)]:
        system.addConstraint(i, j, 0.1)

    IntraMolecularBondedRemovalModification(modification_name="IntraMolecularBondedRemoval:default").apply(system, REGION)

    remaining = sorted(tuple(system.getConstraintParameters(i)[:2]) for i in range(system.getNumConstraints()))
    assert remaining == [(3, 4), (5, 6)]
