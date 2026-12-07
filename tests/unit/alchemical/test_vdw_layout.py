"""LJSoftCore refuses Systems with vdW in a CustomNonbondedForce it did not add."""

import openmm as mm
import pytest

from fes_ml.alchemical.modifications.lj_softcore import LJSoftCoreModification


def _system(custom_groups=None):
    system = mm.System()
    nonbonded = mm.NonbondedForce()
    for charge in (0.2, -0.2, 0.1, -0.1):
        system.addParticle(12.0)
        nonbonded.addParticle(charge, 0.3, 0.5)
    system.addForce(nonbonded)
    custom = mm.CustomNonbondedForce("4*epsilon*((sigma/r)^12-(sigma/r)^6); sigma=0.3; epsilon=0.5")
    custom.setName("vdW")
    for _ in range(4):
        custom.addParticle([])
    for set1, set2 in custom_groups or []:
        custom.addInteractionGroup(set1, set2)
    system.addForce(custom)
    return system


def test_custom_vdw_on_the_alchemical_atoms_is_refused():
    with pytest.raises(ValueError, match="CustomNonbondedForce 'vdW'"):
        LJSoftCoreModification().apply(_system(), [0, 1], 0.5)


def test_custom_force_between_other_atoms_is_allowed():
    system = LJSoftCoreModification().apply(_system([([2], [3])]), [0, 1], 0.5)
    assert any(force.getName().startswith("LJSoftCore") for force in system.getForces())


def test_ljpme_is_refused_with_a_clear_error():
    system = _system([([2], [3])])
    nonbonded = next(force for force in system.getForces() if isinstance(force, mm.NonbondedForce))
    nonbonded.setNonbondedMethod(mm.NonbondedForce.LJPME)
    with pytest.raises(ValueError, match="does not support LJPME"):
        LJSoftCoreModification().apply(system, [0, 1], 0.5)
