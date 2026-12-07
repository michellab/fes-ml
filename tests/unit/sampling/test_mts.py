"""
Unit tests for fes_ml.MTS.

Expected behaviour comes from the ``set_force_groups`` docstring: forces named in
``force_group_dict`` go to the given group, all other forces go to the fastest
group, and the reciprocal-space group of the NonbondedForce is set when asked.
"""

import openmm as mm
import openmm.unit as unit
import pytest

from fes_ml import MTS

from ..toy_systems import pair_positions, toy_alchemical_state


def _system_with_nonbonded_not_last():
    """A periodic system where the NonbondedForce is *not* the last force."""
    system = mm.System()
    system.setDefaultPeriodicBoxVectors(mm.Vec3(3, 0, 0), mm.Vec3(0, 3, 0), mm.Vec3(0, 0, 3))
    for _ in range(2):
        system.addParticle(12.0)
    nb = mm.NonbondedForce()
    nb.setNonbondedMethod(mm.NonbondedForce.PME)
    nb.setCutoffDistance(1.0)
    nb.addParticle(0.5, 0.3, 0.5)
    nb.addParticle(-0.5, 0.3, 0.5)
    nb.setName("NonbondedForce")
    system.addForce(nb)
    bond = mm.HarmonicBondForce()
    bond.addBond(0, 1, 0.15, 1000.0)
    bond.setName("HarmonicBondForce")
    system.addForce(bond)
    restraint = mm.CustomBondForce("0.5*10*r^2")
    restraint.addBond(0, 1, [])
    restraint.setName("Restraint")
    system.addForce(restraint)
    return system


def _groups(state):
    return {f.getName(): f.getForceGroup() for f in state.system.getForces()}


@pytest.fixture
def state(reference_platform):
    return toy_alchemical_state(_system_with_nonbonded_not_last(), reference_platform, pair_positions(0.2))


def test_create_integrator_types():
    mts = MTS()
    groups = [(0, 1), (1, 4)]
    assert isinstance(mts.create_integrator(0.004 * unit.picoseconds, groups), mm.MTSLangevinIntegrator)
    assert isinstance(mts.create_integrator(0.004 * unit.picoseconds, groups, type="mts"), mm.MTSIntegrator)
    with pytest.raises(ValueError):
        mts.create_integrator(0.004 * unit.picoseconds, groups, type="verlet")


def test_named_forces_get_their_group_and_others_the_fastest(state):
    mts = MTS([state])
    mts.create_integrator(0.004 * unit.picoseconds, [(0, 1), (1, 2), (2, 4)])

    mts.set_force_groups(force_group_dict={"NonbondedForce": 0, "Restraint": 1})

    assert _groups(state) == {"NonbondedForce": 0, "Restraint": 1, "HarmonicBondForce": 2}


def test_reciprocal_space_group_is_set(state):
    mts = MTS([state])
    mts.create_integrator(0.004 * unit.picoseconds, [(0, 1), (1, 4)])

    mts.set_force_groups(force_group_dict={"NonbondedForce": 1}, set_reciprocal_space_force_groups=0)

    nb = next(f for f in state.system.getForces() if isinstance(f, mm.NonbondedForce))
    assert nb.getReciprocalSpaceForceGroup() == 0


def test_set_force_groups_without_dict(state):
    mts = MTS([state])
    mts.create_integrator(0.004 * unit.picoseconds, [(0, 1), (1, 4)])

    result = mts.set_force_groups()

    assert isinstance(result, dict)


def test_duplicate_force_names(reference_platform):
    system = _system_with_nonbonded_not_last()
    extra = mm.CustomBondForce("0.5*5*r^2")
    extra.addBond(0, 1, [])
    extra.setName("Restraint")
    system.addForce(extra)
    state = toy_alchemical_state(system, reference_platform, pair_positions(0.2))
    mts = MTS([state])
    mts.create_integrator(0.004 * unit.picoseconds, [(0, 1), (1, 4)])

    mts.set_force_groups(force_group_dict={"Restraint": 0})

    assert [f.getForceGroup() for f in system.getForces() if f.getName() == "Restraint"] == [0, 0]


def test_energy_is_unchanged_by_regrouping(state):
    before = state.context.getState(getEnergy=True).getPotentialEnergy()
    mts = MTS([state])
    mts.create_integrator(0.004 * unit.picoseconds, [(0, 1), (1, 4)])

    mts.set_force_groups(force_group_dict={"NonbondedForce": 0})

    after = state.context.getState(getEnergy=True).getPotentialEnergy()
    assert after.value_in_unit(unit.kilojoule_per_mole) == pytest.approx(before.value_in_unit(unit.kilojoule_per_mole), rel=1e-6)


def test_set_force_groups_before_create_integrator_raises(state):
    with pytest.raises(RuntimeError, match="create_integrator"):
        MTS([state]).set_force_groups(force_group_dict={"NonbondedForce": 0})


def test_a_modification_name_gives_the_group_of_its_forces_in_every_group(reference_platform):
    system = _system_with_nonbonded_not_last()
    for name in ("MLCorrection:ligand", "MLCorrection:site"):
        force = mm.CustomBondForce("0")
        force.addBond(0, 1, [])
        force.setName(name)
        system.addForce(force)
    state = toy_alchemical_state(system, reference_platform, pair_positions(0.2))
    mts = MTS([state])
    mts.create_integrator(0.004 * unit.picoseconds, [(0, 1), (1, 2), (2, 4)])

    # The name of one force wins over the name of its modification
    mts.set_force_groups(force_group_dict={"MLCorrection": 0, "MLCorrection:site": 1})

    groups = _groups(state)
    assert (groups["MLCorrection:ligand"], groups["MLCorrection:site"], groups["Restraint"]) == (0, 1, 2)


def test_an_ml_modification_takes_the_ml_force_of_its_group(reference_platform, caplog):
    system = _system_with_nonbonded_not_last()
    for name in ("TorchForce:ligand", "TorchForce:site", "MLCorrection:ligand: HarmonicBondForce (scaled by lambda)"):
        force = mm.CustomBondForce("0")
        force.addBond(0, 1, [])
        force.setName(name)
        system.addForce(force)
    state = toy_alchemical_state(system, reference_platform, pair_positions(0.2))
    mts = MTS([state])
    mts.create_integrator(0.004 * unit.picoseconds, [(0, 1), (1, 2), (2, 4)])

    with caplog.at_level("WARNING", logger="fes_ml.sampling.mts"):
        mts.set_force_groups(force_group_dict={"MLCorrection": 0, "MLCorrection:site": 1})

    groups = _groups(state)
    assert groups["TorchForce:ligand"] == groups["MLCorrection:ligand: HarmonicBondForce (scaled by lambda)"] == 0
    assert groups["TorchForce:site"] == 1 and groups["Restraint"] == 2
    assert "PythonForce" not in caplog.text  # no warning for the ML forces it added and did not find
