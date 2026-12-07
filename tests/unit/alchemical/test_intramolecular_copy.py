"""The copy of the intramolecular nonbonded terms has the energy of the original NonbondedForce."""

import copy

import numpy as np
import openmm as mm
import openmm.unit as unit
import pytest

from fes_ml.alchemical.modifications.intramolecular import (
    IntraMolecularNonBondedExceptionsModification,
    IntraMolecularNonBondedForcesModification,
)

NB = mm.NonbondedForce
POSITIONS = np.array([[0, 0, 0], [0.15, 0, 0], [0.3, 0.1, 0], [0.5, 0.3, 0.1], [0.95, 0.1, 0.3], [1.3, 0.0, 0.0]]) * unit.nanometer


def _system(method, switching):
    system = mm.System()
    system.setDefaultPeriodicBoxVectors(mm.Vec3(4, 0, 0), mm.Vec3(0, 4, 0), mm.Vec3(0, 0, 4))
    force = NB()
    force.setNonbondedMethod(method)
    force.setCutoffDistance(1.0)
    force.setEwaldErrorTolerance(1e-6)
    if switching:
        force.setUseSwitchingFunction(True)
        force.setSwitchingDistance(0.8)
    for charge in [0.5, -0.4, 0.3, -0.6, 0.2, -0.3]:
        system.addParticle(12.0)
        force.addParticle(charge, 0.3, 0.5)
    force.addException(0, 1, 0.0, 0.1, 0.0)
    force.addException(0, 2, -0.2, 0.3, 0.25)
    system.addForce(force)
    return system


def _energy(system):
    context = mm.Context(system, mm.VerletIntegrator(1.0), mm.Platform.getPlatformByName("Reference"))
    context.setPositions(POSITIONS)
    return context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)


@pytest.mark.parametrize(
    "method, switching",
    [
        (NB.NoCutoff, False),
        (NB.CutoffNonPeriodic, False),
        (NB.CutoffPeriodic, False),
        (NB.CutoffPeriodic, True),
        (NB.PME, False),
        (NB.PME, True),
    ],
)
def test_the_copy_keeps_the_energy_of_every_nonbonded_method(method, switching):
    system = _system(method, switching)
    copied = copy.deepcopy(system)
    atoms = list(range(system.getNumParticles()))
    IntraMolecularNonBondedForcesModification().apply(copied, atoms)
    IntraMolecularNonBondedExceptionsModification().apply(copied, atoms)
    assert _energy(copied) == pytest.approx(_energy(system), abs=1e-4)
