"""ChargeScaling on systems without exactly one NonbondedForce."""

import logging

import openmm as mm
import pytest

from fes_ml.alchemical.modifications.charge_scaling import ChargeScalingModification


def _system(n_nonbonded):
    system = mm.System()
    system.addParticle(1.0)
    for _ in range(n_nonbonded):
        force = mm.NonbondedForce()
        force.addParticle(0.5, 0.3, 1.0)
        system.addForce(force)
    return system


def test_more_than_one_nonbonded_force_is_refused():
    with pytest.raises(ValueError, match="must not contain more than one NonbondedForce"):
        ChargeScalingModification().apply(_system(2), [0], 0.5)


def test_no_nonbonded_force_leaves_the_system_alone(caplog):
    system = _system(0)
    before = mm.XmlSerializer.serialize(system)
    modification = ChargeScalingModification()
    with caplog.at_level(logging.WARNING):
        assert modification.apply(system, [0], 0.5) is system
    assert "does not contain a NonbondedForce" in caplog.text
    assert mm.XmlSerializer.serialize(system) == before
    assert modification.lambda_parameter is None  # no global parameter was added
