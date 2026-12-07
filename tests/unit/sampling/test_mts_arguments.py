"""The arguments of fes_ml.MTS: plain numbers for units, the states given to set_force_groups, and the checks."""

import openmm as mm
import openmm.unit as unit
import pytest

from fes_ml import MTS

from ..toy_systems import harmonic_pair, pair_positions, toy_alchemical_state


@pytest.fixture
def state(reference_platform):
    return toy_alchemical_state(harmonic_pair(1000.0), reference_platform, pair_positions(0.12))


def test_plain_numbers_are_kelvin_and_per_picosecond():
    integrator = MTS().create_integrator(0.004 * unit.picoseconds, [(0, 1), (1, 4)], temperature=310.0, friction=2)
    assert integrator.getGlobalVariableByName("kT") == pytest.approx(0.008314462618 * 310.0, rel=1e-6)  # kJ/mol
    assert integrator.friction.value_in_unit(unit.picosecond**-1) == pytest.approx(2.0)
    assert integrator.getStepSize().value_in_unit(unit.picosecond) == pytest.approx(0.004)


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"temperature": "300 K"}, "The temperature must be a number or a Quantity"),
        ({"friction": "1/ps"}, "The friction must be a number or a Quantity"),
    ],
)
def test_temperature_and_friction_must_be_numbers_or_quantities(arguments, message):
    with pytest.raises(ValueError, match=message):
        MTS().create_integrator(0.004 * unit.picoseconds, [(0, 1), (1, 4)], **arguments)


def test_states_given_to_set_force_groups_replace_those_of_the_object(state):
    mts = MTS(groups=[(0, 1), (1, 4)])
    assert mts.set_force_groups([state], force_group_dict={"HarmonicBondForce": 0}) == {"HarmonicBondForce": 0}
    assert mts.alchemical_states == [state]
    assert state.system.getForce(0).getForceGroup() == 0


def test_bad_states_are_refused(state):
    mts = MTS(groups=[(0, 1), (1, 4)])
    with pytest.raises(TypeError, match="alchemical_states must be a list."):
        mts.set_force_groups((state,))
    with pytest.raises(TypeError, match="All elements in alchemical_states must be AlchemicalState."):
        mts.set_force_groups([mm.System()])
    with pytest.raises(RuntimeError, match="alchemical_states must be provided to set the force groups."):
        mts.set_force_groups()


def test_a_name_that_no_force_has_is_reported(state, caplog):
    mts = MTS([state], groups=[(0, 1), (1, 4)])
    with caplog.at_level("WARNING", logger="fes_ml"):
        groups = mts.set_force_groups(force_group_dict={"HarmonicBondForce": 0, "MLCorrection": 0})
    assert groups == {"HarmonicBondForce": 0}
    assert "The following forces ['MLCorrection'] were not found" in caplog.text
