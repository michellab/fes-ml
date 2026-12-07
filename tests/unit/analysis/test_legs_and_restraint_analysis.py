"""The standard-state correction of Boresch restraints in the analysis, and two-leg results."""

import math

import numpy as np
import openmm as mm
import pytest

from fes_ml import analysis
from fes_ml.alchemical.modifications.boresch_restraint import BoreschRestraintModification

R_KJ = 0.008314462618  # kJ/(mol K), CODATA 2018
LITRE_PER_MOLECULE_NM3 = 1.0e24 / 6.02214076e23  # 1 L/mol, per molecule, in nm^3


def _result(delta_f_kT, error_kT, correction_kT=0.0, temperature=300.0):
    delta_f = np.array([[0.0, delta_f_kT], [-delta_f_kT, 0.0]])
    errors = np.array([[0.0, error_kT], [error_kT, 0.0]])
    return analysis.MBARResult(delta_f, errors, np.eye(2), temperature, [10, 10], correction_kT)


def test_legs_combine_as_the_first_minus_the_second():
    kt = R_KJ * 300.0
    first, second = _result(2.0, 0.3), _result(5.0, 0.4, correction_kT=-1.5)
    legs = analysis.combine_legs(["solvent", "complex"], [first, second])
    assert legs.free_energy_kj_mol == pytest.approx((2.0 - (5.0 - 1.5)) * kt)
    assert legs.uncertainty_kj_mol == pytest.approx(0.5 * kt)
    summary = legs.summary()
    assert summary["free_energy_kcal_mol"] == pytest.approx(legs.free_energy_kj_mol / 4.184)
    assert summary["legs"]["complex"]["standard_state_correction_kj_mol"] == pytest.approx(-1.5 * kt)
    with pytest.raises(ValueError, match="two legs"):
        analysis.combine_legs(["a"], [first])


def _restrained_system():
    system = mm.System()
    for _ in range(6):
        system.addParticle(12.0)
    xyz = np.array([[0.0, 0.0, 0.0], [0.15, 0.0, 0.0], [0.2, 0.14, 0.0], [0.5, 0.3, 0.1], [0.62, 0.35, 0.2], [0.7, 0.5, 0.15]])
    modification = BoreschRestraintModification()
    modification.apply(system, [3, 4, 5], 1.0, positions=xyz, receptor_anchors=[2, 1, 0], ligand_anchors=[3, 4, 5], k_dihedral=83.68)
    return system, modification.restraint


def test_the_restraint_is_read_back_from_the_system():
    system, restraint = _restrained_system()
    (read,) = BoreschRestraintModification.read_restraints(system)
    assert read.keys() == restraint.keys()
    for key, value in restraint.items():
        assert read[key] == pytest.approx(value)
    assert BoreschRestraintModification.read_restraints(mm.System()) == []


def test_the_analysis_adds_the_correction_of_the_recorded_restraint():
    system, restraint = _restrained_system()
    temperature = 298.15
    kt = R_KJ * temperature
    # Boresch et al. (2003), eq. 32, written out here
    k = [restraint[f"k_{name}"] for name in ("r", "theta_a", "theta_b", "phi_a", "phi_b", "phi_c")]
    ratio = 8 * math.pi**2 * LITRE_PER_MOLECULE_NM3 * math.sqrt(math.prod(k))
    ratio /= restraint["r"] ** 2 * math.sin(restraint["theta_a"]) * math.sin(restraint["theta_b"]) * (2 * math.pi * kt) ** 3
    expected = -kt * math.log(ratio)

    record = {"boresch_restraints": BoreschRestraintModification.read_restraints(system)}
    windows = analysis.Windows(u_kn=[np.zeros((2, 3))] * 2, temperature_K=temperature, provenance=[record, record])
    assert analysis.standard_state_correction(windows) * kt == pytest.approx(expected, rel=1e-9)

    no_restraint = analysis.Windows(u_kn=[np.zeros((2, 3))] * 2, temperature_K=temperature, provenance=[{}, {}])
    assert analysis.standard_state_correction(no_restraint) == 0.0


def test_the_provenance_of_a_state_records_its_restraint(reference_platform):
    from fes_ml import provenance

    from ..toy_systems import toy_alchemical_state

    system, restraint = _restrained_system()
    positions = mm.unit.Quantity(np.zeros((6, 3)) + np.arange(6)[:, None] * 0.1, mm.unit.nanometer)
    record = provenance.collect([toy_alchemical_state(system, reference_platform, positions)])
    (recorded,) = record["boresch_restraints"]
    assert recorded["ligand_anchors"] == restraint["ligand_anchors"]
    assert recorded["r"] == pytest.approx(restraint["r"])


def test_the_correction_uses_the_restraint_strength_in_the_last_state():
    system, restraint = _restrained_system()
    temperature = 298.15
    record = {"boresch_restraints": BoreschRestraintModification.read_restraints(system)}
    name = restraint["name"]

    def correction(schedule):
        windows = analysis.Windows(
            u_kn=[np.zeros((2, 3))] * 2, temperature_K=temperature, provenance=[record, record], lambda_schedule=schedule
        )
        return analysis.standard_state_correction(windows)

    full = correction({name: [0.0, 1.0]})
    assert full == correction(None)
    assert correction({name: [0.0, 0.0]}) == 0.0
    # Force constants times 0.25 for six coordinates: sqrt(prod k) changes by 0.25**3
    assert correction({name: [0.0, 0.25]}) == pytest.approx(full - 3 * math.log(0.25), rel=1e-9)
