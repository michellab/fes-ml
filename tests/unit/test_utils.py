"""Unit tests for fes_ml.utils, checked against closed-form energies."""

import numpy as np
import openmm as mm
import openmm.unit as unit
import pytest

from fes_ml.utils import energy_decomposition, write_system_to_xml

from .toy_systems import harmonic_pair, harmonic_pair_energy, make_context, pair_positions


def _kj(q):
    return q.value_in_unit(unit.kilojoule_per_mole)


def test_energy_decomposition_matches_closed_form(reference_platform):
    k, r = 1000.0, 0.13
    system = harmonic_pair(k, name="Bond")
    restraint = mm.CustomBondForce("0.5*kr*r^2")
    restraint.addGlobalParameter("kr", 10.0)
    restraint.addBond(0, 1, [])
    restraint.setName("Restraint")
    system.addForce(restraint)
    context, _ = make_context(system, reference_platform, pair_positions(r))

    decomposition = energy_decomposition(system, context)

    assert set(decomposition) == {"Bond", "Restraint"}
    assert _kj(decomposition["Bond"]) == pytest.approx(harmonic_pair_energy(k, r), rel=1e-6)
    assert _kj(decomposition["Restraint"]) == pytest.approx(0.5 * 10.0 * r**2, rel=1e-6)


def test_energy_decomposition_with_duplicate_force_names(reference_platform):
    k, r = 1000.0, 0.13
    system = harmonic_pair(k, name="Bond")
    second = mm.HarmonicBondForce()
    second.addBond(0, 1, 0.1, 2 * k)
    second.setName("Bond")
    system.addForce(second)
    context, _ = make_context(system, reference_platform, pair_positions(r))

    decomposition = energy_decomposition(system, context)

    total = sum(_kj(e) for e in decomposition.values())
    assert total == pytest.approx(3 * harmonic_pair_energy(k, r), rel=1e-6)


def test_write_system_to_xml_round_trip(tmp_path):
    system = harmonic_pair(500.0)
    path = tmp_path / "system.xml"

    write_system_to_xml(system, str(path))

    loaded = mm.XmlSerializer.deserialize(path.read_text())
    assert loaded.getNumParticles() == 2
    p1, p2, r0, k = loaded.getForce(0).getBondParameters(0)
    assert (p1, p2) == (0, 1)
    assert np.isclose(k.value_in_unit(unit.kilojoule_per_mole / unit.nanometer**2), 500.0)


@pytest.mark.parametrize(
    ("value", "expected"), [(300, True), (300.0, True), (np.float32(1), True), (np.int64(1), True), (True, False), ("300", False)]
)
def test_is_number(value, expected):
    from fes_ml.utils import is_number

    assert is_number(value) is expected


def test_energy_decomposition_restores_force_groups(reference_platform):
    system = harmonic_pair(1000.0)
    system.getForce(0).setForceGroup(5)
    context, _ = make_context(system, reference_platform, pair_positions(0.12))

    energy_decomposition(system, context)

    assert system.getForce(0).getForceGroup() == 5


def test_energy_decomposition_with_more_than_32_forces(reference_platform):
    k, r, n = 10.0, 0.13, 40
    system = harmonic_pair(k)
    for i in range(n - 1):
        force = mm.HarmonicBondForce()
        force.addBond(0, 1, 0.1, k)
        force.setName(f"Bond{i}")
        system.addForce(force)
    context, _ = make_context(system, reference_platform, pair_positions(r))

    decomposition = energy_decomposition(system, context)

    assert len(decomposition) == n
    assert sum(_kj(e) for e in decomposition.values()) == pytest.approx(n * harmonic_pair_energy(k, r), rel=1e-6)


def test_plot_lambda_schedule_writes_a_figure(tmp_path):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    from fes_ml.utils import plot_lambda_schedule

    path = tmp_path / "schedule.png"
    plot_lambda_schedule({"LJSoftCore:ligand": [1.0, 0.5, 0.0], "ChargeScaling:ligand": [1.0, 0.0, 0.0]}, str(path))
    assert path.stat().st_size > 1000
