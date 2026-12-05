"""
Decoupling (LJSoftCore / ChargeScaling) of benzene in water, with the openmm and sire strategies.

The unmodified base system is built without fes-ml (the same upstream call the strategy
makes), and the expected energies come from ``tests/reference/oracle.py``.
fes-ml is only used to build the state under test.
"""

import pytest

from fes_ml import Group

from ..reference import oracle

pytestmark = [pytest.mark.slow]

# Observed |fes-ml - reference| is ~1e-5 kJ/mol on totals of ~-5.7e4 kJ/mol (CUDA, double precision) with
# charges scaled in place, ~4e-4 kJ/mol with charges as parameter offsets (the default),
# while changing any lambda by 0.05 moves the energy by ~1 kJ/mol.
ABS_TOL = 1e-3  # kJ/mol. ChargeScaling uses parameter offsets, for which OpenMM's CUDA PME differs by ~4e-4 kJ/mol
# from scaled charges (Reference: exact); CUDA itself differs from Reference by 1e-2 to 6e-2 kJ/mol here.

LAMBDAS = [
    (1.0, 1.0),
    (0.5, 1.0),
    (0.0, 1.0),
    (0.0, 0.7),
    (0.0, 0.3),
    (0.0, 0.0),
    (0.6, 0.4),
]


def _groups(ligand, lambda_q, lambda_lj):
    return [Group("default", ligand).add("ChargeScaling", lambda_q).add("LJSoftCore", lambda_lj)]


@pytest.mark.parametrize(("lambda_q", "lambda_lj"), LAMBDAS)
def test_pme_decoupling_matches_reference(in_tmp_path, benzene_water_files, energy_platform, build, lambda_q, lambda_lj):
    top, crd, ligand = benzene_water_files
    state = build.state(top, crd, _groups(ligand, [lambda_q], [lambda_lj]))
    positions = state.context.getState(getPositions=True).getPositions(asNumpy=True)
    box = state.context.getState().getPeriodicBoxVectors()
    energy = oracle.potential_energy(state.system, positions, energy_platform, box)

    base = build.base(top, crd)
    reference = oracle.decoupling_reference_pme(base, positions, box, ligand, lambda_q, lambda_lj, energy_platform)

    assert energy == pytest.approx(reference, rel=0, abs=ABS_TOL)


@pytest.mark.parametrize(("lambda_q", "lambda_lj"), [(1.0, 1.0), (0.5, 0.5), (0.0, 0.0)])
def test_gas_phase_energy_does_not_depend_on_lambda(in_tmp_path, benzene_gas_files, energy_platform, build, lambda_q, lambda_lj):
    """Physical check: with no environment there is nothing to decouple from."""
    top, crd, ligand = benzene_gas_files
    state = build.state(top, crd, _groups(ligand, [lambda_q], [lambda_lj]), gas=True)
    positions = state.context.getState(getPositions=True).getPositions(asNumpy=True)

    base = build.base(top, crd, gas=True)

    assert oracle.potential_energy(state.system, positions, energy_platform) == pytest.approx(
        oracle.potential_energy(base, positions, energy_platform), rel=1e-7, abs=1e-5
    )


def test_reference_resolves_small_lambda_changes(in_tmp_path, benzene_water_files, energy_platform, build):
    """Guard against a vacuous comparison: a 0.05 change in lambda must exceed the tolerance by far."""
    top, crd, ligand = benzene_water_files
    base = build.base(top, crd)
    state = build.state(top, crd, _groups(ligand, [0.5], [0.5]))
    positions = state.context.getState(getPositions=True).getPositions(asNumpy=True)
    box = state.context.getState().getPeriodicBoxVectors()

    ref = oracle.decoupling_reference_pme(base, positions, box, ligand, 0.5, 0.5, energy_platform)
    for lq, llj in [(0.45, 0.5), (0.5, 0.45)]:
        shifted = oracle.decoupling_reference_pme(base, positions, box, ligand, lq, llj, energy_platform)
        assert abs(shifted - ref) > 100 * ABS_TOL


def test_shared_context_windows_match_reference(in_tmp_path, benzene_water_files, energy_platform, build):
    """One System for every window; each window's parameters give that window's reference energy."""
    top, crd, ligand = benzene_water_files
    windows = [(1.0, 1.0), (1.0, 0.5), (1.0, 0.0), (0.5, 0.0), (0.0, 0.0)]
    groups = _groups(ligand, [q for q, _ in windows], [lj for _, lj in windows])
    states = build.states(top, crd, groups, shared_context=True)
    positions = states[0].context.getState(getPositions=True).getPositions(asNumpy=True)
    box = states[0].context.getState().getPeriodicBoxVectors()
    base = build.base(top, crd)

    for state, (lambda_q, lambda_lj) in zip(states, windows):
        energy = oracle.potential_energy(state.system, positions, energy_platform, box, state.parameters)
        reference = oracle.decoupling_reference_pme(base, positions, box, ligand, lambda_q, lambda_lj, energy_platform)
        assert energy == pytest.approx(reference, rel=0, abs=ABS_TOL), (lambda_q, lambda_lj)
