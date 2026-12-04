"""
EMLE embedding (TorchForce, PME) in full systems, without Sire.

- At lambda = 0 the System has the energy of the MM System, built on its own.
- Windows that share one Context give the energies of windows built one by one.
- EMLE added as a dependency of MLInterpolation takes its lambda parameter (B2).
- On CUDA, replaying the CUDA graph gives the energy and forces of the plain computation.
"""

from copy import deepcopy

import numpy as np
import openmm.unit as unit
import pytest

from .test_openff import ETHANOL, _mdconfig, _openff_state as _openff_state_vacuum

pytestmark = [pytest.mark.slow, pytest.mark.requires_openff, pytest.mark.requires_emle, pytest.mark.requires_ml]

EMLE = {"device": "cuda"}  # PME, 10 A real-space cutoff
# Two evaluations of the EMLE energy at the same positions differ by up to about 4e-3 kJ/mol on
# CUDA (float32, and atomic adds in a different order), with or without the CUDA graph
NOISE = 0.02  # kJ/mol
WATER = {"smiles_solvent": "[H:2][O:1][H:3]"}  # 1000 waters: a box of about 31 A


def _openff_state(schedule, **kwargs):
    """Ethanol in water, with PME."""
    return _openff_state_vacuum(schedule, mdconfig_dict=_mdconfig(), **WATER, **kwargs)


@pytest.fixture(autouse=True)
def _cuda():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")


def _energy(state, positions, groups=-1):
    state.context.setPositions(positions)
    return state.context.getState(getEnergy=True, groups=groups).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)


def _positions(state):
    return state.context.getState(getPositions=True).getPositions()


def test_lambda_zero_is_the_mm_system(in_tmp_path):
    """The reference is the MM System from the same strategy, with ChargeScaling at 1 (plain charges)."""
    state = _openff_state({"EMLEPotential": 0.0}, modifications_kwargs={"EMLEPotential": {**EMLE, "forceGroup": 1}})
    reference = _openff_state({"ChargeScaling": 1.0}, modifications_kwargs={"ChargeScaling": {"use_global_parameter": False}})
    positions = _positions(state)
    assert _energy(state, positions, {1}) == 0.0
    # The ML-ML pairs move from PME to a CustomBondForce (as with MLInterpolation), and two CUDA
    # Contexts sum the energy in single precision
    assert _energy(state, positions) == pytest.approx(_energy(reference, positions), abs=0.05)

    state.context.setParameter("lambda_emle", 1.0)
    assert abs(_energy(state, positions, {1})) > 1.0  # EMLE changes the energy


def test_shared_context_matches_one_context_per_window(in_tmp_path):
    from fes_ml import FES

    lambdas = [0.0, 0.5, 1.0]
    options = {
        "strategy_name": "openff",
        "smiles_ligand": "CCO",
        "alchemical_atoms": ETHANOL,
        "partial_charges_method": "gasteiger",
        "write_system_xml": False,
        "mdconfig_dict": _mdconfig(),
        **WATER,
        "modifications_kwargs": {"MLPotential": {"name": "ani2x"}, "EMLEPotential": EMLE},
    }
    schedule = {"MLInterpolation": lambdas, "EMLEPotential": lambdas}
    shared = FES(restart=False).create_alchemical_states(lambda_schedule=schedule, shared_context=True, **deepcopy(options))
    positions = _positions(shared[0])
    expected = []
    for i, state in enumerate(shared):
        separate = FES(restart=False).create_alchemical_states(
            lambda_schedule={key: [values[i]] for key, values in schedule.items()}, **deepcopy(options)
        )[0]
        expected.append(_energy(separate, positions))
        state.activate()
        assert _energy(state, positions) == pytest.approx(expected[-1], abs=0.05), lambdas[i]
    assert max(expected) - min(expected) > 5.0


def test_emle_dependency_takes_the_lambda_of_ml_interpolation(in_tmp_path):
    from fes_ml.alchemical.modifications.ml_interpolation import MLInterpolationModification

    MLInterpolationModification.add_post_dependency("EMLEPotential")
    try:
        options = {"MLPotential": {"name": "ani2x"}, "EMLEPotential": {**EMLE, "forceGroup": 1}}
        state = _openff_state({"MLInterpolation": 0.3}, modifications_kwargs=options)
    finally:
        MLInterpolationModification.remove_post_dependency("EMLEPotential")
    assert "lambda_emle" not in state.context.getParameters()
    assert state.context.getParameter("lambda_interpolate") == pytest.approx(0.3)
    positions = _positions(state)
    at_03 = _energy(state, positions, {1})
    state.context.setParameter("lambda_interpolate", 0.6)
    assert _energy(state, positions, {1}) == pytest.approx(2 * at_03, abs=NOISE)
    assert abs(at_03) > 0.1


def test_emle_without_lambda_and_without_interpolation_raises(in_tmp_path):
    from fes_ml.alchemical.modifications.lj_softcore import LJSoftCoreModification

    LJSoftCoreModification.add_post_dependency("EMLEPotential")
    try:
        with pytest.raises(ValueError, match="MLInterpolation:default"):
            _openff_state({"LJSoftCore": 1.0}, modifications_kwargs={"EMLEPotential": EMLE})
    finally:
        LJSoftCoreModification.remove_post_dependency("EMLEPotential")


def test_charge_scaling_on_the_ml_atoms_raises(in_tmp_path):
    with pytest.raises(ValueError, match="ChargeScaling"):
        _openff_state({"ChargeScaling": 0.5, "EMLEPotential": 1.0}, modifications_kwargs={"EMLEPotential": EMLE})


def test_cuda_graph_gives_the_energy_and_forces_without_a_graph(in_tmp_path):
    states = {}
    for graph in (True, False):
        options = {"EMLEPotential": {**EMLE, "cuda_graph": graph, "forceGroup": 1}}
        states[graph] = _openff_state({"EMLEPotential": 0.7}, modifications_kwargs=options)
    positions = _positions(states[False])

    def evaluate(state, n=4):
        state.context.setPositions(positions)
        snapshots = [state.context.getState(getEnergy=True, getForces=True, groups={1}) for _ in range(n)]
        energies = [s.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole) for s in snapshots]
        forces = [s.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer) for s in snapshots]
        return np.array(energies), np.array(forces)

    # The graph is captured at the first call and replayed after
    graph_energies, graph_forces = evaluate(states[True])
    energies, forces = evaluate(states[False])
    energy_noise = np.ptp(energies) + 1e-6
    force_noise = np.ptp(forces, axis=0).max() + 1e-6
    assert np.abs(graph_energies - energies.mean()).max() <= 3 * energy_noise + 1e-3
    assert np.abs(graph_forces - forces.mean(axis=0)).max() <= 3 * force_noise + 1e-3
    assert np.abs(forces.mean(axis=0)).max() > 100 * force_noise  # the forces are far above their noise

    # The replayed graph follows lambda and the positions
    state, reference = states[True], states[False]
    state.context.setParameter("lambda_emle", 0.35)
    assert _energy(state, positions, {1}) == pytest.approx(0.5 * energies.mean(), abs=NOISE)
    state.integrator.step(20)
    moved = _positions(state)
    reference.context.setParameter("lambda_emle", 0.35)
    assert _energy(state, moved, {1}) == pytest.approx(_energy(reference, moved, {1}), abs=NOISE)
