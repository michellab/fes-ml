"""
EMLE through the Sire strategy.

EMLE added as a dependency of MLInterpolation has no lambda of its own: it must take the
lambda of the MLInterpolation in its group (B2), and the strategy must still give it its
inputs (Sire molecules, parm7, charges) although it is not in the lambda schedule.
"""

import pytest

from .helpers import alchemical_state

pytestmark = [pytest.mark.slow, pytest.mark.requires_sire, pytest.mark.requires_emle, pytest.mark.requires_ml]


@pytest.fixture
def emle_after_interpolation():
    from fes_ml.alchemical.modifications.ml_interpolation import MLInterpolationModification

    MLInterpolationModification.add_post_dependency("EMLEPotential")
    yield
    MLInterpolationModification.remove_post_dependency("EMLEPotential")


def _emle_kwargs():
    return {"MLPotential": {"name": "ani2x"}, "EMLEPotential": {"backend": None, "device": "cuda"}}


def test_emle_dependency_takes_lambda_of_ml_interpolation(in_tmp_path, benzene_water_files, dynamics_pme, emle_after_interpolation):
    from fes_ml.alchemical.modifications import emle_potential

    top, crd, ligand = benzene_water_files
    n_calculators = len(emle_potential._EMLE_CALCULATORS)
    state = alchemical_state(top, crd, ligand, {"MLInterpolation": [0.3]}, dynamics_pme, modifications_kwargs=_emle_kwargs())

    assert len(emle_potential._EMLE_CALCULATORS) == n_calculators + 1
    assert list(emle_potential._EMLE_CALCULATORS[-1]._lambda_interpolate) == [pytest.approx(0.3)]
    names = {state.system.getForce(i).getName() for i in range(state.system.getNumForces())}
    assert {"EMLEPotential:default", "MLInterpolation:default"} <= names


def test_emle_without_lambda_and_without_interpolation_raises(in_tmp_path, benzene_water_files, dynamics_pme):
    from fes_ml.alchemical.modifications.lj_softcore import LJSoftCoreModification

    top, crd, ligand = benzene_water_files
    LJSoftCoreModification.add_post_dependency("EMLEPotential")
    try:
        with pytest.raises(ValueError, match="MLInterpolation:default"):
            alchemical_state(top, crd, ligand, {"LJSoftCore": [1.0]}, dynamics_pme, modifications_kwargs=_emle_kwargs())
    finally:
        LJSoftCoreModification.remove_post_dependency("EMLEPotential")


def test_shared_context_emle_matches_one_context_per_window(in_tmp_path, benzene_water_files, dynamics_pme, emle_after_interpolation):
    """R3: EMLE's λ lives in its Python calculator; a shared Context changes it through set_lambda_interpolate."""
    from copy import deepcopy

    import openmm.unit as unit

    from fes_ml import FES

    top, crd, ligand = benzene_water_files
    lambdas = [0.0, 0.4, 1.0]
    options = dict(top_file=top, crd_file=crd, alchemical_atoms=ligand, minimise_iterations=0, modifications_kwargs=_emle_kwargs())
    shared = FES(restart=False).create_alchemical_states(
        strategy_name="sire",
        lambda_schedule={"MLInterpolation": lambdas},
        dynamics_kwargs=deepcopy(dynamics_pme),
        shared_context=True,
        **options,
    )
    positions = shared[0].context.getState(getPositions=True).getPositions()

    def energy(state):
        state.context.setPositions(positions)
        return state.context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)

    # Two builds of the same window differ by ~1e-2 kJ/mol (Sire's mixed-precision CUDA, float32 ANI and EMLE)
    tolerance = 0.05  # kJ/mol
    expected = []
    for lam, state in zip(lambdas, shared):
        separate = FES(restart=False).create_alchemical_states(
            strategy_name="sire", lambda_schedule={"MLInterpolation": [lam]}, dynamics_kwargs=deepcopy(dynamics_pme), **options
        )[0]
        expected.append(energy(separate))
        state.activate()
        assert energy(state) == pytest.approx(expected[-1], abs=tolerance), lam
    assert max(expected) - min(expected) > 100 * tolerance  # the windows differ far more than the tolerance
    # Switching back gives the first window's energy again (nothing cached at the old λ)
    shared[0].activate()
    first = FES(restart=False).create_alchemical_states(
        strategy_name="sire", lambda_schedule={"MLInterpolation": [lambdas[0]]}, dynamics_kwargs=deepcopy(dynamics_pme), **options
    )[0]
    assert energy(shared[0]) == pytest.approx(energy(first), abs=tolerance)
