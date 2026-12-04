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
