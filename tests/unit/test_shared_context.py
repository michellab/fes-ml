"""
λ windows that share one OpenMM Context (R3): FES.create_alchemical_states(..., shared_context=True).

The toy decoupling system (three-atom ligand, three solvent atoms, one ion) is built through the real
Alchemist; the expected energies come from one System and Context per window, as without sharing.
"""

import numpy as np
import openmm as mm
import openmm.unit as unit
import pytest

import fes_ml.fes as fes_module
from fes_ml import FES
from fes_ml.alchemical.alchemist import Alchemist
from fes_ml.alchemical.modifications.base_modification import BaseModification
from fes_ml.sampling import reduced_potentials

from ..reference import oracle
from .test_decoupling_toy import LIGAND, _positions, _toy_system
from .toy_systems import toy_alchemical_state

SCHEDULE = {"LJSoftCore": [1.0, 0.6, 0.0, 0.0, 0.0], "ChargeScaling": [1.0, 1.0, 1.0, 0.5, 0.0]}
KT = 2.494 * unit.kilojoule_per_mole


@pytest.fixture
def toy_factory(monkeypatch, reference_platform):
    """Replace the creation strategy: build the toy system with the real Alchemist."""
    built = []

    def create(strategy_name, alchemical_atoms, lambda_schedule, modifications_kwargs=None, **kwargs):
        system = oracle.copy_system(_toy_system(periodic=False))
        alchemist = Alchemist()
        alchemist.create_alchemical_graph(lambda_schedule)
        alchemist.apply_modifications(system, LIGAND, modifications_kwargs or {})
        built.append(lambda_schedule)
        return toy_alchemical_state(system, reference_platform, _positions(), modifications=dict(lambda_schedule))

    monkeypatch.setattr(fes_module.alchemical_factory, "create_alchemical_state", create)
    return built


def _create(tmp_path, schedule=SCHEDULE, **kwargs):
    fes = FES(output_prefix=str(tmp_path / "fes"), restart=False)
    fes.create_alchemical_states(lambda_schedule=schedule, alchemical_atoms=LIGAND, **kwargs)
    return fes


def test_one_system_for_all_windows(tmp_path, toy_factory):
    fes = _create(tmp_path, shared_context=True)

    assert len(toy_factory) == 1 and len(fes.alchemical_states) == 5
    assert all(s.context is fes.alchemical_states[0].context for s in fes.alchemical_states)
    assert fes.alchemical_states[3].parameters == {"lambda_sterics": 0.0, "lambda_electrostatics": 0.5}


@pytest.mark.parametrize("charges_as_parameters", [True, False])
def test_shared_energies_match_one_context_per_window(tmp_path, toy_factory, charges_as_parameters):
    shared = _create(tmp_path / "a", shared_context=True).alchemical_states
    kwargs = {"ChargeScaling": {"use_global_parameter": True}} if charges_as_parameters else {}
    separate = _create(tmp_path / "b", modifications_kwargs=kwargs).alchemical_states
    rng = np.random.default_rng(7)
    positions = (np.array(_positions().value_in_unit(unit.nanometer)) + rng.normal(0, 0.01, (7, 3))) * unit.nanometer
    box = [mm.Vec3(3, 0, 0), mm.Vec3(0, 3, 0), mm.Vec3(0, 0, 3)] * unit.nanometer

    u_shared = reduced_potentials(shared, positions, box, KT)
    u_separate = reduced_potentials(separate, positions, box, KT)

    np.testing.assert_allclose(u_shared, u_separate, rtol=1e-10, atol=1e-10)
    # The window the Context simulates keeps its own parameters
    assert shared[0].context.getParameter("lambda_sterics") == 1.0


def test_windows_keep_their_own_coordinates(tmp_path, toy_factory):
    states = _create(tmp_path, shared_context=True).alchemical_states
    moved = (np.array(_positions().value_in_unit(unit.nanometer)) + 0.05) * unit.nanometer

    states[2].activate()
    states[2].context.setPositions(moved)
    states[0].activate()
    first = states[0].context.getState(getPositions=True).getPositions(asNumpy=True)
    states[2].activate()
    second = states[2].context.getState(getPositions=True).getPositions(asNumpy=True)

    np.testing.assert_allclose(first.value_in_unit(unit.nanometer), np.array(_positions().value_in_unit(unit.nanometer)))
    np.testing.assert_allclose(second.value_in_unit(unit.nanometer), moved.value_in_unit(unit.nanometer))
    assert states[2].context.getParameter("lambda_electrostatics") == 1.0


def test_production_with_a_shared_context(tmp_path, toy_factory):
    fes = _create(tmp_path, shared_context=True)
    reporter = mm.app.StateDataReporter(str(tmp_path / "log.csv"), 5, step=True)

    u_kln = np.asarray(fes.run_production_batch(niterations=3, nsteps=5, reporters=[reporter]))

    assert u_kln.shape == (5, 5, 3) and np.isfinite(u_kln).all()
    assert reporter not in fes.alchemical_states[0].simulation.reporters


def test_none_in_the_schedule_is_rejected(tmp_path, toy_factory):
    with pytest.raises(ValueError, match="None changes the System"):
        _create(tmp_path, {"LJSoftCore": [1.0, None], "ChargeScaling": [1.0, 0.5]}, shared_context=True)


class _BuiltInLambda(BaseModification):
    NAME = "BuiltInLambda"
    requires_lambda = True

    def apply(self, system, alchemical_atoms, lambda_value, *args, **kwargs):
        return system


def test_lambda_built_into_the_system_must_not_change(tmp_path, toy_factory, monkeypatch):
    monkeypatch.setitem(Alchemist._modification_factories, "BuiltInLambda", None)
    Alchemist.register_modification("BuiltInLambda", _BuiltInLambda)

    with pytest.raises(ValueError, match="build λ into the System"):
        _create(tmp_path, {"LJSoftCore": [1.0, 0.5], "BuiltInLambda": [1.0, 0.5]}, shared_context=True)
    # A constant one is fine
    assert len(_create(tmp_path, {"LJSoftCore": [1.0, 0.5], "BuiltInLambda": [1.0, 1.0]}, shared_context=True).alchemical_states) == 2


class _Source(BaseModification):
    """λ as an OpenMM parameter; adds _Follower, which inherits its λ (like MLInterpolation and EMLE)."""

    NAME = "FakeSource"
    LAMBDA_PARAMETER = "lambda_fake"
    requires_lambda = True
    post_dependencies = ["FakeFollower"]

    def apply(self, system, alchemical_atoms, lambda_value, *args, **kwargs):
        force = mm.CustomExternalForce("0*lambda_fake*x")
        force.addGlobalParameter("lambda_fake", lambda_value)
        force.addParticle(0, [])
        system.addForce(force)
        return system


class _Follower(BaseModification):
    """Holds λ outside OpenMM, like EMLE's calculator; with a lever unless WITH_LEVER is False."""

    NAME = "FakeFollower"
    LAMBDA_FROM = "FakeSource"
    LAMBDA_LEVER = "lambda_follower"
    WITH_LEVER = True
    seen: list = []

    def apply(self, system, alchemical_atoms, lambda_value=None, *args, **kwargs):
        if self.WITH_LEVER:
            self._lambda_levers = {"lambda_fake": _Follower.seen.append}
        return system


@pytest.fixture
def fake_pair(monkeypatch):
    for name in ("FakeSource", "FakeFollower"):
        monkeypatch.setitem(Alchemist._modification_factories, name, None)
    Alchemist.register_modification("FakeSource", _Source)
    Alchemist.register_modification("FakeFollower", _Follower)
    monkeypatch.setattr(_Follower, "seen", [])


def test_inherited_lambda_outside_openmm_follows_the_windows(tmp_path, monkeypatch, reference_platform, fake_pair):
    """A modification holding its λ outside OpenMM gets each window's value through its lever (EMLE)."""

    def create(strategy_name, alchemical_atoms, lambda_schedule, modifications_kwargs=None, **kwargs):
        system = oracle.copy_system(_toy_system(periodic=False))
        alchemist = Alchemist()
        alchemist.create_alchemical_graph(lambda_schedule)
        alchemist.apply_modifications(system, LIGAND, modifications_kwargs or {})
        state = toy_alchemical_state(system, reference_platform, _positions(), modifications=dict(lambda_schedule))
        levers: dict = {}
        for modification in alchemist.modifications():
            for name, lever in modification.lambda_levers.items():
                levers.setdefault(name, []).append(lever)
        state.levers = levers or None
        return state

    monkeypatch.setattr(fes_module.alchemical_factory, "create_alchemical_state", create)
    states = _create(tmp_path, {"FakeSource": [0.0, 0.5, 1.0]}, shared_context=True).alchemical_states
    _Follower.seen.clear()

    states[2].activate()
    assert _Follower.seen == [1.0] and states[2].context.getParameter("lambda_fake") == 1.0
    _Follower.seen.clear()
    reduced_potentials(states, _positions(), [mm.Vec3(3, 0, 0), mm.Vec3(0, 3, 0), mm.Vec3(0, 0, 3)] * unit.nanometer, KT)
    assert _Follower.seen == [0.0, 0.5, 1.0, 1.0]  # every window, then back to the active one


def test_inherited_lambda_without_a_lever_is_rejected(tmp_path, toy_factory, monkeypatch, fake_pair):
    """EMLE's Torch backend keeps λ fixed: it cannot follow the windows."""
    monkeypatch.setattr(_Follower, "WITH_LEVER", False)

    with pytest.raises(ValueError, match=r"FakeFollower:default.*no lever"):
        _create(tmp_path, {"FakeSource": [0.0, 1.0]}, shared_context=True)


def test_inherited_lambda_built_in_without_lever_support_is_rejected(tmp_path, toy_factory, monkeypatch, fake_pair):
    monkeypatch.setattr(_Follower, "LAMBDA_LEVER", None)

    with pytest.raises(ValueError, match=r"FakeFollower:default \(λ from FakeSource\)"):
        _create(tmp_path, {"FakeSource": [0.0, 1.0]}, shared_context=True)
