"""Strategy helpers that need no system: working directories and energy reports."""

import os

import pytest

from fes_ml.alchemical.alchemist import Alchemist
from fes_ml.alchemical.strategies import base_strategy
from fes_ml.alchemical.strategies.base_strategy import AlchemicalStateCreationStrategy as Strategy


def test_each_state_gets_its_own_work_dir(tmp_path, monkeypatch):
    """All states shared one fixed directory, so parallel windows overwrote or deleted each other's files."""
    monkeypatch.chdir(tmp_path)
    first, created_first = Strategy._make_work_dir(None, "tmp_fes_ml_test_")
    second, created_second = Strategy._make_work_dir(None, "tmp_fes_ml_test_")
    assert first != second and created_first and created_second
    assert os.path.dirname(first) == str(tmp_path)


def test_created_work_dir_is_removed_unless_kept(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    kept, created = Strategy._make_work_dir(None, "tmp_fes_ml_test_")
    assert Strategy._remove_work_dir(kept, created, keep_tmp_files=True) == kept and os.path.isdir(kept)
    assert Strategy._remove_work_dir(kept, created, keep_tmp_files=False) is None and not os.path.exists(kept)


def test_given_work_dir_is_used_and_never_removed(tmp_path):
    given = tmp_path / "mine"
    work_dir, created = Strategy._make_work_dir(str(given), "tmp_fes_ml_test_")
    assert work_dir == str(given) and not created and given.is_dir()
    (given / "user_file").write_text("keep me")
    assert Strategy._remove_work_dir(work_dir, created, keep_tmp_files=False) == work_dir
    assert (given / "user_file").read_text() == "keep me"


@pytest.mark.parametrize(("value", "reported"), [(None, False), ("0", False), ("1", True)])
def test_energy_decomposition_only_with_log_devel(monkeypatch, value, reported):
    """The Sire strategy always computed the (expensive) energy decomposition."""
    calls = []
    monkeypatch.setattr(base_strategy, "energy_decomposition", lambda system, context: calls.append(1) or {})
    if value is None:
        monkeypatch.delenv("FES_ML_LOG_DEVEL", raising=False)
    else:
        monkeypatch.setenv("FES_ML_LOG_DEVEL", value)

    class _Context:
        def getState(self, **kwargs):
            class _State:
                def getPotentialEnergy(self):
                    return 0.0

            return _State()

    Strategy._report_energy_decomposition(_Context(), object())
    assert bool(calls) == reported


def test_planned_modifications_get_only_the_inputs_they_declare(monkeypatch):
    """Strategies provide inputs by name; each modification takes what it declares, once per group."""
    from fes_ml.alchemical.alchemist import Alchemist
    from fes_ml.alchemical.modifications.base_modification import BaseModification, Phase

    class Wants(BaseModification):
        NAME = "Wants"
        phase = Phase.PARAMETERS
        inputs = ("topology", "mols", "not_provided")

        def apply(self, system, *args, **kwargs):
            return system

    class Plain(Wants):
        NAME = "Plain"
        inputs = ()

    monkeypatch.setattr(Alchemist, "_modification_factories", dict(Alchemist._modification_factories))
    Alchemist.register_modification("Wants", Wants)  # a class, no factory
    Alchemist.register_modification("Plain", Plain)
    calls = []

    def provider(name):
        return lambda group, atoms: calls.append((name, group)) or f"{name}-{group}"

    kwargs = {"Wants": {"opt": 1}}
    groups = {"a": [0], "b": [1]}
    Strategy._provide_inputs(
        ["Wants:a", "Wants:b", "Plain:a"], kwargs, {"topology": provider("topology"), "mols": provider("mols")}, groups, [0, 1]
    )

    assert kwargs["Wants:a"] == {"opt": 1, "topology": "topology-a", "mols": "mols-a"}  # keeps the Name-level options
    assert kwargs["Wants:b"] == {"opt": 1, "topology": "topology-b", "mols": "mols-b"}
    assert "Plain:a" not in kwargs and "Plain" not in kwargs
    assert sorted(calls) == [("mols", "a"), ("mols", "b"), ("topology", "a"), ("topology", "b")]


def test_integrator_without_temperature_is_rejected_before_the_modifications(monkeypatch):
    """Sire gives a VerletIntegrator when dynamics_kwargs has no temperature. The reduced potentials need kT."""
    import openmm as mm

    class Base:
        integrator = mm.VerletIntegrator(0.001)
        alchemical_atoms = [0]

    monkeypatch.setattr(Alchemist, "apply_modifications", lambda *a, **k: pytest.fail("the modifications must not run"))
    with pytest.raises(ValueError, match="'temperature'"):
        Strategy._finish_state(None, Base(), {"Toy": 1.0}, None, remove_constraints=False, integrator=None, keep_tmp_files=True)


def test_factory_imports_a_strategy_on_first_use_and_keeps_it():
    from fes_ml.alchemical.alchemical_factory import AlchemicalStateFactory
    from fes_ml.alchemical.strategies.openmm_strategy import OpenMMCreationStrategy

    factory = AlchemicalStateFactory()
    factory.register_strategy("openmm", "fes_ml.alchemical.strategies.openmm_strategy:OpenMMCreationStrategy")
    strategy = factory.get_strategy("openmm")
    assert isinstance(strategy, OpenMMCreationStrategy)
    assert factory.get_strategy("openmm") is strategy

    with pytest.raises(ValueError, match=r"Unknown strategy 'sire'. Available strategies: \['openmm'\]"):
        factory.get_strategy("sire")


def test_factory_names_the_missing_package_of_a_strategy():
    from fes_ml.alchemical.alchemical_factory import AlchemicalStateFactory

    factory = AlchemicalStateFactory()
    factory.register_strategy("mine", "no_such_package.strategy:Mine")
    with pytest.raises(ImportError, match=r"The 'mine' strategy needs 'no_such_package'.*pip install fes-ml\[mine\]"):
        factory.create_alchemical_state("mine")


def test_factory_passes_the_arguments_to_the_strategy():
    from fes_ml.alchemical.alchemical_factory import AlchemicalStateFactory

    class Echo(Strategy):
        def create_alchemical_state(self, *args, **kwargs):
            return args, kwargs

    factory = AlchemicalStateFactory()
    factory.register_strategy("echo", Echo())
    assert factory.create_alchemical_state("echo", 1, lambda_schedule={"A": 0.5}) == ((1,), {"lambda_schedule": {"A": 0.5}})


def test_strategy_classes_are_imported_lazily():
    from fes_ml.alchemical import strategies
    from fes_ml.alchemical.strategies.openmm_strategy import OpenMMCreationStrategy

    assert strategies.OpenMMCreationStrategy is OpenMMCreationStrategy
    with pytest.raises(AttributeError, match="has no attribute 'NoSuchStrategy'"):
        strategies.NoSuchStrategy  # noqa: B018


def _complete_state():
    import openmm as mm
    import openmm.app as app

    from fes_ml.alchemical.alchemical_state import AlchemicalState

    system = mm.System()
    system.addParticle(1.0)
    topology = app.Topology()
    topology.addAtom("X", None, topology.addResidue("X", topology.addChain()))
    integrator = mm.VerletIntegrator(0.001)
    simulation = app.Simulation(topology, system, integrator, mm.Platform.getPlatformByName("Reference"))
    return AlchemicalState(
        system=system, integrator=integrator, context=simulation.context, simulation=simulation, topology=topology, modifications={"A": 1.0}
    )


@pytest.mark.parametrize(
    ("attribute", "message"),
    [
        ("system", "System is not an OpenMM System"),
        ("integrator", "Integrator is not an OpenMM Integrator"),
        ("context", "Context is not an OpenMM Context"),
        ("simulation", "Simulation is not an OpenMM Simulation"),
        ("topology", "Topology is not an OpenMM Topology"),
        ("modifications", "Modifications is not a dictionary"),
    ],
)
def test_alchemical_state_integrity(attribute, message):
    state = _complete_state()
    state.check_integrity()
    setattr(state, attribute, None)
    with pytest.raises(TypeError, match=message):
        state.check_integrity()


def test_alchemical_state_activates_its_shared_context():
    state = _complete_state()
    state.activate()  # no shared Context: nothing to do

    class Shared:
        def __init__(self):
            self.activated = []

        def activate(self, window):
            self.activated.append(window)

    state.shared = Shared()
    state.activate()
    assert state.shared.activated == [state]


def test_a_virtual_site_on_the_alchemical_atoms_is_refused():
    import openmm as mm

    from fes_ml.alchemical.strategies.base_strategy import AlchemicalStateCreationStrategy

    system = mm.System()
    for _ in range(4):
        system.addParticle(12.0)
    system.addParticle(0.0)
    system.setVirtualSite(4, mm.TwoParticleAverageSite(0, 1, 0.5, 0.5))
    with pytest.raises(ValueError, match="virtual site on the alchemical atoms"):
        AlchemicalStateCreationStrategy._check_virtual_sites(system, [0, 1])
    AlchemicalStateCreationStrategy._check_virtual_sites(system, [0, 1, 4])
    AlchemicalStateCreationStrategy._check_virtual_sites(system, [2, 3])


def _system_with_constraints(hydrogen_mass):
    import openmm as mm

    system = mm.System()
    for mass in (12.0, hydrogen_mass, 12.0, 1.008):
        system.addParticle(mass)
    system.addConstraint(0, 1, 0.1)  # alchemical C-H
    system.addConstraint(2, 3, 0.1)  # C-H of the solvent
    return system


@pytest.mark.parametrize(("step_fs", "hydrogen_mass", "warns"), [(2.0, 1.008, True), (1.0, 1.008, False), (2.0, 3.0, False)])
def test_long_time_step_with_unconstrained_hydrogens_warns(step_fs, hydrogen_mass, warns):
    import warnings

    import openmm as mm
    import openmm.unit as unit

    system = _system_with_constraints(hydrogen_mass)
    removed = Strategy._remove_constraints(system, [0, 1])
    assert removed == [(0, 1)] and system.getNumConstraints() == 1
    integrator = mm.LangevinMiddleIntegrator(300 * unit.kelvin, 1 / unit.picosecond, step_fs * unit.femtosecond)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        Strategy._check_time_step(system, removed, integrator)
    assert any("hydrogen_mass of 3 amu" in str(w.message) for w in caught) == warns
