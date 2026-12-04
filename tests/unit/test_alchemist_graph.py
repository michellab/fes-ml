"""
Unit tests for the Alchemist dependency graph.

The expected behaviour is taken from the specification in the
``BaseModification`` docstring, not from the implementation:

- if A implies B, B is in A's ``post_dependencies`` and is applied after A;
- if A requires B, B is in A's ``pre_dependencies`` and is applied before A;
- if A is incompatible with B, B is in A's ``skip_dependencies`` and must not be in the graph;
- if several modifications imply B, B is applied only once (per alchemical group);
- modifications are applied in topological order;
- a modification name may carry an alchemical group suffix (``Name:group``).

Fake modifications are used so these tests need only OpenMM.
"""

import networkx as nx
import pytest

from fes_ml.alchemical.alchemist import Alchemist
from fes_ml.alchemical.modifications.base_modification import BaseModification, BaseModificationFactory, ModificationName, Phase


@pytest.fixture
def registry():
    """Snapshot and restore the class-level factory registry around each test."""
    saved = dict(Alchemist._modification_factories)
    yield
    Alchemist._modification_factories.clear()
    Alchemist._modification_factories.update(saved)


@pytest.fixture
def make_mod(registry):
    """Create and register a fake modification that records its application."""
    calls = []

    def _make(name, pre=None, post=None, skip=None, excludes=None, phase=Phase.PARAMETERS):
        def apply(self, system, *args, **kwargs):
            calls.append(
                (
                    self.modification_name,
                    kwargs.get("lambda_value"),
                    {k: v for k, v in kwargs.items() if k.startswith("opt_")},
                    kwargs.get("alchemical_atoms"),
                )
            )
            return system

        cls = type(
            f"Fake{name}",
            (BaseModification,),
            {
                "NAME": name,
                "pre_dependencies": pre,
                "post_dependencies": post,
                "skip_dependencies": skip,
                "excludes": excludes,
                "phase": phase,
                "apply": apply,
            },
        )

        class _Factory(BaseModificationFactory):
            def create_modification(self, *args, **kwargs):
                return cls(*args, **kwargs)

        Alchemist.register_modification_factory(name, _Factory())
        return cls

    _make.calls = calls
    return _make


def _order(graph):
    return list(nx.topological_sort(graph))


# --------------------------------------------------------------------------- #
# Graph construction
# --------------------------------------------------------------------------- #
def test_dependencies_are_expanded_and_ordered(make_mod):
    make_mod("Pre")
    make_mod("Post")
    make_mod("A", pre=["Pre"], post=["Post"])

    graph = Alchemist().create_alchemical_graph({"A": 0.5})

    assert set(graph.nodes) == {"A:default", "Pre:default", "Post:default"}
    order = _order(graph)
    assert order.index("Pre:default") < order.index("A:default") < order.index("Post:default")


def test_scheduled_modifications_carry_lambda_and_dependencies_do_not(make_mod):
    make_mod("Pre")
    make_mod("A", pre=["Pre"])

    graph = Alchemist().create_alchemical_graph({"A": 0.25})

    assert graph.nodes["A:default"]["lambda_value"] == 0.25
    assert graph.nodes["Pre:default"]["lambda_value"] is None


def test_alchemical_group_is_propagated_to_dependencies(make_mod):
    make_mod("Pre")
    make_mod("A", pre=["Pre"])
    kwargs = {"Pre:ligand": {"alchemical_atoms": [0, 1]}, "Pre:host": {"alchemical_atoms": [5, 6]}}

    graph = Alchemist().create_alchemical_graph({"A:ligand": 1.0, "A:host": 0.0}, modifications_kwargs=kwargs)

    assert set(graph.nodes) == {"A:ligand", "A:host", "Pre:ligand", "Pre:host"}
    assert ("Pre:ligand", "A:ligand") in graph.edges
    assert ("Pre:host", "A:host") in graph.edges


def test_identical_dependencies_across_groups_are_merged(make_mod):
    """Without per-group atoms, both groups act on the same atoms, so the dependency runs once."""
    make_mod("Pre")
    make_mod("A", pre=["Pre"])

    graph = Alchemist().create_alchemical_graph({"A:ligand": 1.0, "A:host": 0.0})

    assert len([n for n in graph.nodes if n.startswith("Pre:")]) == 1


def test_merged_dependency_still_runs_before_every_dependant(make_mod):
    make_mod("Pre")
    make_mod("A", pre=["Pre"])

    graph = Alchemist().create_alchemical_graph({"A:ligand": 1.0, "A:host": 0.0})

    (kept,) = [n for n in graph.nodes if n.startswith("Pre:")]
    assert {(kept, "A:ligand"), (kept, "A:host")} <= set(graph.edges)


def test_shared_dependency_is_applied_once_per_group(make_mod):
    make_mod("Post")
    make_mod("A", post=["Post"])
    make_mod("B", post=["Post"])

    graph = Alchemist().create_alchemical_graph({"A": 1.0, "B": 1.0})

    assert [n for n in graph.nodes if n.startswith("Post")] == ["Post:default"]
    assert {("A:default", "Post:default"), ("B:default", "Post:default")} <= set(graph.edges)


def test_transitive_dependencies(make_mod):
    make_mod("Base")
    make_mod("Mid", pre=["Base"])
    make_mod("Top", pre=["Mid"])

    order = _order(Alchemist().create_alchemical_graph({"Top": 1.0}))

    assert order == ["Base:default", "Mid:default", "Top:default"]


def test_unknown_modification_raises(registry):
    with pytest.raises(ValueError):
        Alchemist().create_alchemical_graph({"DoesNotExist": 1.0})


def test_unknown_dependency_raises(make_mod):
    make_mod("A", pre=["Missing"])
    with pytest.raises(ValueError):
        Alchemist().create_alchemical_graph({"A": 1.0})


def test_skip_dependency_is_removed_from_graph(make_mod):
    make_mod("Unwanted")
    make_mod("Base", post=["Unwanted"])
    make_mod("A", pre=["Base"], skip=["Unwanted"])

    graph = Alchemist().create_alchemical_graph({"A": 1.0})

    assert "Unwanted:default" not in graph.nodes
    assert {"A:default", "Base:default"} <= set(graph.nodes)


def test_real_mlcorrection_graph(registry):
    graph = Alchemist().create_alchemical_graph({"MLCorrection": 1.0})

    assert "IntraMolecularBondedRemoval:default" not in graph.nodes
    assert {"MLCorrection:default", "MLPotential:default", "IntraMolecularNonBondedForces:default"} <= set(graph.nodes)


def test_partial_overlap_of_alchemical_atoms_raises(make_mod):
    make_mod("Post")
    make_mod("A", post=["Post"])

    kwargs = {"Post:g1": {"alchemical_atoms": [0, 1, 2]}, "Post:g2": {"alchemical_atoms": [2, 3]}}
    with pytest.raises(ValueError, match="[Pp]artial overlap"):
        Alchemist().create_alchemical_graph({"A:g1": 1.0, "A:g2": 1.0}, modifications_kwargs=kwargs)


def test_caller_modifications_kwargs_are_not_mutated(make_mod):
    make_mod("A")
    kwargs = {"A": {"opt_x": 1}}

    Alchemist().create_alchemical_graph({"A": 1.0}, modifications_kwargs=kwargs)

    assert kwargs == {"A": {"opt_x": 1}}


@pytest.mark.parametrize("as_additional", [False, True])
def test_kwargs_for_both_short_and_full_name_are_rejected(make_mod, as_additional):
    make_mod("A")
    kwargs = {"A": {"opt_x": 1}, "A:default": {"opt_x": 2}}
    schedule, additional = ({}, ["A"]) if as_additional else ({"A": 1.0}, None)

    with pytest.raises(ValueError, match="both 'A' and 'A:default'"):
        Alchemist().create_alchemical_graph(schedule, additional_modifications=additional, modifications_kwargs=kwargs)


# --------------------------------------------------------------------------- #
# Application
# --------------------------------------------------------------------------- #
def test_apply_modifications_order_lambda_and_kwargs(make_mod):
    make_mod("Pre")
    make_mod("Post")
    make_mod("A", pre=["Pre"], post=["Post"])

    alchemist = Alchemist()
    alchemist.create_alchemical_graph({"A:g": 0.3})
    alchemist.apply_modifications(
        system=object(),
        alchemical_atoms=[0],
        modifications_kwargs={"A:g": {"opt_a": 1}, "Post": {"opt_post": 2}},
    )

    calls = make_mod.calls
    assert [c[0] for c in calls] == ["Pre:g", "A:g", "Post:g"]
    assert calls[1][1] == 0.3
    assert calls[0][1] is None and calls[2][1] is None
    # Per-instance kwargs are routed by instance name, with fallback to the base name.
    assert calls[1][2] == {"opt_a": 1}
    assert calls[2][2] == {"opt_post": 2}
    assert calls[0][2] == {}


# --------------------------------------------------------------------------- #
# BaseModification
# --------------------------------------------------------------------------- #
def test_modification_must_define_name():
    with pytest.raises(NotImplementedError):
        type("NoName", (BaseModification,), {"apply": lambda self, *a, **k: None})


def test_alchemical_group_property(make_mod):
    cls = make_mod("A")
    assert cls(modification_name="A:host").alchemical_group == "host"


def test_modification_name_defaults_to_class_name(make_mod):
    cls = make_mod("A")
    assert cls().modification_name == "A"


def test_alchemist_repr_is_a_string(registry):
    assert isinstance(repr(Alchemist()), str)


# --------------------------------------------------------------------------- #
# Names, exclusions, atoms and phases
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(("raw", "base", "group"), [("A", "A", "default"), ("A:host", "A", "host")])
def test_modification_name_parts(raw, base, group):
    name = ModificationName(raw)
    assert (name, name.base, name.group) == (f"{base}:{group}", base, group)
    assert ModificationName(base, group) == name


@pytest.mark.parametrize("raw", ["", ":g", "A:b:c"])
def test_invalid_modification_names_raise(raw):
    with pytest.raises(ValueError):
        ModificationName(raw)


def test_excludes_removes_dependency_only_in_its_own_group(make_mod):
    make_mod("Unwanted")
    make_mod("Base", post=["Unwanted"])
    make_mod("A", pre=["Base"], excludes=["Unwanted"])
    make_mod("B", pre=["Base"])
    kwargs = {"A:g1": {"alchemical_atoms": [0]}, "B:g2": {"alchemical_atoms": [1]}}

    graph = Alchemist().create_alchemical_graph({"A:g1": 1.0, "B:g2": 1.0}, modifications_kwargs=kwargs)

    assert "Unwanted:g1" not in graph.nodes
    assert "Unwanted:g2" in graph.nodes


def test_requesting_an_excluded_modification_raises(make_mod):
    make_mod("Unwanted")
    make_mod("A", excludes=["Unwanted"])

    with pytest.raises(ValueError, match="excluded"):
        Alchemist().create_alchemical_graph({"A": 1.0, "Unwanted": 1.0})


def test_dependencies_inherit_group_atoms_and_apply_receives_them(make_mod):
    """B34: per-group alchemical_atoms in modifications_kwargs used to collide with the global ones."""
    make_mod("Pre")
    make_mod("A", pre=["Pre"])
    kwargs = {"A:l1": {"alchemical_atoms": [1, 2]}, "A:l2": {"alchemical_atoms": [5]}}

    alchemist = Alchemist()
    alchemist.create_alchemical_graph({"A:l1": 1.0, "A:l2": 0.5}, modifications_kwargs=kwargs)
    alchemist.apply_modifications(object(), [0, 1, 2, 3, 4, 5], kwargs)

    atoms = {call[0]: call[3] for call in make_mod.calls}
    assert atoms == {"Pre:l1": [1, 2], "A:l1": [1, 2], "Pre:l2": [5], "A:l2": [5]}


def test_modifications_without_own_atoms_use_the_global_atoms(make_mod):
    make_mod("A")
    alchemist = Alchemist()
    alchemist.create_alchemical_graph({"A": 1.0})
    alchemist.apply_modifications(object(), [3, 4], {})

    assert make_mod.calls[0][3] == [3, 4]


def test_dependency_required_with_different_atoms_in_one_group_raises(make_mod):
    make_mod("Pre")
    make_mod("A", pre=["Pre"])
    make_mod("B", pre=["Pre"])
    kwargs = {"A:g": {"alchemical_atoms": [0]}, "B:g": {"alchemical_atoms": [1]}}

    with pytest.raises(ValueError, match="different alchemical atoms"):
        Alchemist().create_alchemical_graph({"A:g": 1.0, "B:g": 1.0}, modifications_kwargs=kwargs)


@pytest.mark.parametrize("schedule", [{"Late": 1.0, "Early": 1.0}, {"Early": 1.0, "Late": 1.0}])
def test_phase_orders_independent_modifications(make_mod, schedule):
    make_mod("Early", phase=Phase.PREPARE)
    make_mod("Late", phase=Phase.CLEANUP)

    alchemist = Alchemist()
    alchemist.create_alchemical_graph(schedule)

    assert alchemist.application_order() == ["Early:default", "Late:default"]


def test_dependencies_take_precedence_over_phase(make_mod):
    make_mod("Cleanup", phase=Phase.CLEANUP)
    make_mod("A", pre=["Cleanup"], phase=Phase.PREPARE)

    alchemist = Alchemist()
    alchemist.create_alchemical_graph({"A": 1.0})

    assert alchemist.application_order() == ["Cleanup:default", "A:default"]


def test_same_phase_is_ordered_by_name(make_mod):
    make_mod("A")
    make_mod("B")

    for schedule in ({"A": 1.0, "B": 1.0}, {"B": 1.0, "A": 1.0}):
        alchemist = Alchemist()
        alchemist.create_alchemical_graph(schedule)
        assert alchemist.application_order() == ["A:default", "B:default"]


def test_dependency_lists_are_not_shared_between_classes(make_mod):
    """B26: add_pre_dependency used to mutate a list shared with other classes."""
    make_mod("Pre")
    a = make_mod("A", pre=["Pre"])
    b = make_mod("B", pre=["Pre"])

    a.add_pre_dependency("Extra")

    assert a.pre_dependencies == ("Pre", "Extra")
    assert b.pre_dependencies == ("Pre",)
    assert BaseModification.pre_dependencies == ()


def test_builtin_modifications_follow_the_phases(registry):
    """With the real modifications, the order no longer depends on the schedule's key order."""
    orders = set()
    for schedule in (
        {"LJSoftCore": 1.0, "ChargeScaling": 1.0, "MLInterpolation": 1.0},
        {"MLInterpolation": 1.0, "ChargeScaling": 1.0, "LJSoftCore": 1.0},
    ):
        alchemist = Alchemist()
        alchemist.create_alchemical_graph(schedule)
        order = alchemist.application_order()
        phases = [alchemist.graph.nodes[n]["phase"] for n in order]
        assert phases == sorted(phases)
        orders.add(tuple(order))
    assert len(orders) == 1


# --------------------------------------------------------------------------- #
# Declared alchemical groups
# --------------------------------------------------------------------------- #
def test_declared_groups_give_atoms_to_modifications_and_dependencies(make_mod):
    make_mod("Pre")
    make_mod("A", pre=["Pre"])

    alchemist = Alchemist()
    alchemist.create_alchemical_graph({"A:l1": 1.0, "A:l2": 0.5}, alchemical_groups={"l1": [1, 2], "l2": [5]})
    alchemist.apply_modifications(object(), [1, 2, 5], {})

    assert {call[0]: call[3] for call in make_mod.calls} == {"Pre:l1": [1, 2], "A:l1": [1, 2], "Pre:l2": [5], "A:l2": [5]}


def test_undeclared_group_raises(make_mod):
    make_mod("A")
    with pytest.raises(ValueError, match="'ligand2' .* not declared"):
        Alchemist().create_alchemical_graph({"A:ligand1": 1.0, "A:ligand2": 1.0}, alchemical_groups={"ligand1": [0]})


def test_a_list_of_atoms_is_the_default_group(make_mod):
    make_mod("A")
    alchemist = Alchemist()
    alchemist.create_alchemical_graph({"A": 1.0}, alchemical_groups=[3, 4])
    alchemist.apply_modifications(object(), [3, 4, 9], {})

    assert make_mod.calls[0][3] == [3, 4]


@pytest.mark.parametrize(
    ("groups", "match"),
    [
        ({"a": [0, 1], "b": [1, 2]}, "partly overlap"),
        ({"a": []}, "no atoms"),
        ({"a": [0, 0]}, "more than once"),
        ({"a:b": [0]}, "Invalid"),
    ],
)
def test_invalid_groups_raise(make_mod, groups, match):
    make_mod("A")
    with pytest.raises(ValueError, match=match):
        Alchemist().create_alchemical_graph({"A:a": 1.0}, alchemical_groups=groups)


def test_same_kind_on_identical_groups_raises(make_mod):
    """Two groups may share atoms only if they are used by different kinds of modification."""
    make_mod("A")
    make_mod("B")
    groups = {"x": [0, 1], "y": [0, 1]}

    Alchemist().create_alchemical_graph({"A:x": 1.0, "B:y": 1.0}, alchemical_groups=groups)
    with pytest.raises(ValueError, match="same atoms"):
        Alchemist().create_alchemical_graph({"A:x": 1.0, "A:y": 1.0}, alchemical_groups=groups)


def test_per_modification_atoms_must_match_the_declared_group(make_mod):
    make_mod("A")
    with pytest.raises(ValueError, match="differ from the atoms of alchemical group"):
        Alchemist().create_alchemical_graph(
            {"A:g": 1.0}, modifications_kwargs={"A:g": {"alchemical_atoms": [7]}}, alchemical_groups={"g": [0, 1]}
        )


def test_context_lists_every_modification_with_its_group(make_mod):
    seen = {}
    cls = make_mod("A")
    original = cls.apply

    def apply(self, system, *args, **kwargs):
        seen[self.modification_name] = {g: (m.lambda_value, m.alchemical_atoms) for g, m in self.alchemical_context.of_kind("A").items()}
        return original(self, system, *args, **kwargs)

    cls.apply = apply
    alchemist = Alchemist()
    alchemist.create_alchemical_graph({"A:l1": 0.2, "A:l2": 0.7}, alchemical_groups={"l1": [0], "l2": [1, 2]})
    alchemist.apply_modifications(object(), [0, 1, 2], {})

    expected = {"l1": (0.2, (0,)), "l2": (0.7, (1, 2))}
    assert seen == {"A:l1": expected, "A:l2": expected}


# --------------------------------------------------------------------------- #
# Lambda values and arguments (B17, B28)
# --------------------------------------------------------------------------- #
def test_dependency_that_needs_a_lambda_raises_a_clear_error(make_mod):
    """B17: a modification that needs a lambda used to fail inside apply() with a TypeError."""
    needs = make_mod("Needs")
    needs.requires_lambda = True
    make_mod("A", pre=["Needs"])

    alchemist = Alchemist()
    alchemist.create_alchemical_graph({"A": 0.5})
    with pytest.raises(ValueError, match="'Needs:default' needs a lambda value"):
        alchemist.apply_modifications(object(), [0], {})
    assert make_mod.calls == []  # checked before anything is applied


def test_builtin_modifications_that_need_a_lambda(registry):
    from fes_ml.alchemical.modifications.charge_scaling import ChargeScalingModification
    from fes_ml.alchemical.modifications.intramolecular import IntraMolecularNonBondedForcesModification
    from fes_ml.alchemical.modifications.lj_softcore import LJSoftCoreModification

    assert LJSoftCoreModification.requires_lambda and ChargeScalingModification.requires_lambda
    assert not IntraMolecularNonBondedForcesModification.requires_lambda


def test_extra_positional_arguments_are_rejected(make_mod):
    """B28: extra positional arguments filled apply()'s alchemical_atoms slot ("multiple values")."""
    make_mod("A")
    alchemist = Alchemist()
    alchemist.create_alchemical_graph({"A": 0.5})
    with pytest.raises(TypeError, match="keyword arguments"):
        alchemist.apply_modifications(object(), [0], {}, "extra")


def test_registering_a_class_factory_class_or_instance(registry):
    """R5: the registry takes a modification class directly; factories still work."""

    class Direct(BaseModification):
        NAME = "Direct"

        def apply(self, system, *args, **kwargs):
            return system

    class DirectFactory(BaseModificationFactory):
        def create_modification(self, *args, **kwargs):
            return Direct(*args, **kwargs)

    for name, registered in (("ByClass", Direct), ("ByFactoryClass", DirectFactory), ("ByFactory", DirectFactory())):
        Alchemist.register_modification(name, registered)
        alchemist = Alchemist()
        alchemist.create_alchemical_graph({f"{name}:g": 0.5})
        assert isinstance(alchemist.graph.nodes[f"{name}:g"]["modification"], Direct)
    with pytest.raises(TypeError, match="Cannot register"):
        Alchemist.register_modification("Bad", object())
