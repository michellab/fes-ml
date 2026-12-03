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
from fes_ml.alchemical.modifications.base_modification import BaseModification, BaseModificationFactory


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

    def _make(name, pre=None, post=None, skip=None):
        def apply(self, system, *args, **kwargs):
            calls.append((self.modification_name, kwargs.get("lambda_value"), {k: v for k, v in kwargs.items() if k.startswith("opt_")}))
            return system

        cls = type(
            f"Fake{name}",
            (BaseModification,),
            {"NAME": name, "pre_dependencies": pre, "post_dependencies": post, "skip_dependencies": skip, "apply": apply},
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


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="B32: merging duplicate dependencies drops the ordering edge of the removed copy")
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


@pytest.mark.xfail(strict=True, raises=nx.NetworkXError, reason="B1: skip_dependencies removes the bare name, but nodes are named 'Name:group'")
def test_skip_dependency_is_removed_from_graph(make_mod):
    make_mod("Unwanted")
    make_mod("Base", post=["Unwanted"])
    make_mod("A", pre=["Base"], skip=["Unwanted"])

    graph = Alchemist().create_alchemical_graph({"A": 1.0})

    assert "Unwanted:default" not in graph.nodes
    assert {"A:default", "Base:default"} <= set(graph.nodes)


@pytest.mark.xfail(strict=True, raises=nx.NetworkXError, reason="B1: MLCorrection skips IntraMolecularBondedRemoval by bare name")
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


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="B16: create_alchemical_graph mutates the caller's modifications_kwargs")
def test_caller_modifications_kwargs_are_not_mutated(make_mod):
    make_mod("A")
    kwargs = {"A": {"opt_x": 1}}

    Alchemist().create_alchemical_graph({"A": 1.0}, modifications_kwargs=kwargs)

    assert kwargs == {"A": {"opt_x": 1}}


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


@pytest.mark.xfail(strict=True, raises=AttributeError, reason="B24: modification_name=None crashes before falling back to NAME")
def test_modification_name_defaults_to_class_name(make_mod):
    cls = make_mod("A")
    assert cls().modification_name == "A"


@pytest.mark.xfail(strict=True, raises=TypeError, reason="B25: Alchemist.__repr__ returns a dict")
def test_alchemist_repr_is_a_string(registry):
    assert isinstance(repr(Alchemist()), str)
