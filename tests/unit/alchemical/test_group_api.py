"""The Group API: alchemical groups that own their atoms and their modifications."""

import warnings

import pytest

import fes_ml.fes as fes_module
from fes_ml import FES, Group
from fes_ml.alchemical.groups import parse_atoms, schedule_from_groups

KNOWN = ["LJSoftCore", "ChargeScaling", "MLPotential", "MLInterpolation"]


def test_atoms_from_text_and_lists():
    assert parse_atoms("0-3, 7, 10-11", "g") == [0, 1, 2, 3, 7, 10, 11]
    assert Group("g", atoms=range(3)).atoms == [0, 1, 2]
    for atoms, message in (("3-1", "goes down"), ("0-3, 2", "more than once"), ("a", "not an atom index"), ([], "no atoms")):
        with pytest.raises(ValueError, match=message):
            Group("g", atoms=atoms)


def test_a_group_holds_its_modifications():
    ligand = Group("ligand", atoms="0-11").add("LJSoftCore", [1, 0.5, 0], alpha=0.5).add("MLPotential", name="ani2x")
    assert ligand.modifications == ["LJSoftCore", "MLPotential"]
    assert ligand.lambdas("LJSoftCore") == [1.0, 0.5, 0.0] and ligand.options("LJSoftCore") == {"alpha": 0.5}
    assert ligand.lambdas("MLPotential") is None
    assert repr(ligand) == "Group('ligand', 12 atoms, LJSoftCore, MLPotential)"


@pytest.mark.parametrize(
    ("build", "message"),
    [
        (lambda: Group("lig and", atoms=[0]), "Invalid group name"),
        (lambda: Group("lig-1", atoms=[0]), "Invalid group name"),
        (lambda: Group("g", atoms=[0]).add("LJSoftCore:other", [1.0]), "give the name only"),
        (lambda: Group("g", atoms=[0]).add("LJSoftCore", [1.0]).add("LJSoftCore", [0.0]), "has LJSoftCore already"),
        (lambda: Group("g", atoms=[0]).add("LJSoftCore", ["one"]), "one λ value"),
        (lambda: Group("g", atoms=[0]).add("LJSoftCore", []), "one λ value"),
    ],
)
def test_bad_groups_are_refused_where_they_are_made(build, message):
    with pytest.raises(ValueError, match=message):
        build()


def test_groups_give_the_schedule_atoms_and_options():
    ligand = Group("ligand", atoms=[0, 1]).add("LJSoftCore", [1.0, 0.0], alpha=0.5).add("MLPotential", name="ani2x")
    site = Group("site", atoms=[5]).add("ChargeScaling", [1.0, None])
    atoms, schedule, options = schedule_from_groups([ligand, site], known=KNOWN)
    assert atoms == {"ligand": [0, 1], "site": [5]}
    assert schedule == {"LJSoftCore:ligand": [1.0, 0.0], "ChargeScaling:site": [1.0, None]}
    assert options == {"LJSoftCore:ligand": {"alpha": 0.5}, "MLPotential:ligand": {"name": "ani2x"}}
    assert {key.group for key in schedule} == {"ligand", "site"}


@pytest.mark.parametrize(
    ("groups", "message"),
    [
        (lambda: [], "list of fes_ml.Group"),
        (lambda: [Group("a", [0]).add("LJSoftCore", [1.0]), Group("a", [1])], "same name"),
        (lambda: [Group("a", [0]).add("LJSoftCore", [1.0, 0.0]), Group("b", [1]).add("ChargeScaling", [1.0])], "different numbers"),
        (lambda: [Group("a", [0]).add("MLPotential", name="ani2x")], "No modification has λ values"),
        (lambda: [Group("a", [0]).add("LJSoftcore", [1.0])], "Did you mean 'LJSoftCore'"),
        (lambda: [Group("a", [0, 1]).add("LJSoftCore", [1.0]), Group("b", [1, 2]).add("ChargeScaling", [1.0])], "partly overlap"),
    ],
)
def test_bad_group_sets_are_refused(groups, message):
    with pytest.raises(ValueError, match=message):
        schedule_from_groups(groups(), known=KNOWN)


@pytest.fixture
def created(monkeypatch, tmp_path):
    """Call FES.create_alchemical_states with a stub strategy, and return what each window got."""
    calls = []

    def fake_create(strategy_name, *args, **kwargs):
        calls.append(kwargs)
        return object()

    monkeypatch.setattr(fes_module.alchemical_factory, "create_alchemical_state", fake_create)
    return FES(output_prefix=str(tmp_path / "fes"), restart=False), calls


def test_fes_builds_windows_from_groups(created):
    fes, calls = created
    ligand = Group("ligand", atoms=[0, 1]).add("LJSoftCore", [1.0, 0.0], alpha=0.5)
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        fes.create_alchemical_states(groups=[ligand])
    assert [call["lambda_schedule"] for call in calls] == [{"LJSoftCore:ligand": 1.0}, {"LJSoftCore:ligand": 0.0}]
    assert calls[0]["alchemical_atoms"] == {"ligand": [0, 1]}
    assert calls[0]["modifications_kwargs"] == {"LJSoftCore:ligand": {"alpha": 0.5}}


@pytest.mark.parametrize("removed", ["lambda_schedule", "alchemical_atoms", "modifications_kwargs", "emle_kwargs"])
def test_the_arguments_of_fes_ml_0_4_are_refused(created, removed):
    fes, calls = created
    with pytest.raises(TypeError, match=f"{removed}.*since fes-ml 1.0"):
        fes.create_alchemical_states(groups=[Group("a", [0]).add("LJSoftCore", [1.0])], **{removed: {}})
    with pytest.raises(TypeError, match="Give groups"):
        fes.create_alchemical_states({"LJSoftCore": [1.0, 0.0]}, [0, 1])  # the positional form of 0.4
    assert not calls


def test_presets_give_the_lambdas_of_common_transformations():
    ligand = Group("ligand", atoms="0-11").preset("decoupling", charge_windows=3, vdw_windows=3, options={"LJSoftCore": {"alpha": 0.5}})
    assert ligand.lambdas("ChargeScaling") == [1.0, 0.5, 0.0, 0.0, 0.0]
    assert ligand.lambdas("LJSoftCore") == [1.0, 1.0, 1.0, 0.5, 0.0]
    assert ligand.options("LJSoftCore") == {"alpha": 0.5}
    assert Group("g", [0]).preset("ml-interpolation", windows=3).lambdas("MLInterpolation") == [0.0, 0.5, 1.0]
    for build, message in (
        (lambda: Group("g", [0]).preset("anihilation"), "unknown preset"),
        (lambda: Group("g", [0]).preset("decoupling", windows=3), "unexpected keyword"),
        (lambda: Group("g", [0]).preset("decoupling", vdw_windows=1), "2 or more windows"),
        (lambda: Group("g", [0]).preset("decoupling", options={"MLPotential": {}}), "has no MLPotential"),
    ):
        with pytest.raises(ValueError, match=message):
            build()
