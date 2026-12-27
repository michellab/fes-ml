"""The dispersion parameters of the MM atoms for ``vdw="contmie"``, by residue name and by atom."""

import numpy as np
import openmm as mm
import openmm.app as app
import pytest

pytest.importorskip("torch")
emle_models = pytest.importorskip("emle.models")
if not hasattr(emle_models, "ContMieXDM"):
    pytest.skip("this emle-engine has no ContMieXDM", allow_module_level=True)

from fes_ml.alchemical.modifications.emle_potential import _contmie

WATER = ([5.0, 1.0, 1.0], [30.0, 0.5, 0.5])


class Model:
    """In place of the TensorNet model."""

    constants = {"wall_a": 1.04}


class Recorder:
    """In place of ContMieXDM: keeps the parameters it is given."""

    def __init__(self, tensornet, z, qm_parent, qm_sigma, qm_epsilon, mm_parent, alpha, c6, *args, **kwargs):
        self.mm_parent, self.alpha, self.c6 = list(mm_parent), np.array(alpha), np.array(c6)

    @staticmethod
    def molecule_parameters(tensornet, z, xyz):
        """The values of a rigid water."""
        import torch

        return tuple(torch.tensor(v) for v in WATER)


@pytest.fixture
def system(monkeypatch):
    """A methane (ML), two residues LIG with another number of atoms, and a rigid water."""
    monkeypatch.setattr(emle_models, "ContMieXDM", Recorder)
    topology, chain = app.Topology(), None
    chain = topology.addChain()
    for name, symbols in (("ML", "CHHHH"), ("LIG", "OH"), ("LIG", "NHH"), ("HOH", "OHH")):
        residue = topology.addResidue(name, chain)
        atoms = [topology.addAtom(s, app.Element.getBySymbol(s), residue) for s in symbols]
        for hydrogen in atoms[1:]:
            topology.addBond(atoms[0], hydrogen)
    system, force = mm.System(), mm.NonbondedForce()
    for _ in topology.atoms():
        system.addParticle(1.0)
        force.addParticle(0.0, 0.3, 0.5)
    for i, j, d in ((10, 11, 0.09572), (10, 12, 0.09572), (11, 12, 0.15139)):
        system.addConstraint(i, j, d)
    return lambda values, **options: _contmie(Model, system, topology, force, list(range(5)), [6, 1, 1, 1, 1], 0, 12.0, values, None, **options)


def write(path, alpha, c6):
    """Write a parameter file, and return its path."""
    np.savez(path, alpha=alpha, c6=c6)
    return str(path)


def test_by_atom(system, tmp_path):
    """Residues with the same name get their own values; NaN gives the model's water."""
    alpha, c6 = np.arange(13.0), 10 + np.arange(13.0)
    alpha[10:] = c6[10:] = alpha[:5] = c6[:5] = np.nan
    result = system(write(tmp_path / "p.npz", alpha, c6))
    np.testing.assert_allclose(result.alpha, [5, 6, 7, 8, 9, *WATER[0]])
    np.testing.assert_allclose(result.c6, [15, 16, 17, 18, 19, *WATER[1]])
    assert result.mm_parent == [0, 0, 2, 2, 2, 5, 5, 5]


def test_water_of_the_file(system, tmp_path):
    """Values of the file go before those of the model for water."""
    result = system(write(tmp_path / "p.npz", np.arange(13.0), np.arange(13.0)))
    np.testing.assert_allclose(result.alpha[5:], [10, 11, 12])


def test_errors(system, tmp_path):
    """A wrong length, a missing array and an atom without values are errors."""
    with pytest.raises(ValueError, match="13 values"):
        system(write(tmp_path / "a.npz", np.ones(12), np.ones(12)))
    np.savez(tmp_path / "b.npz", alpha=np.ones(13))
    with pytest.raises(ValueError, match="alpha and c6"):
        system(str(tmp_path / "b.npz"))
    alpha = np.ones(13)
    alpha[8] = np.nan
    with pytest.raises(ValueError, match="LIG"):
        system(write(tmp_path / "c.npz", alpha, np.ones(13)))


def test_by_residue_needs_equal_residues(system):
    """By name, the second LIG has the wrong number of atoms."""
    with pytest.raises(ValueError, match="must have 3 values"):
        system({"LIG": {"alpha": [1.0, 2.0], "c6": [3.0, 4.0]}})


def test_array_of_the_force_field(system):
    """The array that the openff strategy gives."""
    result = system(np.stack([np.arange(13.0), 10 + np.arange(13.0)]))
    np.testing.assert_allclose(result.alpha, np.arange(5.0, 13.0))
    np.testing.assert_allclose(result.c6, np.arange(15.0, 23.0))


def test_wall_of_the_force_field(system, monkeypatch):
    """A third row has the amplitude of the wall; an atom without one gets that of the model."""
    given = {}

    class Wall(Recorder):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            given.clear()
            given.update(kwargs)

    monkeypatch.setattr(emle_models, "ContMieXDM", Wall)
    values = np.stack([np.arange(13.0), 10 + np.arange(13.0), np.full(13, np.nan)])
    system(values)
    assert "a" not in given
    values[2, [5, 7]] = 0.8, 0.9
    system(values)
    np.testing.assert_allclose(given["a"], [0.8, 1.04, 0.9, 1.04, 1.04, 1.04, 1.04, 1.04])


def test_all_parameters(system, tmp_path, monkeypatch):
    """A file with all parameters goes before the model and the force field."""
    if not hasattr(emle_models, "ThreeBodyDispersion"):
        pytest.skip("this emle-engine has no ThreeBodyDispersion")
    given = {}

    class All(Recorder):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            given.clear()
            given.update(kwargs)

    monkeypatch.setattr(emle_models, "ContMieXDM", All)
    values = dict(
        alpha=1 + np.arange(13.0), c6=10 + np.arange(13.0), ratio=2 + np.arange(13.0) / 10,
        wall=np.where(np.isin(np.arange(13), [5, 7, 10]), 0.8 + np.arange(13) / 100, np.nan),
        group=np.array([-1] * 5 + [0, 0, 1, 1, 1, -1, -1, -1]),
        n=9.4, damping=6.28, three_body_damping=2.7, three_body_cutoff=9.0, three_body_atoms=4,
    )
    path = tmp_path / "all.npz"
    np.savez(path, **values)
    result = system(None, parameters=str(path))
    np.testing.assert_allclose(result.alpha, values["alpha"][5:])
    np.testing.assert_allclose(given["qm_dispersion"], [values[k][:5] for k in ("alpha", "c6", "ratio")])
    np.testing.assert_allclose(given["mm_ratio"], values["ratio"][5:])
    np.testing.assert_allclose(given["a"], [0.85, 0.85, 0.87, 0.87, 0.87, 0.9, 0.9, 0.9])
    assert (given["n"], given["b"]) == (9.4, 6.28)
    assert type(given["three_body"]).__name__ == "ThreeBodyDispersion"
    np.savez(path, **{**values, "group": np.full(13, -1)})
    system(None, parameters=str(path))
    assert given["three_body"] is None
    del values["ratio"]
    np.savez(path, **values)
    with pytest.raises(ValueError, match="ratio"):
        system(None, parameters=str(path))
