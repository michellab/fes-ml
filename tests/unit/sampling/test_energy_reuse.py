"""
Unit tests for reusing the torch force energies across windows that share a Context.

The reference is the energy of each window evaluated in full, one by one.
"""

from types import SimpleNamespace

import openmm as mm
import openmm.unit as unit
import pytest

pytest.importorskip("torch")
pytest.importorskip("emle.models")
pytest.importorskip("openmmtorch")

from fes_ml.alchemical.modifications.emle_potential import EMLEPotentialModification  # noqa: E402
from fes_ml.sampling import SharedContext, reduced_potentials  # noqa: E402

from ..torch_forces.test_emle_force import ML, POSITIONS_NM, _system  # noqa: E402

KT = 2.494 * unit.kilojoule_per_mole
WINDOWS = [0.0, 0.2, 0.5, 0.8, 1.0]


def _shared(force_group=None):
    system, topology = _system()
    EMLEPotentialModification().apply(system, ML, 1.0, topology=topology, device="cpu", pme_cutoff=8.0, forceGroup=force_group)
    context = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
    context.setPositions(POSITIONS_NM * unit.nanometer)
    shared = SharedContext(context)
    states = [SimpleNamespace(context=context, shared=shared, parameters={"lambda_emle": lam}) for lam in WINDOWS]
    shared.active = states[-1]
    return shared, states


def _one_by_one(context):
    energies = []
    for lam in WINDOWS:
        context.setParameter("lambda_emle", lam)
        energies.append(context.getState(getEnergy=True).getPotentialEnergy() / KT)
    return energies


def test_reused_energies_match_window_by_window():
    shared, states = _shared()
    assert shared.reuse is not None and shared.reuse.parameters == ("lambda_emle",)
    box = shared.context.getState().getPeriodicBoxVectors()
    energies = reduced_potentials(states, POSITIONS_NM * unit.nanometer, box, KT)
    reference = _one_by_one(shared.context)
    assert energies == pytest.approx(reference, rel=1e-9, abs=1e-9)
    assert len(set(round(e, 6) for e in energies)) == len(WINDOWS)  # the windows differ
    assert shared.context.getParameter("lambda_emle") == 1.0  # the active window is restored


def test_no_reuse_when_the_torch_force_shares_a_group():
    shared, _ = _shared(force_group=0)
    assert shared.reuse is None
