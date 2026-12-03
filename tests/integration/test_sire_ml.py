"""
ML/MM states of benzene in water, checked against openmm-ml.

Reference: ``openmmml.MLPotential.createMixedSystem(..., interpolate=True)`` applied to
the unmodified Sire system. Its energy at lambda_interpolate = L is

    E(L) = E_MM - E_MM(ligand internal) + L * E_ML + (1 - L) * E_MM(ligand internal)
         = E_MM + L * (E_ML - E_MM(ligand internal))

which is the definition of both MLInterpolation(L) and MLCorrection(L).
"""

import openmm.app as app
import networkx as nx
import pytest

from ..reference import oracle
from .helpers import alchemical_state, sire_base_system

pytestmark = [pytest.mark.slow, pytest.mark.requires_sire, pytest.mark.requires_ml]

MODEL = "ani2x"


def _reference(top, base, ligand, positions, box, lam, platform):
    from openmmml import MLPotential

    topology = app.AmberPrmtopFile(top).topology
    mixed = MLPotential(MODEL).createMixedSystem(topology, base, ligand, interpolate=True)
    return oracle.potential_energy(mixed, positions, platform, box, parameters={"lambda_interpolate": lam})


def _energy_and_reference(top, crd, ligand, schedule, lam, platform, dynamics):
    state = alchemical_state(top, crd, ligand, schedule, dynamics, modifications_kwargs={"MLPotential": {"name": MODEL}})
    positions = state.context.getState(getPositions=True).getPositions(asNumpy=True)
    box = state.context.getState().getPeriodicBoxVectors()
    energy = oracle.potential_energy(state.system, positions, platform, box)
    reference = _reference(top, sire_base_system(top, crd, dynamics), ligand, positions, box, lam, platform)
    return energy, reference


@pytest.mark.parametrize("lam", [0.0, 0.5, 1.0])
def test_ml_interpolation_matches_openmm_ml(in_tmp_path, benzene_water_files, energy_platform, dynamics_pme, lam):
    top, crd, ligand = benzene_water_files

    energy, reference = _energy_and_reference(top, crd, ligand, {"MLInterpolation": [lam]}, lam, energy_platform, dynamics_pme)

    assert energy == pytest.approx(reference, rel=1e-6, abs=1e-2)


@pytest.mark.xfail(strict=True, raises=nx.NetworkXError, reason="B1: MLCorrection fails to build its dependency graph")
@pytest.mark.parametrize("lam", [0.5, 1.0])
def test_ml_correction_matches_openmm_ml(in_tmp_path, benzene_water_files, energy_platform, dynamics_pme, lam):
    top, crd, ligand = benzene_water_files

    energy, reference = _energy_and_reference(top, crd, ligand, {"MLCorrection": [lam]}, lam, energy_platform, dynamics_pme)

    assert energy == pytest.approx(reference, rel=1e-6, abs=1e-2)


def test_ml_interpolation_at_zero_is_pure_mm(in_tmp_path, benzene_water_files, energy_platform, dynamics_pme):
    """Physical check that does not depend on openmm-ml: lambda = 0 is the original MM system."""
    top, crd, ligand = benzene_water_files
    state = alchemical_state(top, crd, ligand, {"MLInterpolation": [0.0]}, dynamics_pme, modifications_kwargs={"MLPotential": {"name": MODEL}})
    positions = state.context.getState(getPositions=True).getPositions(asNumpy=True)
    box = state.context.getState().getPeriodicBoxVectors()

    base = sire_base_system(top, crd, dynamics_pme)

    assert oracle.potential_energy(state.system, positions, energy_platform, box) == pytest.approx(
        oracle.potential_energy(base, positions, energy_platform, box), rel=1e-6, abs=1e-2
    )
