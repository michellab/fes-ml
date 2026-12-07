"""Fixtures shared by the integration tests."""

import pytest

DYNAMICS_PME = {
    "cutoff_type": "pme",
    "cutoff": "10A",
    "constraint": "none",
    "timestep": "1fs",
    "temperature": "298.15K",
    "integrator": "langevin_middle",
    "perturbable_constraint": "none",
    "map": {"use_dispersion_correction": False},
}


@pytest.fixture
def dynamics_pme(sire_platform):
    """Sire PME settings (dispersion correction off) on the platform Sire should use here."""
    return {**DYNAMICS_PME, "platform": sire_platform}


@pytest.fixture(params=["openmm", pytest.param("sire", marks=pytest.mark.requires_sire)])
def build(request, sire_platform):
    """Builds states with the openmm strategy, and with the sire strategy when Sire is installed."""
    from .helpers import Builder

    return Builder(request.param, sire_platform)
