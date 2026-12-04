"""Shared pytest configuration and fixtures for the fes-ml test suite."""

import importlib.util
import os
from pathlib import Path

import pytest

TESTS_DIR = Path(__file__).resolve().parent
REPO_DIR = TESTS_DIR.parent
TEST_DATA_DIR = TESTS_DIR / "test_data"
DATA_DIR = REPO_DIR / "data"

# Optional-dependency markers -> modules that must be importable.
_OPTIONAL_MARKERS = {
    "requires_sire": ["sire"],
    "requires_openff": ["openff.toolkit", "openff.interchange"],
    "requires_ml": ["openmmml", "openmmtorch", "torchani"],
    "requires_emle": ["emle", "sire"],
}


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except ModuleNotFoundError:
        return False


def pytest_configure(config):
    """Register the custom markers."""
    config.addinivalue_line("markers", "slow: slow test (builds full solvated systems)")
    config.addinivalue_line("markers", "gpu: needs a CUDA/OpenCL platform")
    for marker, modules in _OPTIONAL_MARKERS.items():
        config.addinivalue_line("markers", f"{marker}: needs {', '.join(modules)}")


def pytest_collection_modifyitems(config, items):
    """Skip tests whose optional dependencies are not installed."""
    for item in items:
        for marker, modules in _OPTIONAL_MARKERS.items():
            if item.get_closest_marker(marker) is None:
                continue
            missing = [m for m in modules if not _has_module(m)]
            if missing:
                item.add_marker(pytest.mark.skip(reason=f"missing optional dependency: {', '.join(missing)}"))


def _platform_names():
    import openmm as mm

    return [mm.Platform.getPlatform(i).getName() for i in range(mm.Platform.getNumPlatforms())]


@pytest.fixture(scope="session")
def reference_platform():
    """OpenMM's double-precision Reference platform, for small systems with tight tolerances."""
    import openmm as mm

    return mm.Platform.getPlatformByName("Reference")


@pytest.fixture(scope="session")
def energy_platform():
    """
    Platform used to evaluate energies of full systems, as ``(platform, properties)``.

    CUDA in double precision when available, else Reference. The CPU platform is
    avoided because it rejects fes-ml softcore systems (B31).
    """
    import openmm as mm

    if "CUDA" in _platform_names():
        return mm.Platform.getPlatformByName("CUDA"), {"Precision": "double"}
    return mm.Platform.getPlatformByName("Reference"), {}


@pytest.fixture(scope="session")
def sire_platform():
    """Platform name for Sire-built contexts: CUDA when available (CPU hits B31), else Reference."""
    return "CUDA" if "CUDA" in _platform_names() else "Reference"


@pytest.fixture(autouse=True)
def in_tmp_path(tmp_path, monkeypatch):
    """Run every test inside its own temporary directory: the strategies write tmp files to the CWD (B19)."""
    monkeypatch.chdir(tmp_path)
    return tmp_path


@pytest.fixture(scope="session")
def benzene_water_files():
    """Benzene (atoms 0-11, GAFF2) in a TIP3P box."""
    return (
        str(TEST_DATA_DIR / "benzene_gaff2_water.prm7"),
        str(TEST_DATA_DIR / "benzene_gaff2_water.rst7"),
        list(range(12)),
    )


@pytest.fixture(scope="session")
def benzene_gas_files():
    """Benzene (Sage) in vacuum."""
    return (
        str(DATA_DIR / "benzene" / "benzene_sage_gas.prm7"),
        str(DATA_DIR / "benzene" / "benzene_sage_gas.rst7"),
        list(range(12)),
    )


def pytest_report_header(config):
    """Show which optional stacks are available."""
    avail = {m: all(_has_module(x) for x in mods) for m, mods in _OPTIONAL_MARKERS.items()}
    return (
        "fes-ml optional stacks: "
        + ", ".join(f"{k.removeprefix('requires_')}={'yes' if v else 'no'}" for k, v in avail.items())
        + (f" | OPENMM_CPU_THREADS={os.environ.get('OPENMM_CPU_THREADS', 'default')}")
    )
