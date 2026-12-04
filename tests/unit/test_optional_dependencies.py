"""
fes-ml without its optional dependencies (Phase 2).

Each test runs Python in a subprocess where Sire, OpenFF, EMLE and the ML packages cannot be
imported, as in a core install (OpenMM, NumPy, networkx).
"""

import subprocess
import sys
import textwrap

BLOCK = """
import importlib.abc, sys
BLOCKED = ("sire", "openff", "emle", "openmmml", "openmmtorch", "torch", "torchani", "matplotlib")
class _Block(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in BLOCKED:
            raise ImportError(f"No module named {name!r} (blocked)", name=name)
        return None
sys.meta_path.insert(0, _Block())
"""


def _run(code: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-c", BLOCK + textwrap.dedent(code)], capture_output=True, text=True, timeout=300)


def test_import_and_decouple_with_core_dependencies_only():
    result = _run(
        """
        import openmm as mm
        import fes_ml
        from fes_ml import FES, MTS
        from fes_ml.alchemical import Alchemist

        system = mm.System()
        nb = mm.NonbondedForce()
        for charge in (0.5, -0.5, 0.2):
            system.addParticle(12.0)
            nb.addParticle(charge, 0.3, 0.5)
        system.addForce(nb)
        alchemist = Alchemist()
        alchemist.create_alchemical_graph({"LJSoftCore": 0.5, "ChargeScaling": 0.5})
        alchemist.apply_modifications(system, [0], {})
        names = sorted(system.getForce(i).getName() for i in range(system.getNumForces()))
        assert "LJSoftCore:default" in names, names
        assert not any(m.split(".")[0] in ("sire", "openff", "emle", "torch") for m in sys.modules), "optional module imported"
        print("ok")
        """
    )
    assert result.returncode == 0, result.stderr[-3000:]
    assert result.stdout.strip().endswith("ok")


def test_strategy_without_its_dependency_says_what_to_install():
    result = _run(
        """
        from fes_ml.alchemical import alchemical_factory
        for name in ("sire", "openff"):
            try:
                alchemical_factory.get_strategy(name)
            except ImportError as error:
                print(name, "|", error)
        """
    )
    assert result.returncode == 0, result.stderr[-3000:]
    lines = dict(line.split(" | ", 1) for line in result.stdout.strip().splitlines())
    assert "The 'sire' strategy requires 'sire'" in lines["sire"] and "fes-ml[sire]" in lines["sire"]
    assert "The 'openff' strategy requires 'openff'" in lines["openff"]
