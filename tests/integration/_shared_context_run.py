"""
Run in a subprocess by test_cuda_context.py: EMLE energy and forces on CUDA, as JSON on stdout.

Argument: "shared" to make OpenMM use the primary context first, "shared-serial" for the same with
the ML force and the MM forces one after the other (FES_ML_OVERLAP=0), or "own".
"""

import ctypes
import json
import os
import sys

import numpy as np
import openmm as mm
import openmm.unit as unit

from fes_ml import share_cuda_context
from fes_ml.torch_forces import cuda as _cuda_context

shared = sys.argv[1].startswith("shared")
if sys.argv[1] == "shared-serial":
    os.environ["FES_ML_OVERLAP"] = "0"
if shared:
    assert share_cuda_context()

import torch  # noqa: E402

from fes_ml.alchemical.modifications.emle_potential import EMLEPotentialModification  # noqa: E402
from fes_ml.torch_forces import force as _torch_force  # noqa: E402

calls = {"n": 0}
_call = _torch_force.PythonComputation.__call__


def _counted(self, state, positions):
    calls["n"] += 1
    return _call(self, state, positions)


_torch_force.PythonComputation.__call__ = _counted
from tests.unit.torch_forces.test_emle_force import ML, POSITIONS_NM, _system  # noqa: E402


def run(torch_force):
    system, topology = _system()
    EMLEPotentialModification().apply(system, ML, 1.0, topology=topology, device="cuda", pme_cutoff=8.0, torch_force=torch_force)
    context = mm.Context(system, mm.VerletIntegrator(0.0005), mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
    context.setPositions(POSITIONS_NM * unit.nanometer)
    context.getIntegrator().step(5)  # past the warmup, into the CUDA graph
    before = calls["n"]
    context.getIntegrator().step(20)
    python_calls = calls["n"] - before
    context.setPositions(POSITIONS_NM * unit.nanometer)
    state = context.getState(getEnergy=True, getForces=True)
    energy = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    forces = state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer)
    del context  # destroyed: the next Context must still work
    return energy, np.asarray(forces).tolist(), python_calls


results = {name: run(name) for name in ("torchscript", "compile")}
torch.zeros(1, device="cuda")
current = ctypes.c_void_p()
ctypes.CDLL("libcuda.so.1").cuCtxGetCurrent(ctypes.byref(current))
results["shared_contexts"] = _cuda_context.num_shared_contexts()
results["torch_uses_openmm_context"] = current.value in _cuda_context._state.primaries.values()
print("RESULT " + json.dumps(results))
