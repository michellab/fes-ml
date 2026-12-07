"""
OpenMM on the device's primary CUDA context, shared with PyTorch (fes_ml.share_cuda_context), and
fes-ml's kernel for PythonTorchForce, which then replays the CUDA graph from C++.

The reference is the same EMLE force in a process where OpenMM keeps its own context. Each run is a
subprocess, because sharing the context cannot be undone, and the process must also exit cleanly.
"""

import json
import os
import subprocess
import sys

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("openmmtorch")
pytest.importorskip("emle.models")

pytestmark = [pytest.mark.slow, pytest.mark.requires_emle]
NOISE = 5e-3  # kJ/mol: float32 on CUDA
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _run(mode):
    import torch

    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    environment = {key: value for key, value in os.environ.items() if key not in ("FES_ML_SHARED_CUDA_CONTEXT", "FES_ML_OVERLAP")}
    environment["PYTHONPATH"] = ROOT + os.pathsep + environment.get("PYTHONPATH", "")
    process = subprocess.run(
        [sys.executable, os.path.join(ROOT, "tests", "integration", "_shared_context_run.py"), mode],
        capture_output=True,
        text=True,
        env=environment,
        cwd=ROOT,
        timeout=1200,
    )
    assert process.returncode == 0, process.stderr[-3000:]
    line = [line for line in process.stdout.splitlines() if line.startswith("RESULT ")][-1]
    return json.loads(line[len("RESULT ") :])


def test_shared_context_gives_the_same_energies_and_forces():
    own, shared = _run("own"), _run("shared")
    assert own["shared_contexts"] == 0 and not own["torch_uses_openmm_context"]
    assert shared["shared_contexts"] == 2  # two Contexts, one after the other
    assert shared["torch_uses_openmm_context"]
    for backend in ("torchscript", "compile"):
        assert shared[backend][0] == pytest.approx(own[backend][0], abs=NOISE)
        assert np.allclose(shared[backend][1], own[backend][1], atol=0.05)
    # With a shared context, fes-ml's kernel replays the graph without calling Python
    assert own["compile"][2] == 20
    assert shared["compile"][2] == 0


def test_the_ml_force_gives_the_same_results_with_and_without_running_alongside_the_mm_forces():
    serial, overlapped = _run("shared-serial"), _run("shared")
    for results in (serial, overlapped):
        assert results["compile"][2] == 0  # replayed by fes-ml's kernel
    assert overlapped["compile"][0] == pytest.approx(serial["compile"][0], abs=NOISE)
    assert np.allclose(overlapped["compile"][1], serial["compile"][1], atol=0.05)
