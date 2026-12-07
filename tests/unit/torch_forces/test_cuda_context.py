"""
Unit tests for finding the CUDA driver functions in the GOT of OpenMM's CUDA plugin.

The reference is binutils' readelf on the same file.
"""

import os
import re
import shutil
import subprocess

import openmm
import pytest

from fes_ml.torch_forces import cuda as _cuda_context

NAMES = ("cuCtxCreate_v2", "cuCtxDestroy_v2")


def _plugin():
    path = os.path.join(openmm.version.openmm_library_path, "plugins", "libOpenMMCUDA.so")
    if not os.path.exists(path):
        pytest.skip("OpenMM has no CUDA plugin here")
    return path


@pytest.mark.skipif(shutil.which("readelf") is None, reason="needs readelf")
def test_got_slots_match_readelf():
    path = _plugin()
    output = subprocess.run(["readelf", "-rW", path], capture_output=True, text=True, check=True).stdout
    expected = {}
    for line in output.splitlines():
        match = re.match(r"\s*([0-9a-f]+)\s+[0-9a-f]+\s+R_X86_64_(GLOB_DAT|JUMP_SLOT)\s+[0-9a-f]+\s+(\S+?)(@\S+)?\s+\+", line)
        if match and match.group(3) in NAMES:
            expected[match.group(3)] = int(match.group(1), 16)
    assert set(expected) == set(NAMES)
    assert _cuda_context._got_slots(path, NAMES) == expected


def test_first_load_address():
    assert _cuda_context._first_load_address(_plugin()) == 0


def test_environment_variable(monkeypatch):
    monkeypatch.setenv(_cuda_context.ENVIRONMENT_VARIABLE, "1")
    assert _cuda_context.enabled_by_environment()
    monkeypatch.setenv(_cuda_context.ENVIRONMENT_VARIABLE, "0")
    assert not _cuda_context.enabled_by_environment()
