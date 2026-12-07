"""The top-level package: sharing PyTorch's CUDA context, on request or from the environment."""

import importlib

import fes_ml
from fes_ml.torch_forces import cuda


def test_share_cuda_context_asks_the_cuda_module(monkeypatch):
    calls = []
    monkeypatch.setattr(cuda, "share_primary_context", lambda: calls.append("shared") or True)
    assert fes_ml.share_cuda_context() is True
    assert calls == ["shared"]


def test_the_environment_variable_shares_the_context_on_import(monkeypatch):
    calls = []
    monkeypatch.setattr(cuda, "share_primary_context", lambda: calls.append("shared") or True)
    monkeypatch.setenv(cuda.ENVIRONMENT_VARIABLE, "0")
    importlib.reload(fes_ml)
    assert calls == []
    monkeypatch.setenv(cuda.ENVIRONMENT_VARIABLE, "Yes")
    importlib.reload(fes_ml)
    assert calls == ["shared"]
