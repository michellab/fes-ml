"""
Run a ``torch.nn.Module`` as an OpenMM force: openmm-torch's ``TorchForce`` or ``PythonTorchForce``.

The module takes the positions in nm, then the box vectors in nm if the System is periodic, then
one tensor per global parameter, and returns the energy in kJ/mol.

- ``TorchForce`` runs the module compiled with TorchScript, from C++, and can replay it from a
  CUDA graph. It is the fastest, but TorchScript is deprecated in PyTorch.
- ``PythonTorchForce`` calls the module from Python at each evaluation, so the module need not
  compile with TorchScript. It needs openmm-torch from GitHub (it is not in release 1.5.1). On
  CUDA, :class:`PythonComputation` replays the energy and forces from a CUDA graph.
- ``"compile"`` is ``PythonTorchForce`` with the module run through ``torch.compile``, which fuses
  its many small kernels: 2 to 4 times faster than ``TorchForce`` for the EMLE models. It needs a
  C compiler and the CUDA headers for Triton.

``"auto"`` uses ``"compile"`` if openmm-torch has ``PythonTorchForce``, and ``TorchForce`` if not.
A module that fails in ``torch.compile`` runs without it, with a warning.
"""

import logging
import warnings
from typing import Any, Dict, List, Sequence, Tuple

import openmm as _mm

from ..._optional import require

logger = logging.getLogger(__name__)

TORCH_FORCES = ("auto", "torchscript", "python", "compile")
# The default force group of fes-ml's torch forces. With a group of their own (OpenMM puts forces in
# group 0 by default), the energies of windows that share a Context can reuse them
TORCH_FORCE_GROUP = 1


def make_torch_force(
    module: Any,
    periodic: bool,
    parameters: Sequence[Tuple[str, float]],
    torch_force: str = "auto",
    cuda_graph: bool = True,
) -> _mm.Force:
    """
    An OpenMM force that runs ``module``.

    Parameters
    ----------
    module : torch.nn.Module
        The module, on the device it should run on.
    periodic : bool
        Whether the module takes the box vectors.
    parameters : sequence of (str, float)
        The global parameters the module takes, in order, with their default values.
    torch_force : str, optional, default="auto"
        "torchscript" (``TorchForce``), "python" (``PythonTorchForce``), "compile"
        (``PythonTorchForce`` with ``torch.compile``) or "auto".
    cuda_graph : bool, optional, default=True
        Replay the module from a CUDA graph on CUDA devices.
    """
    torch = require("TorchForce", "torch")
    openmmtorch = require("TorchForce", "openmmtorch")
    if torch_force not in TORCH_FORCES:
        raise ValueError(f"torch_force must be one of {TORCH_FORCES}, not {torch_force!r}.")
    on_cuda = _device(module).type == "cuda"
    has_python_force = hasattr(openmmtorch, "PythonTorchForce")
    if torch_force == "auto" and has_python_force:
        torch_force = "compile"

    if torch_force in ("auto", "torchscript"):
        force = openmmtorch.TorchForce(torch.jit.script(module))
        for name, default in parameters:
            force.addGlobalParameter(name, float(default))
        force.setProperty("useCUDAGraphs", "true" if cuda_graph and on_cuda else "false")
        force.setUsesPeriodicBoundaryConditions(periodic)
        return force

    if not has_python_force:
        raise ValueError(f"torch_force={torch_force!r} needs openmm-torch with PythonTorchForce (from GitHub, not release 1.5.1).")
    computation = PythonComputation(
        module, periodic, [name for name, _ in parameters], cuda_graph and on_cuda, compile=torch_force == "compile"
    )
    python_force = openmmtorch.PythonTorchForce(computation, {name: float(default) for name, default in parameters})
    python_force.setUsesPeriodicBoundaryConditions(periodic)
    return python_force


def _device(module: Any) -> Any:
    import torch

    # The first tensor only: listing all the tensors of a large model (ANI-2x is 8 networks) is slow
    for tensors in (module.buffers(), module.parameters()):
        for tensor in tensors:
            return tensor.device
    return torch.device("cpu")


class PythonComputation:
    """
    The computation of a ``PythonTorchForce``: energy and forces of a module, from Python.

    The box vectors and global parameters go to the device through one pinned host buffer, with no
    blocking copy. On CUDA, the first calls run the module as is, then one call captures the energy
    and forces in a CUDA graph, which later calls replay. With ``compile``, the module runs through
    ``torch.compile``, which fuses its small kernels. Positions on another device (OpenMM's
    minimiser can evaluate on the CPU) run the module as is. It pickles without the graph.
    """

    def __init__(self, module: Any, periodic: bool, parameters: List[str], cuda_graph: bool, warmup: int = 3, compile: bool = False) -> None:
        self.module = module
        self.periodic = periodic
        self.parameters = list(parameters)
        self.cuda_graph = cuda_graph
        self.warmup = warmup
        self.compile = compile
        self.device = _device(module)  # found once: a call runs at each step
        self._reset()

    def _reset(self) -> None:
        self._calls = 0
        self._graph: Any = None
        self._compiled: Any = None
        self._host: Any = None
        self._copied: Any = None
        self._inputs: List[Any] = []
        self._outputs: Tuple[Any, Any] = (None, None)

    def __getstate__(self) -> Dict[str, Any]:
        state = dict(self.__dict__)
        for key in ("_calls", "_graph", "_compiled", "_host", "_copied", "_inputs", "_outputs"):
            state.pop(key, None)
        return state

    def __setstate__(self, state: Dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._reset()

    def _energy_and_forces(self, inputs: List[Any], module: Any = None) -> Tuple[Any, Any]:
        import torch

        positions = inputs[0].detach().requires_grad_(True)
        energy = (self.module if module is None else module)(positions, *inputs[1:])
        (gradient,) = torch.autograd.grad(energy, positions)
        return energy.detach(), -gradient

    def _scalars(self, state: _mm.State, positions: Any) -> Any:
        """The box vectors and parameters, on the device of the positions, in one tensor."""
        import torch

        size = (9 if self.periodic else 0) + len(self.parameters)
        on_cuda = positions.is_cuda
        if self._host is None or self._host.dtype != positions.dtype or self._host.is_pinned() != on_cuda:
            self._host = torch.empty(size, dtype=positions.dtype, pin_memory=on_cuda)
            self._copied = None
        if self._copied is not None:
            self._copied.synchronize()  # the last copy from the buffer has finished
        host = self._host.numpy()
        if self.periodic:
            host[:9] = state.getPeriodicBoxVectors(asNumpy=True)._value.ravel()  # nm
        values = state.getParameters()
        for index, name in enumerate(self.parameters):
            host[size - len(self.parameters) + index] = values[name]
        scalars = self._host.to(positions.device, non_blocking=True)
        if on_cuda:
            self._copied = torch.cuda.Event()
            self._copied.record()
        return scalars

    def _split(self, positions: Any, scalars: Any) -> List[Any]:
        inputs = [positions]
        start = 0
        if self.periodic:
            inputs.append(scalars[:9].view(3, 3))
            start = 9
        inputs += [scalars[start + index] for index in range(len(self.parameters))]
        return inputs

    def __call__(self, state: _mm.State, positions: Any) -> Tuple[Any, Any]:
        import torch

        scalars = self._scalars(state, positions)
        if not self.cuda_graph or positions.device != self.device:
            return self._energy_and_forces(self._split(positions, scalars))
        if self.compile and self._compiled is None:
            _allow_recompiles()
            self._compiled = torch.compile(self.module, dynamic=False)
        self._calls += 1
        if self._graph is None and self._calls <= self.warmup:
            if self._compiled is not None:
                try:
                    return self._energy_and_forces(self._split(positions, scalars), self._compiled)
                except Exception as error:
                    warnings.warn(
                        f"torch.compile failed, so the model runs without it: {type(error).__name__}: {str(error)[:500]}", stacklevel=2
                    )
                    self.compile, self._compiled = False, None
            return self._energy_and_forces(self._split(positions, scalars))
        if self._graph is None:
            self._capture(positions, scalars)
        else:
            self._inputs[0].copy_(positions)
            self._inputs[1].copy_(scalars)
            self._graph.replay()
        energy, forces = self._outputs
        return energy.clone(), forces.clone()

    def _capture(self, positions: Any, scalars: Any) -> None:
        import torch

        self._inputs = [positions.detach().clone(), scalars.clone()]
        static = self._split(*self._inputs)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            self._energy_and_forces(static, self._compiled)  # warm the allocator on the capture stream
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(graph, pool=torch.cuda.graph_pool_handle()):
                self._outputs = self._energy_and_forces(static, self._compiled)
        except Exception as error:
            logger.info(f"No CUDA graph for the PythonTorchForce ({type(error).__name__}: {error}); running without one")
            self.cuda_graph = False
            self._outputs = self._energy_and_forces(self._split(positions, scalars), self._compiled)
            return
        self._graph = graph
        self._graph.replay()


def _allow_recompiles(limit: int = 256) -> None:
    """
    Let torch.compile compile many module instances.

    Each Context (each window, unless they share one) has its own copy of the module, and
    torch.compile compiles each one. Past its recompile limit (8 by default), it would run the
    rest without compiling them, with no error.
    """
    import torch._dynamo

    config = torch._dynamo.config
    for name in ("recompile_limit", "cache_size_limit", "accumulated_recompile_limit", "accumulated_cache_size_limit"):
        if hasattr(config, name) and getattr(config, name) < limit:
            setattr(config, name, limit)


def fused_ops_available(device: Any) -> bool:
    """
    Whether emle-engine's fused CUDA operators load on ``device``.

    They are compiled the first time (cached by PyTorch), which needs a C++ compiler and a CUDA
    toolkit that matches PyTorch's (``CUDA_HOME``). A CUDA graph can capture them.
    """
    if getattr(device, "type", str(device)) != "cuda":
        return False
    try:
        from emle._ops import load_ops

        return bool(load_ops())
    except Exception as error:
        logger.info(f"emle-engine's fused operators are not available, so the models use the dense ones: {error}")
        return False
