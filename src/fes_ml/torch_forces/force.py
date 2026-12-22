"""
Run a ``torch.nn.Module`` as an OpenMM force: openmm-torch's ``TorchForce`` or ``PythonTorchForce``.

The module takes the positions in nm, then the box vectors in nm if the System is periodic, then
one tensor per global parameter, and returns the energy in kJ/mol.

- ``TorchForce`` runs the module compiled with TorchScript, from C++, and can replay it from a
  CUDA graph. It is the fastest, but TorchScript is deprecated in PyTorch.
- ``"compile"`` is ``PythonTorchForce``, which calls the module from Python, so the module need not
  compile with TorchScript. It needs openmm-torch from GitHub (it is not in release 1.5.1). On
  CUDA, :class:`PythonComputation` runs the module through ``torch.compile``, which fuses its many
  small kernels (2 to 4 times faster than ``TorchForce`` for the EMLE models; it needs a C compiler
  and the CUDA headers for Triton), and replays the energy and forces from a CUDA graph. A module
  that fails in ``torch.compile`` runs without it, with a warning. With a shared CUDA context
  (:mod:`fes_ml.torch_forces.cuda`), fes-ml's kernel replays the graph with no Python call.

``"auto"`` uses ``"compile"`` if openmm-torch has ``PythonTorchForce``, and ``TorchForce`` if not.
"""

import logging
import math
import warnings
from typing import Any, Dict, List, Sequence, Tuple

import openmm as _mm

from . import cuda

logger = logging.getLogger(__name__)

TORCH_FORCES = ("auto", "torchscript", "compile")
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
    Make an OpenMM force that runs ``module``.

    Parameters
    ----------
    module : torch.nn.Module
        The module, on the device it should run on.
    periodic : bool
        Whether the module takes the box vectors.
    parameters : sequence of (str, float)
        The global parameters the module takes, in order, with their default values.
    torch_force : str, optional, default="auto"
        "torchscript" (``TorchForce``), "compile" (``PythonTorchForce`` with ``torch.compile``) or
        "auto".
    cuda_graph : bool, optional, default=True
        Replay the module from a CUDA graph on CUDA devices.

    Returns
    -------
    openmm.Force
        A ``TorchForce`` or a ``PythonTorchForce``.
    """
    import openmmtorch

    if torch_force not in TORCH_FORCES:
        raise ValueError(f"torch_force must be one of {TORCH_FORCES}, not {torch_force!r}.")
    on_cuda = _device(module).type == "cuda"
    has_python_force = has_python_torch_force()
    if torch_force == "auto" and has_python_force:
        torch_force = "compile"

    if torch_force in ("auto", "torchscript"):
        force = _torchscript_force(module, asked=torch_force == "torchscript")
        for name, default in parameters:
            force.addGlobalParameter(name, float(default))
        # openmm-torch stops the run if its capture fails, so try one capture here first
        graph = cuda_graph and on_cuda and _capturable(module, periodic, len(parameters))
        force.setProperty("useCUDAGraphs", "true" if graph else "false")
        force.setUsesPeriodicBoundaryConditions(periodic)
        return force

    if not has_python_force:
        raise ValueError(f"torch_force={torch_force!r} needs openmm-torch with PythonTorchForce (from GitHub, not release 1.5.1).")
    computation = PythonComputation(module, periodic, [name for name, _ in parameters], cuda_graph and on_cuda)
    if computation.cuda_graph:
        cuda.graph_kernel()  # registers it, with a shared context, for the Contexts created from now on
    python_force = openmmtorch.PythonTorchForce(computation, {name: float(default) for name, default in parameters})
    python_force.setUsesPeriodicBoundaryConditions(periodic)
    return python_force


def has_python_torch_force() -> bool:
    """Return True if openmm-torch has ``PythonTorchForce`` (built from GitHub; release 1.5.1 does not)."""
    import openmmtorch

    return hasattr(openmmtorch, "PythonTorchForce")


_told_about_torchscript = False


def _torchscript_force(module: Any, asked: bool) -> Any:
    """
    Return a ``TorchForce`` of ``module``, compiled with TorchScript.

    PyTorch deprecates TorchScript. fes-ml uses it only when openmm-torch has no
    ``PythonTorchForce`` (release 1.5.1) or when ``torch_force="torchscript"`` is asked for, so
    PyTorch's warning is replaced by one log message that says what to do.

    Parameters
    ----------
    module : torch.nn.Module
        The module.
    asked : bool
        ``torch_force="torchscript"`` was given (no message then).

    Returns
    -------
    openmmtorch.TorchForce
        The force, without global parameters.

    Raises
    ------
    RuntimeError
        If this PyTorch cannot compile the module with TorchScript.
    """
    import warnings

    import openmmtorch
    import torch

    global _told_about_torchscript
    if not asked and not _told_about_torchscript:
        logger.info(
            "openmm-torch has no PythonTorchForce, so the ML forces use TorchScript, which PyTorch deprecates. "
            "Install openmm-torch with PythonTorchForce (from GitHub) to run them with torch.compile."
        )
        _told_about_torchscript = True
    with warnings.catch_warnings():
        # torch.jit.script and torch.jit.save (in the TorchForce constructor) warn that TorchScript is deprecated
        warnings.filterwarnings("ignore", message=r".*torch\.jit\..* is deprecated", category=DeprecationWarning)
        try:
            scripted = torch.jit.script(module)
        except Exception as error:
            raise RuntimeError(
                f"TorchScript cannot compile the ML force ({type(error).__name__}: {str(error)[:300]}). "
                "Install openmm-torch with PythonTorchForce (from GitHub) and use torch_force='compile'."
            ) from error
        return openmmtorch.TorchForce(scripted)


def _capturable(module: Any, periodic: bool, n_parameters: int) -> bool:
    """
    Return whether a CUDA graph can capture the energy and forces of ``module``.

    The module gets positions of as many atoms as its largest ML or MM index needs, as
    ``TorchForce`` gives them. If the capture fails, a warning says that the force runs without a
    CUDA graph. A module without ``ml`` atoms is not checked.

    Parameters
    ----------
    module : torch.nn.Module
        The module, on a CUDA device.
    periodic : bool
        Whether the module takes the box vectors.
    n_parameters : int
        The number of global parameters the module takes.

    Returns
    -------
    bool
        True if the capture works, or if the module was not checked.
    """
    import torch

    indices = [getattr(module, name) for name in ("ml", "mm") if isinstance(getattr(module, name, None), torch.Tensor)]
    if not indices:
        return True
    n_atoms = 1 + max(int(index.max()) for index in indices if index.numel())
    device = _device(module)
    side = math.ceil(n_atoms ** (1 / 3))
    grid = torch.stack(torch.meshgrid(*[torch.arange(side)] * 3, indexing="ij"), -1).reshape(-1, 3)[:n_atoms]
    positions = (0.3 * grid).to(device, torch.float32).requires_grad_(True)  # atoms 0.3 nm apart
    box = torch.eye(3, device=device, dtype=torch.float32) * (0.3 * side + 3.0)
    arguments = [positions] + ([box] if periodic else []) + [torch.ones((), device=device, dtype=torch.float64)] * n_parameters

    def energy_and_forces() -> None:
        torch.autograd.grad(module(*arguments), positions)

    try:
        stream = torch.cuda.Stream(device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            for _ in range(2):
                energy_and_forces()
        torch.cuda.current_stream(device).wait_stream(stream)
        with torch.cuda.graph(torch.cuda.CUDAGraph()):
            energy_and_forces()
    except Exception as error:
        torch.cuda.synchronize(device)
        logger.warning(
            f"The ML force cannot run in a CUDA graph, so each step is slower: {type(error).__name__}: {str(error)[:300]}. "
            "An operation of the model copies data from the CPU or waits for the GPU."
        )
        return False
    return True


def _device(module: Any) -> Any:
    """
    Return the device of the first tensor of ``module``, or the CPU if it has none.

    Parameters
    ----------
    module : torch.nn.Module
        The module.

    Returns
    -------
    torch.device
        The device of its first buffer or parameter, or the CPU.
    """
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
    and forces in a CUDA graph, which later calls replay; the module runs through ``torch.compile``,
    which fuses its small kernels. Positions on another device (OpenMM's minimiser can evaluate on
    the CPU) run the module as is. With a shared CUDA context, the graph is given to fes-ml's
    kernel, which then replays it itself. It pickles without the graph.

    Parameters
    ----------
    module : torch.nn.Module
        The module, on its device.
    periodic : bool
        Whether the module takes the box vectors.
    parameters : list of str
        The global parameters the module takes, in order.
    cuda_graph : bool
        Run through ``torch.compile`` and replay from a CUDA graph (CUDA devices only).
    warmup : int, optional, default=3
        Calls before the graph is captured.
    """

    def __init__(self, module: Any, periodic: bool, parameters: List[str], cuda_graph: bool, warmup: int = 3) -> None:
        """Store the module and its settings (see the class docstring for the parameters)."""
        self.module = module
        self.periodic = periodic
        self.parameters = list(parameters)
        self.cuda_graph = cuda_graph
        self.warmup = warmup
        self.compile = cuda_graph and compile_safe(module)
        self.device = _device(module)  # found once: a call runs at each step
        self._reset()

    def _reset(self) -> None:
        """Forget the call count, the compiled module, the CUDA graph and its buffers."""
        self._calls = 0
        self._graph: Any = None
        self._compiled: Any = None
        self._host: Any = None
        self._copied: Any = None
        self._inputs: List[Any] = []
        self._outputs: Tuple[Any, Any] = (None, None)

    def __getstate__(self) -> Dict[str, Any]:
        """Return the attributes to pickle, without the graph, the compiled module and the buffers."""
        state = dict(self.__dict__)
        for key in ("_calls", "_graph", "_compiled", "_host", "_copied", "_inputs", "_outputs"):
            state.pop(key, None)
        return state

    def __setstate__(self, state: Dict[str, Any]) -> None:
        """Restore the attributes, and build the graph kernel if the CUDA graph is used."""
        self.__dict__.update(state)
        if self.cuda_graph:
            cuda.graph_kernel()
        self._reset()

    def _energy_and_forces(self, inputs: List[Any], module: Any = None) -> Tuple[Any, Any]:
        """
        Compute the energy and the forces (minus the gradient of the energy with respect to the positions).

        Parameters
        ----------
        inputs : list of torch.Tensor
            The positions, then the box vectors if periodic, then one tensor per global parameter.
        module : torch.nn.Module or callable, optional, default=None
            The module to run, such as the compiled one. None runs ``self.module``.

        Returns
        -------
        tuple of (torch.Tensor, torch.Tensor)
            The energy, detached, and the forces.
        """
        import torch

        positions = inputs[0].detach().requires_grad_(True)
        energy = (self.module if module is None else module)(positions, *inputs[1:])
        (gradient,) = torch.autograd.grad(energy, positions)
        return energy.detach(), -gradient

    def _scalars(self, state: _mm.State, positions: Any) -> Any:
        """
        Return the box vectors and parameters, on the device of the positions, in one tensor.

        Parameters
        ----------
        state : openmm.State
            The OpenMM State, with the box vectors and the global parameters.
        positions : torch.Tensor
            The positions. The tensor has their device and dtype.

        Returns
        -------
        torch.Tensor
            The 9 box vector components in nm (if periodic), then the global parameters, in order.
        """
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
        """
        Return the inputs of the module from the positions and the tensor of :meth:`_scalars`.

        Parameters
        ----------
        positions : torch.Tensor
            The positions in nm.
        scalars : torch.Tensor
            The box vectors (if periodic) and the global parameters, in one tensor.

        Returns
        -------
        list of torch.Tensor
            The positions, then the 3 x 3 box vectors if periodic, then one tensor per global parameter.
        """
        inputs = [positions]
        start = 0
        if self.periodic:
            inputs.append(scalars[:9].view(3, 3))
            start = 9
        inputs += [scalars[start + index] for index in range(len(self.parameters))]
        return inputs

    def __call__(self, state: _mm.State, positions: Any) -> Tuple[Any, Any]:
        """
        Compute the energy and forces for OpenMM.

        Parameters
        ----------
        state : openmm.State
            The OpenMM State, with the box vectors and the global parameters.
        positions : torch.Tensor
            The positions in nm.

        Returns
        -------
        tuple of (torch.Tensor, torch.Tensor)
            The energy in kJ/mol and the forces in kJ/mol/nm.
        """
        import torch

        scalars = self._scalars(state, positions)
        if positions.device != self.device:
            return self._energy_and_forces(self._split(positions, scalars))
        if not self.cuda_graph:  # no graph (turned off, or its capture failed): still compiled
            return self._energy_and_forces(self._split(positions, scalars), self._compiled)
        if self.compile and self._compiled is None:
            _allow_recompiles()
            self._compiled = torch.compile(self.module, dynamic=False)
        self._calls += 1
        if self._graph is None and self._calls <= self.warmup:
            # The first call runs without torch.compile: some models set themselves up on their first
            # call (TorchMDNet 3.1), and torch.compile fails on a model that has not.
            if self._compiled is not None and self._calls > 1:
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
        if self._graph is not None:
            self._offer()
        return energy.clone(), forces.clone()

    def _offer(self) -> None:
        """Give the graph and its static buffers to fes-ml's kernel, which then replays it itself."""
        import torch

        module = cuda.graph_kernel()
        energy, forces = self._outputs
        positions, scalars = self._inputs
        if module is None or not (positions.is_contiguous() and scalars.is_contiguous() and forces.is_contiguous()):
            return
        module.offer(
            self._graph.raw_cuda_graph_exec(),
            positions.data_ptr(),
            scalars.data_ptr(),
            energy.data_ptr(),
            forces.data_ptr(),
            positions.shape[0],
            positions.dtype == torch.float64,
            energy.dtype == torch.float64,
            forces.dtype == torch.float64,
            self.periodic,
            self.parameters,
        )

    def _capture(self, positions: Any, scalars: Any) -> None:
        """
        Capture the energy and forces in a CUDA graph, and replay it once.

        If the capture fails, the CUDA graph is turned off and the outputs are computed without it.

        Parameters
        ----------
        positions : torch.Tensor
            The positions in nm. They are copied to the static input buffers of the graph.
        scalars : torch.Tensor
            The box vectors and global parameters, in one tensor. They are copied too.
        """
        import torch

        self._inputs = [positions.detach().clone(), scalars.clone()]
        static = self._split(*self._inputs)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with _capture_mode(), torch.cuda.stream(stream):
            # Warm the allocator on the capture stream, and compile the module as it runs in a capture
            for _ in range(2):
                self._energy_and_forces(static, self._compiled)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        try:
            # A compiled frame that checks torch.cuda.is_current_stream_capturing() would be compiled
            # again inside the capture, which PyTorch 2.14 refuses: it runs without torch.compile
            # there instead. The models of emle-engine are already compiled for it (_capture_mode).
            with _capture_mode(), _no_recompile(), torch.cuda.graph(graph, pool=torch.cuda.graph_pool_handle()):
                self._outputs = self._energy_and_forces(static, self._compiled)
        except Exception as error:
            logger.warning(
                f"The ML force cannot run in a CUDA graph, so each step is slower: {type(error).__name__}: {str(error)[:300]}. "
                "An operation of the model copies data from the CPU or waits for the GPU."
            )
            self.cuda_graph = False
            self._outputs = self._energy_and_forces(self._split(positions, scalars), self._compiled)
            return
        self._graph = graph
        self._graph.replay()


def _capture_mode() -> Any:
    """
    Return a context in which emle-engine's models run as in the capture of a CUDA graph.

    Returns
    -------
    contextlib.AbstractContextManager
        ``emle.models.capture_mode()``, or a context that does nothing if emle-engine is not
        imported or does not have it.
    """
    import contextlib
    import sys

    capture_mode = getattr(sys.modules.get("emle.models"), "capture_mode", None)
    return contextlib.nullcontext() if capture_mode is None else capture_mode()


def _no_recompile() -> Any:
    """
    Return a context in which torch.compile runs a frame without compiling it again.

    Returns
    -------
    contextlib.AbstractContextManager
        ``torch.compiler.set_stance("eager_on_recompile")``, or a context that does nothing if
        this PyTorch does not have it.
    """
    import contextlib

    import torch

    try:
        return torch.compiler.set_stance("eager_on_recompile")
    except (AttributeError, ValueError):
        return contextlib.nullcontext()


def compile_safe(module: Any) -> bool:
    """
    Return whether ``module`` may run through ``torch.compile``.

    A module (or one of its submodules) with ``compile_safe = False`` gives other results when
    compiled, so it runs without ``torch.compile``.

    Parameters
    ----------
    module : torch.nn.Module
        The module.

    Returns
    -------
    bool
        False if a submodule says it is not safe to compile.
    """
    return all(getattr(submodule, "compile_safe", True) for submodule in module.modules())


def _allow_recompiles(limit: int = 256) -> None:
    """
    Let torch.compile compile many module instances.

    Each Context (each window, unless they share one) has its own copy of the module, and
    torch.compile compiles each one. Past its recompile limit (8 by default), it would run the
    rest without compiling them, with no error.

    Parameters
    ----------
    limit : int, optional, default=256
        The smallest value for the recompile and cache size limits of ``torch._dynamo``.
    """
    import torch._dynamo

    config = torch._dynamo.config
    for name in ("recompile_limit", "cache_size_limit", "accumulated_recompile_limit", "accumulated_cache_size_limit"):
        if hasattr(config, name) and getattr(config, name) < limit:
            setattr(config, name, limit)


# Above this number of ML atoms the dense features are much slower than the fused operators (their
# cost grows with the cube of the number of atoms; see dev-tools/benchmarks/RESULTS.md)
DENSE_AEV_MAX_ATOMS = 50


def check_dense_aev(dense_aev: bool, n_atoms: int) -> None:
    """
    Warn if the dense features are used for a large ML region.

    Parameters
    ----------
    dense_aev : bool
        Whether the model uses emle-engine's dense features.
    n_atoms : int
        The number of ML atoms.
    """
    if dense_aev and n_atoms > DENSE_AEV_MAX_ATOMS:
        logger.warning(
            f"The ML region has {n_atoms} atoms and uses the dense features, whose cost grows with the cube of "
            "the number of atoms. The fused operators are much faster: install a CUDA toolkit that matches "
            "PyTorch and set CUDA_HOME, so that they compile."
        )


def fused_ops_available(device: Any) -> bool:
    """
    Return whether emle-engine's fused CUDA operators load on ``device``.

    They are compiled the first time (cached by PyTorch), which needs a C++ compiler and a CUDA
    toolkit that matches PyTorch's (``CUDA_HOME``). A CUDA graph can capture them.

    Parameters
    ----------
    device : torch.device or str
        The device.

    Returns
    -------
    bool
        True if the device is a CUDA device and the operators load.
    """
    if getattr(device, "type", str(device)) != "cuda":
        return False
    try:
        from emle._ops import load_ops

        return bool(load_ops())
    except Exception as error:
        logger.info(f"emle-engine's fused operators are not available, so the models use the dense ones: {error}")
        return False
