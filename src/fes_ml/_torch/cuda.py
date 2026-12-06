"""
OpenMM and PyTorch on one CUDA context, and fes-ml's kernel for PythonTorchForce (opt-in, Linux x86-64).

OpenMM's CUDA platform creates a CUDA context of its own, and PyTorch uses the device's primary
context. With two contexts, each call of a torch force switches context, and the GPU runs the work
of the two contexts one after the other, with the host waiting in between. With one context, the
work of OpenMM and of the model is queued on the same stream.

OpenMM has no option for this, so :func:`share_primary_context` changes, in the process, where
OpenMM's CUDA plugin finds two CUDA driver functions (its global offset table, GOT):

- ``cuCtxCreate`` retains the primary context of the device instead of creating a context;
- ``cuCtxDestroy`` does nothing for the primary context (PyTorch keeps it), and destroys any other
  context. It is a few bytes of machine code, because Contexts can be destroyed while Python shuts
  down, when Python code can no longer run.

Only Contexts created afterwards share the primary context. Nothing changes on disk.

With one context, fes-ml's CUDA kernel for openmm-torch's ``PythonTorchForce``
(``graph_kernel.cu``) can replace openmm-torch's: once the Python computation has captured its CUDA
graph, the kernel replays it on OpenMM's stream, with no Python call and no wait on the host. It is
compiled the first time it is used (and cached by PyTorch), against the headers and libraries of
OpenMM and openmm-torch, which needs nvcc and ``CUDA_HOME``, as emle-engine's fused operators do.
"""

import ctypes
import logging
import os
import platform as _platform
import struct
import sys
import threading
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

ENVIRONMENT_VARIABLE = "FES_ML_SHARED_CUDA_CONTEXT"

_PROT_READ, _PROT_WRITE, _PROT_EXEC = 1, 2, 4
_MAP_PRIVATE, _MAP_ANONYMOUS = 0x02, 0x20
_R_X86_64_GLOB_DAT, _R_X86_64_JUMP_SLOT = 6, 7
_SHT_RELA, _PT_LOAD = 4, 1
_CUDA_SUCCESS = 0

_CREATE_V2 = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint, ctypes.c_int)
_CREATE_V4 = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_uint, ctypes.c_int)


class _State:
    """What the hooks need. It lives as long as the process: the plugin points into it."""

    def __init__(self) -> None:
        """Start with no hooks installed."""
        self.lock = threading.Lock()
        self.installed = False
        self.created = 0
        self.primaries: Dict[int, int] = {}  # device -> primary context handle
        self.cuda: Optional[ctypes.CDLL] = None
        self.libc: Optional[ctypes.CDLL] = None
        self.callbacks: List[object] = []
        self.stub: Optional[int] = None  # executable page of the cuCtxDestroy stub
        self.real_destroy = 0
        self.kernel: Any = None  # the compiled graph kernel, once built
        self.kernel_failed = False


_state = _State()


def enabled_by_environment() -> bool:
    """
    Return whether ``FES_ML_SHARED_CUDA_CONTEXT`` asks for a shared context.

    Returns
    -------
    bool
        True if the variable is "1", "true", "yes" or "on" (in any case).
    """
    return os.environ.get(ENVIRONMENT_VARIABLE, "").strip().lower() in ("1", "true", "yes", "on")


def num_shared_contexts() -> int:
    """
    Return how many OpenMM CUDA contexts the primary context has replaced in this process.

    Returns
    -------
    int
        The number of calls of cuCtxCreate that gave the primary context.
    """
    return _state.created


def share_primary_context() -> bool:
    """
    Make the CUDA Contexts that OpenMM creates from now on use the device's primary context.

    Returns
    -------
    bool
        Whether OpenMM's CUDA plugin now uses the primary context. False (with a warning in the
        log) if it cannot: not Linux x86-64, no CUDA platform, or a plugin it does not recognise.
    """
    with _state.lock:
        if _state.installed:
            return True
        try:
            _install()
        except _Unsupported as error:
            logger.warning(f"OpenMM keeps its own CUDA context: {error}")
            return False
        _state.installed = True
    logger.info("OpenMM's CUDA Contexts will use the device's primary context, shared with PyTorch")
    return True


class _Unsupported(Exception):
    """The CUDA context cannot be shared here."""

    pass


def _install() -> None:
    """
    Point the GOT entries of cuCtxCreate and cuCtxDestroy in OpenMM's CUDA plugin to the hooks.

    Raises
    ------
    _Unsupported
        If this is not Linux x86-64, there is no CUDA platform, or the plugin is not as expected.
    """
    if sys.platform != "linux" or _platform.machine() != "x86_64":
        raise _Unsupported("a shared CUDA context needs Linux on x86-64")
    import openmm

    try:
        openmm.Platform.getPlatformByName("CUDA")
    except Exception as error:
        raise _Unsupported(f"no CUDA platform ({error})") from error
    path, start = _loaded_library("libOpenMMCUDA.so")
    slots = _got_slots(path, ("cuCtxCreate_v2", "cuCtxCreate_v4", "cuCtxDestroy_v2"))
    if "cuCtxCreate_v2" not in slots and "cuCtxCreate_v4" not in slots or "cuCtxDestroy_v2" not in slots:
        raise _Unsupported(f"{path} does not call cuCtxCreate and cuCtxDestroy through its GOT")
    bias = start - _first_load_address(path)

    _state.cuda = ctypes.CDLL("libcuda.so.1")
    _state.libc = ctypes.CDLL(None, use_errno=True)
    _state.libc.mmap.restype = ctypes.c_void_p
    _state.libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
    _state.libc.mprotect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    _state.real_destroy = ctypes.cast(_state.cuda.cuCtxDestroy_v2, ctypes.c_void_p).value or 0
    _state.stub = _executable_page()
    _write_destroy_stub()

    create_v2 = _CREATE_V2(lambda pctx, flags, device: _retain_primary(pctx, flags, device))
    create_v4 = _CREATE_V4(lambda pctx, params, flags, device: _retain_primary(pctx, flags, device))
    _state.callbacks += [create_v2, create_v4]
    replacements = {
        "cuCtxCreate_v2": ctypes.cast(create_v2, ctypes.c_void_p).value,
        "cuCtxCreate_v4": ctypes.cast(create_v4, ctypes.c_void_p).value,
        "cuCtxDestroy_v2": _state.stub,
    }
    for name, offset in slots.items():
        _write_pointer(bias + offset, int(replacements[name] or 0))


def _retain_primary(pctx: Any, flags: int, device: int) -> int:
    """
    Replace cuCtxCreate: give the primary context of ``device``, made current as cuCtxCreate does.

    Parameters
    ----------
    pctx : Any
        The ctypes pointer where the context handle is written.
    flags : int
        The context flags given to cuCtxCreate. They are set on the primary context, without
        CU_CTX_MAP_HOST.
    device : int
        The CUDA device.

    Returns
    -------
    int
        A CUDA result code: 0 (CUDA_SUCCESS) on success, else the error of the CUDA call, or 999
        (CUDA_ERROR_UNKNOWN) if Python raised an exception.
    """
    try:
        cuda = _state.cuda
        assert cuda is not None
        # The flags can only be set before the primary context is first used (by PyTorch, for example)
        cuda.cuDevicePrimaryCtxSetFlags_v2(ctypes.c_int(device), ctypes.c_uint(flags & ~0x08))  # without CU_CTX_MAP_HOST
        context = ctypes.c_void_p()
        result = cuda.cuDevicePrimaryCtxRetain(ctypes.byref(context), ctypes.c_int(device))
        if result != _CUDA_SUCCESS:
            return int(result)
        result = cuda.cuCtxPushCurrent_v2(context)
        if result != _CUDA_SUCCESS:
            cuda.cuDevicePrimaryCtxRelease_v2(ctypes.c_int(device))
            return int(result)
        pctx[0] = context.value
        with _state.lock:
            if _state.primaries.get(device) != context.value:
                _state.primaries[device] = context.value or 0
                _write_destroy_stub()
            _state.created += 1
        return _CUDA_SUCCESS
    except Exception:  # an exception cannot cross into C++
        logger.exception("Could not give OpenMM the primary CUDA context")
        return 999  # CUDA_ERROR_UNKNOWN


def _write_destroy_stub() -> None:
    """
    cuCtxDestroy(context): return CUDA_SUCCESS for the primary contexts, else jump to the real one.

    For each primary context:  mov rax, imm64; cmp rdi, rax; jne +3; xor eax, eax; ret
    Then:                      mov rax, imm64 (cuCtxDestroy_v2); jmp rax
    """
    code = b""
    for handle in _state.primaries.values():
        code += b"\x48\xb8" + struct.pack("<Q", handle) + b"\x48\x39\xc7" + b"\x75\x03" + b"\x31\xc0\xc3"
    code += b"\x48\xb8" + struct.pack("<Q", _state.real_destroy) + b"\xff\xe0"
    assert _state.stub is not None and _state.libc is not None and len(code) <= 4096
    _protect(_state.stub, 4096, _PROT_READ | _PROT_WRITE)
    ctypes.memmove(_state.stub, code, len(code))
    _protect(_state.stub, 4096, _PROT_READ | _PROT_EXEC)


def _executable_page() -> int:
    """
    Map one private, anonymous page of memory for the cuCtxDestroy stub.

    Returns
    -------
    int
        The address of the page.

    Raises
    ------
    _Unsupported
        If mmap fails.
    """
    assert _state.libc is not None
    address = _state.libc.mmap(None, 4096, _PROT_READ | _PROT_WRITE, _MAP_PRIVATE | _MAP_ANONYMOUS, -1, 0)
    if address in (None, ctypes.c_void_p(-1).value):
        raise _Unsupported(f"mmap failed: {os.strerror(ctypes.get_errno())}")
    return int(address)


def _protect(address: int, size: int, protection: int) -> None:
    """
    Set the protection of the pages that hold ``size`` bytes from ``address``.

    Parameters
    ----------
    address : int
        The first address.
    size : int
        The number of bytes.
    protection : int
        The protection flags for mprotect (``_PROT_READ``, ``_PROT_WRITE``, ``_PROT_EXEC``).

    Raises
    ------
    _Unsupported
        If mprotect fails.
    """
    assert _state.libc is not None
    page = address & ~4095
    if _state.libc.mprotect(page, (address + size - page + 4095) & ~4095, protection) != 0:
        raise _Unsupported(f"mprotect failed: {os.strerror(ctypes.get_errno())}")


def _write_pointer(address: int, value: int) -> None:
    """
    Write a pointer into the plugin's GOT, which the loader made read-only (RELRO).

    Parameters
    ----------
    address : int
        The address of the GOT entry.
    value : int
        The pointer to write.
    """
    _protect(address, 8, _PROT_READ | _PROT_WRITE)
    ctypes.c_void_p.from_address(address).value = value
    _protect(address, 8, _PROT_READ)


def _loaded_library(name: str) -> Tuple[str, int]:
    """
    Return the path of a loaded library and the address where its first page is mapped.

    Parameters
    ----------
    name : str
        The file name of the library, such as ``"libOpenMMCUDA.so"``.

    Returns
    -------
    tuple of (str, int)
        The path of the library, and the address of its mapping at file offset 0.

    Raises
    ------
    _Unsupported
        If the library is not loaded.
    """
    with open("/proc/self/maps") as maps:
        for line in maps:
            fields = line.split()
            if len(fields) >= 6 and os.path.basename(fields[5]) == name and int(fields[2], 16) == 0:
                return fields[5], int(fields[0].split("-")[0], 16)
    raise _Unsupported(f"{name} is not loaded")


def _read_elf(path: str) -> Tuple[bytes, Tuple[int, ...]]:
    """
    Read an ELF file and its header.

    Parameters
    ----------
    path : str
        The path of the file.

    Returns
    -------
    tuple of (bytes, tuple)
        The content of the file, and the fields of the ELF64 header.

    Raises
    ------
    _Unsupported
        If the file is not a 64-bit little-endian ELF file.
    """
    with open(path, "rb") as file:
        data = file.read()
    if data[:4] != b"\x7fELF" or data[4] != 2 or data[5] != 1:
        raise _Unsupported(f"{path} is not a 64-bit little-endian ELF file")
    return data, struct.unpack_from("<16sHHIQQQIHHHHHH", data, 0)


def _first_load_address(path: str) -> int:
    """
    Return the virtual address of the loadable segment at file offset 0 of an ELF file.

    Parameters
    ----------
    path : str
        The path of the ELF file.

    Returns
    -------
    int
        The virtual address of the segment.

    Raises
    ------
    _Unsupported
        If the file has no loadable segment at offset 0.
    """
    data, header = _read_elf(path)
    phoff, phentsize, phnum = header[5], header[9], header[10]
    for index in range(phnum):
        p_type, _, p_offset, p_vaddr = struct.unpack_from("<IIQQ", data, phoff + index * phentsize)
        if p_type == _PT_LOAD and p_offset == 0:
            return int(p_vaddr)
    raise _Unsupported(f"{path} has no loadable segment at offset 0")


def _got_slots(path: str, names: Tuple[str, ...]) -> Dict[str, int]:
    """
    Return the offsets of the GOT entries of the dynamic symbols ``names`` (GLOB_DAT or JUMP_SLOT).

    Parameters
    ----------
    path : str
        The path of the ELF file.
    names : tuple of str
        The names of the symbols.

    Returns
    -------
    dict of str to int
        The offset of the GOT entry of each symbol found, by name.
    """
    data, header = _read_elf(path)
    shoff, shentsize, shnum = header[6], header[11], header[12]
    sections = [struct.unpack_from("<IIQQQQIIQQ", data, shoff + index * shentsize) for index in range(shnum)]
    found: Dict[str, int] = {}
    for _, sh_type, _, _, offset, size, link, _, _, entsize in sections:
        if sh_type != _SHT_RELA or not entsize:
            continue
        symtab = sections[link]
        strtab = sections[symtab[6]]
        for entry in range(size // entsize):
            r_offset, r_info, _ = struct.unpack_from("<QQq", data, offset + entry * entsize)
            if r_info & 0xFFFFFFFF not in (_R_X86_64_GLOB_DAT, _R_X86_64_JUMP_SLOT):
                continue
            st_name = struct.unpack_from("<I", data, symtab[4] + (r_info >> 32) * symtab[9])[0]
            start = strtab[4] + st_name
            name = data[start : data.index(b"\0", start)].decode()
            if name in names:
                found[name] = int(r_offset)
    return found


def graph_kernel() -> Optional[Any]:
    """
    Return fes-ml's CUDA kernel for PythonTorchForce, registered with OpenMM's CUDA platform.

    Returns
    -------
    module or None
        The compiled extension, or None if OpenMM does not share the primary context, or if the
        kernel cannot be built here (with a warning in the log).
    """
    if not _state.installed:
        return None
    if _state.kernel is None and not _state.kernel_failed:
        try:
            _state.kernel = _build_kernel()
            _state.kernel.register_kernel()  # for the Contexts created from now on
        except Exception as error:
            _state.kernel_failed = True
            logger.warning(f"fes-ml's CUDA kernel for PythonTorchForce could not be built, so torch forces call Python at each step: {error}")
    return _state.kernel


def _build_kernel() -> Any:
    """
    Compile ``graph_kernel.cu`` against OpenMM and openmm-torch, and load it.

    Returns
    -------
    Any
        The compiled extension module.

    Raises
    ------
    FileNotFoundError
        If a header of OpenMM or openmm-torch is missing.
    """
    import openmm
    from torch.utils import cpp_extension

    library = openmm.version.openmm_library_path
    prefix = os.path.dirname(library)
    include = os.path.join(prefix, "include")
    for header in ("PythonTorchForce.h", "TorchKernels.h", os.path.join("openmm", "cuda", "CudaContext.h")):
        if not os.path.exists(os.path.join(include, header)):
            raise FileNotFoundError(f"{os.path.join(include, header)} (headers of OpenMM and openmm-torch)")
    plugins = os.path.join(library, "plugins")
    # libcuda comes with the driver; a node with no GPU links against the toolkit's stub
    stubs = [
        os.path.join(root, *parts)
        for root in (os.environ.get("CUDA_HOME", ""), prefix)
        if root
        for parts in (("lib64", "stubs"), ("lib", "stubs"), ("targets", "x86_64-linux", "lib", "stubs"))
        if os.path.isdir(os.path.join(root, *parts))
    ]
    return cpp_extension.load(
        name="fes_ml_torch_graph_kernel",
        sources=[os.path.join(os.path.dirname(os.path.abspath(__file__)), "graph_kernel.cu")],
        extra_include_paths=[include],
        extra_cuda_cflags=["-O3", "-std=c++20"],  # PyTorch 2.14 needs C++20
        extra_ldflags=[
            f"-L{library}",
            f"-L{plugins}",
            "-lOpenMM",
            "-lOpenMMCUDA",
            "-lOpenMMTorch",
            *[f"-L{stub}" for stub in stubs],
            "-lcuda",
            f"-Wl,-rpath,{library}",
            f"-Wl,-rpath,{plugins}",
        ],
        verbose=False,
    )
