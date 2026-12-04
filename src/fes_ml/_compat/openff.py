"""
OpenFF Interchange helpers.

``pack_box`` and ``UNIT_CUBE`` only exist in a private module (``openff.interchange.components._packmol``);
they are imported here, and nowhere else, so that a change in Interchange breaks one place.
Positions use the public ``Interchange.get_positions``.
"""

from typing import Any

from .._optional import require


def pack_box(*args: Any, **kwargs: Any) -> Any:
    """``openff.interchange.components._packmol.pack_box``."""
    return _packmol().pack_box(*args, **kwargs)


def unit_cube() -> Any:
    """``openff.interchange.components._packmol.UNIT_CUBE``."""
    return _packmol().UNIT_CUBE


def to_openmm_positions(interchange: Any, include_virtual_sites: bool = True) -> Any:
    """Positions of an Interchange as an OpenMM quantity."""
    return interchange.get_positions(include_virtual_sites=include_virtual_sites).to_openmm()


def _packmol() -> Any:
    try:
        return require("The OpenFF strategy", "openff.interchange.components._packmol")
    except ImportError as error:
        raise ImportError(
            "openff.interchange.components._packmol could not be imported; this Interchange version may have moved "
            "pack_box. Update fes_ml/_compat/openff.py."
        ) from error
