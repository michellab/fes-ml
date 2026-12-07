"""
Checkpoints of a free-energy run, as plain data.

A checkpoint stores what is needed to resume: progress counters, the reduced potentials sampled
so far, the last configuration (NumPy arrays in nm), and the arguments that created the
alchemical states, as plain data rather than the ``FES`` object.

The file is HDF5: the arrays are datasets, and everything else is JSON text in the dataset
``checkpoint``. Reading it never runs code, as reading a pickle could. Quantities are stored with
their unit, and OpenMM objects (such as an integrator) as OpenMM's XML. An argument of another
type cannot be stored: it is written as a marker, and only creating the states again from the
checkpoint (``recreate_alchemical_states=True``) then stops with an error that names it.
"""

import ast
import json
import os
import warnings
from dataclasses import dataclass, fields
from typing import Any, Dict, List, Optional, Tuple

import h5py
import numpy as np
import openmm as _mm
import openmm.unit as _unit

FORMAT = 3


@dataclass
class Checkpoint:
    """Everything needed to resume a run."""

    iteration: Optional[int] = None  # next iteration of the window being sampled (of all windows in replica exchange)
    window: Optional[int] = None  # next window of run_production_batch
    u_kl: Optional[List[List[float]]] = None  # window being sampled: reduced potentials in every state
    u_kln: Optional[List[List[List[float]]]] = None  # finished windows
    positions_nm: Optional[np.ndarray] = None
    box_nm: Optional[np.ndarray] = None  # 3 x 3, one box vector per row
    # Arguments of FES.create_alchemical_states
    lambda_schedule: Optional[Dict[str, List[Optional[float]]]] = None
    alchemical_atoms: Any = None
    modifications_kwargs: Optional[Dict[str, Dict[str, Any]]] = None
    strategy_name: str = "openff"
    create_kwargs: Optional[Dict[str, Any]] = None
    # FES settings
    output_prefix: Optional[str] = None
    checkpoint_frequency: Optional[int] = None
    # Provenance records (fes_ml.provenance), one for each start or restart of a window
    provenance: Optional[List[Dict[str, Any]]] = None
    # Replica exchange (FES.run_replica_exchange): u_kln holds the samples of all windows
    replica_positions_nm: Optional[np.ndarray] = None  # windows x atoms x 3
    replica_velocities: Optional[np.ndarray] = None  # windows x atoms x 3, in nm/ps
    replica_box_nm: Optional[np.ndarray] = None  # windows x 3 x 3
    replicas: Optional[List[int]] = None  # the replica in each window
    exchange_attempts: Optional[List[int]] = None  # one count per pair of neighbour windows
    exchange_accepted: Optional[List[int]] = None
    exchange_rng: Optional[Dict[str, Any]] = None  # state of the NumPy bit generator of the swaps
    openmm_state: Optional[str] = None  # the running window's Simulation state, as OpenMM XML

    def save(self, path: str) -> None:
        """
        Write the checkpoint to ``path``, an HDF5 file.

        Parameters
        ----------
        path : str
            The path of the checkpoint file.
        """
        arrays: List[np.ndarray] = []
        unsupported: List[str] = []
        data = {f.name: _encode(getattr(self, f.name), arrays, unsupported, f.name) for f in fields(self)}
        if unsupported:
            warnings.warn(
                f"The checkpoint cannot store {', '.join(unsupported)}: the run can restart, but not with recreate_alchemical_states=True.",
                stacklevel=2,
            )
        # Write a new file and then rename it, so a job killed while writing keeps the last checkpoint
        tmp = f"{path}.tmp"
        with h5py.File(tmp, "w") as handle:
            handle.attrs["format"] = FORMAT
            handle.create_dataset("checkpoint", data=json.dumps(data), dtype=h5py.string_dtype())
            for index, array in enumerate(arrays):
                handle.create_dataset(f"arrays/{index}", data=array)
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: str) -> "Checkpoint":
        """
        Read a checkpoint written by :meth:`save`.

        Parameters
        ----------
        path : str
            The path of the checkpoint file.

        Returns
        -------
        Checkpoint
            The checkpoint read from the file.

        Raises
        ------
        ValueError
            If the file is not a checkpoint of this format.
        """
        if not h5py.is_hdf5(path):
            raise ValueError(f"{path} is not a checkpoint of this fes-ml: start the run again without restart.")
        with h5py.File(path, "r") as handle:
            if handle.attrs.get("format") != FORMAT or "checkpoint" not in handle:
                raise ValueError(f"{path} is not a checkpoint of this fes-ml: start the run again without restart.")
            data = json.loads(handle["checkpoint"].asstr()[()])
            arrays = {int(key): np.array(handle["arrays"][key]) for key in handle["arrays"]} if "arrays" in handle else {}
        known = {f.name for f in fields(cls)}
        return cls(**{key: _decode(value, arrays) for key, value in data.items() if key in known})


class Unsupported:
    """A value the checkpoint could not store: its place and its type."""

    def __init__(self, where: str, kind: str) -> None:
        """
        Make the marker.

        Parameters
        ----------
        where : str
            The place of the value, such as ``create_kwargs.forcefield``.
        kind : str
            The name of its type.
        """
        self.where, self.kind = where, kind

    def __repr__(self) -> str:
        """Return the place and type of the value."""
        return f"Unsupported({self.where}: {self.kind})"


def unsupported_values(value: Any) -> List[str]:
    """
    Return the places of the values that a checkpoint could not store.

    Parameters
    ----------
    value : Any
        A value read from a checkpoint.

    Returns
    -------
    list of str
        The places, such as ``create_kwargs.forcefield (ForceField)``.
    """
    if isinstance(value, Unsupported):
        return [f"{value.where} ({value.kind})"]
    if isinstance(value, dict):
        return [place for item in value.values() for place in unsupported_values(item)]
    if isinstance(value, (list, tuple)):
        return [place for item in value for place in unsupported_values(item)]
    return []


def _encode(value: Any, arrays: List[np.ndarray], unsupported: List[str], where: str) -> Any:
    """
    Return ``value`` as JSON data; arrays go to ``arrays``, and are replaced by their index.

    Parameters
    ----------
    value : Any
        The value.
    arrays : list of numpy.ndarray
        The arrays of the file, in order. New arrays are appended.
    unsupported : list of str
        The places of values that cannot be stored. New places are appended.
    where : str
        The place of the value, for ``unsupported``.

    Returns
    -------
    Any
        The JSON data.
    """
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, (int, float, np.integer, np.floating)):
        return value.item() if isinstance(value, np.generic) else value
    if isinstance(value, np.ndarray):
        arrays.append(value)
        return {"__array__": len(arrays) - 1}
    if isinstance(value, _unit.Quantity):
        return {"__quantity__": _encode(value._value, arrays, unsupported, where), "unit": str(value.unit)}
    if isinstance(value, dict) and all(isinstance(key, str) for key in value):
        return {key: _encode(item, arrays, unsupported, f"{where}.{key}") for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_encode(item, arrays, unsupported, f"{where}[{i}]") for i, item in enumerate(value)]
    if type(value).__module__.startswith("openmm"):
        try:
            return {"__openmm_xml__": _mm.XmlSerializer.serialize(value)}
        except Exception:  # noqa: BLE001 - not every OpenMM object has a serializer
            pass
    unsupported.append(where)
    return {"__unsupported__": type(value).__name__, "where": where}


def _decode(value: Any, arrays: Dict[int, np.ndarray]) -> Any:
    """
    Return the value that :func:`_encode` stored as ``value``.

    Parameters
    ----------
    value : Any
        The JSON data.
    arrays : dict of int to numpy.ndarray
        The arrays of the file, by index.

    Returns
    -------
    Any
        The value.
    """
    if isinstance(value, list):
        return [_decode(item, arrays) for item in value]
    if not isinstance(value, dict):
        return value
    if "__array__" in value:
        return arrays[value["__array__"]]
    if "__quantity__" in value:
        return _unit.Quantity(_decode(value["__quantity__"], arrays), _parse_unit(value["unit"]))
    if "__openmm_xml__" in value:
        return _mm.XmlSerializer.deserialize(value["__openmm_xml__"])
    if "__unsupported__" in value:
        return Unsupported(value["where"], value["__unsupported__"])
    return {key: _decode(item, arrays) for key, item in value.items()}


def _parse_unit(text: str) -> _unit.Unit:
    """
    Return the OpenMM unit written as ``text`` by ``str(unit)``, such as ``kilojoule/(nanometer**2*mole)``.

    Only names of ``openmm.unit``, ``*``, ``/``, ``**`` and integers are accepted, so no code runs.

    Parameters
    ----------
    text : str
        The unit.

    Returns
    -------
    openmm.unit.Unit
        The unit.

    Raises
    ------
    ValueError
        If ``text`` is not a unit.
    """

    def evaluate(node: ast.AST) -> Any:
        if isinstance(node, ast.Name) and isinstance(getattr(_unit, node.id, None), _unit.Unit):
            return getattr(_unit, node.id)
        if isinstance(node, ast.Constant) and isinstance(node.value, int):
            return node.value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -evaluate(node.operand)
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Mult, ast.Div, ast.Pow)):
            left, right = evaluate(node.left), evaluate(node.right)
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                return left / right
            return left**right
        raise ValueError(f"{text!r} is not an OpenMM unit.")

    if text == "dimensionless":
        return _unit.dimensionless
    try:
        tree = ast.parse(f"1{text}" if text.startswith("/") else text, mode="eval")  # "/picosecond" is 1/picosecond
    except SyntaxError as error:
        raise ValueError(f"{text!r} is not an OpenMM unit.") from error
    unit = evaluate(tree.body)
    if isinstance(unit, _unit.Quantity):  # 1/unit
        unit = unit.unit
    if not isinstance(unit, _unit.Unit):
        raise ValueError(f"{text!r} is not an OpenMM unit.")
    return unit


def positions_to_nm(positions: Any) -> Optional[np.ndarray]:
    """
    Convert positions (a Quantity, a list of Vec3 in nm, or an array in nm) to an N x 3 array in nm.

    Parameters
    ----------
    positions : Any
        The positions, or None.

    Returns
    -------
    numpy.ndarray or None
        The positions as an N x 3 array in nm, or None if ``positions`` is None.
    """
    if positions is None:
        return None
    if isinstance(positions, _unit.Quantity):
        positions = positions.value_in_unit(_unit.nanometer)
    return np.array([[v[0], v[1], v[2]] for v in positions], dtype=float)


def box_to_nm(box: Any) -> Optional[np.ndarray]:
    """
    Convert box vectors to a 3 x 3 array in nm.

    Parameters
    ----------
    box : Any
        The three box vectors (each a Quantity, or a Vec3 or sequence in nm), or None.

    Returns
    -------
    numpy.ndarray or None
        The box vectors as a 3 x 3 array in nm, one vector per row, or None if ``box`` is None.
    """
    if box is None:
        return None
    return np.array(
        [[v[0], v[1], v[2]] for v in (b.value_in_unit(_unit.nanometer) if isinstance(b, _unit.Quantity) else b for b in box)], dtype=float
    )


def box_vectors(box_nm: np.ndarray) -> Tuple[Any, Any, Any]:
    """
    Make box vectors for ``Context.setPeriodicBoxVectors``.

    Parameters
    ----------
    box_nm : numpy.ndarray
        The box vectors as a 3 x 3 array in nm, one vector per row.

    Returns
    -------
    tuple of openmm.unit.Quantity
        The three box vectors, as Vec3 quantities in nm.
    """
    return tuple(_mm.Vec3(*map(float, row)) * _unit.nanometer for row in box_nm)
