"""
Checkpoints of a free-energy run, as plain data.

A checkpoint stores what is needed to resume: progress counters, the reduced potentials sampled
so far, the last configuration (NumPy arrays in nm), and the arguments that created the
alchemical states. It no longer pickles the ``FES`` object, so renaming an attribute of ``FES``
cannot break restarts. The file is still a pickle, because the creation arguments may hold
arbitrary objects (integrators, quantities). Checkpoints written by older versions, which pickled
``FES.__dict__``, are read too.
"""

import os
import pickle
from dataclasses import dataclass, fields
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import openmm as _mm
import openmm.unit as _unit

FORMAT = 2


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
    strategy_name: str = "sire"
    create_args: Tuple[Any, ...] = ()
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

    def save(self, path: str) -> None:
        """
        Write the checkpoint to ``path``.

        Parameters
        ----------
        path : str
            The path of the checkpoint file.
        """
        data = {"format": FORMAT, **{f.name: getattr(self, f.name) for f in fields(self)}}
        # Write a new file and then rename it, so a job killed while writing keeps the last checkpoint
        tmp = f"{path}.tmp"
        with open(tmp, "wb") as handle:
            pickle.dump(data, handle)
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: str) -> "Checkpoint":
        """
        Read a checkpoint written by :meth:`save` or by an older fes-ml (a pickled ``FES.__dict__``).

        Parameters
        ----------
        path : str
            The path of the checkpoint file.

        Returns
        -------
        Checkpoint
            The checkpoint read from the file.
        """
        with open(path, "rb") as handle:
            data = pickle.load(handle)
        if isinstance(data, dict) and data.get("format") == FORMAT:
            known = {f.name for f in fields(cls)}
            return cls(**{key: value for key, value in data.items() if key in known})
        return cls.from_legacy(data)

    @classmethod
    def from_legacy(cls, state: Dict[str, Any]) -> "Checkpoint":
        """
        Convert the attribute dictionary that older versions pickled.

        Parameters
        ----------
        state : dict of str to Any
            The pickled ``FES.__dict__`` of an older fes-ml.

        Returns
        -------
        Checkpoint
            The checkpoint with the values found in ``state``.
        """
        return cls(
            iteration=state.get("_iter"),
            window=state.get("_alc_id"),
            u_kl=state.get("_U_kl"),
            u_kln=state.get("_U_kln"),
            positions_nm=positions_to_nm(state.get("_positions") if "_positions" in state else state.get("_pos")),
            box_nm=box_to_nm(state.get("_pbc")),
            lambda_schedule=state.get("_lambda_schedule"),
            alchemical_atoms=state.get("_alchemical_atoms"),
            modifications_kwargs=state.get("_modifications_kwargs"),
            strategy_name=state.get("_strategy_name", "sire"),  # older checkpoints: the old default
            create_args=tuple(state.get("_create_alchemical_states_args") or ()),
            create_kwargs=state.get("_create_alchemical_states_kwargs"),
            output_prefix=state.get("output_prefix"),
            checkpoint_frequency=state.get("checkpoint_frequency"),
        )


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
