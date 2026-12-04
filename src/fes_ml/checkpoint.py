"""
Checkpoints of a free-energy run, as plain data (R4).

A checkpoint stores what is needed to resume: progress counters, the reduced potentials sampled
so far, the last configuration (NumPy arrays in nm), and the arguments that created the
alchemical states. It no longer pickles the ``FES`` object, so renaming an attribute of ``FES``
cannot break restarts. The file is still a pickle, because the creation arguments may hold
arbitrary objects (integrators, quantities). Checkpoints written by older versions, which pickled
``FES.__dict__``, are read too.
"""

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

    iteration: Optional[int] = None  # next iteration of the window being sampled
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

    def save(self, path: str) -> None:
        """Write the checkpoint to ``path``."""
        data = {"format": FORMAT, **{f.name: getattr(self, f.name) for f in fields(self)}}
        with open(path, "wb") as handle:
            pickle.dump(data, handle)

    @classmethod
    def load(cls, path: str) -> "Checkpoint":
        """Read a checkpoint written by :meth:`save` or by an older fes-ml (a pickled ``FES.__dict__``)."""
        with open(path, "rb") as handle:
            data = pickle.load(handle)
        if isinstance(data, dict) and data.get("format") == FORMAT:
            known = {f.name for f in fields(cls)}
            return cls(**{key: value for key, value in data.items() if key in known})
        return cls.from_legacy(data)

    @classmethod
    def from_legacy(cls, state: Dict[str, Any]) -> "Checkpoint":
        """Convert the attribute dictionary that older versions pickled."""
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
            strategy_name=state.get("_strategy_name", "sire"),  # older checkpoints: the old default (B5)
            create_args=tuple(state.get("_create_alchemical_states_args") or ()),
            create_kwargs=state.get("_create_alchemical_states_kwargs"),
            output_prefix=state.get("output_prefix"),
            checkpoint_frequency=state.get("checkpoint_frequency"),
        )


def positions_to_nm(positions: Any) -> Optional[np.ndarray]:
    """Positions (a Quantity, a list of Vec3 in nm, or an array in nm) as an N x 3 array in nm."""
    if positions is None:
        return None
    if isinstance(positions, _unit.Quantity):
        positions = positions.value_in_unit(_unit.nanometer)
    return np.array([[v[0], v[1], v[2]] for v in positions], dtype=float)


def box_to_nm(box: Any) -> Optional[np.ndarray]:
    """Box vectors as a 3 x 3 array in nm."""
    if box is None:
        return None
    return np.array(
        [[v[0], v[1], v[2]] for v in (b.value_in_unit(_unit.nanometer) if isinstance(b, _unit.Quantity) else b for b in box)], dtype=float
    )


def box_vectors(box_nm: np.ndarray) -> Tuple[Any, Any, Any]:
    """Box vectors for ``Context.setPeriodicBoxVectors``."""
    return tuple(_mm.Vec3(*map(float, row)) * _unit.nanometer for row in box_nm)  # type: ignore[return-value]
