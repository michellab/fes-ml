"""
Window output files.

Each window of a run writes one HDF5 file, ``<output_prefix>_window_<k>.h5``. It holds:

- ``reduced_potentials``: an array of shape (states, samples). Column n is the reduced potential
  u = U / kT of sample n of this window, evaluated in every state. A column is added and written
  to disk at each iteration.
- ``provenance``: the provenance records of the window (JSON text, see :mod:`fes_ml.io.provenance`).
- attributes: ``format``, ``window``, ``temperature_K``, ``state_labels`` and ``lambda_schedule``
  (JSON text).

A run of non-equilibrium switches (:meth:`fes_ml.FES.run_switching`) writes one HDF5 file,
``<output_prefix>_switching.h5``. It holds:

- ``forward_work`` and ``reverse_work``: the reduced work W / kT of each switch from the first
  state to the last, and from the last state to the first. A value is added and written to disk
  after each switch.
- ``provenance``: as in a window file.
- attributes: ``format``, ``temperature_K``, ``state_labels``, ``lambda_schedule`` (JSON text) and
  ``nsteps``, the number of steps of each switch.

:mod:`fes_ml.analysis` reads these files.
"""

import json
import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import h5py
import numpy as np

FORMAT = 1


def window_file(output_prefix: str, window: int) -> str:
    """
    Return the path of the output file of ``window``.

    Parameters
    ----------
    output_prefix : str
        The output prefix of the run.
    window : int
        The index of the window.

    Returns
    -------
    str
        The path ``<output_prefix>_window_<window>.h5``.
    """
    return f"{output_prefix}_window_{window}.h5"


@dataclass
class WindowData:
    """The content of a window output file."""

    window: int
    temperature_K: float
    u_kn: np.ndarray  # (states, samples)
    state_labels: List[str] = field(default_factory=list)
    lambda_schedule: Optional[Dict[str, Any]] = None
    provenance: List[Dict[str, Any]] = field(default_factory=list)
    path: Optional[str] = None


class WindowWriter:
    """
    Write the output file of one window, one sample at a time.

    Parameters
    ----------
    path : str
        The file to write.
    window : int
        The index of the window.
    temperature_K : float
        The temperature of the window, in kelvin.
    state_labels : list of str
        One label for each state in which the samples are evaluated.
    lambda_schedule : dict, optional
        The lambda schedule of the run.
    keep_samples : int, optional
        None starts a new file. A number continues the existing file after its first
        ``keep_samples`` samples, and removes the samples after them: a restart continues from the
        checkpoint, so the samples after the checkpoint are made again.
    """

    def __init__(
        self,
        path: str,
        window: int,
        temperature_K: float,
        state_labels: Sequence[str],
        lambda_schedule: Optional[Dict[str, Any]] = None,
        keep_samples: Optional[int] = None,
    ) -> None:
        """Create the file, or open it to continue it (see the class docstring for the parameters)."""
        self.path = path
        n_states = len(state_labels)
        if keep_samples is None:
            self._file = h5py.File(path, "w")
            self._file.attrs.update(
                format=FORMAT,
                window=window,
                temperature_K=float(temperature_K),
                state_labels=json.dumps(list(state_labels)),
                lambda_schedule=json.dumps(lambda_schedule),
            )
            self._file.create_dataset("reduced_potentials", shape=(n_states, 0), maxshape=(n_states, None), dtype="f8", chunks=(n_states, 64))
            self._file.create_dataset("provenance", shape=(0,), maxshape=(None,), dtype=h5py.string_dtype())
        else:
            self._file = h5py.File(path, "a")
            found = (self._file.attrs.get("window"), self._file["reduced_potentials"].shape[0])
            if found != (window, n_states):
                self._file.close()
                raise ValueError(f"{path} holds window {found[0]} with {found[1]} states, not window {window} with {n_states} states.")
            samples = self._file["reduced_potentials"]
            if samples.shape[1] < keep_samples:
                found_samples = samples.shape[1]  # read before closing the file
                self._file.close()
                raise ValueError(f"{path} has {found_samples} samples, but the checkpoint has {keep_samples}.")
            samples.resize(keep_samples, axis=1)
        self._file.flush()

    def add_sample(self, reduced_potentials: Sequence[float]) -> None:
        """
        Add one sample: its reduced potential in every state.

        Parameters
        ----------
        reduced_potentials : sequence of float
            The reduced potential of the sample in each state, in the order of the state labels.
        """
        samples = self._file["reduced_potentials"]
        n = samples.shape[1]
        samples.resize(n + 1, axis=1)
        samples[:, n] = np.asarray(reduced_potentials, dtype=float)
        self._file.flush()

    def add_provenance(self, record: Dict[str, Any]) -> None:
        """
        Add a provenance record.

        Parameters
        ----------
        record : dict of str to Any
            The provenance record. It is stored as JSON text.
        """
        records = self._file["provenance"]
        records.resize(records.shape[0] + 1, axis=0)
        records[-1] = json.dumps(record, sort_keys=True)
        self._file.flush()

    def close(self) -> None:
        """Close the file."""
        if self._file.id.valid:
            self._file.close()

    def __enter__(self) -> "WindowWriter":
        """Return the writer."""
        return self

    def __exit__(self, *exc: Any) -> None:
        """Close the file."""
        self.close()


def replica_exchange_file(output_prefix: str) -> str:
    """
    Return the path of the swap statistics of a replica exchange run.

    Parameters
    ----------
    output_prefix : str
        The output prefix of the run.

    Returns
    -------
    str
        The path ``<output_prefix>_replica_exchange.json``.
    """
    return f"{output_prefix}_replica_exchange.json"


def read_exchange_statistics(window_files: Sequence[str]) -> Optional[Dict[str, Any]]:
    """
    Return the swap statistics of the replica exchange run that wrote ``window_files``.

    Parameters
    ----------
    window_files : sequence of str
        The window files ``<output_prefix>_window_<k>.h5`` of one run.

    Returns
    -------
    dict of str to Any or None
        The content of ``<output_prefix>_replica_exchange.json``, or None if the files do not have
        one output prefix or the run was not a replica exchange.
    """
    prefixes = {re.sub(r"_window_\d+\.h5$", "", path) for path in window_files}
    if len(prefixes) != 1 or any(prefix in window_files for prefix in prefixes):
        return None
    path = replica_exchange_file(prefixes.pop())
    if not os.path.exists(path):
        return None
    with open(path) as handle:
        statistics: Dict[str, Any] = json.load(handle)
    return statistics


def switching_file(output_prefix: str) -> str:
    """
    Return the path of the switching output file of a run.

    Parameters
    ----------
    output_prefix : str
        The output prefix of the run.

    Returns
    -------
    str
        The path ``<output_prefix>_switching.h5``.
    """
    return f"{output_prefix}_switching.h5"


@dataclass
class SwitchingData:
    """The content of a switching output file."""

    temperature_K: float
    forward_work: np.ndarray  # reduced work of each switch from the first state to the last
    reverse_work: np.ndarray  # reduced work of each switch from the last state to the first
    nsteps: int
    state_labels: List[str] = field(default_factory=list)
    lambda_schedule: Optional[Dict[str, Any]] = None
    provenance: List[Dict[str, Any]] = field(default_factory=list)
    path: Optional[str] = None
    lambda_interval: int = 1  # steps between changes of the parameters


class SwitchingWriter:
    """
    Write the output file of a run of non-equilibrium switches, one work value at a time.

    Parameters
    ----------
    path : str
        The file to write.
    temperature_K : float
        The temperature of the run, in kelvin.
    state_labels : list of str
        The labels of the states of the schedule, from the first to the last.
    nsteps : int
        The number of steps of each switch.
    lambda_schedule : dict, optional
        The lambda schedule of the run.
    lambda_interval : int, optional, default=1
        The number of steps between changes of the parameters.
    append : bool, optional, default=False
        Add the works to an existing file of the same switches, instead of a new file.

    Raises
    ------
    ValueError
        If ``append`` is True and the file holds switches of another schedule, temperature,
        number of steps or ``lambda_interval``: their works do not belong together.
    """

    def __init__(
        self,
        path: str,
        temperature_K: float,
        state_labels: Sequence[str],
        nsteps: int,
        lambda_schedule: Optional[Dict[str, Any]] = None,
        lambda_interval: int = 1,
        append: bool = False,
    ) -> None:
        """Create the file, or open it to add works (see the class docstring for the parameters)."""
        self.path = path
        attributes = {
            "temperature_K": float(temperature_K),
            "state_labels": json.dumps(list(state_labels)),
            "lambda_schedule": json.dumps(lambda_schedule),
            "nsteps": int(nsteps),
            "lambda_interval": int(lambda_interval),
        }
        if append:
            self._file = h5py.File(path, "a")
            found = {key: self._file.attrs.get(key, 1 if key == "lambda_interval" else None) for key in attributes}
            changed = [key for key, value in attributes.items() if found[key] != value]
            if changed:
                self._file.close()
                raise ValueError(f"{path} holds switches with other {', '.join(changed)}: start a new file.")
        else:
            self._file = h5py.File(path, "w")
            self._file.attrs.update(format=FORMAT, **attributes)
            for name in ("forward_work", "reverse_work"):
                self._file.create_dataset(name, shape=(0,), maxshape=(None,), dtype="f8", chunks=(64,))
            self._file.create_dataset("provenance", shape=(0,), maxshape=(None,), dtype=h5py.string_dtype())
        self._file.flush()

    def add_work(self, direction: str, work: float) -> None:
        """
        Add the reduced work of one switch.

        Parameters
        ----------
        direction : str
            "forward" (from the first state to the last) or "reverse".
        work : float
            The reduced work W / kT of the switch.
        """
        works = self._file[f"{direction}_work"]
        works.resize(works.shape[0] + 1, axis=0)
        works[-1] = float(work)
        self._file.flush()

    def add_provenance(self, record: Dict[str, Any]) -> None:
        """
        Add a provenance record.

        Parameters
        ----------
        record : dict of str to Any
            The provenance record. It is stored as JSON text.
        """
        records = self._file["provenance"]
        records.resize(records.shape[0] + 1, axis=0)
        records[-1] = json.dumps(record, sort_keys=True)
        self._file.flush()

    def close(self) -> None:
        """Close the file."""
        if self._file.id.valid:
            self._file.close()

    def __enter__(self) -> "SwitchingWriter":
        """Return the writer."""
        return self

    def __exit__(self, *exc: Any) -> None:
        """Close the file."""
        self.close()


def read_switching(path: str) -> SwitchingData:
    """
    Read a switching output file.

    Parameters
    ----------
    path : str
        The path of the switching file.

    Returns
    -------
    SwitchingData
        The content of the file.

    Raises
    ------
    ValueError
        If the file has a newer format than this fes-ml can read.
    """
    with h5py.File(path, "r") as handle:
        version = int(handle.attrs.get("format", 0))
        if version > FORMAT:
            raise ValueError(f"{path} has format {version}. This fes-ml reads format {FORMAT} or older: update fes-ml.")
        return SwitchingData(
            temperature_K=float(handle.attrs["temperature_K"]),
            forward_work=np.array(handle["forward_work"], dtype=float),
            reverse_work=np.array(handle["reverse_work"], dtype=float),
            nsteps=int(handle.attrs["nsteps"]),
            lambda_interval=int(handle.attrs.get("lambda_interval", 1)),
            state_labels=json.loads(handle.attrs["state_labels"]),
            lambda_schedule=json.loads(handle.attrs["lambda_schedule"]),
            provenance=[json.loads(text) for text in handle["provenance"].asstr()[()]],
            path=path,
        )


def read_window(path: str) -> WindowData:
    """
    Read a window output file.

    Parameters
    ----------
    path : str
        The path of the window file.

    Returns
    -------
    WindowData
        The content of the file.

    Raises
    ------
    ValueError
        If the file has a newer format than this fes-ml can read.
    """
    with h5py.File(path, "r") as handle:
        version = int(handle.attrs.get("format", 0))
        if version > FORMAT:
            raise ValueError(f"{path} has format {version}. This fes-ml reads format {FORMAT} or older: update fes-ml.")
        return WindowData(
            window=int(handle.attrs["window"]),
            temperature_K=float(handle.attrs["temperature_K"]),
            u_kn=np.array(handle["reduced_potentials"], dtype=float),
            state_labels=json.loads(handle.attrs["state_labels"]),
            lambda_schedule=json.loads(handle.attrs["lambda_schedule"]),
            provenance=[json.loads(text) for text in handle["provenance"].asstr()[()]],
            path=path,
        )
