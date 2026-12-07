"""
Window output files.

Each window of a run writes one HDF5 file, ``<output_prefix>_window_<k>.h5``. It holds:

- ``reduced_potentials``: an array of shape (states, samples). Column n is the reduced potential
  u = U / kT of sample n of this window, evaluated in every state. A column is added and written
  to disk at each iteration.
- ``provenance``: the provenance records of the window (JSON text, see :mod:`fes_ml.provenance`).
- attributes: ``format``, ``window``, ``temperature_K``, ``state_labels`` and ``lambda_schedule``
  (JSON text).

:mod:`fes_ml.analysis` reads these files.
"""

import json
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
                self._file.close()
                raise ValueError(f"{path} has {samples.shape[1]} samples, but the checkpoint has {keep_samples}.")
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
