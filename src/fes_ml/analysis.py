"""
Free energies from the window outputs, with MBAR.

:func:`load_windows` reads the output files of the windows and checks that they belong to one run:
one file for each window, the same states, the same temperature and lambda schedule, and the same
setup in the provenance. :func:`mbar` gives the free energies. The ``fes-ml-analyse`` command does
both::

    fes-ml-analyse OUTPUT_*/fes_window_*.h5

It also reads the ``.npy`` files of fes-ml 0.3 and earlier: one file of shape (states, samples)
for each window, in window order, or one file of shape (windows, states, samples). These files
have no temperature, so give it with ``temperature_K``.
"""

import argparse
import json
import logging
import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from . import provenance as _provenance
from ._optional import require
from .output import WindowData, read_window

logger = logging.getLogger(__name__)

# Molar gas constant in kJ/(mol K) (CODATA 2018, exact), and the thermochemical calorie
GAS_CONSTANT_KJ = 0.008314462618
KJ_PER_KCAL = 4.184


@dataclass
class Windows:
    """The samples of all the windows of a run."""

    u_kn: List[np.ndarray]  # one (states, samples) array for each window, in window order
    temperature_K: float
    state_labels: List[str] = field(default_factory=list)
    lambda_schedule: Optional[Dict[str, Any]] = None
    provenance: List[Dict[str, Any]] = field(default_factory=list)  # the first record of each window

    @property
    def n_states(self) -> int:
        return int(self.u_kn[0].shape[0])

    @property
    def n_samples(self) -> List[int]:
        return [u.shape[1] for u in self.u_kn]


@dataclass
class MBARResult:
    """
    The result of :func:`mbar`.

    ``delta_f[i, j]`` is the free energy of state j minus that of state i, in kT, and
    ``d_delta_f[i, j]`` its statistical uncertainty.
    """

    delta_f: np.ndarray
    d_delta_f: np.ndarray
    overlap: np.ndarray
    temperature_K: float
    n_samples: List[int]

    @property
    def kT_kj_mol(self) -> float:
        return GAS_CONSTANT_KJ * self.temperature_K

    def free_energy(self, first: int = 0, last: int = -1, unit: str = "kJ/mol") -> float:
        """The free energy of state ``last`` minus that of state ``first``, in kJ/mol, kcal/mol or kT."""
        return float(self.delta_f[first, last]) * self._scale(unit)

    def uncertainty(self, first: int = 0, last: int = -1, unit: str = "kJ/mol") -> float:
        """The statistical uncertainty of :meth:`free_energy`."""
        return float(self.d_delta_f[first, last]) * self._scale(unit)

    def _scale(self, unit: str) -> float:
        scales = {"kT": 1.0, "kJ/mol": self.kT_kj_mol, "kcal/mol": self.kT_kj_mol / KJ_PER_KCAL}
        if unit not in scales:
            raise ValueError(f"unit must be one of {sorted(scales)}, not {unit!r}.")
        return scales[unit]

    def summary(self) -> Dict[str, Any]:
        """The result as JSON data."""
        return {
            "temperature_K": self.temperature_K,
            "n_samples": self.n_samples,
            "free_energy_kj_mol": self.free_energy(),
            "uncertainty_kj_mol": self.uncertainty(),
            "free_energy_kcal_mol": self.free_energy(unit="kcal/mol"),
            "uncertainty_kcal_mol": self.uncertainty(unit="kcal/mol"),
            "delta_f_kT": self.delta_f.tolist(),
            "d_delta_f_kT": self.d_delta_f.tolist(),
            "overlap": self.overlap.tolist(),
        }


def _read_legacy(path: str) -> List[np.ndarray]:
    """The windows in a ``.npy`` file of fes-ml 0.3 or earlier."""
    array = np.load(path)
    if array.ndim == 2:
        return [np.asarray(array, dtype=float)]
    if array.ndim == 3:
        return [np.asarray(u, dtype=float) for u in array]
    raise ValueError(f"{path} has shape {array.shape}: expected (states, samples) or (windows, states, samples).")


def load_windows(paths: Sequence[str], temperature_K: Optional[float] = None, strict: bool = True) -> Windows:
    """
    Read the output files of the windows of a run, and check that they belong together.

    Parameters
    ----------
    paths : list of str
        Window output files (``.h5``), in any order, or ``.npy`` files of fes-ml 0.3 and earlier,
        in window order.
    temperature_K : float, optional
        The temperature. Needed for ``.npy`` files. For ``.h5`` files it must agree with the files.
    strict : bool, optional, default=True
        Raise a ``ValueError`` when the provenance shows that the windows ran with other package
        versions, another fes-ml commit, or another platform or integrator. With False, log a
        warning.

    Returns
    -------
    Windows
    """
    if not paths:
        raise ValueError("No window files given.")
    legacy = [path for path in paths if str(path).endswith(".npy")]
    if legacy and len(legacy) != len(paths):
        raise ValueError("Give either .h5 window files or .npy files, not both.")
    if legacy:
        if temperature_K is None:
            raise ValueError(".npy files have no temperature: give temperature_K.")
        u_kn = [u for path in paths for u in _read_legacy(path)]
        _check_shapes(u_kn, [str(i) for i in range(len(u_kn))])
        return Windows(u_kn=u_kn, temperature_K=float(temperature_K))

    data: List[WindowData] = sorted((read_window(path) for path in paths), key=lambda d: d.window)
    windows = [d.window for d in data]
    if len(set(windows)) != len(windows):
        raise ValueError(f"More than one file for windows {sorted({w for w in windows if windows.count(w) > 1})}.")
    missing = sorted(set(range(data[0].u_kn.shape[0])) - set(windows))
    if missing:
        raise ValueError(f"No file for windows {missing}.")
    _check_shapes([d.u_kn for d in data], [str(d.path) for d in data])

    first = data[0]
    for d in data[1:]:
        if d.state_labels != first.state_labels:
            raise ValueError(f"{d.path} and {first.path} have different states.")
        if d.lambda_schedule != first.lambda_schedule:
            raise ValueError(f"{d.path} and {first.path} have different lambda schedules.")
        if not np.isclose(d.temperature_K, first.temperature_K, rtol=0, atol=1e-6):
            raise ValueError(f"{d.path} is at {d.temperature_K} K and {first.path} at {first.temperature_K} K.")
    if temperature_K is not None and not np.isclose(temperature_K, first.temperature_K, rtol=0, atol=1e-6):
        raise ValueError(f"temperature_K is {temperature_K} K, but the windows are at {first.temperature_K} K.")

    records = [d.provenance[0] if d.provenance else {} for d in data]
    for d, record in zip(data[1:], records[1:]):
        changed = _provenance.differences(records[0], record) if record and records[0] else {}
        if changed:
            message = f"{d.path} and {first.path} ran with a different setup: {changed}"
            if strict:
                raise ValueError(message + ". Pass strict=False (--allow-mixed) to use them together.")
            warnings.warn(message, stacklevel=2)

    return Windows(
        u_kn=[d.u_kn for d in data],
        temperature_K=float(first.temperature_K),
        state_labels=first.state_labels,
        lambda_schedule=first.lambda_schedule,
        provenance=records,
    )


def _check_shapes(u_kn: List[np.ndarray], names: List[str]) -> None:
    n_states = u_kn[0].shape[0]
    if len(u_kn) != n_states:
        raise ValueError(f"There are {len(u_kn)} windows and {n_states} states: MBAR needs a window for each state.")
    for u, name in zip(u_kn, names):
        if u.ndim != 2 or u.shape[0] != n_states:
            raise ValueError(f"{name} has shape {u.shape}: expected ({n_states}, samples).")
        if u.shape[1] == 0:
            raise ValueError(f"{name} has no samples.")
        if not np.all(np.isfinite(u)):
            raise ValueError(f"{name} has reduced potentials that are not finite.")


def select_samples(windows: Windows, discard: int = 0, stride: int = 1, decorrelate: bool = False) -> List[np.ndarray]:
    """
    The samples of each window that go to MBAR.

    Parameters
    ----------
    discard : int
        Remove the first ``discard`` samples of each window (equilibration).
    stride : int
        Then keep every ``stride``-th sample.
    decorrelate : bool
        Then find the equilibrated part of each window and keep uncorrelated samples, with
        ``pymbar.timeseries``. The time series is the reduced potential in the state of the window.
    """
    if discard < 0 or stride < 1:
        raise ValueError("discard must be 0 or more, and stride 1 or more.")
    selected = []
    for k, u in enumerate(windows.u_kn):
        u = u[:, discard::stride]
        if u.shape[1] == 0:
            raise ValueError(f"Window {k} has no samples left after discard={discard} and stride={stride}.")
        if decorrelate:
            timeseries = require("MBAR analysis", "pymbar.timeseries")
            t0, g, _ = timeseries.detect_equilibration(u[k])
            indices = timeseries.subsample_correlated_data(u[k, t0:], g=g)
            u = u[:, t0:][:, indices]
            logger.info(f"Window {k}: {t0} samples discarded, statistical inefficiency {g:.1f}, {u.shape[1]} samples kept")
        selected.append(u)
    return selected


def mbar(windows: Windows, discard: int = 0, stride: int = 1, decorrelate: bool = False) -> MBARResult:
    """
    The free energies of the states, with MBAR (pymbar).

    The samples are chosen with :func:`select_samples`. Window k must sample state k.
    """
    pymbar = require("MBAR analysis", "pymbar")
    selected = select_samples(windows, discard, stride, decorrelate)
    n_k = [u.shape[1] for u in selected]
    estimator = pymbar.MBAR(np.concatenate(selected, axis=1), n_k, solver_protocol="robust")
    try:
        result = estimator.compute_free_energy_differences(compute_uncertainty=True)
        d_delta_f = np.asarray(result["dDelta_f"], dtype=float)
    except Exception as error:  # the uncertainty can fail for bad overlap (pymbar issue 419)
        logger.warning(f"MBAR could not compute the uncertainty: {error}")
        result = estimator.compute_free_energy_differences(compute_uncertainty=False)
        d_delta_f = np.full_like(np.asarray(result["Delta_f"], dtype=float), np.nan)
    return MBARResult(
        delta_f=np.asarray(result["Delta_f"], dtype=float),
        d_delta_f=d_delta_f,
        overlap=np.asarray(estimator.compute_overlap()["matrix"], dtype=float),
        temperature_K=windows.temperature_K,
        n_samples=n_k,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    """The ``fes-ml-analyse`` command."""
    parser = argparse.ArgumentParser(prog="fes-ml-analyse", description="Free energy of a fes-ml run with MBAR.")
    parser.add_argument("files", nargs="+", help="window output files (.h5), or .npy files of fes-ml 0.3 in window order")
    parser.add_argument("--temperature", type=float, help="temperature in K (needed for .npy files)")
    parser.add_argument("--discard", type=int, default=0, help="samples to remove from the start of each window")
    parser.add_argument("--stride", type=int, default=1, help="keep every n-th sample")
    parser.add_argument("--decorrelate", action="store_true", help="detect equilibration and keep uncorrelated samples")
    parser.add_argument("--allow-mixed", action="store_true", help="use windows that ran with a different setup")
    parser.add_argument("--json", help="write the result to this JSON file")
    args = parser.parse_args(argv)

    windows = load_windows(args.files, temperature_K=args.temperature, strict=not args.allow_mixed)
    result = mbar(windows, args.discard, args.stride, args.decorrelate)
    overlap = min(result.overlap[i, i + 1] for i in range(windows.n_states - 1)) if windows.n_states > 1 else 1.0
    print(f"{windows.n_states} states at {result.temperature_K:g} K, samples per window: {result.n_samples}")
    print(f"f(last state) - f(first state) = {result.free_energy():.3f} +- {result.uncertainty():.3f} kJ/mol")
    print(f"                               = {result.free_energy(unit='kcal/mol'):.3f} +- {result.uncertainty(unit='kcal/mol'):.3f} kcal/mol")
    print(f"Smallest overlap between neighbouring states: {overlap:.3f}")
    if overlap < 0.03:
        print("The overlap is low: add states between the neighbours with low overlap.")
    if args.json:
        with open(args.json, "w") as handle:
            json.dump(result.summary(), handle, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
