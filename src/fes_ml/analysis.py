"""
Free energies from the window outputs, with MBAR.

:func:`load_windows` reads the output files of the windows and checks that they belong to one run:
one file for each window, the same states, the same temperature and lambda schedule, and the same
setup in the provenance. :func:`mbar` gives the free energies. The ``fes-ml-analyse`` command
(:mod:`fes_ml.cli.analyse`) does both::

    fes-ml-analyse OUTPUT_*/fes_window_*.h5

It also reads the ``.npy`` files of fes-ml 0.3 and earlier: one file of shape (states, samples)
for each window, in window order, or one file of shape (windows, states, samples). These files
have no temperature, so give it with ``temperature_K``.
"""

import logging
import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from . import provenance as _provenance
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
        """The number of states."""
        return int(self.u_kn[0].shape[0])

    @property
    def n_samples(self) -> List[int]:
        """The number of samples of each window."""
        return [u.shape[1] for u in self.u_kn]


@dataclass
class MBARResult:
    """
    The result of :func:`mbar`.

    ``delta_f[i, j]`` is the free energy of state j minus that of state i, in kT, and
    ``d_delta_f[i, j]`` its statistical uncertainty. With a Boresch restraint,
    ``standard_state_correction`` is the free energy, in kT, of releasing the restrained,
    decoupled ligand into the standard volume; :meth:`leg_free_energy` adds it.
    """

    delta_f: np.ndarray
    d_delta_f: np.ndarray
    overlap: np.ndarray
    temperature_K: float
    n_samples: List[int]
    standard_state_correction: float = 0.0

    @property
    def kT_kj_mol(self) -> float:
        """The value of kT in kJ/mol."""
        return GAS_CONSTANT_KJ * self.temperature_K

    def free_energy(self, first: int = 0, last: int = -1, unit: str = "kJ/mol") -> float:
        """
        Return the free energy of state ``last`` minus that of state ``first``, in kJ/mol, kcal/mol or kT.

        Parameters
        ----------
        first : int, optional, default=0
            The index of the first state.
        last : int, optional, default=-1
            The index of the last state.
        unit : str, optional, default="kJ/mol"
            The unit of the result: "kJ/mol", "kcal/mol" or "kT".

        Returns
        -------
        float
            The free energy difference, in ``unit``.

        Raises
        ------
        ValueError
            If ``unit`` is not known.
        """
        return float(self.delta_f[first, last]) * self._scale(unit)

    def uncertainty(self, first: int = 0, last: int = -1, unit: str = "kJ/mol") -> float:
        """
        Return the statistical uncertainty of :meth:`free_energy`.

        Parameters
        ----------
        first : int, optional, default=0
            The index of the first state.
        last : int, optional, default=-1
            The index of the last state.
        unit : str, optional, default="kJ/mol"
            The unit of the result: "kJ/mol", "kcal/mol" or "kT".

        Returns
        -------
        float
            The uncertainty of the free energy difference, in ``unit``. NaN if MBAR could not compute it.

        Raises
        ------
        ValueError
            If ``unit`` is not known.
        """
        return float(self.d_delta_f[first, last]) * self._scale(unit)

    def leg_free_energy(self, unit: str = "kJ/mol") -> float:
        """
        Return the free energy of the leg: from the first state to the last, plus the standard-state correction.

        Parameters
        ----------
        unit : str, optional, default="kJ/mol"
            The unit of the result: "kJ/mol", "kcal/mol" or "kT".

        Returns
        -------
        float
            The free energy of the leg, in ``unit``. Its uncertainty is that of :meth:`free_energy`.
        """
        return (float(self.delta_f[0, -1]) + self.standard_state_correction) * self._scale(unit)

    def _scale(self, unit: str) -> float:
        """
        Return the factor that converts a value in kT to ``unit``.

        Parameters
        ----------
        unit : str
            The unit: "kT", "kJ/mol" or "kcal/mol".

        Returns
        -------
        float
            The value of 1 kT in ``unit``.

        Raises
        ------
        ValueError
            If ``unit`` is not known.
        """
        scales = {"kT": 1.0, "kJ/mol": self.kT_kj_mol, "kcal/mol": self.kT_kj_mol / KJ_PER_KCAL}
        if unit not in scales:
            raise ValueError(f"unit must be one of {sorted(scales)}, not {unit!r}.")
        return scales[unit]

    def summary(self) -> Dict[str, Any]:
        """
        Return the result as JSON data.

        Returns
        -------
        dict of str to Any
            The temperature, the number of samples, the free energy and its uncertainty from the
            first to the last state (in kJ/mol and kcal/mol), the ``delta_f``, ``d_delta_f`` and
            ``overlap`` matrices as lists, the standard-state correction, and the free energy of
            the leg (:meth:`MBARResult.leg_free_energy`).
        """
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
            "standard_state_correction_kj_mol": self.standard_state_correction * self.kT_kj_mol,
            "leg_free_energy_kj_mol": self.leg_free_energy(),
            "leg_free_energy_kcal_mol": self.leg_free_energy(unit="kcal/mol"),
        }


def _read_legacy(path: str) -> List[np.ndarray]:
    """
    Return the windows in a ``.npy`` file of fes-ml 0.3 or earlier.

    Parameters
    ----------
    path : str
        The path of the ``.npy`` file.

    Returns
    -------
    list of numpy.ndarray
        One (states, samples) array for each window in the file.

    Raises
    ------
    ValueError
        If the array has neither 2 nor 3 dimensions.
    """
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
        The samples of all the windows, in window order.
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
    """
    Check that there is one window for each state, and that the samples are usable.

    Parameters
    ----------
    u_kn : list of numpy.ndarray
        One (states, samples) array for each window.
    names : list of str
        One name for each window, for error messages.

    Raises
    ------
    ValueError
        If the number of windows is not the number of states, an array has the wrong shape or
        no samples, or a reduced potential is not finite.
    """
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
    Return the samples of each window that go to MBAR.

    Parameters
    ----------
    windows : Windows
        The samples of all the windows.
    discard : int
        Remove the first ``discard`` samples of each window (equilibration).
    stride : int
        Then keep every ``stride``-th sample.
    decorrelate : bool
        Then find the equilibrated part of each window and keep uncorrelated samples, with
        ``pymbar.timeseries``. The time series is the reduced potential in the state of the window.

    Returns
    -------
    list of numpy.ndarray
        The selected (states, samples) array of each window.

    Raises
    ------
    ValueError
        If ``discard`` or ``stride`` is not valid, or a window has no samples left.
    """
    if discard < 0 or stride < 1:
        raise ValueError("discard must be 0 or more, and stride 1 or more.")
    selected = []
    for k, u in enumerate(windows.u_kn):
        u = u[:, discard::stride]
        if u.shape[1] == 0:
            raise ValueError(f"Window {k} has no samples left after discard={discard} and stride={stride}.")
        if decorrelate:
            from pymbar import timeseries

            t0, g, _ = timeseries.detect_equilibration(u[k])
            indices = timeseries.subsample_correlated_data(u[k, t0:], g=g)
            u = u[:, t0:][:, indices]
            logger.info(f"Window {k}: {t0} samples discarded, statistical inefficiency {g:.1f}, {u.shape[1]} samples kept")
        selected.append(u)
    return selected


def mbar(windows: Windows, discard: int = 0, stride: int = 1, decorrelate: bool = False) -> MBARResult:
    """
    Return the free energies of the states, with MBAR (pymbar).

    The samples are chosen with :func:`select_samples`. Window k must sample state k.

    Parameters
    ----------
    windows : Windows
        The samples of all the windows.
    discard : int, optional, default=0
        Remove the first ``discard`` samples of each window.
    stride : int, optional, default=1
        Then keep every ``stride``-th sample.
    decorrelate : bool, optional, default=False
        Then keep only uncorrelated samples (see :func:`select_samples`).

    Returns
    -------
    MBARResult
        The free energy differences, their uncertainties and the overlap matrix.
    """
    import pymbar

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
        standard_state_correction=standard_state_correction(windows),
    )


def standard_state_correction(windows: Windows) -> float:
    """
    Return the standard-state correction of the Boresch restraints of a run, in kT.

    The restraints are those in the provenance of the window files. The correction is
    :meth:`BoreschRestraintModification.standard_state_correction`, the free energy of releasing
    the restrained, decoupled ligand into the standard volume.

    Parameters
    ----------
    windows : Windows
        The samples of all the windows.

    Returns
    -------
    float
        The correction in kT, summed over the restraints. 0 if the run has no restraint.
    """
    from .alchemical.modifications.boresch_restraint import BoreschRestraintModification

    restraints = windows.provenance[0].get("boresch_restraints", []) if windows.provenance else []
    correction = sum(BoreschRestraintModification.standard_state_correction(r, windows.temperature_K) for r in restraints)
    return float(correction) / (GAS_CONSTANT_KJ * windows.temperature_K)


@dataclass
class LegsResult:
    """
    The free energy of a two-leg calculation, :func:`combine_legs`: the first leg minus the second.

    For a hydration free energy, decouple the solute in vacuum (first leg) and in water (second).
    For a binding free energy, decouple the ligand in solvent (first leg) and in the complex with
    a Boresch restraint (second); the standard-state correction is in the second leg.
    """

    names: List[str]
    legs: List[MBARResult]
    free_energy_kj_mol: float
    uncertainty_kj_mol: float

    def summary(self) -> Dict[str, Any]:
        """
        Return the result as JSON data.

        Returns
        -------
        dict of str to Any
            The free energy and its uncertainty, in kJ/mol and kcal/mol, and the summary of each leg.
        """
        return {
            "free_energy_kj_mol": self.free_energy_kj_mol,
            "uncertainty_kj_mol": self.uncertainty_kj_mol,
            "free_energy_kcal_mol": self.free_energy_kj_mol / KJ_PER_KCAL,
            "uncertainty_kcal_mol": self.uncertainty_kj_mol / KJ_PER_KCAL,
            "legs": {name: leg.summary() for name, leg in zip(self.names, self.legs)},
        }


def combine_legs(names: Sequence[str], legs: Sequence[MBARResult]) -> LegsResult:
    """
    Return the free energy of the first leg minus that of the second, with its uncertainty.

    Each leg's free energy is :meth:`MBARResult.leg_free_energy`. The uncertainties of the two
    legs, which are independent runs, add in quadrature.

    Parameters
    ----------
    names : sequence of str
        The names of the two legs.
    legs : sequence of MBARResult
        The analyses of the two legs.

    Returns
    -------
    LegsResult
        The combined free energy.

    Raises
    ------
    ValueError
        If there are not two legs.
    """
    if len(legs) != 2 or len(names) != 2:
        raise ValueError(f"Give two legs, not {len(legs)}.")
    first, second = legs
    value = first.leg_free_energy() - second.leg_free_energy()
    uncertainty = float(np.hypot(first.uncertainty(), second.uncertainty()))
    return LegsResult(names=list(names), legs=list(legs), free_energy_kj_mol=value, uncertainty_kj_mol=uncertainty)
