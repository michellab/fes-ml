"""
Free energies from the works of non-equilibrium switches.

:func:`neq` gives the free energy from the works of non-equilibrium switches
(:meth:`fes_ml.FES.run_switching`): Jarzynski's estimator on the forward and on the reverse
switches, and BAR on both (Crooks)::

    fes-ml-analyse OUTPUT_switching.h5
"""

import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import numpy.typing as npt

from .mbar import GAS_CONSTANT_KJ, _scale, restraint_correction

logger = logging.getLogger(__name__)


@dataclass
class NEQResult:
    """
    The result of :func:`neq`.

    ``estimates`` maps each estimator ("bar", "jarzynski_forward", "jarzynski_reverse") to the free
    energy of the last state minus that of the first, in kT, and its statistical uncertainty.
    ``standard_state_correction`` is the correction of the Boresch restraints, in kT (see
    :func:`fes_ml.analysis.mbar.restraint_correction`).
    """

    estimates: Dict[str, Tuple[float, float]]
    forward_work: np.ndarray  # reduced work of each forward switch
    reverse_work: np.ndarray  # reduced work of each reverse switch
    temperature_K: float
    standard_state_correction: float = 0.0

    @property
    def kT_kj_mol(self) -> float:
        """The value of kT in kJ/mol."""
        return GAS_CONSTANT_KJ * self.temperature_K

    @property
    def estimator(self) -> str:
        """The default estimator: BAR if there are switches in both directions, else Jarzynski."""
        return "bar" if "bar" in self.estimates else next(iter(self.estimates))

    def free_energy(self, estimator: Optional[str] = None, unit: str = "kJ/mol") -> float:
        """
        Return the free energy of the last state minus that of the first, in kJ/mol, kcal/mol or kT.

        Parameters
        ----------
        estimator : str, optional
            "bar", "jarzynski_forward" or "jarzynski_reverse". The default is :attr:`estimator`.
        unit : str, optional, default="kJ/mol"
            The unit of the result: "kJ/mol", "kcal/mol" or "kT".

        Returns
        -------
        float
            The free energy difference, in ``unit``.

        Raises
        ------
        ValueError
            If ``estimator`` has no estimate, or ``unit`` is not known.
        """
        return self._estimate(estimator)[0] * _scale(self.kT_kj_mol, unit)

    def uncertainty(self, estimator: Optional[str] = None, unit: str = "kJ/mol") -> float:
        """
        Return the statistical uncertainty of :meth:`free_energy`.

        Parameters
        ----------
        estimator : str, optional
            "bar", "jarzynski_forward" or "jarzynski_reverse". The default is :attr:`estimator`.
        unit : str, optional, default="kJ/mol"
            The unit of the result: "kJ/mol", "kcal/mol" or "kT".

        Returns
        -------
        float
            The uncertainty of the free energy difference, in ``unit``.

        Raises
        ------
        ValueError
            If ``estimator`` has no estimate, or ``unit`` is not known.
        """
        return self._estimate(estimator)[1] * _scale(self.kT_kj_mol, unit)

    def leg_free_energy(self, unit: str = "kJ/mol") -> float:
        """
        Return the free energy of the leg: :meth:`free_energy` with the default estimator, plus the standard-state correction.

        With it, :func:`fes_ml.analysis.combine_legs` takes switching results as legs.

        Parameters
        ----------
        unit : str, optional, default="kJ/mol"
            The unit of the result: "kJ/mol", "kcal/mol" or "kT".

        Returns
        -------
        float
            The free energy of the leg, in ``unit``. Its uncertainty is that of :meth:`free_energy`.
        """
        return self.free_energy(unit=unit) + self.standard_state_correction * _scale(self.kT_kj_mol, unit)

    def _estimate(self, estimator: Optional[str]) -> Tuple[float, float]:
        """
        Return the free energy and the uncertainty of an estimator, in kT.

        Parameters
        ----------
        estimator : str or None
            The estimator. None gives :attr:`estimator`.

        Returns
        -------
        tuple of (float, float)
            The free energy difference and its uncertainty, in kT.

        Raises
        ------
        ValueError
            If ``estimator`` has no estimate.
        """
        name = self.estimator if estimator is None else estimator
        if name not in self.estimates:
            raise ValueError(f"No {name!r} estimate: the estimates are {sorted(self.estimates)}.")
        return self.estimates[name]

    def summary(self) -> Dict[str, Any]:
        """
        Return the result as JSON data.

        Returns
        -------
        dict of str to Any
            The temperature, the number of switches, the free energy and its uncertainty from the
            first to the last state with the default estimator (in kJ/mol and kcal/mol), the
            estimates of every estimator (in kT), and the works (in kT).
        """
        return {
            "temperature_K": self.temperature_K,
            "n_forward": int(self.forward_work.size),
            "n_reverse": int(self.reverse_work.size),
            "estimator": self.estimator,
            "free_energy_kj_mol": self.free_energy(),
            "uncertainty_kj_mol": self.uncertainty(),
            "free_energy_kcal_mol": self.free_energy(unit="kcal/mol"),
            "uncertainty_kcal_mol": self.uncertainty(unit="kcal/mol"),
            "standard_state_correction_kj_mol": self.standard_state_correction * self.kT_kj_mol,
            "estimates_kT": {name: {"free_energy": value, "uncertainty": error} for name, (value, error) in self.estimates.items()},
            "forward_work_kT": self.forward_work.tolist(),
            "reverse_work_kT": self.reverse_work.tolist(),
        }


def _works(work: Optional[npt.ArrayLike], name: str) -> np.ndarray:
    """
    Return works as a 1D array, and check them.

    Parameters
    ----------
    work : array_like of float or None
        The works, in kT. None gives no works.
    name : str
        The name of the works, for error messages.

    Returns
    -------
    numpy.ndarray
        The works.

    Raises
    ------
    ValueError
        If the works are not a 1D sequence of finite numbers.
    """
    array = np.asarray([] if work is None else work, dtype=float)
    if array.ndim != 1:
        raise ValueError(f"{name} has shape {array.shape}: expected one work per switch.")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} has works that are not finite.")
    return array


def jarzynski(work: npt.ArrayLike) -> Tuple[float, float]:
    """
    Return the free energy from the works of switches in one direction, with Jarzynski's equality.

    dF = -ln <exp(-W)>, with the exponential average taken after a shift by the smallest work
    (log-sum-exp), so that it does not overflow. The uncertainty is the first-order (delta method)
    estimate std(exp(-W)) / (sqrt(N) <exp(-W)>). For reverse switches, the free energy of the end
    state of the forward switches is minus the result.

    Parameters
    ----------
    work : array_like of float
        The work of each switch, in kT.

    Returns
    -------
    tuple of (float, float)
        The free energy of the end state of the switches minus that of their start state, and its
        uncertainty, in kT. The uncertainty is NaN for one switch.

    Raises
    ------
    ValueError
        If there are no works, or a work is not finite.
    """
    works = _works(work, "work")
    if works.size == 0:
        raise ValueError("Jarzynski's estimator needs at least one work.")
    shift = float(works.min())
    weights = np.exp(-(works - shift))
    mean = float(weights.mean())
    error = float(weights.std(ddof=1) / (np.sqrt(works.size) * mean)) if works.size > 1 else float("nan")
    return shift - float(np.log(mean)), error


def bar(forward_work: npt.ArrayLike, reverse_work: npt.ArrayLike) -> Tuple[float, float]:
    """
    Return the free energy from the works of forward and reverse switches, with BAR (pymbar).

    BAR is the maximum-likelihood estimate from Crooks' fluctuation theorem
    P_F(W) / P_R(-W) = exp(W - dF), with W and dF in kT.

    Parameters
    ----------
    forward_work : array_like of float
        The work of each switch from the first state to the last, in kT.
    reverse_work : array_like of float
        The work of each switch from the last state to the first, in kT.

    Returns
    -------
    tuple of (float, float)
        The free energy of the last state minus that of the first, and its uncertainty, in kT.

    Raises
    ------
    ValueError
        If a direction has no works, or a work is not finite.
    """
    forward, reverse = _works(forward_work, "forward_work"), _works(reverse_work, "reverse_work")
    if forward.size == 0 or reverse.size == 0:
        raise ValueError("BAR needs works in both directions.")
    from pymbar import other_estimators

    result = other_estimators.bar(forward, reverse)
    return float(result["Delta_f"]), float(result["dDelta_f"])


def neq(
    forward_work: Optional[npt.ArrayLike],
    reverse_work: Optional[npt.ArrayLike],
    temperature_K: float,
    provenance: Optional[List[Dict[str, Any]]] = None,
    lambda_schedule: Optional[Dict[str, Any]] = None,
) -> NEQResult:
    """
    Return the free energy from the works of non-equilibrium switches.

    Jarzynski's estimator runs on each direction that has works, and BAR (pymbar) when both have.

    Parameters
    ----------
    forward_work : array_like of float or None
        The work of each switch from the first state to the last, in kT.
    reverse_work : array_like of float or None
        The work of each switch from the last state to the first, in kT.
    temperature_K : float
        The temperature of the switches.
    provenance : list of dict, optional
        The provenance records of the switching file. Its Boresch restraints give the
        standard-state correction.
    lambda_schedule : dict, optional
        The λ schedule of the switches, for the λ of each restraint in the last state.

    Returns
    -------
    NEQResult
        The estimates of the free energy of the last state minus that of the first.

    Raises
    ------
    ValueError
        If there are no works, or a work is not finite.
    """
    forward, reverse = _works(forward_work, "forward_work"), _works(reverse_work, "reverse_work")
    if forward.size == 0 and reverse.size == 0:
        raise ValueError("No works given.")
    estimates: Dict[str, Tuple[float, float]] = {}
    if forward.size and reverse.size:
        estimates["bar"] = bar(forward, reverse)
    if forward.size:
        estimates["jarzynski_forward"] = jarzynski(forward)
    if reverse.size:
        value, error = jarzynski(reverse)
        estimates["jarzynski_reverse"] = (-value, error)
    for name, (value, error) in estimates.items():
        logger.info(f"{name}: {value:.3f} +- {error:.3f} kT")
    correction = restraint_correction(provenance or [], float(temperature_K), lambda_schedule)
    return NEQResult(estimates, forward, reverse, float(temperature_K), standard_state_correction=correction)
