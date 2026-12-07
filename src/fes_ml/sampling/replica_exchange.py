"""
Hamiltonian replica exchange: swaps of configurations between neighbour windows.

:meth:`fes_ml.FES.run_replica_exchange` runs all windows together. After each iteration it tries
swaps between neighbour windows (:func:`try_swaps`), with the Metropolis probability of
:func:`exchange_probability` on the reduced potentials that the samples already have.
"""

import math
from typing import List, Optional, Sequence, Tuple

import numpy as np
import openmm.unit as _unit

from ..alchemical import AlchemicalState
from ..io.checkpoint import box_to_nm, box_vectors

Configuration = Tuple[np.ndarray, np.ndarray, np.ndarray]  # positions (nm), velocities (nm/ps), box (nm)


def exchange_probability(u_kl: Sequence[Sequence[float]], first: int, second: int) -> float:
    """
    Return the Metropolis probability to swap the configurations of two windows.

    The probability is min(1, exp(-Δ)), with Δ = u_ij + u_ji - u_ii - u_jj, which keeps the joint
    distribution of all windows (detailed balance).

    Parameters
    ----------
    u_kl : sequence of sequence of float
        ``u_kl[k][l]`` is the reduced potential of the configuration of window k in state l.
    first : int
        The index i of one window.
    second : int
        The index j of the other window.

    Returns
    -------
    float
        The probability to accept the swap, in [0, 1]. It is 0 if Δ is not a number.
    """
    delta = u_kl[first][second] + u_kl[second][first] - u_kl[first][first] - u_kl[second][second]
    if math.isnan(delta):
        return 0.0
    return 1.0 if delta <= 0.0 else math.exp(-delta)


def try_swaps(
    u_kl: Sequence[Sequence[float]],
    iteration: int,
    configurations: List[Configuration],
    replicas: List[int],
    attempts: List[int],
    accepted: List[int],
    rng: np.random.Generator,
) -> None:
    """
    Try swaps between neighbour windows, and swap the configurations of the accepted pairs.

    The pairs (0, 1), (2, 3), ... are tried at even iterations, and (1, 2), (3, 4), ... at odd
    ones, so that no window is in two pairs. The lists are changed in place.

    Parameters
    ----------
    u_kl : sequence of sequence of float
        ``u_kl[k][l]`` is the reduced potential of the configuration of window k in state l.
    iteration : int
        The index of the iteration.
    configurations : list of tuple of numpy.ndarray
        The configuration of each window.
    replicas : list of int
        The replica in each window.
    attempts : list of int
        The number of swaps tried between windows k and k + 1, for each k.
    accepted : list of int
        The number of those swaps that were accepted.
    rng : numpy.random.Generator
        The random numbers of the swaps.
    """
    for first in range(iteration % 2, len(u_kl) - 1, 2):
        second = first + 1
        attempts[first] += 1
        if rng.random() < exchange_probability(u_kl, first, second):
            accepted[first] += 1
            configurations[first], configurations[second] = configurations[second], configurations[first]
            replicas[first], replicas[second] = replicas[second], replicas[first]


def acceptance_rates(attempts: Sequence[int], accepted: Sequence[int]) -> List[Optional[float]]:
    """
    Return the fraction of the swaps between windows k and k + 1 that were accepted, for each k.

    Parameters
    ----------
    attempts : sequence of int
        The number of swaps tried for each pair of neighbour windows.
    accepted : sequence of int
        The number of those swaps that were accepted.

    Returns
    -------
    list of float or None
        The acceptance rate of each pair, or None for a pair with no try yet.
    """
    return [n_accepted / n_attempts if n_attempts else None for n_accepted, n_attempts in zip(accepted, attempts)]


def configuration(alchemical_state: AlchemicalState) -> Configuration:
    """
    Return the configuration that the Context of a window holds.

    Parameters
    ----------
    alchemical_state : AlchemicalState
        The state of the window. It is activated first.

    Returns
    -------
    tuple of numpy.ndarray
        The positions (nm), the velocities (nm/ps) and the box vectors (nm, one per row).
    """
    alchemical_state.activate()
    state = alchemical_state.context.getState(getPositions=True, getVelocities=True)
    positions = state.getPositions(asNumpy=True).value_in_unit(_unit.nanometer)
    velocities = state.getVelocities(asNumpy=True).value_in_unit(_unit.nanometer / _unit.picosecond)
    box = box_to_nm(state.getPeriodicBoxVectors())
    assert box is not None  # a State always has box vectors
    return np.array(positions), np.array(velocities), box


def set_configuration(alchemical_state: AlchemicalState, configuration: Configuration) -> None:
    """
    Activate a window and give its Context a configuration.

    Parameters
    ----------
    alchemical_state : AlchemicalState
        The state of the window.
    configuration : tuple of numpy.ndarray
        The positions (nm), the velocities (nm/ps) and the box vectors (nm, one per row).
    """
    positions, velocities, box = configuration
    alchemical_state.activate()
    alchemical_state.context.setPeriodicBoxVectors(*box_vectors(box))
    alchemical_state.context.setPositions(positions)
    alchemical_state.context.setVelocities(velocities)
