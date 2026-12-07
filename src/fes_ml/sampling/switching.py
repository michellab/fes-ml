"""
Non-equilibrium switches between the end states of a λ schedule, in one shared Context.

A switch starts from a configuration of the equilibrium sampling of one end state, and moves the
λ global parameters to the other end state over ``nsteps`` steps of dynamics. Each step first
changes the parameters by one increment, which adds U(λ_new, x) - U(λ_old, x) to the work, and
then moves the atoms by one step. The work is in units of kT. :mod:`fes_ml.analysis` turns the
works of forward and reverse switches into free energies (Jarzynski, BAR).

The path between the end states goes through the windows of the schedule: window i is at
progress i / (windows - 1), and each global parameter changes linearly between neighbouring
windows. Several λ parameters can so switch together, or one after the other.

The work needs only the energy of the force groups whose forces use a λ that changes: the other
groups give the same energy before and after an increment. A switch evaluates only these groups.
With ``lambda_interval`` above 1, the parameters change every ``lambda_interval`` steps, in larger
increments, and the energy is evaluated less often. The work is exact for this protocol too.
"""

import logging
import math
from typing import Callable, Dict, List, Optional, Sequence, Set

import openmm as _mm
import openmm.unit as _unit

from ..alchemical import AlchemicalState
from .shared_context import _torch_force_parameters

logger = logging.getLogger(__name__)


def switching_path(states: Sequence[AlchemicalState]) -> List[Dict[str, float]]:
    """
    Return the global parameters of each window, from the first window to the last.

    Parameters
    ----------
    states : sequence of AlchemicalState
        The windows of the schedule. They must share one Context.

    Returns
    -------
    list of dict of str to float
        The global-parameter values of each window.

    Raises
    ------
    ValueError
        If there are fewer than two windows, or the windows do not share one Context.
    """
    if len(states) < 2:
        raise ValueError("A switch needs at least two windows: the two end states.")
    shared = states[0].shared
    if shared is None or any(state.shared is not shared or state.parameters is None for state in states):
        raise ValueError("Non-equilibrium switches need windows that share one Context: pass shared_context=True.")
    return [dict(state.parameters or {}) for state in states]


def interpolate(path: Sequence[Dict[str, float]], progress: float) -> Dict[str, float]:
    """
    Return the global parameters at ``progress`` along the path.

    Parameters
    ----------
    path : sequence of dict of str to float
        The global parameters of each window. Window i is at progress i / (len(path) - 1).
    progress : float
        The progress along the path, from 0 (first window) to 1 (last window).

    Returns
    -------
    dict of str to float
        The value of each global parameter, linear between neighbouring windows.
    """
    position = min(max(progress, 0.0), 1.0) * (len(path) - 1)
    index = min(int(position), len(path) - 2)
    fraction = position - index
    before, after = path[index], path[index + 1]
    return {name: (1.0 - fraction) * value + fraction * after[name] for name, value in before.items()}


def _force_parameters(force: _mm.Force) -> List[str]:
    """
    Return the names of the global parameters that the energy of a force uses.

    Parameters
    ----------
    force : openmm.Force
        The force. The parameters of a CustomCVForce include those of its collective variables.

    Returns
    -------
    list of str
        The names of the global parameters. Empty for a force with none.
    """
    names = _torch_force_parameters(force)
    if names is not None:
        return names
    names = []
    if hasattr(force, "getNumGlobalParameters"):
        names += [force.getGlobalParameterName(i) for i in range(force.getNumGlobalParameters())]
    if isinstance(force, _mm.CustomCVForce):
        for i in range(force.getNumCollectiveVariables()):
            names += _force_parameters(force.getCollectiveVariable(i))
    return names


def dependent_groups(system: _mm.System, path: Sequence[Dict[str, float]]) -> Optional[Set[int]]:
    """
    Return the force groups whose energy changes along ``path``.

    Parameters
    ----------
    system : openmm.System
        The System of the shared Context.
    path : sequence of dict of str to float
        The global parameters of each window.

    Returns
    -------
    set of int or None
        The groups with a force that uses a global parameter that changes along the path. None if
        that is every group of the System, so that the energy of all groups is needed.
    """
    changing = {name for name in path[0] if any(window[name] != path[0][name] for window in path)}
    groups = set()
    for force in system.getForces():
        if changing & set(_force_parameters(force)):
            groups.add(force.getForceGroup())
            # PME and Ewald can put the reciprocal-space energy in a group of its own
            if isinstance(force, _mm.NonbondedForce) and force.getReciprocalSpaceForceGroup() >= 0:
                groups.add(force.getReciprocalSpaceForceGroup())
    if groups == {force.getForceGroup() for force in system.getForces()} | groups:
        return None
    return groups


def _potential_energy(state: AlchemicalState, groups: Optional[Set[int]] = None) -> float:
    """
    Return the potential energy of the Context of ``state``, in kJ/mol.

    Parameters
    ----------
    state : AlchemicalState
        The state whose Context is evaluated, at its current parameters and positions.
    groups : set of int, optional
        The force groups to evaluate. None evaluates all of them.

    Returns
    -------
    float
        The potential energy in kJ/mol.
    """
    if groups is None:
        energy = state.context.getState(getEnergy=True).getPotentialEnergy()
    else:
        energy = state.context.getState(getEnergy=True, groups=groups).getPotentialEnergy()
    return float(energy.value_in_unit(_unit.kilojoule_per_mole))


def switch(
    state: AlchemicalState,
    path: Sequence[Dict[str, float]],
    nsteps: int,
    kT: _unit.Quantity,
    lambda_interval: int = 1,
    groups: Optional[Set[int]] = None,
) -> float:
    """
    Run one switch along ``path`` from the configuration of the Context, and return its work.

    The Context is left at the end of the path: the caller restores the configuration and the
    parameters it needs.

    Parameters
    ----------
    state : AlchemicalState
        A window of the shared Context. The switch starts at its current configuration.
    path : sequence of dict of str to float
        The global parameters of each window, from the start state of the switch to its end state.
    nsteps : int
        The number of steps of the switch.
    kT : openmm.unit.Quantity
        The molar thermal energy.
    lambda_interval : int, optional, default=1
        The number of steps between changes of the parameters. The parameters change by one
        increment before the first step and then every ``lambda_interval`` steps.
    groups : set of int, optional
        The force groups whose energy changes along the path (:func:`dependent_groups`). None
        evaluates all groups.

    Returns
    -------
    float
        The work of the switch, in kT.
    """
    shared, integrator = state.shared, state.context.getIntegrator()
    assert shared is not None
    kT_kj_mol = float(kT.value_in_unit(_unit.kilojoule_per_mole))
    updates = math.ceil(nsteps / lambda_interval)
    work = 0.0
    energy = _potential_energy(state, groups)
    for update in range(1, updates + 1):
        shared.set_parameters(interpolate(path, update / updates))
        work += _potential_energy(state, groups) - energy
        integrator.step(min(lambda_interval, nsteps - (update - 1) * lambda_interval))
        if update < updates:
            energy = _potential_energy(state, groups)
    return work / kT_kj_mol


def run_switches(
    state: AlchemicalState,
    path: Sequence[Dict[str, float]],
    nswitches: int,
    nsteps: int,
    steps_between: int,
    kT: _unit.Quantity,
    record: Optional[Callable[[float], None]] = None,
    lambda_interval: int = 1,
) -> List[float]:
    """
    Run switches from the equilibrium sampling of ``state``, and return their works.

    Before each switch, ``state`` runs ``steps_between`` steps of equilibrium dynamics. The switch
    starts from the configuration reached. After the switch, the configuration, velocities and
    parameters before it are restored, so the equilibrium sampling of ``state`` goes on.

    Parameters
    ----------
    state : AlchemicalState
        The start state of the switches. It must be the first window of ``path``.
    path : sequence of dict of str to float
        The global parameters of each window, from ``state`` to the end state of the switches.
    nswitches : int
        The number of switches.
    nsteps : int
        The number of steps of each switch.
    steps_between : int
        The number of steps of equilibrium dynamics before each switch.
    kT : openmm.unit.Quantity
        The molar thermal energy.
    record : callable, optional
        A function called with the work of each switch, in kT, as soon as it is known.
    lambda_interval : int, optional, default=1
        The number of steps between changes of the parameters (see :func:`switch`).

    Returns
    -------
    list of float
        The work of each switch, in kT.
    """
    state.activate()
    context = state.context
    groups = dependent_groups(context.getSystem(), path)
    works = []
    for index in range(nswitches):
        state.simulation.step(steps_between)
        saved = context.getState(getPositions=True, getVelocities=True, getParameters=True)
        work = switch(state, path, nsteps, kT, lambda_interval, groups)
        context.setState(saved)
        works.append(work)
        if record is not None:
            record(work)
        logger.info(f"{state} switch {index + 1} / {nswitches}: work {work:.3f} kT")
    return works
