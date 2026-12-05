"""Energy evaluation shared by the samplers, and λ windows that share one OpenMM Context."""

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import openmm as _mm
import openmm.unit as _unit

from .alchemical import AlchemicalState


class SharedContext:
    """
    One OpenMM Context that serves several λ windows.

    Each window is a set of global-parameter values. Switching window with :meth:`activate` saves the
    coordinates and velocities of the window that was active and restores those of the new one, so
    each window keeps its own trajectory, as it would with its own Context.
    """

    def __init__(self, context: _mm.Context) -> None:
        """
        Wrap a Context and find which force groups can reuse torch energies.

        Parameters
        ----------
        context : openmm.Context
            The Context that the windows share.
        """
        self.context = context
        self.active: Optional[AlchemicalState] = None
        self._saved: Dict[int, _mm.State] = {}
        self._known = set(context.getParameters().keys())
        self.reuse: Optional[_LinearGroups] = _linear_groups(context.getSystem())

    def set_parameters(self, parameters: Dict[str, float]) -> None:
        """
        Set global parameters without touching coordinates.

        Parameters
        ----------
        parameters : dict of str to float
            The values of the global parameters, by name. Names that the Context does not have are
            skipped.
        """
        for name, value in parameters.items():
            if name in self._known:
                self.context.setParameter(name, value)

    def activate(self, state: AlchemicalState) -> None:
        """
        Make ``state`` the window the Context simulates.

        Parameters
        ----------
        state : AlchemicalState
            The window to activate. Its saved coordinates and velocities, if any, are restored.
        """
        if self.active is state:
            return
        if self.active is not None:
            self._saved[id(self.active)] = self.context.getState(getPositions=True, getVelocities=True)
        self.set_parameters(state.parameters or {})
        saved = self._saved.pop(id(state), None)
        if saved is not None:
            self.context.setState(saved)  # also restores the box and the parameters
        self.active = state


@dataclass(frozen=True)
class _LinearGroups:
    """Force groups whose energy is c0 + sum_p lambda_p * c_p in the global parameters ``parameters``."""

    groups: Set[int]
    others: Set[int]
    parameters: Tuple[str, ...]


def _torch_force_parameters(force: _mm.Force) -> Optional[List[str]]:
    """
    Return the global parameters of a torch force, or None if ``force`` is not one.

    Parameters
    ----------
    force : openmm.Force
        The force to check: a TorchForce, a PythonTorchForce, a PythonForce or another force.

    Returns
    -------
    list of str or None
        The names of the global parameters of the torch force, or None if it is not a torch force.
    """
    try:
        import openmmtorch
    except ImportError:
        openmmtorch = None
    # A System gives plugin forces as plain Force objects: openmm-torch casts them back
    if openmmtorch is not None and openmmtorch.TorchForce.isinstance(force):
        force = openmmtorch.TorchForce.cast(force)
        return [force.getGlobalParameterName(i) for i in range(force.getNumGlobalParameters())]
    python_torch_force: Any = getattr(openmmtorch, "PythonTorchForce", None)
    if python_torch_force is not None and python_torch_force.isinstance(force):
        return list(python_torch_force.cast(force).getGlobalParameters().keys())
    python_force: Any = getattr(_mm, "PythonForce", None)
    if python_force is not None and isinstance(force, python_force):
        return list(force.getGlobalParameters().keys()) if hasattr(force, "getGlobalParameters") else []
    return None


def _is_linear(force: _mm.Force, parameters: List[str]) -> bool:
    """
    Return whether the energy of a torch force is linear in its global parameters, with no constant term.

    fes-ml builds its torch forces so: EMLEPotential (lambda * E_EMLE, or lambda_interpolate * E_vac
    + lambda_emle * E_EMLE) and the ML potentials it scales by the MLInterpolation lambda. A force
    with no global parameters is constant across windows.

    Parameters
    ----------
    force : openmm.Force
        The torch force. Its name tells which fes-ml modification made it.
    parameters : list of str
        The global parameters of the force.

    Returns
    -------
    bool
        True if the energy is linear in ``parameters``.
    """
    if not parameters:
        return True
    name = force.getName()
    if name.split(":")[0] == "EMLEPotential":
        return True
    return name.split(":")[0] == "TorchForce" and all(parameter.startswith("lambda_interpolate") for parameter in parameters)


def _linear_groups(system: _mm.System) -> Optional[_LinearGroups]:
    """
    Return the force groups of the torch forces, if they hold no other force and all are linear.

    Parameters
    ----------
    system : openmm.System
        The System of the shared Context.

    Returns
    -------
    _LinearGroups or None
        The torch force groups, the other force groups and the global parameters of the torch
        forces, or None if there are no torch forces, one is not linear, or a group mixes torch
        and other forces.
    """
    groups: Set[int] = set()
    others: Set[int] = set()
    parameters: List[str] = []
    for force in system.getForces():
        force_parameters = _torch_force_parameters(force)
        if force_parameters is None:
            others.add(force.getForceGroup())
            continue
        if not _is_linear(force, force_parameters):
            return None
        groups.add(force.getForceGroup())
        parameters += [name for name in force_parameters if name not in parameters]
    if not groups or groups & others:
        return None
    return _LinearGroups(groups, others, tuple(parameters))


def _reused_energies(shared: "SharedContext", states: Sequence[AlchemicalState]) -> List[_unit.Quantity]:
    """
    Return the energies of ``states`` (which share ``shared``) at the current positions.

    The torch forces run only once per global parameter (and once at zero), not once per window.

    Parameters
    ----------
    shared : SharedContext
        The shared Context, with a reuse plan.
    states : sequence of AlchemicalState
        The windows that share the Context.

    Returns
    -------
    list of openmm.unit.Quantity
        The potential energy of each state, in the order of ``states``.
    """
    plan = shared.reuse
    assert plan is not None
    context = shared.context
    current = context.getParameters()
    saved = {name: current[name] for name in plan.parameters}

    def torch_energy() -> _unit.Quantity:
        """
        Return the energy of the torch force groups at the current global parameters.

        Returns
        -------
        openmm.unit.Quantity
            The potential energy of the torch force groups.
        """
        return context.getState(getEnergy=True, groups=plan.groups).getPotentialEnergy()

    for name in plan.parameters:
        context.setParameter(name, 0.0)
    constant = torch_energy()
    slopes = {}
    for name in plan.parameters:
        context.setParameter(name, 1.0)
        slopes[name] = torch_energy() - constant
        context.setParameter(name, 0.0)
    for name, value in saved.items():
        context.setParameter(name, value)

    energies = []
    for state in states:
        shared.set_parameters(state.parameters or {})
        values = context.getParameters()
        energy = constant + sum((values[name] * slopes[name] for name in plan.parameters), 0.0 * constant)
        if plan.others:
            energy += context.getState(getEnergy=True, groups=plan.others).getPotentialEnergy()
        energies.append(energy)
    return energies


def thermal_energy(state: AlchemicalState) -> _unit.Quantity:
    """
    Return kT (per mole) at the temperature of the state's integrator.

    Parameters
    ----------
    state : AlchemicalState
        The state. Its integrator has ``getTemperature()`` or a ``temperature`` attribute.

    Returns
    -------
    openmm.unit.Quantity
        The molar thermal energy N_A * k_B * T.
    """
    try:
        temperature = state.integrator.getTemperature()
    except AttributeError:
        temperature = state.integrator.temperature
    return _unit.AVOGADRO_CONSTANT_NA * _unit.BOLTZMANN_CONSTANT_kB * temperature


def reduced_potentials(states: Sequence[AlchemicalState], positions: Any, box_vectors: Any, kT: _unit.Quantity) -> List[float]:
    """
    Return the reduced potential energy u = U / kT of one configuration in every state.

    States that share a Context get the configuration once and are evaluated by changing the global
    parameters; the parameters of the window that Context simulates are restored afterwards. For
    them, the torch forces (ML potentials, EMLE), whose energy is linear in their lambda parameters,
    run once per parameter rather than once per window, when they have force groups of their own.

    Parameters
    ----------
    states : sequence of AlchemicalState
        The states in which the configuration is evaluated.
    positions : Any
        The positions of the configuration, in a form that ``Context.setPositions`` takes.
    box_vectors : Any
        The three box vectors of the configuration.
    kT : openmm.unit.Quantity
        The molar thermal energy.

    Returns
    -------
    list of float
        The reduced potential of the configuration in each state, in the order of ``states``.
    """
    energies: List[Optional[float]] = [None] * len(states)
    configured: List[_mm.Context] = []
    shared: List[SharedContext] = []
    for state in states:
        context = state.context
        if not any(context is done for done in configured):
            context.setPositions(positions)
            context.setPeriodicBoxVectors(*box_vectors)
            configured.append(context)
        if state.shared is not None and not any(state.shared is s for s in shared):
            shared.append(state.shared)

    for group in shared:
        members = [index for index, state in enumerate(states) if state.shared is group]
        plan = group.reuse
        if plan is not None and len(members) > len(plan.parameters) + 1:
            for index, energy in zip(members, _reused_energies(group, [states[i] for i in members])):
                energies[index] = energy / kT
    for index, state in enumerate(states):
        if energies[index] is None:
            if state.shared is not None:
                state.shared.set_parameters(state.parameters or {})
            energies[index] = state.context.getState(getEnergy=True).getPotentialEnergy() / kT
    for group in shared:
        if group.active is not None:
            group.set_parameters(group.active.parameters or {})
    return [float(energy) for energy in energies if energy is not None]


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
