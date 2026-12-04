"""Energy evaluation shared by the samplers, and λ windows that share one OpenMM Context (R3, R4)."""

from typing import Any, Callable, Dict, List, Optional, Sequence

import openmm as _mm
import openmm.unit as _unit

from .alchemical import AlchemicalState


class SharedContext:
    """
    One OpenMM Context that serves several λ windows (R3).

    Each window is a set of global-parameter values. Switching window with :meth:`activate` saves the
    coordinates and velocities of the window that was active and restores those of the new one, so
    each window keeps its own trajectory, as it would with its own Context.
    """

    def __init__(self, context: _mm.Context, levers: Optional[Dict[str, List[Callable[[float], None]]]] = None) -> None:
        self.context = context
        self.levers = levers or {}
        self.active: Optional[AlchemicalState] = None
        self._saved: Dict[int, _mm.State] = {}
        self._known = set(context.getParameters().keys())

    def set_parameters(self, parameters: Dict[str, float]) -> None:
        """Set global parameters, and call the levers of lambdas held outside OpenMM, without touching coordinates."""
        for name, value in parameters.items():
            if name in self._known:
                self.context.setParameter(name, value)
            for lever in self.levers.get(name, ()):
                lever(value)

    def activate(self, state: AlchemicalState) -> None:
        """Make ``state`` the window the Context simulates."""
        if self.active is state:
            return
        if self.active is not None:
            self._saved[id(self.active)] = self.context.getState(getPositions=True, getVelocities=True)
        self.set_parameters(state.parameters or {})
        saved = self._saved.pop(id(state), None)
        if saved is not None:
            self.context.setState(saved)  # also restores the box and the parameters
        self.active = state


def thermal_energy(state: AlchemicalState) -> _unit.Quantity:
    """kT (per mole) at the temperature of the state's integrator."""
    try:
        temperature = state.integrator.getTemperature()
    except AttributeError:
        temperature = state.integrator.temperature
    return _unit.AVOGADRO_CONSTANT_NA * _unit.BOLTZMANN_CONSTANT_kB * temperature


def reduced_potentials(states: Sequence[AlchemicalState], positions: Any, box_vectors: Any, kT: _unit.Quantity) -> List[float]:
    """
    Reduced potential energy u = U / kT of one configuration in every state.

    States that share a Context get the configuration once and are evaluated by changing the global
    parameters; the parameters of the window that Context simulates are restored afterwards.
    """
    energies = []
    configured: List[_mm.Context] = []
    shared: List[SharedContext] = []
    for state in states:
        context = state.context
        if not any(context is done for done in configured):
            context.setPositions(positions)
            context.setPeriodicBoxVectors(*box_vectors)
            configured.append(context)
        if state.shared is not None:
            state.shared.set_parameters(state.parameters or {})
            if not any(state.shared is s for s in shared):
                shared.append(state.shared)
        energies.append(context.getState(getEnergy=True).getPotentialEnergy() / kT)
    for group in shared:
        if group.active is not None:
            group.set_parameters(group.active.parameters or {})
    return energies
