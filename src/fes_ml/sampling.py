"""Energy evaluation shared by the samplers (R4)."""

from typing import Any, List, Sequence

import openmm.unit as _unit

from .alchemical import AlchemicalState


def thermal_energy(state: AlchemicalState) -> _unit.Quantity:
    """kT (per mole) at the temperature of the state's integrator."""
    try:
        temperature = state.integrator.getTemperature()
    except AttributeError:
        temperature = state.integrator.temperature
    return _unit.AVOGADRO_CONSTANT_NA * _unit.BOLTZMANN_CONSTANT_kB * temperature


def reduced_potentials(states: Sequence[AlchemicalState], positions: Any, box_vectors: Any, kT: _unit.Quantity) -> List[float]:
    """Reduced potential energy u = U / kT of one configuration in every state."""
    energies = []
    for state in states:
        state.context.setPositions(positions)
        state.context.setPeriodicBoxVectors(*box_vectors)
        energies.append(state.context.getState(getEnergy=True).getPotentialEnergy() / kT)
    return energies
