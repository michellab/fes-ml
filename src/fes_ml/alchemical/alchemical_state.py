"""Module that defines the AlchemicalState dataclass."""

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Union

import openmm as _mm
import openmm.app as _app


@dataclass
class AlchemicalState:
    """
    A dataclass representing the alchemical state of a molecular system.

    Attributes
    ----------
    system : openmm.System
        The OpenMM system associated with the alchemical state.
    context : openmm.Context
        The OpenMM context associated with the alchemical state.
    integrator : openmm.Integrator
        The OpenMM integrator associated with the alchemical state.
    simulation : openmm.app.Simulation
        The OpenMM simulation associated with the alchemical state.
    topology : openmm.app.Topology
        The OpenMM topology associated with the alchemical state.
    modifications : dict
        Dictionary mapping the name of the alchemical modifications
        applied to the system to the λ value.
    work_dir : str, optional
        Directory with the files the creation strategy wrote for this state (None if removed).
    parameters : dict, optional
        Global-parameter values that define this window when it shares its Context with other
        windows (``FES.create_alchemical_states(..., shared_context=True)``).
    shared : fes_ml.sampling.SharedContext, optional
        The shared Context, or None if the state has a Context of its own.
    levers : dict, optional
        Callbacks that change lambdas held outside OpenMM (EMLE's calculator), by parameter name.
    """

    # OpenMM objects
    system: _mm.System = field(repr=False, default=None)
    integrator: _mm.Integrator = field(repr=False, default=None)
    context: _mm.Context = field(repr=False, default=None)
    simulation: _app.Simulation = field(repr=False, default=None)
    topology: _mm.app.Topology = field(repr=False, default=None)

    # Alchemical state parameters
    modifications: Optional[Dict[str, Union[float, int]]] = field(repr=True, default=None)

    # Files written by the creation strategy
    work_dir: Optional[str] = field(repr=False, default=None)

    # Windows that share one Context (R3)
    parameters: Optional[Dict[str, float]] = field(repr=False, default=None)
    shared: Optional[Any] = field(repr=False, default=None)
    levers: Optional[Dict[str, List[Callable[[float], None]]]] = field(repr=False, default=None)

    def activate(self) -> None:
        """Make the Context simulate this window (a no-op unless the Context is shared)."""
        if self.shared is not None:
            self.shared.activate(self)

    def check_integrity(self):
        """Check that the state holds OpenMM objects and a modifications dict; raise ``TypeError`` if not."""
        if not isinstance(self.system, _mm.System):
            raise TypeError("System is not an OpenMM System.")
        if not isinstance(self.integrator, _mm.Integrator):
            raise TypeError("Integrator is not an OpenMM Integrator.")
        if not isinstance(self.context, _mm.Context):
            raise TypeError("Context is not an OpenMM Context.")
        if not isinstance(self.simulation, _app.Simulation):
            raise TypeError("Simulation is not an OpenMM Simulation.")
        if not isinstance(self.topology, _mm.app.Topology):
            raise TypeError("Topology is not an OpenMM Topology.")
        if not isinstance(self.modifications, dict):
            raise TypeError("Modifications is not a dictionary.")
