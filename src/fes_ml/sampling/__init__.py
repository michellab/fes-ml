"""
How the windows are sampled.

- :mod:`~fes_ml.sampling.shared_context`: windows that share one Context, and the reduced
  potentials of a sample in every state.
- :mod:`~fes_ml.sampling.replica_exchange`: swaps of configurations between neighbour windows.
- :mod:`~fes_ml.sampling.switching`: non-equilibrium switches between the end states.
- :mod:`~fes_ml.sampling.mts`: multiple time stepping integrators.
"""

from .mts import MTS
from .shared_context import SharedContext, reduced_potentials, thermal_energy

__all__ = ["MTS", "SharedContext", "reduced_potentials", "thermal_energy"]
