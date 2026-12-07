"""The attributes that the parts of :class:`fes_ml.fes.FES` share, and helpers of those parts."""

import logging
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np

from ..alchemical import AlchemicalState

logger = logging.getLogger("fes_ml.fes")


# Reporters for one call: one list for every window, or a function of the window index that
# gives the reporters of that window
Reporters = Optional[Union[List[Any], Callable[[int], List[Any]]]]

# Strategy used when create_alchemical_states gets no strategy_name
DEFAULT_STRATEGY = "openff"


class _NoWindowFile:
    """Stands in for a WindowWriter when no window file is written."""

    def add_sample(self, reduced_potentials: Any) -> None:
        """
        Do nothing with a sample.

        Parameters
        ----------
        reduced_potentials : Any
            The reduced potentials of the sample. They are not used.
        """
        pass

    def add_work(self, direction: str, work: float) -> None:
        """
        Do nothing with the work of a switch.

        Parameters
        ----------
        direction : str
            The direction of the switch. It is not used.
        work : float
            The work of the switch. It is not used.
        """
        pass

    def __enter__(self) -> "_NoWindowFile":
        """Return the object."""
        return self

    def __exit__(self, *exc: Any) -> None:
        """Do nothing."""
        pass


class FESBase:
    """The attributes of :class:`fes_ml.fes.FES`, declared for the parts that use them."""

    __non_serializables__ = ["alchemical_states"]

    output_prefix: str
    write_window_files: bool
    checkpoint_frequency: int
    checkpoint_file: str
    _iter: int
    _alc_id: int
    alchemical_states: List[AlchemicalState]
    _positions: Optional[Any]
    _pbc: Any
    _U_kl: Optional[List[List[float]]]
    _U_kln: Optional[List[List[List[float]]]]
    _configurations: Optional[List[Tuple[np.ndarray, np.ndarray, np.ndarray]]]
    _replicas: Optional[List[int]]
    _exchange_attempts: Optional[List[int]]
    _exchange_accepted: Optional[List[int]]
    _exchange_rng: Optional[np.random.Generator]
    _lambda_schedule: Optional[Dict[str, List[Union[float, None]]]]
    _alchemical_atoms: Optional[Union[List[int], Dict[str, List[int]]]]
    _modifications_kwargs: Optional[Dict[str, Dict[str, Any]]]
    _strategy_name: str
    _create_alchemical_states_args: Optional[Tuple[Any, ...]]
    _create_alchemical_states_kwargs: Optional[Dict[str, Any]]
    _provenance: List[Dict[str, Any]]
