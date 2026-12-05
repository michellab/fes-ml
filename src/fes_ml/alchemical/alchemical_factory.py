"""Module that defines the AlchemicalStateFactory class."""

import importlib
import logging
from typing import Any, Dict, Union

from .alchemical_state import AlchemicalState
from .strategies.base_strategy import AlchemicalStateCreationStrategy

logger = logging.getLogger(__name__)


class AlchemicalStateFactory:
    """
    Factory to create alchemical states using different strategies.

    Attributes
    ----------
    strategies : dict
        A dictionary with the available strategies to create alchemical states.
        Values are strategy instances, or ``"module:Class"`` paths imported on first use,
        so that each strategy's dependencies are only needed when it is used.
    """

    def __init__(self) -> None:
        """Initialize the AlchemicalStateFactory."""
        self.strategies: Dict[str, Union[str, AlchemicalStateCreationStrategy]] = {}

    def register_strategy(self, name: str, strategy: Union[str, AlchemicalStateCreationStrategy]) -> None:
        """
        Register a new strategy to create alchemical states.

        Parameters
        ----------
        name : str
            The name of the strategy.
        strategy : AlchemicalStateCreationStrategy
            The strategy to create alchemical states.
        """
        self.strategies[name] = strategy

    def get_strategy(self, name: str) -> AlchemicalStateCreationStrategy:
        """
        Get a strategy to create alchemical states.

        Parameters
        ----------
        name : str
            The name of the strategy.

        Returns
        -------
        AlchemicalStateCreationStrategy
            The strategy to create alchemical states.
        """
        if name not in self.strategies:
            raise ValueError(f"Unknown strategy '{name}'. Available strategies: {sorted(self.strategies)}.")
        strategy = self.strategies[name]
        if isinstance(strategy, str):
            module_name, class_name = strategy.split(":")
            try:
                module = importlib.import_module(module_name)
            except ImportError as error:
                raise ImportError(
                    f"The '{name}' strategy needs '{(error.name or str(error)).split('.')[0]}', which could not be imported "
                    f"({error}). Install it with conda (environment.yaml), or `pip install fes-ml[{name}]`."
                ) from error
            strategy = self.strategies[name] = getattr(module, class_name)()
        return strategy

    def create_alchemical_state(self, strategy_name: str = "openff", *args: Any, **kwargs: Any) -> AlchemicalState:
        """
        Create an alchemical state for the given λ values.

        Parameters
        ----------
        strategy_name : str, default='openff'
            The name of the strategy to create the alchemical state.
        *args : Any
            Positional arguments for the ``create_alchemical_state`` method of the strategy.
        **kwargs : Any
            Keyword arguments for the ``create_alchemical_state`` method of the strategy.

        Returns
        -------
        AlchemicalState
            The alchemical state.
        """
        strategy = self.get_strategy(strategy_name)
        if strategy:
            alchemical_state = strategy.create_alchemical_state(*args, **kwargs)
            return alchemical_state
        else:  # pragma: no cover  (get_strategy raises for an unknown name, and strategies are never falsy)
            raise ValueError(f"No strategy found with name {strategy_name}. Available strategies are {list(self.strategies.keys())}.")


# Create the alchemical factory and register the available strategies
alchemical_factory = AlchemicalStateFactory()
alchemical_factory.register_strategy("sire", "fes_ml.alchemical.strategies.sire_strategy:SireCreationStrategy")
alchemical_factory.register_strategy("openff", "fes_ml.alchemical.strategies.openff_strategy:OpenFFCreationStrategy")
alchemical_factory.register_strategy("openmm", "fes_ml.alchemical.strategies.openmm_strategy:OpenMMCreationStrategy")
