"""Build the alchemical states of each window."""

import logging
import math
import warnings
from copy import deepcopy as _deepcopy
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

from ..alchemical import AlchemicalState, alchemical_factory
from ..alchemical.alchemist import Alchemist
from ..alchemical.groups import Group, schedule_from_groups
from ..alchemical.modifications.base_modification import ModificationName
from ..sampling.shared_context import SharedContext
from ..utils import is_number
from .base import DEFAULT_STRATEGY, FESBase

logger = logging.getLogger("fes_ml.fes")


class StatesMixin(FESBase):
    """Build the alchemical states of each window."""

    def _recreate_alchemical_states(self) -> None:
        """Create the alchemical states again from the stored arguments, at the stored configuration."""
        self.alchemical_states = []
        if self._lambda_schedule is None:
            raise ValueError("The checkpoint has no lambda schedule: create the alchemical states again.")
        self._create_states(
            self._lambda_schedule,
            self._alchemical_atoms,
            getattr(self, "_modifications_kwargs", None),
            getattr(self, "_strategy_name", "sire"),
            *(self._create_alchemical_states_args or ()),
            **(self._create_alchemical_states_kwargs or {}),
        )
        for alc in self.alchemical_states:
            if not isinstance(alc, AlchemicalState):
                raise TypeError("alchemical_state must be an AlchemicalState object.")
            alc.check_integrity()
            if getattr(self, "_positions", None) is not None:
                alc.context.setPositions(self._positions)
            if getattr(self, "_pbc", None) is not None:
                alc.context.setPeriodicBoxVectors(*self._pbc)

    def _create_shared_states(
        self,
        lambda_schedule: Dict[str, List[Union[float, None]]],
        nstates: int,
        alchemical_atoms: Any,
        modifications_kwargs: Optional[Dict[str, Dict[str, Any]]],
        strategy_name: str,
        kwargs: Dict[str, Any],
    ) -> List[AlchemicalState]:
        """
        Build one System and Context, and one window per set of λ global parameters.

        Every λ that changes between windows must live in a global parameter: ChargeScaling is
        switched to its parameter form, and modifications that build λ into the System (CustomLJ) must keep the same λ in every window.

        Parameters
        ----------
        lambda_schedule : dict of str to list of float
            The lambda values of each modification, one per window.
        nstates : int
            The number of windows.
        alchemical_atoms : Any
            The alchemical atoms, or the atoms of each alchemical group.
        modifications_kwargs : dict of str to dict, optional
            The keyword arguments of the modifications. It is not changed.
        strategy_name : str
            The name of the creation strategy.
        kwargs : dict of str to Any
            Other keyword arguments of the strategy.

        Returns
        -------
        list of AlchemicalState
            One state per window, all with the same System and Context.

        Raises
        ------
        ValueError
            If a window has a None value, a lambda that changes between windows is not a global
            parameter, two modifications set one parameter to different values, or the System
            lacks a global parameter.
        """
        windows: List[Dict[str, float]] = [{} for _ in range(nstates)]
        for key, row in lambda_schedule.items():
            for window, value in zip(windows, row):
                if value is None:
                    raise ValueError("shared_context needs a λ value for every modification in every window: None changes the System.")
                window[key] = float(value)

        alchemist = Alchemist()
        parameter_of: Dict[str, Optional[str]] = {}
        for key in lambda_schedule:
            name = ModificationName(key)
            cls = type(alchemist._create(name))
            parameter_of[key] = cls.lambda_parameter_for(name.group)
        built_in = [key for key, parameter in parameter_of.items() if parameter is None and len(set(lambda_schedule[key])) > 1]
        # Modifications added as dependencies may take their lambda from another one
        groups = alchemical_atoms if isinstance(alchemical_atoms, dict) else None
        alchemist.create_alchemical_graph(windows[0], modifications_kwargs=_deepcopy(modifications_kwargs), alchemical_groups=groups)
        for node in alchemist.application_order():
            name = ModificationName(node)
            cls = type(alchemist._create(name))
            if cls.LAMBDA_PARAMETER is not None or cls.LAMBDA_FROM is None or node in lambda_schedule or name.base in lambda_schedule:
                continue
            source = [key for key in lambda_schedule if ModificationName(key) == ModificationName(cls.LAMBDA_FROM, name.group)]
            if not any(len(set(lambda_schedule[key])) > 1 for key in source):
                continue
            built_in.append(f"{node} (λ from {source[0]})")
        if built_in:
            raise ValueError(f"shared_context: {built_in} build λ into the System, so their λ must be the same in every window.")

        kwargs_by_name = _deepcopy(modifications_kwargs) or {}
        for key in lambda_schedule:
            name = ModificationName(key)
            if name.base == "ChargeScaling":
                target = str(name) if str(name) in kwargs_by_name else key
                base_kwargs = kwargs_by_name.get(target, kwargs_by_name.get(name.base, {}))
                kwargs_by_name[target] = {**base_kwargs, "use_global_parameter": True}

        parameters: List[Dict[str, float]] = []
        for window in windows:
            values: Dict[str, float] = {}
            for key, parameter in parameter_of.items():
                if parameter is None:
                    continue
                if parameter in values and values[parameter] != window[key]:
                    raise ValueError(f"shared_context: two modifications set '{parameter}' to different values in one window.")
                values[parameter] = window[key]
            parameters.append(values)

        first = alchemical_factory.create_alchemical_state(
            strategy_name,
            alchemical_atoms=alchemical_atoms,
            lambda_schedule=windows[0],
            modifications_kwargs=kwargs_by_name,
            **kwargs,
        )
        known = set(first.context.getParameters().keys())
        missing = sorted({p for values in parameters for p in values} - known)
        if missing:
            raise ValueError(f"shared_context: the System has no global parameters {missing}.")

        shared = SharedContext(first.context)
        states = []
        for window, values in zip(windows, parameters):
            modifications = dict(first.modifications or {})
            for key, value in window.items():
                modifications[str(ModificationName(key))] = value
            states.append(
                AlchemicalState(
                    system=first.system,
                    integrator=first.integrator,
                    context=first.context,
                    simulation=first.simulation,
                    topology=first.topology,
                    modifications=modifications,
                    work_dir=first.work_dir,
                    parameters=values,
                    shared=shared,
                )
            )
        shared.activate(states[0])
        logger.info(f"Created {len(states)} windows sharing one Context; parameters {sorted(known & set(parameters[0]))}")
        return states

    @staticmethod
    def _check_lambda_schedule(lambda_schedule: Dict[str, List[Union[float, None]]]) -> int:
        """
        Check the λ schedule and return the number of windows.

        Raises ``ValueError`` if it is empty, if the rows differ in length, if a value is not a
        finite number or ``None``, or if a window has no value at all. Warns about values outside [0, 1].

        Parameters
        ----------
        lambda_schedule : dict of str to list of float
            The lambda values of each modification, one per window. None means no value.

        Returns
        -------
        int
            The number of windows.

        Raises
        ------
        ValueError
            If the schedule is not valid.
        """
        if not lambda_schedule:
            raise ValueError("The λ schedule is empty.")
        lengths = {name: len(values) for name, values in lambda_schedule.items()}
        nstates = next(iter(lengths.values()))
        if nstates == 0:
            raise ValueError("The λ schedule has no windows.")
        if any(n != nstates for n in lengths.values()):
            raise ValueError(f"All λ parameters must have the same number of λ values; got {lengths}.")
        for name, values in lambda_schedule.items():
            for window, value in enumerate(values):
                if value is None:
                    continue
                if not is_number(value) or not math.isfinite(value):
                    raise ValueError(f"λ value {value!r} of '{name}' in window {window} is not a finite number or None.")
                if not 0.0 <= value <= 1.0:
                    warnings.warn(f"λ value {value} of '{name}' in window {window} is outside [0, 1].", stacklevel=3)
        for window in range(nstates):
            if all(values[window] is None for values in lambda_schedule.values()):
                raise ValueError(f"Window {window} has no λ values (all None).")
        return nstates

    def create_alchemical_states(
        self,
        groups: Sequence[Group],
        strategy_name: Optional[str] = None,
        *args: Any,
        **kwargs: Any,
    ) -> List[AlchemicalState]:
        """
        Create one alchemical state per window, from the alchemical groups and their modifications.

        Parameters
        ----------
        groups : sequence of Group
            The alchemical groups. Each holds its atoms and its modifications, with their λ
            values and options (see :class:`fes_ml.Group`).
        strategy_name : str, optional, default='openff'
            The name of the strategy that builds the System: "openff" (SMILES or SDF input)
            or "sire" (Amber topology and coordinates in ``top_file`` and ``crd_file``).
        *args : Any
            Not allowed: a TypeError is raised if given.
        **kwargs : Any
            Keyword arguments for the ``create_alchemical_state`` method of the strategy.
            ``shared_context=True`` makes all windows share one System and Context.

        Returns
        -------
        list of AlchemicalState
            One state per window.

        Raises
        ------
        TypeError
            If ``groups`` is not a sequence of groups, or an argument of fes-ml 0.4 is given.
        ValueError
            If the groups are not valid (see :func:`fes_ml.alchemical.groups.schedule_from_groups`).
        """
        removed = sorted(set(kwargs) & {"lambda_schedule", "alchemical_atoms", "modifications_kwargs", "emle_kwargs"})
        if removed or isinstance(groups, Mapping):
            raise TypeError(
                f"{removed or ['lambda_schedule']} are not arguments since fes-ml 1.0. Give groups=[fes_ml.Group(...)]: each group "
                "holds its atoms and its modifications, with their lambda values and options."
            )
        alchemical_atoms, lambda_schedule, modifications_kwargs = schedule_from_groups(groups, known=Alchemist._modification_factories.keys())
        return self._create_states(lambda_schedule, alchemical_atoms, modifications_kwargs, strategy_name, *args, **kwargs)

    def _create_states(
        self,
        lambda_schedule: Dict[str, List[Union[float, None]]],
        alchemical_atoms: Optional[Union[List[int], Dict[str, List[int]]]] = None,
        modifications_kwargs: Optional[Dict[str, Dict[str, Any]]] = None,
        strategy_name: Optional[str] = None,
        *args: Any,
        **kwargs: Any,
    ) -> List[AlchemicalState]:
        """
        Create a batch of alchemical states for the given λ values.

        Parameters
        ----------
        lambda_schedule : dict
            Dictionary with the λ values for the alchemical states.
        alchemical_atoms : list of int or dict of str to list of int
            Atom indices to be alchemically modified, or a dictionary mapping alchemical
            group names (the ``group`` in ``"Name:group"`` schedule keys) to atom indices.
        modifications_kwargs : dict
            A dictionary of keyword arguments for the modifications.
            It is structured as follows:
            {
                "modification_name": {
                    "key1": value1,
                    "key2": value2,
                    ...
                },
                ...
            }
        strategy_name : str, optional, default='openff'
            The name of the strategy that builds the System: "openff" (SMILES or SDF input)
            or "sire" (Amber topology and coordinates in ``top_file`` and ``crd_file``).
        *args : Any
            Not allowed: a TypeError is raised if given.
        **kwargs : Any
            Keyword arguments for the ``create_alchemical_state`` method of the strategy.
            ``shared_context=True`` makes all windows share one System and Context.

        Returns
        -------
        alchemical_states : list of AlchemicalState
            List of alchemical states.
        """
        if args:
            # They would be passed positionally after keyword arguments ("multiple values")
            raise TypeError("create_alchemical_states takes keyword arguments only after strategy_name.")

        if strategy_name is None:
            sire_inputs = sorted(key for key in ("top_file", "crd_file") if key in kwargs)
            if sire_inputs:
                # The default was "sire" before 0.3.0: do not send Amber files to OpenFF
                raise ValueError(
                    f"{sire_inputs} are inputs of the Sire strategy, and the default strategy is 'openff'. Pass strategy_name='sire'."
                )
            strategy_name = DEFAULT_STRATEGY

        kwargs = dict(kwargs)
        shared_context = bool(kwargs.pop("shared_context", False))

        # Store the arguments and keyword arguments to recreate the alchemical states
        # when the object is deserialized
        self._create_alchemical_states_args = args
        self._create_alchemical_states_kwargs = {**kwargs, "shared_context": True} if shared_context else kwargs
        self._lambda_schedule = lambda_schedule
        self._alchemical_atoms = alchemical_atoms
        self._modifications_kwargs = modifications_kwargs
        self._strategy_name = strategy_name

        # Check the schedule before any state is built
        nstates = self._check_lambda_schedule(lambda_schedule)

        if shared_context:
            self.alchemical_states = self._create_shared_states(
                lambda_schedule, nstates, alchemical_atoms, modifications_kwargs, strategy_name, kwargs
            )
            return self.alchemical_states

        self.alchemical_states = []
        integrator = kwargs.get("integrator")
        seed = integrator.getRandomNumberSeed() if integrator is not None and hasattr(integrator, "getRandomNumberSeed") else 0
        for i in range(nstates):
            window_kwargs = kwargs
            if seed:
                # The same seed in each window would give all windows the same random forces
                window_kwargs = {**kwargs, "integrator": _deepcopy(integrator)}
                window_kwargs["integrator"].setRandomNumberSeed(seed + i)
            alchemical_state = alchemical_factory.create_alchemical_state(
                strategy_name,
                alchemical_atoms=alchemical_atoms,
                lambda_schedule={k: v[i] for k, v in lambda_schedule.items() if v[i] is not None},
                modifications_kwargs=modifications_kwargs,
                *args,
                **window_kwargs,
            )

            self.alchemical_states.append(alchemical_state)

        return self.alchemical_states
