"""Free Energy Simulation (FES) module."""

import functools
import json
import logging
import math
import os
import warnings
from contextlib import ExitStack, contextmanager
from copy import deepcopy as _deepcopy
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import openmm as _mm
import openmm.unit as _unit

from .alchemical import AlchemicalState, alchemical_factory as alchemical_factory
from .alchemical.alchemist import Alchemist
from .alchemical.groups import Group, schedule_from_groups
from .alchemical.modifications.base_modification import ModificationName
from .io import output, provenance
from .io.checkpoint import Checkpoint, box_to_nm, box_vectors, positions_to_nm
from .sampling import replica_exchange
from .sampling.shared_context import SharedContext, reduced_potentials, thermal_energy
from .sampling.switching import run_switches, switching_path
from .utils import is_number

logger = logging.getLogger(__name__)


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


class FES:
    """
    A class to perform free energy calculations.

    Attributes
    ----------
    alchemical_states : list of AlchemicalState
        List of alchemical states.
    output_prefix : str
        Prefix for the output files.
    checkpoint_frequency : int
        Frequency to save the state of the object.
    checkpoint_file : str
        Path to the checkpoint file.
    _iter : int
        Current iteration.
    _alc_id : int
        Current alchemical state id.
    _positions : postions vectors
        Current positions.
    _pbc : pbc vectors
        Current periodic box vectors.
    _U_kl : list of list float
        Potential energies sampled at a single state k and evaluated at all states l.
    _U_kln : list of list of list float
        Potential energies sampled at a all states k and evaluated at all states l.
    _configurations : list of tuple of numpy.ndarray
        Replica exchange: the positions (nm), velocities (nm/ps) and box (nm) of each window.
    _replicas : list of int
        Replica exchange: the replica in each window.
    _exchange_attempts : list of int
        Replica exchange: the swaps tried between windows k and k + 1, for each k.
    _exchange_accepted : list of int
        Replica exchange: the swaps accepted between windows k and k + 1, for each k.
    _exchange_rng : numpy.random.Generator
        Replica exchange: the random numbers of the swaps.
    _create_alchemical_states_args : tuple
        Arguments to recreate the alchemical states upon deserialization.
    _create_alchemical_states_kwargs : dict
        Keyword arguments to recreate the alchemical states upon deserialization.
    _lambda_schedule : dict
        Dictionary with the λ values for the alchemical states.
    _alchemical_atoms : list of int
        List of atom indices to be alchemically modified.
    """

    __non_serializables__ = ["alchemical_states"]

    def __init__(
        self,
        output_prefix: str = "fes",
        checkpoint_frequency: int = 10,
        checkpoint_file: Optional[str] = None,
        restart: bool = True,
        recreate_alchemical_states: bool = False,
        write_window_files: bool = True,
    ) -> None:
        """
        Initialize the FES object.

        Parameters
        ----------
        output_prefix : str, optional, default="fes"
            Prefix for the output files.
        checkpoint_frequency : int, optional, default=10
            Save the state of the FES object every ``checkpoint_frequency`` iterations (0: never).
        checkpoint_file : str, optional, default=f"{output_prefix}.pickle"
            Path to the checkpoint file.
        restart : bool, optional, default=True
            Whether to restart from the last checkpoint.
        recreate_alchemical_states : bool, optional, default=False
            Whether to recreate the alchemical states upon deserialization.
        write_window_files : bool, optional, default=True
            Write the reduced potentials, the temperature and the provenance of each window to
            ``<output_prefix>_window_<k>.h5`` (see :mod:`fes_ml.io.output`), for
            :mod:`fes_ml.analysis`.
        """
        self.alchemical_states: List[AlchemicalState] = []
        self.output_prefix = output_prefix
        self.write_window_files = write_window_files
        self.checkpoint_frequency = checkpoint_frequency
        self.checkpoint_file = checkpoint_file or f"{output_prefix}.pickle"

        # Checkpoint variables
        self._iter = 0
        self._alc_id = 0
        self._positions: Optional[Any] = None
        self._pbc: Any = None
        self._U_kl: Optional[List[List[float]]] = None
        self._U_kln: Optional[List[List[List[float]]]] = None
        self._configurations: Optional[List[Tuple[np.ndarray, np.ndarray, np.ndarray]]] = None
        self._replicas: Optional[List[int]] = None
        self._exchange_attempts: Optional[List[int]] = None
        self._exchange_accepted: Optional[List[int]] = None
        self._exchange_rng: Optional[np.random.Generator] = None

        # Variables to recreate the alchemical states
        self._lambda_schedule: Optional[Dict[str, List[Union[float, None]]]] = None
        self._alchemical_atoms: Optional[Union[List[int], Dict[str, List[int]]]] = None
        self._modifications_kwargs: Optional[Dict[str, Dict[str, Any]]] = None
        self._strategy_name: str = DEFAULT_STRATEGY
        self._create_alchemical_states_args: Optional[Tuple[Any, ...]] = None
        self._create_alchemical_states_kwargs: Optional[Dict[str, Any]] = None
        # One record for each start or restart of a window (see fes_ml.io.provenance)
        self._provenance: List[Dict[str, Any]] = []

        # Automatically load the state if restart is True
        if os.path.exists(self.checkpoint_file) and restart:
            self._load_state(recreate_alchemical_states=recreate_alchemical_states)
        elif restart and not os.path.exists(self.checkpoint_file):
            logger.warning(f"Attempted to restart from {self.checkpoint_file} but the file does not exist. Restarting from scratch.")

    def __getstate__(self) -> Dict[str, Any]:
        """Get the state of the object."""
        state = {key: getattr(self, key) for key in self.__dict__ if key not in self.__non_serializables__}
        return state

    def __setstate__(self, state: Dict[str, Any], recreate_alchemical_states: bool = False) -> None:
        """Set the state of the object (used when an ``FES`` object itself is unpickled)."""
        for key, value in state.items():
            setattr(self, key, value)
        if recreate_alchemical_states:
            self._recreate_alchemical_states()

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

    def _checkpoint(self) -> Checkpoint:
        """
        Return the state of the run as plain data.

        Returns
        -------
        Checkpoint
            The progress, samples, last configuration and creation arguments of the run.
        """
        return Checkpoint(
            iteration=self._iter,
            window=self._alc_id,
            u_kl=self._U_kl,
            u_kln=self._U_kln,
            positions_nm=positions_to_nm(self._positions),
            box_nm=box_to_nm(self._pbc),
            lambda_schedule=self._lambda_schedule,
            alchemical_atoms=self._alchemical_atoms,
            modifications_kwargs=self._modifications_kwargs,
            strategy_name=self._strategy_name,
            create_args=tuple(self._create_alchemical_states_args or ()),
            create_kwargs=self._create_alchemical_states_kwargs,
            output_prefix=self.output_prefix,
            checkpoint_frequency=self.checkpoint_frequency,
            provenance=self._provenance,
            replica_positions_nm=None if self._configurations is None else np.array([c[0] for c in self._configurations]),
            replica_velocities=None if self._configurations is None else np.array([c[1] for c in self._configurations]),
            replica_box_nm=None if self._configurations is None else np.array([c[2] for c in self._configurations]),
            replicas=self._replicas,
            exchange_attempts=self._exchange_attempts,
            exchange_accepted=self._exchange_accepted,
            exchange_rng=None if self._exchange_rng is None else dict(self._exchange_rng.bit_generator.state),
        )

    def _apply_checkpoint(self, checkpoint: Checkpoint) -> None:
        """
        Restore the state of the run from a checkpoint.

        Parameters
        ----------
        checkpoint : Checkpoint
            The checkpoint to restore.
        """
        self._iter = checkpoint.iteration or 0
        self._alc_id = checkpoint.window or 0
        self._U_kl = checkpoint.u_kl
        self._U_kln = checkpoint.u_kln
        self._positions = checkpoint.positions_nm
        self._pbc = None if checkpoint.box_nm is None else box_vectors(checkpoint.box_nm)
        self._lambda_schedule = checkpoint.lambda_schedule
        self._alchemical_atoms = checkpoint.alchemical_atoms
        self._modifications_kwargs = checkpoint.modifications_kwargs
        self._strategy_name = checkpoint.strategy_name
        self._create_alchemical_states_args = checkpoint.create_args
        self._create_alchemical_states_kwargs = checkpoint.create_kwargs
        if checkpoint.output_prefix is not None:
            self.output_prefix = checkpoint.output_prefix
        if checkpoint.checkpoint_frequency is not None:
            self.checkpoint_frequency = checkpoint.checkpoint_frequency
        self._provenance = list(checkpoint.provenance or [])
        self._configurations = None
        if checkpoint.replica_positions_nm is not None:
            assert checkpoint.replica_velocities is not None and checkpoint.replica_box_nm is not None
            self._configurations = list(zip(checkpoint.replica_positions_nm, checkpoint.replica_velocities, checkpoint.replica_box_nm))
        self._replicas = checkpoint.replicas
        self._exchange_attempts = checkpoint.exchange_attempts
        self._exchange_accepted = checkpoint.exchange_accepted
        self._exchange_rng = None
        if checkpoint.exchange_rng is not None:
            self._exchange_rng = np.random.default_rng()
            self._exchange_rng.bit_generator.state = checkpoint.exchange_rng

    def _load_state(self, recreate_alchemical_states: bool) -> None:
        """
        Reload the state of the run from the checkpoint file.

        Parameters
        ----------
        recreate_alchemical_states : bool
            Create the alchemical states again from the arguments in the checkpoint.
        """
        logger.info(f"Simulation will restart from {self.checkpoint_file}")
        self._apply_checkpoint(Checkpoint.load(self.checkpoint_file))
        if recreate_alchemical_states:
            self._recreate_alchemical_states()

    @property
    def provenance_file(self) -> str:
        """The JSON file with the provenance records of the run."""
        return f"{self.output_prefix}_provenance.json"

    @property
    def provenance(self) -> List[Dict[str, Any]]:
        """The provenance records of the run: one for each start or restart of a window."""
        return getattr(self, "_provenance", [])

    def _record_provenance(self, alchemical_state: AlchemicalState, window: Optional[int], **run: Any) -> None:
        """
        Add a provenance record for a window that starts, and warn if the setup changed.

        The records are written to :attr:`provenance_file`.

        Parameters
        ----------
        alchemical_state : AlchemicalState
            The state of the window.
        window : int or None
            The index of the window.
        **run : Any
            The settings of the run, such as the number of iterations, stored in the record.
        """
        settings = {
            "window": window,
            "run": run,
            "lambda_schedule": self._lambda_schedule,
            "alchemical_atoms": self._alchemical_atoms,
            "modifications_kwargs": self._modifications_kwargs,
            "strategy_name": self._strategy_name,
            "create_kwargs": self._create_alchemical_states_kwargs,
        }
        record = provenance.collect([alchemical_state], settings)
        if self.provenance:
            changed = provenance.differences(self.provenance[0], record)
            if changed:
                logger.warning(f"The setup of this run differs from its first record in {self.provenance_file}: {changed}")
        self._provenance = [*self.provenance, record]
        provenance.write(self._provenance, self.provenance_file)

    def _window_writer(self, window: Optional[int], kT: _unit.Quantity, samples: Optional[List[List[float]]] = None) -> Any:
        """
        Return the writer of the output file of ``window``, or one that writes nothing.

        On a restart, the file continues after the samples in the checkpoint.

        Parameters
        ----------
        window : int or None
            The index of the window. None writes nothing.
        kT : openmm.unit.Quantity
            The molar thermal energy of the window, for the temperature in the file.
        samples : list of list of float, optional
            The samples of the window in the checkpoint, in every state. The default is ``_U_kl``.

        Returns
        -------
        Any
            A WindowWriter, or a ``_NoWindowFile`` if no window file is written.
        """
        if not getattr(self, "write_window_files", True) or window is None:
            return _NoWindowFile()
        path = output.window_file(self.output_prefix, window)
        temperature = (kT / (_unit.AVOGADRO_CONSTANT_NA * _unit.BOLTZMANN_CONSTANT_kB)).value_in_unit(_unit.kelvin)
        samples = (self._U_kl or []) if samples is None else samples
        done = len(samples[0]) if samples else 0  # samples in the checkpoint
        labels = [str(state) for state in self.alchemical_states]
        resume = done > 0 and os.path.exists(path)
        writer = output.WindowWriter(path, window, temperature, labels, self._lambda_schedule, keep_samples=done if resume else None)
        if done and not resume:
            # A checkpoint from a run without a window file: write its samples first
            for sample in zip(*samples):
                writer.add_sample(sample)
        for record in self.provenance if not resume else self.provenance[-1:]:
            if record.get("settings", {}).get("window") == window:
                writer.add_provenance(record)
        return writer

    def _save_state(self) -> None:
        """Save the state of the run to the checkpoint file."""
        self._checkpoint().save(self.checkpoint_file)
        logger.info(f"Saved state to {self.checkpoint_file}")

    @contextmanager
    def _reporters_attached(self, alchemical_state: AlchemicalState, reporters: Reporters) -> Iterator[None]:
        """
        Attach the reporters of a window to its Simulation, and remove them afterwards.

        Parameters
        ----------
        alchemical_state : AlchemicalState
            The state of the window.
        reporters : list or callable or None
            The reporters, or a function of the window index that gives them.

        Yields
        ------
        None
            While the reporters are attached.

        Raises
        ------
        ValueError
            If ``reporters`` is a function and the state is not in ``alchemical_states``.
        """
        if callable(reporters):
            window = next((i for i, alc in enumerate(self.alchemical_states or []) if alc is alchemical_state), None)
            if window is None:
                raise ValueError("A reporters function needs a state from fes.alchemical_states.")
            attached = list(reporters(window))
        else:
            attached = list(reporters or [])
        simulation_reporters = alchemical_state.simulation.reporters
        simulation_reporters.extend(attached)
        try:
            yield
        finally:
            # Other windows, and windows that share this Simulation, must not get these reporters
            for reporter in attached:
                if reporter in simulation_reporters:
                    simulation_reporters.remove(reporter)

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

    def set_velocities(
        self,
        temperature: Union[float, _unit.Quantity],
        window: Optional[int] = None,
        alchemical_state: Optional[AlchemicalState] = None,
    ) -> List[AlchemicalState]:
        """
        Set the velocities of the alchemical states.

        Parameters
        ----------
        temperature : openmm.unit.Quantity or float
            Temperature of the system in Kelvin.
        window : int, optional, default=None
            Window index.
        alchemical_state : AlchemicalState
            Alchemical state to set the velocities.

        Returns
        -------
        list of AlchemicalState
            The alchemical states.
        """
        if isinstance(temperature, _unit.Quantity):
            temperature = temperature.value_in_unit(_unit.kelvin)
        elif not is_number(temperature):
            raise ValueError("Temperature must be a float or a Quantity.")

        if window is None and alchemical_state is None:
            for alc in self.alchemical_states:
                alc.activate()
                alc.context.setVelocitiesToTemperature(temperature)
        else:
            if alchemical_state is None:
                assert window is not None
                alchemical_state = self.alchemical_states[window]

            alchemical_state.activate()
            alchemical_state.context.setVelocitiesToTemperature(temperature)

        return self.alchemical_states

    def _minimize_state(
        self,
        tolerance: _unit.Quantity = 10 * _unit.kilojoules_per_mole / _unit.nanometer,
        max_iterations: int = 0,
        alchemical_state: AlchemicalState = None,
        window: int = None,
        reporter: Any = None,
    ) -> AlchemicalState:
        """
        Run a single minimization.

        Parameters
        ----------
        tolerance : openmm.unit.Quantity
            The energy tolerance to which the system should be minimized.
        max_iterations : int, optional, default=0
            The maximum number of iterations to run the minimization.
        alchemical_state : AlchemicalState
            Alchemical state to minimize.
        window : int, optional, default=None
            Window index, used if ``alchemical_state`` is None.
        reporter: OpenMM Minimization Report, optional, default=None
            A reporter object to report the minimization progress.
            See http://docs.openmm.org/latest/api-python/generated/openmm.openmm.MinimizationReporter.html

        Returns
        -------
        alchemical_state : AlchemicalState
            Alchemical state.
        """
        # Initial checks
        if alchemical_state is None:
            if window is None:
                raise ValueError("Either alchemical_state or window must be provided.")
            else:
                alchemical_state = self.alchemical_states[window]

        if not isinstance(alchemical_state, AlchemicalState):
            raise TypeError("alchemical_state must be an AlchemicalState object.")
        alchemical_state.check_integrity()

        logger.info(f"Minimizing {alchemical_state} with tolerance {tolerance} and max_iterations {max_iterations}")
        alchemical_state.activate()
        _mm.LocalEnergyMinimizer.minimize(alchemical_state.context, tolerance, max_iterations, reporter)

        return alchemical_state

    def minimize(
        self,
        tolerance: _unit.Quantity = 10 * _unit.kilojoules_per_mole / _unit.nanometer,
        max_iterations: int = 0,
        reporter: Any = None,
        window: int = None,
        alchemical_state: AlchemicalState = None,
    ) -> List[AlchemicalState]:
        """
        Minimize the energy of the alchemical states.

        Parameters
        ----------
        tolerance : openmm.unit.Quantity
            The energy tolerance to which the system should be minimized.
        max_iterations : int, optional, default=0
            The maximum number of iterations to run the minimization.
        reporter : OpenMM Minimization Report, optional, default=None
            A reporter object to report the minimization progress.
            See http://docs.openmm.org/latest/api-python/generated/openmm.openmm.MinimizationReporter.html
        window : int, optional, default=None
            Window index.
        alchemical_state : AlchemicalState
            Alchemical state to minimize.

        Returns
        -------
        alchemical_states : list of AlchemicalState
            List of alchemical states.
        """
        if window is None and alchemical_state is None:
            # Attempt batch minimization
            if not self.alchemical_states:
                raise RuntimeError("The alchemical states have not been created. Run `create_alchemical_states` first.")
            for alc in self.alchemical_states:
                self._minimize_state(tolerance, max_iterations, alc, reporter=reporter)
        else:
            self._minimize_state(tolerance, max_iterations, alchemical_state, window, reporter)

        return self.alchemical_states

    def _equilibrate_state(
        self,
        nsteps: int,
        alchemical_state: AlchemicalState = None,
        window: int = None,
        reporters: Reporters = None,
    ) -> AlchemicalState:
        """
        Equilibrate a single alchemical state.

        Parameters
        ----------
        nsteps : int
            Number of steps to run the equilibration.
        alchemical_state : AlchemicalState
            Alchemical state to equilibrate.
        window : int
            Window index. alchemical_state takes precedence over window.
        reporters : list of OpenMM reporters, or function, optional, default=None
            Reporters for the simulation. A list goes to every window. A function gets the
            window index and gives the reporters of that window, for example
            ``lambda window: [DCDReporter(f"traj_{window}.dcd", 1000)]``. The reporters are
            removed from the Simulation when the window finishes.

        Returns
        -------
        alchemical_state : AlchemicalState
            Alchemical state.
        """
        if alchemical_state is None:
            if window is None:
                raise ValueError("Either alchemical_state or window must be provided.")
            else:
                alchemical_state = self.alchemical_states[window]

        if not isinstance(alchemical_state, AlchemicalState):
            raise TypeError("alchemical_state must be an AlchemicalState object.")
        alchemical_state.check_integrity()

        logger.info(f"Equilibrating {alchemical_state}")
        alchemical_state.activate()
        with self._reporters_attached(alchemical_state, reporters):
            alchemical_state.simulation.step(nsteps)

        return alchemical_state

    def equilibrate(
        self,
        nsteps: int,
        alchemical_state: AlchemicalState = None,
        window: int = None,
        reporters: Reporters = None,
    ) -> List[AlchemicalState]:
        """
        Equilibrate batch of alchemical states..

        Parameters
        ----------
        nsteps : int
            Number of steps to run each equilibration.
        window : int, optional, default=None
            Window index.
        alchemical_state : AlchemicalState
            Alchemical state to equilibrate.
        reporters : list of OpenMM reporters, or function, optional, default=None
            Reporters for the simulation. A list goes to every window. A function gets the
            window index and gives the reporters of that window, for example
            ``lambda window: [DCDReporter(f"traj_{window}.dcd", 1000)]``. The reporters are
            removed from the Simulation when the window finishes.

        Returns
        -------
        alchemical_states : list of AlchemicalState
            List of alchemical states.
        """
        if window is None and alchemical_state is None:
            # Attempt batch equilibration
            if not self.alchemical_states:
                raise RuntimeError("The alchemical states have not been created. Run `create_alchemical_states` first.")
            for alc in self.alchemical_states:
                self._equilibrate_state(nsteps, alc, reporters=reporters)
        else:
            self._equilibrate_state(nsteps, alchemical_state, window, reporters=reporters)

        return self.alchemical_states

    def run_single_state(
        self,
        niterations: int,
        nsteps: int,
        alchemical_state: AlchemicalState = None,
        window: int = None,
        reporters: Reporters = None,
    ) -> List[List[float]]:
        """
        Run a simulation for a given alchemical state or window index.

        Parameters
        ----------
        niterations : int
            Number of iterations to run the simulations.
        nsteps : int
            Number of steps per iteration.
        alchemical_state : AlchemicalState
            Alchemical state to run the simulation.
        window : int
            Window index. alchemical_state takes precedence over window.
        reporters : list of OpenMM reporters, or function, optional, default=None
            Reporters for the simulation. A list goes to every window. A function gets the
            window index and gives the reporters of that window, for example
            ``lambda window: [DCDReporter(f"traj_{window}.dcd", 1000)]``. The reporters are
            removed from the Simulation when the window finishes.

        Returns
        -------
        U_kl : list of list float
            Potential energies of the sampled configurations evaluated for the various alchemical states.
        """
        if alchemical_state is None:
            if window is None:
                raise ValueError("Either alchemical_state or window must be provided.")
            else:
                alchemical_state = self.alchemical_states[window]

        # Check the integrity of the alchemical state
        if not isinstance(alchemical_state, AlchemicalState):
            raise TypeError("alchemical_state must be an AlchemicalState object.")
        alchemical_state.check_integrity()
        alchemical_state.activate()

        if not self._U_kl:
            self._iter = 0
            self._U_kl = [[] for _ in range(len(self.alchemical_states))]
        else:
            # We are resuming from a checkpoint, so we need to set the initial state
            alchemical_state.simulation.loadState(f"{self.output_prefix}_openmm.chk")

        logger.info(f"Running production for {alchemical_state} with {niterations} iterations and {nsteps} steps per iteration")
        window = next((i for i, alc in enumerate(self.alchemical_states or []) if alc is alchemical_state), None)
        self._record_provenance(alchemical_state, window, niterations=niterations, nsteps=nsteps, first_iteration=self._iter)

        kT = thermal_energy(alchemical_state)
        writer = self._window_writer(window, kT)

        with self._reporters_attached(alchemical_state, reporters), writer:
            for iteration in range(self._iter, niterations):
                logger.info(f"{alchemical_state} iteration {iteration + 1} / {niterations}")

                alchemical_state.simulation.step(nsteps)
                self._positions = alchemical_state.context.getState(getPositions=True).getPositions()
                self._pbc = alchemical_state.context.getState().getPeriodicBoxVectors()

                # Reduced potential of this configuration in every state
                sample = reduced_potentials(self.alchemical_states, self._positions, self._pbc, kT)
                for alc_id, energy in enumerate(sample):
                    self._U_kl[alc_id].append(energy)
                writer.add_sample(sample)

                # Save the checkpoint
                if self.checkpoint_frequency > 0 and (iteration + 1) % self.checkpoint_frequency == 0:
                    self._iter = iteration + 1
                    self._save_state()
                    alchemical_state.simulation.saveState(f"{self.output_prefix}_openmm.chk")

        tmp_U_kl = _deepcopy(self._U_kl)
        self._U_kl = None

        return tmp_U_kl

    def run_production_batch(self, niterations: int, nsteps: int, reporters: Reporters = None) -> List[List[List[float]]]:
        """
        Run simulations for all alchemical states.

        Parameters
        ----------
        niterations : int
            Number of iterations to run the simulations.
        nsteps : int
            Number of steps per iteration.
        reporters : list of OpenMM reporters, or function, optional, default=None
            Reporters for the simulation. A list goes to every window. A function gets the
            window index and gives the reporters of that window, for example
            ``lambda window: [DCDReporter(f"traj_{window}.dcd", 1000)]``. The reporters are
            removed from the Simulation when the window finishes.

        Returns
        -------
        u_kln : np.ndarray
            Array with the potential energies of the simulations.
        """
        if not self.alchemical_states:
            raise RuntimeError("The alchemical states have not been created. Run `create_alchemical_states` first.")
        if self._configurations is not None:
            raise RuntimeError("The checkpoint is from run_replica_exchange: continue it with run_replica_exchange.")
        # Resume from the last checkpoint
        if not self._U_kln:
            self._alc_id = 0
            self._U_kln = []

        logger.info(f"Starting production run with {self.alchemical_states[self._alc_id]} with id {self._alc_id}")
        for alc_id in range(self._alc_id, len(self.alchemical_states)):
            alc = self.alchemical_states[alc_id]
            self._U_kln.append(self.run_single_state(niterations, nsteps, alc, reporters=reporters))
            self._alc_id = alc_id + 1
            self._iter = 0
            self._save_state()

        return self._U_kln

    @property
    def replica_exchange_file(self) -> str:
        """The JSON file with the swap statistics of :meth:`run_replica_exchange`."""
        return output.replica_exchange_file(self.output_prefix)

    @property
    def acceptance_rates(self) -> List[Optional[float]]:
        """The fraction of the swaps between windows k and k + 1 that were accepted, for each k (None before the first try)."""
        return replica_exchange.acceptance_rates(self._exchange_attempts or [], self._exchange_accepted or [])

    def _write_exchange_statistics(self) -> None:
        """Write the swap statistics of the replica exchange to :attr:`replica_exchange_file`."""
        attempts = self._exchange_attempts or []
        statistics = {
            "iterations": self._iter,
            "pairs": [[k, k + 1] for k in range(len(attempts))],
            "attempts": attempts,
            "accepted": self._exchange_accepted,
            "acceptance_rates": self.acceptance_rates,
            "replicas": self._replicas,
        }
        with open(self.replica_exchange_file, "w") as handle:
            json.dump(statistics, handle, indent=1)

    def run_replica_exchange(
        self, niterations: int, nsteps: int, reporters: Reporters = None, seed: Optional[int] = None
    ) -> List[List[List[float]]]:
        """
        Run all windows together, with swaps of configurations between neighbour windows.

        At each iteration, every window runs ``nsteps`` steps and its configuration is evaluated in
        every state, as in :meth:`run_production_batch`. Then swaps between neighbour windows are
        tried, with Metropolis acceptance on these reduced potentials. A swap exchanges the
        positions, velocities and box of two windows. The samples of a window are always taken at
        the λ of that window, so its output file is analysed as without swaps. The swap statistics
        are in :attr:`acceptance_rates` and in :attr:`replica_exchange_file`.

        Windows that share a Context (``shared_context=True``) and windows with their own Context
        both work. All windows must have the same temperature.

        Parameters
        ----------
        niterations : int
            Number of iterations to run.
        nsteps : int
            Number of steps of each window per iteration.
        reporters : list of OpenMM reporters, or function, optional, default=None
            Reporters for the simulation. A list goes to every window. A function gets the
            window index and gives the reporters of that window. A window's reporters see the
            configurations sampled at that window, from whichever replica.
        seed : int, optional, default=None
            The seed of the random numbers of the swaps. A restart continues the random numbers of
            the checkpoint.

        Returns
        -------
        u_kln : list of list of list float
            ``u_kln[k][l][n]`` is the reduced potential of sample n of window k in state l.

        Raises
        ------
        RuntimeError
            If the states have not been created, or the checkpoint is from :meth:`run_production_batch`.
        ValueError
            If the windows have different temperatures.
        """
        if not self.alchemical_states:
            raise RuntimeError("The alchemical states have not been created. Run `create_alchemical_states` first.")
        states = self.alchemical_states
        kT = thermal_energy(states[0])
        if any(abs(thermal_energy(alc) / kT - 1.0) > 1e-12 for alc in states):
            raise ValueError("Replica exchange needs the same temperature in every window.")

        if not self._U_kln:
            self._iter = 0
            self._U_kln = [[[] for _ in states] for _ in states]
            self._configurations = [replica_exchange.configuration(alc) for alc in states]
            self._replicas = list(range(len(states)))
            self._exchange_attempts = [0] * (len(states) - 1)
            self._exchange_accepted = [0] * (len(states) - 1)
            self._exchange_rng = np.random.default_rng(seed)
        elif self._configurations is None:
            raise RuntimeError("The checkpoint is from run_production_batch: continue it with run_production_batch.")
        configurations = self._configurations

        logger.info(f"Starting replica exchange of {len(states)} windows at iteration {self._iter} of {niterations}")
        attached = [list(reporters(window)) if callable(reporters) else list(reporters or []) for window in range(len(states))]
        with ExitStack() as stack:
            writers = []
            for window, alc in enumerate(states):
                self._record_provenance(alc, window, niterations=niterations, nsteps=nsteps, first_iteration=self._iter, replica_exchange=True)
                writers.append(stack.enter_context(self._window_writer(window, kT, self._U_kln[window])))

            for iteration in range(self._iter, niterations):
                logger.info(f"Replica exchange iteration {iteration + 1} / {niterations}")
                u_kl = []
                for window, alc in enumerate(states):
                    replica_exchange.set_configuration(alc, configurations[window])
                    with self._reporters_attached(alc, attached[window]):
                        alc.simulation.step(nsteps)
                    configurations[window] = replica_exchange.configuration(alc)

                    # Reduced potential of this configuration in every state
                    positions, _, box = configurations[window]
                    sample = reduced_potentials(states, positions, box_vectors(box), kT)
                    for alc_id, energy in enumerate(sample):
                        self._U_kln[window][alc_id].append(energy)
                    writers[window].add_sample(sample)
                    u_kl.append(sample)
                assert self._replicas is not None and self._exchange_rng is not None
                assert self._exchange_attempts is not None and self._exchange_accepted is not None
                replica_exchange.try_swaps(
                    u_kl, iteration, configurations, self._replicas, self._exchange_attempts, self._exchange_accepted, self._exchange_rng
                )

                # Save the checkpoint
                if self.checkpoint_frequency > 0 and (iteration + 1) % self.checkpoint_frequency == 0:
                    self._iter = iteration + 1
                    self._save_state()
                    self._write_exchange_statistics()

        # Each window keeps its configuration, as after run_production_batch
        for alc, configuration in zip(states, configurations):
            replica_exchange.set_configuration(alc, configuration)
        self._iter = max(self._iter, niterations)
        self._save_state()
        self._write_exchange_statistics()
        logger.info(f"Acceptance rates of the swaps between neighbour windows: {self.acceptance_rates}")

        return self._U_kln

    def run_switching(
        self,
        nswitches: int,
        nsteps: int,
        steps_between: int,
        directions: Sequence[str] = ("forward", "reverse"),
        lambda_interval: int = 1,
        resume: bool = False,
    ) -> Dict[str, List[float]]:
        """
        Run non-equilibrium switches between the first and the last window.

        Forward switches start from the equilibrium sampling of the first window and end in the
        last; reverse switches go the other way. Each switch moves the λ global parameters along
        the windows of the schedule over ``nsteps`` steps (see :mod:`fes_ml.sampling.switching`). The
        windows must share one Context (``shared_context=True``), and the two end states should be
        equilibrated first. The works go to ``<output_prefix>_switching.h5`` (see
        :mod:`fes_ml.io.output`); :func:`fes_ml.analysis.neq` gives the free energies.

        Parameters
        ----------
        nswitches : int
            Number of switches in each direction.
        nsteps : int
            Number of steps of each switch.
        steps_between : int
            Number of steps of equilibrium dynamics of the start state before each switch.
        directions : sequence of str, optional, default=("forward", "reverse")
            The directions to run: "forward" (first window to last) and "reverse" (last to first).
        lambda_interval : int, optional, default=1
            The number of steps between changes of the λ parameters during a switch.
        resume : bool, optional, default=False
            If the switching file of a run of the same switches exists, add to it only the
            switches it does not have yet, so that each direction has ``nswitches``. The new
            switches start from the equilibrium sampling of this run.

        Returns
        -------
        dict of str to list of float
            The work of each switch, in kT, for each direction.

        Raises
        ------
        RuntimeError
            If the alchemical states have not been created.
        ValueError
            If a direction or a number of steps is not valid, or the windows do not share one Context.
        """
        if not self.alchemical_states:
            raise RuntimeError("The alchemical states have not been created. Run `create_alchemical_states` first.")
        unknown = sorted(set(directions) - {"forward", "reverse"})
        if unknown or not directions:
            raise ValueError(f"directions must be 'forward', 'reverse' or both, not {list(directions)}.")
        if nswitches < 1 or nsteps < 1 or steps_between < 0 or lambda_interval < 1:
            raise ValueError("nswitches, nsteps and lambda_interval must be 1 or more, and steps_between 0 or more.")
        path = switching_path(self.alchemical_states)
        first, last = self.alchemical_states[0], self.alchemical_states[-1]

        logger.info(f"Running {nswitches} switches of {nsteps} steps in directions {list(directions)}")
        self._record_provenance(
            first,
            None,
            nswitches=nswitches,
            nsteps=nsteps,
            steps_between=steps_between,
            directions=list(directions),
            lambda_interval=lambda_interval,
        )
        kT = thermal_energy(first)
        writer: Any = _NoWindowFile()
        works: Dict[str, List[float]] = {direction: [] for direction in directions}
        if getattr(self, "write_window_files", True):
            temperature = (kT / (_unit.AVOGADRO_CONSTANT_NA * _unit.BOLTZMANN_CONSTANT_kB)).value_in_unit(_unit.kelvin)
            labels = [str(state) for state in self.alchemical_states]
            path_file = output.switching_file(self.output_prefix)
            append = resume and os.path.exists(path_file)
            if append:
                done = output.read_switching(path_file)
                works = {direction: getattr(done, f"{direction}_work").tolist() for direction in directions}
                logger.info(f"Resuming {path_file}: " + ", ".join(f"{len(w)} {d} switches done" for d, w in works.items()))
            writer = output.SwitchingWriter(
                path_file, temperature, labels, nsteps, self._lambda_schedule, lambda_interval=lambda_interval, append=append
            )
            writer.add_provenance(self.provenance[-1])

        with writer:
            for direction in directions:
                missing = nswitches - len(works[direction])
                if missing <= 0:
                    continue
                start, schedule = (first, path) if direction == "forward" else (last, path[::-1])
                works[direction] += run_switches(
                    start,
                    schedule,
                    missing,
                    nsteps,
                    steps_between,
                    kT,
                    record=functools.partial(writer.add_work, direction),
                    lambda_interval=lambda_interval,
                )
        return works
