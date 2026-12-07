"""Base strategy for alchemical state creation."""

import logging
import os
import shutil
import tempfile
from abc import ABC, abstractmethod
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import openmm as _mm
import openmm.app as _app

from ...utils import energy_decomposition as energy_decomposition
from ..alchemical_state import AlchemicalState
from ..alchemist import Alchemist
from ..groups import AlchemicalAtoms, all_alchemical_atoms, normalise_alchemical_groups
from ..modifications.base_modification import ModificationName

logger = logging.getLogger(__name__)


# Provider of one modification input, called with the modification's group and atoms
InputProvider = Callable[[str, List[int]], Any]


@dataclass
class BaseSystem:
    """
    What a strategy builds before the alchemical modifications: the strategy-specific part.

    :meth:`AlchemicalStateCreationStrategy._finish_state` runs the shared steps on it.
    """

    system: _mm.System
    topology: _app.Topology  # stored in the AlchemicalState
    positions: Any
    integrator: _mm.Integrator  # used unless the caller passes one
    alchemical_atoms: AlchemicalAtoms  # as given to the Alchemist: a list, or {group: atoms}
    work_dir: str
    created_work_dir: bool
    # Inputs that modifications may declare in ``inputs``, beyond ``topology`` and ``positions``,
    # which every strategy provides; computed only when a planned modification needs them
    inputs: Dict[str, InputProvider] = field(default_factory=dict)
    simulation_topology: Optional[_app.Topology] = None  # for the Simulation; defaults to ``topology``
    platform: Optional[_mm.Platform] = None
    set_velocities: bool = False
    velocities_temperature: Optional[float] = None  # kelvin, if the integrator has no temperature
    after_state: Optional[Callable[[AlchemicalState], None]] = None  # e.g. write files


class AlchemicalStateCreationStrategy(ABC):
    """Base class for alchemical state creation strategies."""

    @abstractmethod
    def create_alchemical_state(self, *args: Any, **kwargs: Any) -> AlchemicalState:
        """
        Create an alchemical state for the given λ values.

        Parameters
        ----------
        *args : Any
            Positional arguments of the strategy.
        **kwargs : Any
            Keyword arguments of the strategy, such as the lambda schedule and the alchemical atoms.

        Returns
        -------
        AlchemicalState
            The alchemical state.
        """
        pass

    def _run_alchemist(
        self,
        system: _mm.System,
        alchemical_atoms: AlchemicalAtoms,
        lambda_schedule: Dict[str, Union[float, int]],
        modifications_kwargs: Optional[Dict[str, Dict[str, Any]]] = None,
        *args: Any,
        **kwargs: Any,
    ) -> Alchemist:
        """
        Run the alchemist to apply the alchemical modifications to the system; returns the Alchemist.

        Parameters
        ----------
        lambda_schedule : dict
            A dictionary containing a mapping of the alchemical modifications to the λ values.
        system : openmm.System
            The system to be modified.
        alchemical_atoms : list of int or dict of str to list of int
            The alchemical atoms, or the atoms of each alchemical group (see ``fes_ml.alchemical.groups``).
        modifications_kwargs : dict, optional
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
        args : list
            Additional arguments to be passed to the Alchemist ``apply_modifications`` method.
        kwargs : dict
            Additional keyword arguments to be passed to the Alchemist ``apply_modifications`` method.

        Returns
        -------
        Alchemist
            The Alchemist that applied the modifications.
        """
        alchemist = Alchemist()
        alchemist.create_alchemical_graph(lambda_schedule, modifications_kwargs=modifications_kwargs, alchemical_groups=alchemical_atoms)

        if modifications_kwargs is None:
            modifications_kwargs = {}

        alchemist.apply_modifications(
            system,
            all_alchemical_atoms(normalise_alchemical_groups(alchemical_atoms)),
            modifications_kwargs,
            *args,
            **kwargs,
        )
        return alchemist

    @staticmethod
    def _report_dict(
        dict_to_report: Dict[str, Any],
        dict_name: Optional[str] = None,
        indentation: int = 0,
        initial: bool = True,
    ) -> None:
        """
        Log a dictionary at debug level, one key per line, with nested dictionaries indented.

        Parameters
        ----------
        dict_to_report : dict of str to Any
            The dictionary to log.
        dict_name : str, optional, default=None
            A title to log before the dictionary.
        indentation : int, optional, default=0
            The number of spaces before each key.
        initial : bool, optional, default=True
            Log separator lines before and after the dictionary (False for nested dictionaries).
        """
        if initial:
            logger.debug("")
            logger.debug("+" + "-" * 98 + "+")
        if dict_name is not None:
            logger.debug(f"{dict_name}")
            logger.debug("+" + "-" * 98 + "+")

        for key, value in dict_to_report.items():
            if isinstance(value, dict):
                logger.debug(f"{key}:")
                AlchemicalStateCreationStrategy._report_dict(value, None, indentation + 4, False)
            else:
                logger.debug(f"{' ' * indentation}{key}: {value}")

        if initial:
            logger.debug("+" + "-" * 98 + "+")

    def _finish_state(
        self,
        base: BaseSystem,
        lambda_schedule: Dict[str, Union[float, int]],
        modifications_kwargs: Optional[Dict[str, Dict[str, Any]]],
        remove_constraints: bool,
        integrator: Optional[_mm.Integrator],
        keep_tmp_files: bool,
    ) -> AlchemicalState:
        """
        Run the steps shared by all strategies: constraints, modification inputs, Alchemist, Simulation, state.

        Parameters
        ----------
        base : BaseSystem
            The strategy-specific part, built by the strategy.
        lambda_schedule : dict of str to float
            As given to ``create_alchemical_state``.
        modifications_kwargs : dict of str to dict, optional
            As given to ``create_alchemical_state``. It is not changed.
        remove_constraints : bool
            Remove constraints involving alchemical atoms.
        integrator : openmm.Integrator, optional
            Integrator to copy; ``base.integrator`` if None.
        keep_tmp_files : bool
            Keep ``base.work_dir`` (a directory given by the caller is always kept).

        Returns
        -------
        AlchemicalState
            The new alchemical state.

        Raises
        ------
        TypeError
            If the integrator is not an OpenMM Integrator.
        ValueError
            If the integrator has no temperature.
        """
        integrator = base.integrator if integrator is None else integrator
        if not isinstance(integrator, _mm.Integrator):
            raise TypeError("integrator must be an OpenMM Integrator.")
        if not (hasattr(integrator, "getTemperature") or hasattr(integrator, "temperature")):
            # The reduced potentials need kT. Sire gives a VerletIntegrator when dynamics_kwargs has no temperature.
            raise ValueError(
                f"fes-ml samples at constant temperature, but the {type(integrator).__name__} has no temperature. "
                "Use an integrator with a thermostat: pass integrator=..., or with the Sire strategy add "
                "'temperature' (for example '298.15K') to dynamics_kwargs."
            )
        groups = normalise_alchemical_groups(base.alchemical_atoms)
        all_atoms = all_alchemical_atoms(groups)
        self._check_virtual_sites(base.system, all_atoms)
        if remove_constraints:
            self._remove_constraints(base.system, all_atoms)

        modifications_kwargs = deepcopy(modifications_kwargs) or {}
        planned = self._planned_modifications(lambda_schedule, base.alchemical_atoms, modifications_kwargs)
        # Every strategy provides the topology and positions; strategies add their own inputs
        providers: Dict[str, InputProvider] = {
            "topology": lambda group, atoms: base.topology,
            "positions": lambda group, atoms: base.positions,
            **base.inputs,
        }
        self._provide_inputs(planned, modifications_kwargs, providers, groups, all_atoms)
        self._run_alchemist(base.system, base.alchemical_atoms, lambda_schedule, modifications_kwargs=modifications_kwargs)

        integrator = deepcopy(integrator)
        simulation_topology = base.topology if base.simulation_topology is None else base.simulation_topology
        simulation = _app.Simulation(simulation_topology, base.system, integrator, base.platform)
        simulation.context.setPositions(base.positions)
        if base.set_velocities:
            # With a seed in the integrator, the velocities are reproducible too
            seed = integrator.getRandomNumberSeed() if hasattr(integrator, "getRandomNumberSeed") else 0
            seed_args = (seed,) if seed else ()
            try:
                simulation.context.setVelocitiesToTemperature(integrator.getTemperature(), *seed_args)
            except AttributeError:
                simulation.context.setVelocitiesToTemperature(base.velocities_temperature, *seed_args)
        self._report_energy_decomposition(simulation.context, base.system)

        state = AlchemicalState(
            system=base.system,
            context=simulation.context,
            integrator=integrator,
            simulation=simulation,
            topology=base.topology,
            modifications=lambda_schedule,
        )
        if base.after_state is not None:
            base.after_state(state)
        state.work_dir = self._remove_work_dir(base.work_dir, base.created_work_dir, keep_tmp_files)
        logger.debug("Alchemical state created successfully.")
        logger.debug("=" * 100)
        return state

    @staticmethod
    def _provide_inputs(
        planned: List[str],
        modifications_kwargs: Dict[str, Dict[str, Any]],
        providers: Dict[str, InputProvider],
        groups: Dict[str, List[int]],
        all_atoms: List[int],
    ) -> None:
        """
        Give each planned modification the inputs it declares and the strategy provides.

        A provider is called once per (input, group). Strategy inputs replace values given in
        ``modifications_kwargs``.

        Parameters
        ----------
        planned : list of str
            The ``Name:group`` names of the modifications that will be applied.
        modifications_kwargs : dict of str to dict
            The keyword arguments of the modifications, keyed by ``Name`` or ``Name:group``.
            The inputs are added to it.
        providers : dict of str to callable
            The input providers of the strategy, by input name. Each takes a group and its atoms.
        groups : dict of str to list of int
            The atoms of each alchemical group.
        all_atoms : list of int
            All alchemical atoms, for modifications whose group is not in ``groups``.
        """
        computed: Dict[Any, Any] = {}
        for name in planned:
            modification_name = ModificationName(name)
            factory = Alchemist._modification_factories[modification_name.base]
            cls = getattr(factory, "cls", None)  # modifications registered by class
            modification = cls if cls is not None else factory.create_modification(modification_name=str(name))
            declared: Tuple[str, ...] = tuple(getattr(modification, "inputs", ()))
            group = modification_name.group
            atoms = groups.get(group, all_atoms)
            for input_name in declared:
                if input_name not in providers:
                    continue
                key = (input_name, group)
                if key not in computed:
                    computed[key] = providers[input_name](group, atoms)
                AlchemicalStateCreationStrategy._instance_kwargs(modifications_kwargs, name)[input_name] = computed[key]

    @staticmethod
    def _make_work_dir(work_dir: Optional[str], prefix: str) -> "tuple[str, bool]":
        """
        Return the directory for the files a strategy writes, and whether this call created it.

        Without ``work_dir``, each call gets a new directory in the current directory, so that
        states created at the same time (for example parallel windows) never share files.

        Parameters
        ----------
        work_dir : str or None
            The directory given by the caller, created if it does not exist. None makes a new one.
        prefix : str
            The prefix of the name of a new directory.

        Returns
        -------
        tuple of (str, bool)
            The directory, and True if it is a new temporary directory.
        """
        if work_dir is not None:
            os.makedirs(work_dir, exist_ok=True)
            return str(work_dir), False
        return tempfile.mkdtemp(prefix=prefix, dir=os.getcwd()), True

    @staticmethod
    def _remove_work_dir(work_dir: str, created: bool, keep_tmp_files: bool) -> Optional[str]:
        """
        Remove ``work_dir`` if it is not to be kept and this strategy created it.

        Parameters
        ----------
        work_dir : str
            The work directory.
        created : bool
            True if the strategy created the directory.
        keep_tmp_files : bool
            Keep the directory.

        Returns
        -------
        str or None
            The directory if it is kept, else None.
        """
        if keep_tmp_files:
            return work_dir
        if not created:
            logger.info(f"Keeping {work_dir}: it was given as work_dir, so fes-ml does not delete it.")
            return work_dir
        shutil.rmtree(work_dir)
        return None

    @staticmethod
    def _planned_modifications(
        lambda_schedule: Dict[str, Union[float, int]],
        alchemical_atoms: AlchemicalAtoms,
        modifications_kwargs: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> List[str]:
        """
        Names (``Name:group``) of every modification the Alchemist will apply, dependencies included.

        Strategies use this to prepare inputs for modifications that are only added as
        dependencies, and so do not appear in the lambda schedule.

        Parameters
        ----------
        lambda_schedule : dict of str to float
            The lambda value of each requested modification.
        alchemical_atoms : list of int or dict of str to list of int
            The alchemical atoms, or the atoms of each alchemical group.
        modifications_kwargs : dict of str to dict, optional, default=None
            The keyword arguments of the modifications.

        Returns
        -------
        list of str
            The ``Name:group`` names, in application order.
        """
        alchemist = Alchemist()
        alchemist.create_alchemical_graph(lambda_schedule, modifications_kwargs=modifications_kwargs, alchemical_groups=alchemical_atoms)
        return alchemist.application_order()

    @staticmethod
    def _instance_kwargs(modifications_kwargs: Dict[str, Dict[str, Any]], name: str) -> Dict[str, Any]:
        """
        Return the keyword-argument dictionary of one modification, created if needed, for a strategy to add inputs to.

        Follows the Alchemist's lookup: ``Name:group`` first, then ``Name`` for every group without its own entry.
        A new entry for a named group starts as a copy of the ``Name`` entry, so those options are kept.

        Parameters
        ----------
        modifications_kwargs : dict of str to dict
            The keyword arguments of the modifications, keyed by ``Name`` or ``Name:group``.
            A new entry is added to it if needed.
        name : str
            The name of the modification, ``Name`` or ``Name:group``.

        Returns
        -------
        dict of str to Any
            The keyword arguments of the modification: the entry in ``modifications_kwargs`` itself.
        """
        full = ModificationName(name)
        for key in (name, full):
            if key in modifications_kwargs:
                return modifications_kwargs[key]
        if full.group == ModificationName.DEFAULT_GROUP:
            return modifications_kwargs.setdefault(full.base, {})
        modifications_kwargs[full] = dict(modifications_kwargs.get(full.base, {}))
        return modifications_kwargs[full]

    @staticmethod
    def _energy_report_enabled() -> bool:
        """
        Return whether energy decompositions are reported (environment variable ``FES_ML_LOG_DEVEL=1``).

        Returns
        -------
        bool
            True if ``FES_ML_LOG_DEVEL`` is a non-zero integer.
        """
        return bool(int(os.getenv("FES_ML_LOG_DEVEL", "0") or 0))

    @staticmethod
    def _report_energy_decomposition(context: _mm.Context, system: _mm.System) -> None:
        """
        Report the energy decomposition of the system.

        Parameters
        ----------
        system : openmm.System
            The OpenMM system.
        context : openmm.Context
            The OpenMM context.
        """
        if not AlchemicalStateCreationStrategy._energy_report_enabled():
            return  # expensive (reinitialises the Context): only with FES_ML_LOG_DEVEL=1
        logger.debug("")
        logger.debug("-" * 100)
        logger.debug("ENERGY DECOMPOSITION")
        logger.debug("-" * 100)
        logger.debug(f"Total potential energy: {context.getState(getEnergy=True).getPotentialEnergy()}")
        energy_decomp = energy_decomposition(system, context)
        for force, energy in energy_decomp.items():
            logger.debug(f"{force}: {energy}")
        logger.debug("-" * 100)
        logger.debug("")

    @staticmethod
    def _check_virtual_sites(system: _mm.System, atoms: List[int]) -> None:
        """
        Raise if a virtual site belongs to the alchemical atoms but is not one of them.

        The modifications change the atoms that are listed, so such a site would keep its charge
        and Lennard-Jones terms at every λ.

        Parameters
        ----------
        system : openmm.System
            The System.
        atoms : list of int
            All the alchemical atoms.

        Raises
        ------
        ValueError
            If a virtual site that is not alchemical is built from alchemical atoms.
        """
        alchemical = set(atoms)
        for index in range(system.getNumParticles()):
            if index in alchemical or not system.isVirtualSite(index):
                continue
            site = system.getVirtualSite(index)
            parents = {site.getParticle(i) for i in range(site.getNumParticles())}
            if parents & alchemical:
                raise ValueError(
                    f"Particle {index} is a virtual site on the alchemical atoms {sorted(parents & alchemical)}, but it is not "
                    "alchemical, so it would keep its charge and Lennard-Jones terms. fes-ml does not support virtual sites "
                    "on the alchemical region: use a force field without them for the alchemical molecule."
                )

    @staticmethod
    def _remove_constraints(system: _mm.System, atoms: List[int]) -> _mm.System:
        """
        Remove constraints involving alchemical atoms from the system.

        Parameters
        ----------
        system : openmm.System
            The OpenMM system.
        atoms : list of int
            The list of atoms to remove constraints from.

        Returns
        -------
        openmm.System
            The modified OpenMM system.
        """
        # Remove constraints involving alchemical atoms
        atom_set = set(atoms)
        for i in range(system.getNumConstraints() - 1, -1, -1):
            p1, p2, _ = system.getConstraintParameters(i)
            if p1 in atom_set or p2 in atom_set:
                system.removeConstraint(i)

        return system
