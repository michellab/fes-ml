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
    What a strategy builds before the alchemical modifications: the strategy-specific part (R2).

    :meth:`AlchemicalStateCreationStrategy._finish_state` runs the shared steps on it.
    """

    system: _mm.System
    topology: _app.Topology  # stored in the AlchemicalState
    positions: Any
    integrator: _mm.Integrator  # used unless the caller passes one
    alchemical_atoms: AlchemicalAtoms  # as given to the Alchemist: a list, or {group: atoms}
    work_dir: str
    created_work_dir: bool
    # Inputs that modifications may declare in ``inputs`` (R1), computed only when a planned modification needs them
    inputs: Dict[str, InputProvider] = field(default_factory=dict)
    simulation_topology: Optional[_app.Topology] = None  # for the Simulation; defaults to ``topology``
    platform: Optional[_mm.Platform] = None
    set_velocities: bool = False
    velocities_temperature: Optional[float] = None  # kelvin, if the integrator has no temperature
    after_state: Optional[Callable[[AlchemicalState], None]] = None  # e.g. write files


class AlchemicalStateCreationStrategy(ABC):
    """Base class for alchemical state creation strategies."""

    @abstractmethod
    def create_alchemical_state(self, *args, **kwargs) -> AlchemicalState:
        """
        Create an alchemical state for the given λ values.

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
        *args,
        **kwargs,
    ) -> Alchemist:
        """
        Run the alchemist to apply the alchemical modifications to the system; returns the Alchemist.

        Parameters
        ----------
        lambda_schedule : dict
            A dicitonary containing a mapping of the alchemical modifications to the λ values.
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
        initial=True,
    ) -> None:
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
        Steps shared by all strategies (R2): constraints, modification inputs, Alchemist, Simulation, state.

        Parameters
        ----------
        base : BaseSystem
            The strategy-specific part, built by the strategy.
        lambda_schedule, modifications_kwargs
            As given to ``create_alchemical_state``.
        remove_constraints : bool
            Remove constraints involving alchemical atoms.
        integrator : openmm.Integrator, optional
            Integrator to copy; ``base.integrator`` if None.
        keep_tmp_files : bool
            Keep ``base.work_dir`` (a directory given by the caller is always kept).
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
        if remove_constraints:
            self._remove_constraints(base.system, all_atoms)

        modifications_kwargs = deepcopy(modifications_kwargs) or {}
        planned = self._planned_modifications(lambda_schedule, base.alchemical_atoms, modifications_kwargs)
        self._provide_inputs(planned, modifications_kwargs, base.inputs, groups, all_atoms)
        alchemist = self._run_alchemist(base.system, base.alchemical_atoms, lambda_schedule, modifications_kwargs=modifications_kwargs)
        levers: Dict[str, List[Any]] = {}
        for modification in alchemist.modifications():
            for name, lever in modification.lambda_levers.items():
                levers.setdefault(name, []).append(lever)

        integrator = deepcopy(integrator)
        simulation_topology = base.topology if base.simulation_topology is None else base.simulation_topology
        simulation = _app.Simulation(simulation_topology, base.system, integrator, base.platform)
        simulation.context.setPositions(base.positions)
        if base.set_velocities:
            try:
                simulation.context.setVelocitiesToTemperature(integrator.getTemperature())
            except AttributeError:
                simulation.context.setVelocitiesToTemperature(base.velocities_temperature)
        self._report_energy_decomposition(simulation.context, base.system)

        state = AlchemicalState(
            system=base.system,
            context=simulation.context,
            integrator=integrator,
            simulation=simulation,
            topology=base.topology,
            modifications=lambda_schedule,
            levers=levers or None,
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
        Give each planned modification the inputs it declares and the strategy provides (R1).

        A provider is called once per (input, group). Strategy inputs replace values given in
        ``modifications_kwargs``, as before.
        """
        computed: Dict[Any, Any] = {}
        for name in planned:
            modification_name = ModificationName(name)
            factory = Alchemist._modification_factories[modification_name.base]
            cls = getattr(factory, "cls", None)  # modifications registered by class (R5)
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
        Directory for the files a strategy writes, and whether this call created it.

        Without ``work_dir``, each call gets a new directory in the current directory, so that
        states created at the same time (for example parallel windows) never share files (B19).
        """
        if work_dir is not None:
            os.makedirs(work_dir, exist_ok=True)
            return str(work_dir), False
        return tempfile.mkdtemp(prefix=prefix, dir=os.getcwd()), True

    @staticmethod
    def _remove_work_dir(work_dir: str, created: bool, keep_tmp_files: bool) -> Optional[str]:
        """Remove ``work_dir`` if it is not to be kept and this strategy created it. Returns the directory left, if any."""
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
        """
        alchemist = Alchemist()
        alchemist.create_alchemical_graph(lambda_schedule, modifications_kwargs=modifications_kwargs, alchemical_groups=alchemical_atoms)
        return alchemist.application_order()

    @staticmethod
    def _instance_kwargs(modifications_kwargs: Dict[str, Dict[str, Any]], name: str) -> Dict[str, Any]:
        """
        The keyword-argument dictionary of one modification, created if needed, for a strategy to add inputs to.

        Follows the Alchemist's lookup: ``Name:group`` first, then ``Name`` for every group without its own entry.
        A new entry for a named group starts as a copy of the ``Name`` entry, so those options are kept.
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
        """Whether energy decompositions are reported (environment variable ``FES_ML_LOG_DEVEL=1``)."""
        return bool(int(os.getenv("FES_ML_LOG_DEVEL", "0") or 0))

    @staticmethod
    def _report_energy_decomposition(context, system) -> None:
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
            return  # expensive (reinitialises the Context): only with FES_ML_LOG_DEVEL=1 (B12)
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
