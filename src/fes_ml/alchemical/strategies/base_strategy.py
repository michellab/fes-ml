"""Base strategy for alchemical state creation."""

import logging
from abc import ABC, abstractmethod
from typing import Any, Dict, Iterable, List, Optional, Union

import openmm as _mm

from ...utils import energy_decomposition as energy_decomposition
from ..alchemical_state import AlchemicalState
from ..alchemist import Alchemist
from ..groups import AlchemicalAtoms, all_alchemical_atoms, normalise_alchemical_groups
from ..modifications.base_modification import ModificationName

logger = logging.getLogger(__name__)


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
    ) -> None:
        """
        Run the alchemist to apply the alchemical modifications to the system.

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
    def _has_modification_type(names: Iterable[str], base_name: str) -> bool:
        """
        Check if any modification of a given base type is in ``names``.

        Parameters
        ----------
        names : iterable of str
            Modification names, e.g. the keys of a lambda schedule or :meth:`_planned_modifications`.
        base_name : str
            The base modification type name (e.g., "EMLEPotential", "CustomLJ").
        """
        return bool(AlchemicalStateCreationStrategy._get_modification_instances(names, base_name))

    @staticmethod
    def _get_modification_instances(names: Iterable[str], base_name: str) -> List[str]:
        """
        Get all modification names of a given base type.

        Parameters
        ----------
        names : iterable of str
            Modification names, e.g. the keys of a lambda schedule or :meth:`_planned_modifications`.
        base_name : str
            The base modification type name (e.g., "EMLEPotential", "CustomLJ").

        Returns
        -------
        List[str]
            Examples: ["CustomLJ", "CustomLJ:region1", "CustomLJ:region2"]
        """
        return [name for name in names if name == base_name or name.startswith(f"{base_name}:")]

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
        for i in range(system.getNumConstraints() - 1, -1, -1):
            p1, p2, _ = system.getConstraintParameters(i)
            if p1 in atoms or p2 in atoms:
                system.removeConstraint(i)

        return system
