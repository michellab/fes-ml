"""Module that contains the MTS class with various utility functions for the Multiple Timestep (MTS) integrator."""

import logging
from typing import Any, Dict, List, Optional, Tuple, Union

import openmm as _mm
import openmm.unit as _unit

from ..alchemical import AlchemicalState
from ..alchemical.modifications.base_modification import ModificationName
from ..utils import is_number

logger = logging.getLogger(__name__)


# Modifications whose group also gets the ML forces (TorchForce, PythonForce) of their alchemical group
_ML_MODIFICATIONS = ("MLPotential", "MLInterpolation", "MLCorrection")


def _with_ml_forces(force_group_dict: Dict[Any, int]) -> Dict[Any, int]:
    """
    Add the ML forces to ``force_group_dict``, in the group of the ML modification given for them.

    The ML force of a group is a force of its own (``TorchForce:<group>``), which the ML
    modifications use. Names given in ``force_group_dict`` keep their group.

    Parameters
    ----------
    force_group_dict : dict
        The force group of each modification or force name.

    Returns
    -------
    dict
        A copy, with the names of the ML forces added.
    """
    from ..alchemical.modifications.ml_base_modification import MLBaseModification

    result = dict(force_group_dict)
    for key, group in force_group_dict.items():
        base, alchemical_group = ModificationName.parse(str(key))
        if base in _ML_MODIFICATIONS and (alchemical_group is None or ":" not in alchemical_group):  # not a force of one
            for name in MLBaseModification.ML_FORCE_NAMES:
                result.setdefault(name if alchemical_group is None else f"{name}:{alchemical_group}", group)
    return result


class MTS:
    """Class with various utility functions for the Multiple Timestep (MTS) integrator."""

    def __init__(self, alchemical_states: Optional[List[AlchemicalState]] = None, groups: Optional[List[Tuple[int, int]]] = None) -> None:
        """
        Initialize the MTS object.

        Parameters
        ----------
        alchemical_states : list of AlchemicalState, optional, default=None
            The alchemical states whose force groups are set by ``set_force_groups``.
        groups : list of tuple of (int, int), optional, default=None
            The force groups of an integrator made elsewhere, as in :meth:`create_integrator`.
            ``create_integrator`` sets them too.
        """
        self.alchemical_states = alchemical_states
        self._groups: Optional[List[Tuple[int, int]]] = groups

    def create_integrator(
        self,
        dt: Union[float, _unit.Quantity],
        groups: List[Tuple[int, int]],
        temperature: Union[float, _unit.Quantity] = 298.15 * _unit.kelvin,
        friction: Union[float, _unit.Quantity] = 1.0 / _unit.picosecond,
        type: str = "langevin",
    ) -> Any:
        """
        Create the MTS integrator.

        For more information on the MTS integrator, see the OpenMM documentation:
        - Langevin: http://docs.openmm.org/latest/api-python/generated/openmm.mtsintegrator.MTSLangevinIntegrator.html
        - MTS: http://docs.openmm.org/7.0.0/api-python/generated/simtk.openmm.mtsintegrator.MTSIntegrator.html

        Parameters
        ----------
        dt
            The largest (outermost) integration timestep.
        groups
            A list of tuples defining the force groups.
            The first element of each tuple is the force group index,
            and the second element is the number of times that force
            group should be evaluated in one time step.
            0 should be the slowest force group.
        temperature
            The temperature of the system.
        friction
            The friction coefficient.
        type
            The type of integrator. Options are "langevin" or "mts".


        Returns
        -------
        integrator : Any
            MTS integrator.
        """
        if type.lower() == "langevin":
            if is_number(temperature):
                temperature = temperature * _unit.kelvin
            elif not isinstance(temperature, _unit.Quantity):
                raise ValueError("Temperature must be a float or a Quantity.")

            if is_number(friction):
                friction = friction / _unit.picosecond
            elif not isinstance(friction, _unit.Quantity):
                raise ValueError("Friction must be a float or a Quantity.")

            integrator = _mm.MTSLangevinIntegrator(
                temperature,
                friction,
                dt,
                groups,
            )
        elif type.lower() == "mts":
            integrator = _mm.MTSIntegrator(dt, groups)
        else:
            raise ValueError(f"Invalid MTS integrator type: {type}")

        self._groups = groups

        return integrator

    def set_force_groups(
        self,
        alchemical_states: Optional[List[AlchemicalState]] = None,
        force_group_dict: Optional[Dict[Any, int]] = None,
        set_reciprocal_space_force_groups: Optional[int] = None,
    ) -> Dict[Any, int]:
        """
        Set the force groups for the alchemical states.

        Parameters
        ----------
        alchemical_states : list of AlchemicalState, optional, default=None
            List of alchemical states to set the force groups.
            If not provided, the alchemical states set in the object initialization are used.
        force_group_dict : dict, optional, default=None
            The force group of each force. A key is the name of a modification, such as
            ``"MLCorrection"``, which gives the group of its forces in every alchemical group, or
            the name of one force. The name of a force wins over the name of a modification.
        set_reciprocal_space_force_groups: int, Optional, default=None
            Which group to set the reciprocal space force group to. By default, this is not set seperately.

        Returns
        -------
        dict of str to int
            The force group of each force, by force name, for the last alchemical state.

        Notes
        -----
        - If a group is not provided, all forces are set to the fastest force group.
        """
        if alchemical_states is not None:
            if not isinstance(alchemical_states, list):
                raise TypeError("alchemical_states must be a list.")
            for alc in alchemical_states:
                if not isinstance(alc, AlchemicalState):
                    raise TypeError("All elements in alchemical_states must be AlchemicalState.")
                alc.check_integrity()
            self.alchemical_states = alchemical_states
        else:
            if self.alchemical_states is None:
                raise RuntimeError("alchemical_states must be provided to set the force groups.")
        if self._groups is None:
            raise RuntimeError("Call create_integrator before set_force_groups: the fastest force group comes from its groups.")
        given = set(force_group_dict or {})
        force_group_dict = _with_ml_forces(force_group_dict or {})

        # Forces not in force_group_dict go to the fastest force group
        fastest_group = max(self._groups, key=lambda fg_dt: fg_dt[1])[0]

        force_groups: Dict[str, int] = {}
        for state_index, state in enumerate(self.alchemical_states):
            assigned_names = set()

            for force in state.system.getForces():
                name = force.getName()
                kind = ModificationName.parse(name)[0]
                key = name if name in force_group_dict else kind if kind in force_group_dict else None
                if key is not None:
                    force.setForceGroup(force_group_dict[key])
                    assigned_names.add(key)
                else:
                    force.setForceGroup(fastest_group)

                # set the reciprocal force group to the defined group
                if set_reciprocal_space_force_groups is not None and isinstance(force, _mm.NonbondedForce):
                    force.setReciprocalSpaceForceGroup(set_reciprocal_space_force_groups)

            unassigned_dict_forces = [name for name in force_group_dict if name not in assigned_names and name in given]
            if unassigned_dict_forces:
                logger.warning(f"Warning: the following forces {unassigned_dict_forces} were not found in {state}.")

            state.context.reinitialize(preserveState=True)

            force_groups = {force.getName(): force.getForceGroup() for force in state.system.getForces()}
            logger.info(f"Force groups for state index {state_index} set to:")
            for force_name, group in force_groups.items():
                logger.info(f"{force_name}: {group}")

        return force_groups
