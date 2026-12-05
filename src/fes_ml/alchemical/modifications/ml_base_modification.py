"""Module that contains the MLModificationBase from which ML modifications can inherit."""

from copy import deepcopy as _deepcopy
from typing import Any, List, Optional, Sequence, Tuple

import openmm as _mm

from .base_modification import ModificationName
from .intramolecular import IntraMolecularBondedRemovalModification


class MLBaseModification:
    """
    MLModificationBase from which ML modifications can inherit.

    This class only contains utily functions and is not supposed to be used as a stand-alone modification.

    Each alchemical group has its own ML forces and its own lambda parameter. The default group
    keeps the names used by openmm-ml (``TorchForce``, ``PythonForce``, ``lambda_interpolate``);
    group ``g`` uses ``TorchForce:g``, ``PythonForce:g`` and ``lambda_interpolate_g``.
    """

    alchemical_group: str  # provided by BaseModification

    ML_FORCE_NAMES: Tuple[str, ...] = ("TorchForce", "PythonForce")

    @staticmethod
    def _is_default_group(group: str) -> bool:
        """
        Return True if ``group`` is the default alchemical group.

        Parameters
        ----------
        group : str
            The alchemical group.

        Returns
        -------
        bool
            True for ``""`` and ``"default"``.
        """
        return group in ("", "default")

    LAMBDA_PARAMETER: Optional[str] = "lambda_interpolate"

    @property
    def lambda_parameter_name(self) -> str:
        """Name of the global parameter that holds this group's lambda."""
        group = self.alchemical_group
        return "lambda_interpolate" if self._is_default_group(group) else f"lambda_interpolate_{group}"

    @property
    def ml_force_names(self) -> Tuple[str, ...]:
        """Names of this group's ML forces."""
        group = self.alchemical_group
        if self._is_default_group(group):
            return self.ML_FORCE_NAMES
        return tuple(str(ModificationName(name, group)) for name in self.ML_FORCE_NAMES)

    @staticmethod
    def create_cv(
        system: _mm.System,
        alchemical_atoms: List[int],
        lambda_value: float,
        lambda_paramter_name: str = "lambda_interpolate",
        *args: Any,
        ml_force_names: Sequence[str] = ML_FORCE_NAMES,
        require_ml: bool = True,
        **kwargs: Any,
    ) -> Tuple[_mm.CustomCVForce, List[str], List[str], List[_mm.Force], List[Tuple[int, _mm.Force]]]:
        """
        Create a CustomCVForce that will contain the ML and bonded MM forces.

        Parameters
        ----------
        system : openmm.System
            The system from which the forces will be extracted.
        alchemical_atoms : list of int
            The indices of the alchemical atoms.
        lambda_value : float
            The value of the lambda parameter.
        lambda_paramter_name : str
            The name of the lambda parameter.
        *args : Any
            Not used.
        ml_force_names : sequence of str
            Names of the ML forces to put in the CV (those of one alchemical group).
        require_ml : bool
            Raise an error if there are no ML forces.
        **kwargs : Any
            Not used.

        Returns
        -------
        CustomCVForce
            The CustomCVForce containing the ML and MM forces.
        list of str
            The names of the collective variables of the MM forces.
        list of str
            The names of the collective variables of the ML forces.
        list of openmm.Force
            The bonded MM forces.
        list of tuple of (int, openmm.Force)
            The index in the system and the force of each ML force.

        Raises
        ------
        ValueError
            If there are no ML forces and ``require_ml`` is True.
        """
        cv = _mm.CustomCVForce("")
        cv.addGlobalParameter(lambda_paramter_name, lambda_value)

        # Add ML forces to the CV
        ml_forces = []
        for force_id, force in enumerate(system.getForces()):
            if force.getName() in ml_force_names:
                ml_forces.append((force_id, force))
        if not ml_forces and require_ml:
            raise ValueError(f"No ML forces named {list(ml_force_names)} found; is the matching MLPotential applied?")

        ml_vars = []
        for i, (force_id, force) in enumerate(ml_forces):
            name = f"mlForce{i + 1}"
            cv.addCollectiveVariable(name, _deepcopy(force))
            ml_vars.append(name)

        # Add bonded forces to the CV
        bonded_forces = []
        for force in system.getForces():
            if hasattr(force, "addBond") or hasattr(force, "addAngle") or hasattr(force, "addTorsion"):
                # Remove bonded interactions between non-alchemical atoms
                force = _deepcopy(force)
                IntraMolecularBondedRemovalModification._remove_bonded_interactions(force, alchemical_atoms, False)
                bonded_forces.append(force)

        mm_vars = []
        for i, force in enumerate(bonded_forces):
            name = f"{force.getName()}{i + 1}"
            cv.addCollectiveVariable(name, _deepcopy(force))
            mm_vars.append(name)

        return cv, mm_vars, ml_vars, bonded_forces, ml_forces
