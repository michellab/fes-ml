"""Module for the MLCorrectionModification class."""

import logging
from copy import deepcopy
from typing import Any, List, Tuple

import openmm as _mm

from .base_modification import BaseModification, Phase
from .intramolecular import IntraMolecularBondedRemovalModification, IntraMolecularNonBondedExceptionsModification
from .ml_base_modification import MLBaseModification
from .ml_potential import MLPotentialModification

logger = logging.getLogger(__name__)


class MLCorrectionModification(MLBaseModification, BaseModification):
    """
    Add a Δ ML correction: lambda * (ML - MM bonded terms between the ML atoms), on top of the MM energy.

    When fes-ml runs the ML potential itself, its torch force multiplies the ML energy by lambda,
    and copies of the MM bonded forces scaled by -lambda take off the MM terms. Otherwise both go
    in a CustomCVForce, as in openmm-ml.
    """

    NAME = "MLCorrection"
    phase = Phase.INTERPOLATION
    requires_lambda = True
    pre_dependencies: List[str] = [MLPotentialModification.NAME]
    post_dependencies = [IntraMolecularNonBondedExceptionsModification.NAME]
    # Keeps the MM bonded terms of the alchemical region: the correction is added on top of them
    excludes: Tuple[str, ...] = (IntraMolecularBondedRemovalModification.NAME,)

    def apply(
        self,
        system: _mm.System,
        alchemical_atoms: List[int],
        lambda_value: float,
        *args: Any,
        **kwargs: Any,
    ) -> _mm.System:
        """
        Apply the ML interpolation modification to the system.

        Parameters
        ----------
        system : openmm.System
            The system to be modified.
        alchemical_atoms : list of int
            The indices of the alchemical atoms in the system.
        lambda_value : float
            The value of the alchemical state parameter.
        args : tuple
            Additional arguments to be passed to the modification.
        kwargs : dict
            Additional keyword arguments to be passed to the modification.

        Returns
        -------
        openmm.System
            The modified system.

        Notes
        -----
        This code is heavily inspired on this https://github.com/openmm/openmm-ml/blob/main/openmmml/mlpotential.py#L190-L351.
        """
        from .emle_potential import combined_model
        from .ml_interpolation import _restricted, scaled_copies
        from .ml_potential import scales_itself

        lam = self.lambda_parameter_name
        group = self.alchemical_group or "default"
        context = getattr(self, "alchemical_context", None)
        if combined_model(context, group) is None and scales_itself(context, group):
            # The torch force gives lambda * ML itself; the MM bonded terms between ML atoms are taken
            # off by copies scaled by -lambda. A CustomCVForce (an inner Context) is only needed for
            # bonded forces that have no scaled copy
            copies, unscalable = scaled_copies(system, alchemical_atoms, f"(-{lam})", lam, lambda_value)
            for copy in copies:
                copy.setName(f"{self.modification_name}: {copy.getName()}")
                system.addForce(copy)
            if unscalable:
                cv = _mm.CustomCVForce("")
                cv.addGlobalParameter(lam, lambda_value)
                names = []
                for number, index in enumerate(unscalable):
                    names.append(f"mm{number + 1}")
                    cv.addCollectiveVariable(names[-1], deepcopy(_restricted(system.getForce(index), alchemical_atoms)))
                cv.setEnergyFunction(f"-{lam}*({'+'.join(names)})")
                cv.setName(self.modification_name)
                system.addForce(cv)
            logger.debug(f"ML correction: ML energy scaled by its own force, {len(copies)} MM forces scaled by -{lam}")
            return system

        # Otherwise the ML forces and the MM bonded terms go in a CustomCVForce
        cv, mm_vars, ml_vars, _, ml_forces = self.create_cv(
            system, alchemical_atoms, lambda_value, lam, *args, ml_force_names=self.ml_force_names, **kwargs
        )

        # Remove all ML forces from the system as we are interested in the correction
        forces_to_remove = sorted([force_id for force_id, _ in ml_forces], reverse=True)
        for force_id in forces_to_remove:
            system.removeForce(force_id)

        # Set the energy function
        ml_sum = "+".join(ml_vars) if len(ml_vars) > 0 else "0"
        mm_sum = "+".join(mm_vars) if len(mm_vars) > 0 else "0"
        ml_interpolation_function = f"{lam}*({ml_sum} - ({mm_sum}))"
        cv.setEnergyFunction(ml_interpolation_function)
        cv.setName(self.modification_name)
        system.addForce(cv)

        logger.debug(f"ML correction function: {ml_interpolation_function}")

        return system
