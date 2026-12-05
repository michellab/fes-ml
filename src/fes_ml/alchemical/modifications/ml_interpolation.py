"""Module for the MLInterpolationModification class and its factory."""

import logging
from copy import deepcopy
from typing import List

import openmm as _mm

from .base_modification import BaseModification, BaseModificationFactory, Phase
from .intramolecular import IntraMolecularBondedRemovalModification, IntraMolecularNonBondedExceptionsModification
from .ml_base_modification import MLBaseModification
from .ml_potential import MLPotentialModification

logger = logging.getLogger(__name__)


class MLInterpolationModificationFactory(BaseModificationFactory):
    """Factory for creating MLInterpolationModification instances."""

    def create_modification(self, *args, **kwargs) -> BaseModification:
        """Create an instance of MLInterpolationModification.

        Parameters
        ----------
        args : list
            Additional arguments to be passed to the modification.
        kwargs : dict
            Additional keyword arguments to be passed to the modification.

        Returns
        -------
        MLInterpolationModification
            The modification to be applied.
        """
        return MLInterpolationModification(*args, **kwargs)


class MLInterpolationModification(MLBaseModification, BaseModification):
    """Class to add a CustomCVForce to interpolate between ML and MM forces."""

    NAME = "MLInterpolation"
    phase = Phase.INTERPOLATION
    requires_lambda = True
    pre_dependencies = [MLPotentialModification.NAME]
    post_dependencies: List[str] = [
        IntraMolecularBondedRemovalModification.NAME,
        IntraMolecularNonBondedExceptionsModification.NAME,
    ]

    def apply(
        self,
        system: _mm.System,
        alchemical_atoms: List[int],
        lambda_value: float,
        *args,
        **kwargs,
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
        This code is heavily inspired on https://github.com/openmm/openmm-ml/blob/main/openmmml/mlpotential.py#L190-L351.
        """
        # Create the CustomCVForce
        from ._scaled_terms import scaled_copies
        from .emle_potential import combined_model
        from .ml_potential import scales_itself

        group = self.alchemical_group or "default"
        context = getattr(self, "alchemical_context", None)
        lam = self.lambda_parameter_name
        # The ML energy: in the EMLE force (combined model), in a torch force that scales itself,
        # or in openmm-ml forces, which go in a CustomCVForce
        ml_in_cv = combined_model(context, group) is None and not scales_itself(context, group)
        ml_forces = (
            [(index, force) for index, force in enumerate(system.getForces()) if force.getName() in self.ml_force_names] if ml_in_cv else []
        )
        if ml_in_cv and not ml_forces:
            raise ValueError(f"No ML forces named {list(self.ml_force_names)} found; is the matching MLPotential applied?")

        # The MM terms between ML atoms, scaled by (1 - lambda) in their own expression. A
        # CustomCVForce runs its forces in an inner Context at each step, which is slow on a GPU, so
        # only the forces that cannot be scaled so go in one
        ml_indices = {index for index, _ in ml_forces}
        copies, unscalable = scaled_copies(system, alchemical_atoms, f"(1-{lam})", lam, lambda_value, skip=ml_indices)
        for copy in copies:
            copy.setName(f"{self.modification_name}: {copy.getName()}")  # keeps the suffix of a scaled copy
            system.addForce(copy)

        cv_forces = [force for _, force in ml_forces] + [_restricted(system.getForce(index), alchemical_atoms) for index in unscalable]
        if cv_forces:
            cv = _mm.CustomCVForce("")
            cv.addGlobalParameter(lam, lambda_value)
            ml_vars: List[str] = []
            mm_vars: List[str] = []
            for number, force in enumerate(cv_forces):
                name = f"mlForce{number + 1}" if number < len(ml_forces) else f"{force.getName()}{number + 1}"
                cv.addCollectiveVariable(name, deepcopy(force))
                (ml_vars if number < len(ml_forces) else mm_vars).append(name)
            terms = []
            if ml_vars:
                terms.append(f"{lam}*({'+'.join(ml_vars)})")
            if mm_vars:
                terms.append(f"(1-{lam})*({'+'.join(mm_vars)})")
            cv.setEnergyFunction(" + ".join(terms))
            cv.setName(self.modification_name)
            for index in sorted(ml_indices, reverse=True):
                system.removeForce(index)
            system.addForce(cv)
            logger.debug(f"ML interpolation CustomCVForce: {cv.getEnergyFunction()}")
        logger.debug(
            f"ML interpolation: {len(copies)} scaled MM forces, ML energy {'in a CustomCVForce' if ml_forces else 'scaled by its own force'}"
        )

        return system


def _restricted(force: _mm.Force, alchemical_atoms: List[int]) -> _mm.Force:
    """A copy of a bonded force with only its terms between alchemical atoms."""
    force = deepcopy(force)
    IntraMolecularBondedRemovalModification._remove_bonded_interactions(force, alchemical_atoms, False)
    return force
