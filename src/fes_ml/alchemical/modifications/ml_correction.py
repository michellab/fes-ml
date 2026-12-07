"""Module for the MLCorrectionModification class."""

import logging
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
        Apply the ML correction to the system.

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
        This code is based on https://github.com/openmm/openmm-ml/blob/main/openmmml/mlpotential.py#L190-L351.
        """
        from .emle_potential import combined_model
        from .ml_interpolation import add_lambda_forces
        from .ml_potential import scales_itself

        lam = str(self.lambda_parameter)
        group = self.alchemical_group
        context = self.alchemical_context
        # The ML energy is scaled by its own torch force, or goes in a CustomCVForce
        ml_in_cv = not (combined_model(context, group) is None and scales_itself(context, group))
        add_lambda_forces(self, system, alchemical_atoms, lambda_value, ml_in_cv, mm_factor=f"(-{lam})")
        return system
