"""Module for the ChargeScalingModification class and its factory."""

import logging
from typing import List, Optional

import openmm as _mm

from .base_modification import BaseModification, BaseModificationFactory, Phase
from .intramolecular import IntraMolecularNonBondedExceptionsModification, IntraMolecularNonBondedForcesModification

logger = logging.getLogger(__name__)


class ChargeScalingModificationFactory(BaseModificationFactory):
    """Factory for creating ChargeScalingModification instances."""

    def create_modification(self, *args, **kwargs) -> BaseModification:
        """
        Create an instance of ChargeScalingModification.

        Returns
        -------
        ChargeScalingModification
            The modification to be applied.
        """
        return ChargeScalingModification(*args, **kwargs)


class ChargeScalingModification(BaseModification):
    """Class to scale the charges of the alchemical atoms in the System."""

    NAME = "ChargeScaling"
    phase = Phase.PARAMETERS
    requires_lambda = True
    pre_dependencies: List[str] = [IntraMolecularNonBondedForcesModification.NAME]
    post_dependencies: List[str] = [IntraMolecularNonBondedExceptionsModification.NAME]

    LAMBDA_PARAMETER = "lambda_electrostatics"

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._uses_parameter = False

    @property
    def lambda_parameter(self) -> Optional[str]:
        """``lambda_electrostatics[_<group>]`` once applied (None if applied with ``use_global_parameter=False``)."""
        return super().lambda_parameter if self._uses_parameter else None

    def apply(
        self,
        system: _mm.System,
        alchemical_atoms: List[int],
        lambda_value: float,
        use_global_parameter: bool = True,
        *args,
        **kwargs,
    ) -> _mm.System:
        """
        Scale the charges of the alchemical atoms in the System.

        Only the intermolecular interactions are affected by this modification.

        Parameters
        ----------
        system : openmm.System
            The System to modify.
        lambda_value : float
            The value of the alchemical state parameter.
        alchemical_atoms : list of int
            The indices of the alchemical atoms in the System.
        use_global_parameter : bool, optional, default=True
            Keep lambda in the global parameter ``lambda_electrostatics[_<group>]`` (NonbondedForce
            particle-parameter offsets), so that ``Context.setParameter`` changes it (R3). With False
            the scaled charges are written into the System. The two agree exactly on the Reference
            platform; on CUDA, OpenMM's PME takes a different code path when offsets exist, which
            shifts energies by ~4e-4 kJ/mol (double) on a 5,000-atom box, 25-100x less than CUDA's
            own difference from the Reference platform.

        Returns
        -------
        system : openmm.System
            The modified System with the charges scaled.
        """
        nonbondedforces = [force for force in system.getForces() if isinstance(force, _mm.NonbondedForce)]
        if len(nonbondedforces) > 1:
            raise ValueError("The system must not contain more than one NonbondedForce.")
        elif len(nonbondedforces) == 0:
            logger.warning("The system does not contain a NonbondedForce and therefore no charge scaling will be applied.")
            return system
        else:
            force = nonbondedforces[0]
            if use_global_parameter:
                # charge = lambda * original charge, with lambda a global parameter (R3): the charge
                # moves into a parameter offset, so that changing the parameter scales it
                self._uses_parameter = True
                parameter = str(self.lambda_parameter)
                force.addGlobalParameter(parameter, float(lambda_value))
                for index in sorted(set(alchemical_atoms)):
                    charge, sigma, epsilon = force.getParticleParameters(index)
                    force.setParticleParameters(index, 0.0, sigma, epsilon)
                    force.addParticleParameterOffset(parameter, index, charge, 0.0, 0.0)
            else:
                for index in sorted(set(alchemical_atoms)):
                    charge, sigma, epsilon = force.getParticleParameters(index)
                    force.setParticleParameters(index, charge * lambda_value, sigma, epsilon)

        return system
