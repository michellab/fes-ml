"""Module for the ChargeScalingModification class."""

import logging
from typing import Any, List, Optional

import openmm as _mm

from .base_modification import BaseModification, Phase, boundary_exceptions
from .intramolecular import IntraMolecularNonBondedExceptionsModification, IntraMolecularNonBondedForcesModification

logger = logging.getLogger(__name__)


class ChargeScalingModification(BaseModification):
    """Class to scale the charges of the alchemical atoms in the System."""

    NAME = "ChargeScaling"
    phase = Phase.PARAMETERS
    requires_lambda = True
    pre_dependencies: List[str] = [IntraMolecularNonBondedForcesModification.NAME]
    post_dependencies: List[str] = [IntraMolecularNonBondedExceptionsModification.NAME]

    LAMBDA_PARAMETER = "lambda_electrostatics"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """
        Initialize the modification.

        Parameters
        ----------
        *args : Any
            Positional arguments for ``BaseModification.__init__``.
        **kwargs : Any
            Keyword arguments for ``BaseModification.__init__``.
        """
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
        *args: Any,
        **kwargs: Any,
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
            particle-parameter offsets), so that ``Context.setParameter`` changes it. With False
            the scaled charges are written into the System. The two agree exactly on the Reference
            platform; on CUDA, OpenMM's PME takes a different code path when offsets exist, which
            shifts energies by ~4e-4 kJ/mol (double) on a 5,000-atom box, 25-100x less than CUDA's
            own difference from the Reference platform.
        *args : Any
            Not used.
        **kwargs : Any
            Not used.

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
            others = []
            if self.alchemical_context is not None:
                others = [
                    a for g, m in self.alchemical_context.of_kind(self.NAME).items() if g != self.alchemical_group for a in m.alchemical_atoms
                ]
            # Pairs with one atom in the group, such as 1-4 pairs when the group is part of a molecule
            crossing = boundary_exceptions(force, alchemical_atoms, others, "chargeProd", self.modification_name)
            if use_global_parameter:
                # charge = lambda * original charge, with lambda a global parameter: the charge
                # moves into a parameter offset, so that changing the parameter scales it
                self._uses_parameter = True
                parameter = str(self.lambda_parameter)
                force.addGlobalParameter(parameter, float(lambda_value))
                for index in sorted(set(alchemical_atoms)):
                    charge, sigma, epsilon = force.getParticleParameters(index)
                    force.setParticleParameters(index, 0.0, sigma, epsilon)
                    force.addParticleParameterOffset(parameter, index, charge, 0.0, 0.0)
                for index, p1, p2, charge_prod, sigma, epsilon in crossing:
                    force.setExceptionParameters(index, p1, p2, 0.0, sigma, epsilon)
                    force.addExceptionParameterOffset(parameter, index, charge_prod, 0.0, 0.0)
            else:
                for index, p1, p2, charge_prod, sigma, epsilon in crossing:
                    force.setExceptionParameters(index, p1, p2, charge_prod * lambda_value, sigma, epsilon)
                for index in sorted(set(alchemical_atoms)):
                    charge, sigma, epsilon = force.getParticleParameters(index)
                    force.setParticleParameters(index, charge * lambda_value, sigma, epsilon)

        return system
