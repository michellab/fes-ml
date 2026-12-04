"""Module for the EMLEPotentialModification class and its factory."""

import logging
from typing import TYPE_CHECKING, List, Optional

import numpy as _np
import openmm as _mm

from ..._optional import require
from .base_modification import BaseModification, BaseModificationFactory, Phase

if TYPE_CHECKING:
    import sire as _sr  # noqa: F401

logger = logging.getLogger(__name__)

_EMLE_CALCULATORS: List = []


class EMLEPotentialModificationFactory(BaseModificationFactory):
    """Factory for creating EMLEPotentialModification instances."""

    def create_modification(self, *args, **kwargs) -> BaseModification:
        """Create an instance of EMLEPotential.

        Parameters
        ----------
        args : list
            Additional arguments to be passed to the modification.
        kwargs : dict
            Additional keyword arguments to be passed to the modification.

        Returns
        -------
        EMLEPotential
            The modification to be applied.
        """
        return EMLEPotentialModification(*args, **kwargs)


class EMLEPotentialModification(BaseModification):
    """Modification to add the EMLE potential to the OpenMM System."""

    NAME = "EMLEPotential"
    LAMBDA_FROM = "MLInterpolation"  # B2: without its own lambda, EMLE takes its group's MLInterpolation lambda
    LAMBDA_LEVER = "lambda_emle_interpolate"  # EMLECalculator.set_lambda_interpolate
    phase = Phase.POTENTIALS
    inputs = ("mols", "parm7", "mm_charges", "openmm_charges", "top_file", "crd_file")

    pre_dependencies = ["IntraMolecularNonBondedForces"]
    post_dependencies = ["IntraMolecularNonBondedExceptions"]

    def apply(
        self,
        system: _mm.System,
        alchemical_atoms: List[int],
        lambda_value: float,
        mols: "_sr.mol.Molecule",
        parm7: str,
        mm_charges: _np.ndarray,
        openmm_charges: List[float] = None,
        backend: str = None,
        method: str = "electrostatic",
        torch_model: bool = False,
        cutoff: str = "12A",
        neighbour_list_frequency: int = 0,
        device: Optional[str] = None,
        *args,
        **kwargs,
    ) -> _mm.System:
        """
        Add the EMLE potential to the OpenMM system.

        Note that the charges of the atoms in the alchemical region are set to zero,
        which may interfere with other modifications.

        Parameters
        ----------
        system : openmm.System
            The OpenMM System to modify.
        alchemical_atoms : list of int
            The indices of the alchemical atoms in the System.
        lambda_value : float
            The value of the alchemical state parameter.
        mols : sire.mol.Molecule
            The molecular system.
        parm7 : str
            The path to the topology file.
        mm_charges : np.ndarray
            The charges of the atoms in the ML region.
        args : list
            Additional arguments to be passed to the EMLE calculator.
        backend : str, optional, default=None
            The backend to use for the EMLE calculation.
        method : str, optional, default="electrostatic"
            The method to use for the EMLE calculation.
        torch_model : bool, optional, default=False
            Whether to use a PyTorch model for the EMLE calculation.
            Requires the feature_aev branch of the emle package.
        cutoff : str, optional, default="12A"
            The cutoff to use for the EMLE calculation.
        neighbour_list_frequency : int, optional, default=0
            The frequency at which to update the neighbour list.
        device : str, optional, default=None
            The device to use for the EMLE calculation.
        kwargs : dict
            Additional keyword arguments to be passed to the EMLECalculator or EMLE Torch model.""
            See https://github.com/chemle/emle-engine/blob/main/emle/calculator.py#L399-L519.

        Returns
        -------
        system : openmm.System
            The modified OpenMM System with the EMLE potential added.
        """
        _sr = require("EMLEPotential", "sire")
        _EMLECalculator = require("EMLEPotential", "emle.calculator").EMLECalculator

        inherited = lambda_value is None
        if lambda_value is None:
            # This can only occur when MLInterpolation is also being used: take the lambda value
            # of the MLInterpolation of the same group to create the EMLECalculator.
            # Because we also add the interpolation force, we are sure that the lambda_interpolate
            # does not scale the EMLE potential.
            interpolations = self.alchemical_context.of_kind("MLInterpolation") if self.alchemical_context else {}
            group = self.alchemical_group or "default"
            if group not in interpolations:
                raise ValueError(
                    f"'{self.modification_name}' has no lambda value, and there is no MLInterpolation in its group "
                    f"('MLInterpolation:{group}') to take it from."
                )
            lambda_value = interpolations[group].lambda_value

            logger.debug(f"Using λ={lambda_value} to create EMLE potential. This is the lambda value of MLInterpolation in the same group.")

            if backend is not None:
                logger.warning(
                    f"The EMLE potential backend is {backend}, but an MLInterpolation force is present. "
                    "Typically, backend should be None when using MLInterpolation. "
                    "Make sure this is the desired behavior."
                )

        if torch_model:
            try:
                from emle.models import EMLE as _EMLE

                calculator = _EMLE(*args, **kwargs).to(device)
            except ImportError:
                raise ImportError("The feature_aev branch of the emle package is required when using an EMLE torch model.")
        else:
            # Create a calculator.
            calculator = _EMLECalculator(
                backend=backend,
                method=method,
                parm7=parm7,
                mm_charges=mm_charges,
                lambda_interpolate=lambda_value,
                qm_indices=alchemical_atoms,
                device=device,
                *args,
                **kwargs,
            )
            _EMLE_CALCULATORS.append(calculator)
            # The calculator reads lambda on every call, so a shared Context can change it (R3)
            if inherited:
                from .ml_interpolation import MLInterpolationModification

                lever = MLInterpolationModification.lambda_parameter_for(self.alchemical_group)
            else:
                lever = self.lambda_lever_for(self.alchemical_group)
            self._lambda_levers = {str(lever): calculator.set_lambda_interpolate}

        # Create a perturbable molecular system and EMLEEngine. (First molecule is QM region.)
        mols, engine = _sr.qm.emle(
            mols,
            mols.atoms(alchemical_atoms),
            calculator,
            cutoff,
            neighbour_list_frequency,
        )

        # Set the system charges explicitly if they are provided.
        if openmm_charges is not None:
            engine.set_charges(openmm_charges)

        # Get the OpenMM EMLEForce object.
        emle_force, interpolation_force = engine.get_forces()

        # Add the EMLE force to the system.
        emle_force.setName(self.modification_name)
        system.addForce(emle_force)
        # Add the interpolation force to the system, so that the EMLE force does not scale
        # with the MLInterpolation force.
        interpolation_force.setName("EMLECustomBondForce_" + self.modification_name)
        interpolation_force.setEnergyFunction("0.0")  # No energy contribution.
        system.addForce(interpolation_force)

        # Determine if LJ parameters should be zeroed out.
        disp_mode = kwargs.get("dispersion_mode", None)
        if disp_mode not in (None, "lj", "c6"):
            logger.warning(f"dispersion_mode {disp_mode} not recognised. Must be one of None, 'lj', or 'c6'. ")
        zero_lj = disp_mode in ("lj", "c6")

        # Zero the charges and/or LJ parameters on the atoms within the QM region
        logger.debug(f"Zeroing charges and{' LJ parameters' if zero_lj else ''} for atoms in QM region: {alchemical_atoms}")
        for force in system.getForces():
            if isinstance(force, _mm.NonbondedForce):
                for i in alchemical_atoms:
                    try:
                        _, sigma, epsilon = force.getParticleParameters(i)
                        force.setParticleParameters(i, 0, sigma, epsilon if not zero_lj else 0)
                    except _mm.OpenMMException:
                        logger.warning(f"Could not set charge and/or LJ parameters to 0 for atom {i}. Check if this is the expected behaviour.")
                # Charges scaled through a global parameter (ChargeScaling, R3) are offsets: zero them too
                qm_atoms = set(alchemical_atoms)
                for offset in range(force.getNumParticleParameterOffsets()):
                    parameter, index, _, sigma_scale, epsilon_scale = force.getParticleParameterOffset(offset)
                    if index in qm_atoms:
                        force.setParticleParameterOffset(offset, parameter, index, 0.0, sigma_scale, epsilon_scale)

        return system
