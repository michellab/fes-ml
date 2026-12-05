"""
EMLE electrostatic embedding of the ML region.

One OpenMM ``TorchForce`` (openmm-torch) adds ``lambda * E_EMLE``, the EMLE embedding energy (static
and induced) of the ML atoms in the field of the MM charges. The MM charges of the ML atoms are
scaled by ``1 - lambda`` with parameter offsets in the NonbondedForce, so the MM electrostatics
between the ML and MM atoms go from full (lambda = 0) to none (lambda = 1). The ML-ML pairs move
to a separate force, as with MLInterpolation, so they do not change with lambda. At lambda = 0 the
System is the MM System; at lambda = 1 the ML-MM electrostatics are EMLE.

With periodic boundary conditions, EMLE sums the electrostatics over all periodic images with PME
(``electrostatics="pme"``, the default). ``electrostatics="cutoff"`` uses a cutoff and a switch.
The force is TorchScript, replayed from a CUDA graph on CUDA devices: no Python runs at each step.
"""

import logging
import warnings
from typing import Any, List, Optional, Union

import numpy as np
import openmm as _mm
import openmm.unit as _unit

from ..._optional import require
from .base_modification import BaseModification, BaseModificationFactory, Phase

logger = logging.getLogger(__name__)

HARTREE_TO_KJ_MOL = 2625.4996394798254

# Options of the Sire EMLE path that the EMLE force does not use
_REMOVED_OPTIONS = {
    "backend": "The ML energy of the ML atoms comes from MLPotential or MLInterpolation.",
    "torch_model": "The EMLE force always uses the EMLE torch model.",
    "neighbour_list_frequency": "The EMLE force does not use a neighbour list.",
    "lambda_interpolate": "Set lambda in the lambda schedule.",
    "interpolate_steps": "Set lambda in the lambda schedule.",
    "dispersion_mode": "The EMLE force does not change the Lennard-Jones parameters.",
}
# Inputs that the Sire strategy gave to the Sire EMLE path
_OLD_INPUTS = ("mols", "parm7", "mm_charges", "openmm_charges", "top_file", "crd_file")


class EMLEPotentialModificationFactory(BaseModificationFactory):
    """Factory for creating EMLEPotentialModification instances."""

    def create_modification(self, *args: Any, **kwargs: Any) -> BaseModification:
        return EMLEPotentialModification(*args, **kwargs)


class EMLEPotentialModification(BaseModification):
    """
    EMLE electrostatic embedding of the alchemical atoms.

    lambda = 1 is electrostatic embedding with EMLE, and lambda = 0 is the MM electrostatics. Without
    its own lambda, EMLEPotential uses the lambda of the MLInterpolation of its group. It needs
    emle-engine and openmm-torch, and not Sire.
    """

    NAME = "EMLEPotential"
    LAMBDA_PARAMETER = "lambda_emle"
    LAMBDA_FROM = "MLInterpolation"
    phase = Phase.POTENTIALS
    inputs = ("topology",)

    # The ML-ML pairs move to a CustomBondForce, so that scaling the ML charges leaves them alone
    pre_dependencies = ["IntraMolecularNonBondedForces"]
    post_dependencies = ["IntraMolecularNonBondedExceptions"]

    @property
    def lambda_parameter(self) -> Optional[str]:
        """The global parameter of lambda: that of the MLInterpolation of the group, if lambda comes from it."""
        return getattr(self, "_parameter", None) or super().lambda_parameter

    def apply(
        self,
        system: _mm.System,
        alchemical_atoms: List[int],
        lambda_value: Optional[float],
        topology: Optional[_mm.app.Topology] = None,
        method: str = "electrostatic",
        model: Optional[str] = None,
        alpha_mode: str = "fixed",
        qm_charge: Optional[int] = None,
        electrostatics: Optional[str] = None,
        pme_cutoff: Union[str, float] = "10A",
        pme_tolerance: float = 2e-5,
        cutoff: Union[str, float] = "12A",
        switch_width: float = 0.2,
        device: Optional[str] = None,
        cuda_graph: bool = True,
        dense_aev: bool = True,
        forceGroup: int = 0,
        *args: Any,
        **kwargs: Any,
    ) -> _mm.System:
        """
        Add the EMLE embedding force to the System.

        Parameters
        ----------
        system : openmm.System
            The System to modify.
        alchemical_atoms : list of int
            The ML atoms.
        lambda_value : float or None
            lambda. None takes the lambda of the MLInterpolation of the group.
        topology : openmm.app.Topology
            The topology, for the elements of the ML atoms. The strategies give it.
        method : str, optional, default="electrostatic"
            The EMLE method: "electrostatic" (static and induced), "mechanical" or "nonpol".
        model : str, optional
            The EMLE model file. None uses the default model of emle-engine.
        alpha_mode : str, optional, default="fixed"
            How emle-engine computes the polarisabilities ("fixed", "species" or "reference",
            depending on the emle-engine version).
        qm_charge : int, optional
            The total charge of the ML atoms. None uses the sum of their MM charges, rounded.
        electrostatics : str, optional
            "pme" sums the ML-MM electrostatics over all periodic images. "cutoff" uses a cutoff and
            a switch. The default is "pme" with periodic boundary conditions, and "cutoff" (with
            all MM atoms, no cutoff) without.
        pme_cutoff : str or float, optional, default="10A"
            The real-space cutoff of PME: a number in Angstrom, or text such as "10A". It must be
            shorter than half the width of the box minus the size of the ML region.
        pme_tolerance : float, optional, default=2e-5
            The Ewald error tolerance of PME, as in OpenMM.
        cutoff : str or float, optional, default="12A"
            The cutoff with ``electrostatics="cutoff"`` and periodic boundary conditions.
        switch_width : float, optional, default=0.2
            The part of the cutoff over which the switch goes from 1 to 0.
        device : str, optional
            The device of the EMLE model. None uses CUDA if it is available.
        cuda_graph : bool, optional, default=True
            Replay the force from a CUDA graph on CUDA devices (openmm-torch's ``useCUDAGraphs``).
        dense_aev : bool, optional, default=True
            Compute the EMLE features with emle-engine's dense implementation, which a CUDA graph
            can capture. Its cost grows with the cube of the number of ML atoms.
        forceGroup : int, optional, default=0
            The force group of the EMLE force.
        """
        torch = require("EMLEPotential", "torch")
        emle_models = require("EMLEPotential", "emle.models")
        openmmtorch = require("EMLEPotential", "openmmtorch")
        self._check_options(kwargs)
        if topology is None:
            raise ValueError("EMLEPotential needs the topology, for the elements of the ML atoms.")
        if not 0.0 < switch_width <= 1.0:
            raise ValueError("switch_width must be more than 0 and at most 1.")
        periodic = system.usesPeriodicBoundaryConditions()
        if electrostatics is None:
            electrostatics = "pme" if periodic else "cutoff"
        if electrostatics not in ("pme", "cutoff"):
            raise ValueError(f"electrostatics must be 'pme' or 'cutoff', not {electrostatics!r}.")
        if electrostatics == "pme" and not periodic:
            raise ValueError("electrostatics='pme' needs periodic boundary conditions.")

        group = self.alchemical_group or "default"
        if lambda_value is None:
            from .ml_interpolation import MLInterpolationModification

            interpolations = self.alchemical_context.of_kind("MLInterpolation") if self.alchemical_context else {}
            if group not in interpolations:
                raise ValueError(
                    f"'{self.modification_name}' has no lambda value, and there is no MLInterpolation in its group "
                    f"('MLInterpolation:{group}') to take it from."
                )
            lambda_value = interpolations[group].lambda_value
            self._parameter = MLInterpolationModification.lambda_parameter_for(group)
        if lambda_value is None:
            raise ValueError(f"'{self.modification_name}' needs a lambda value.")
        parameter = str(self.lambda_parameter)

        nonbonded = [force for force in system.getForces() if isinstance(force, _mm.NonbondedForce)]
        if len(nonbonded) != 1:
            raise ValueError(f"EMLEPotential needs one NonbondedForce, not {len(nonbonded)}.")
        nonbonded_force = nonbonded[0]
        ml_atoms = set(alchemical_atoms)
        for offset in range(nonbonded_force.getNumParticleParameterOffsets()):
            _, index, charge_scale, _, _ = nonbonded_force.getParticleParameterOffset(offset)
            if index in ml_atoms and charge_scale != 0.0:
                raise ValueError("EMLEPotential and ChargeScaling cannot both scale the charges of the same atoms.")
        charges = [nonbonded_force.getParticleParameters(i)[0].value_in_unit(_unit.elementary_charge) for i in range(system.getNumParticles())]
        ml_charges = [charges[i] for i in alchemical_atoms]
        if qm_charge is None:
            qm_charge = round(sum(ml_charges))
        elements = {atom.index: atom.element for atom in topology.atoms()}
        atomic_numbers = [elements[i].atomic_number for i in alchemical_atoms]

        # The MM charges of the ML atoms are (1 - lambda) q: no ML-MM MM electrostatics at lambda = 1
        if parameter not in [nonbonded_force.getGlobalParameterName(i) for i in range(nonbonded_force.getNumGlobalParameters())]:
            nonbonded_force.addGlobalParameter(parameter, float(lambda_value))
        for index, charge in zip(alchemical_atoms, ml_charges):
            if charge != 0.0:
                nonbonded_force.addParticleParameterOffset(parameter, index, -charge, 0.0, 0.0)

        torch_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        options: dict = {"electrostatics": electrostatics}
        if electrostatics == "pme":
            options.update(pme_cutoff=_angstrom(pme_cutoff), pme_tolerance=pme_tolerance)
        elif periodic:
            options.update(cutoff=_angstrom(cutoff), switch_width=switch_width)
        emle = emle_models.EMLE(
            model=model,
            method=method,
            alpha_mode=alpha_mode,
            qm_charge=qm_charge,
            mm_charges=np.asarray(ml_charges, dtype=np.float64),
            device=torch_device,
            dense_aev=dense_aev,
            **options,
        )
        from ._emle_torch import PeriodicEmbedding, VacuumEmbedding

        module = (PeriodicEmbedding if periodic else VacuumEmbedding)(
            emle, list(alchemical_atoms), system.getNumParticles(), atomic_numbers, charges, qm_charge, electrostatics == "cutoff" and periodic
        ).to(torch_device)
        force = openmmtorch.TorchForce(torch.jit.script(module))
        force.setUsesPeriodicBoundaryConditions(periodic)
        force.addGlobalParameter(parameter, float(lambda_value))
        force.setProperty("useCUDAGraphs", "true" if cuda_graph and torch_device.type == "cuda" else "false")
        force.setForceGroup(forceGroup)
        force.setName(self.modification_name)
        system.addForce(force)
        logger.debug(f"EMLE ({method}, {electrostatics}) on {len(alchemical_atoms)} atoms, lambda in '{parameter}' = {lambda_value}")
        return system

    @staticmethod
    def _check_options(kwargs: dict) -> None:
        removed = sorted(set(kwargs) & set(_REMOVED_OPTIONS))
        for name in removed:
            if kwargs[name] not in (None, False, 0):
                raise ValueError(f"EMLEPotential no longer takes '{name}'. {_REMOVED_OPTIONS[name]}")
        unknown = sorted(set(kwargs) - set(_REMOVED_OPTIONS) - set(_OLD_INPUTS))
        if unknown:
            warnings.warn(f"EMLEPotential ignores the options {unknown}.", stacklevel=3)


def _angstrom(cutoff: Union[str, float]) -> float:
    """A cutoff in Angstrom, from a number or text such as "12A" or "1.2nm"."""
    if isinstance(cutoff, (int, float)) and not isinstance(cutoff, bool):
        return float(cutoff)
    text = str(cutoff).strip().replace(" ", "")
    for suffix, scale in (("nm", 10.0), ("A", 1.0), ("angstrom", 1.0)):
        if text.lower().endswith(suffix.lower()):
            return float(text[: -len(suffix)]) * scale
    raise ValueError(f"cutoff {cutoff!r} is not a number in Angstrom or text such as '12A'.")
