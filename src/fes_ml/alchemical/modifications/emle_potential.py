"""
EMLE electrostatic embedding of the ML region.

One OpenMM ``TorchForce`` (openmm-torch) adds ``lambda * E_EMLE``, the EMLE embedding energy (static
and induced) of the ML atoms in the field of the MM charges. The MM charges of the ML atoms are
scaled by ``1 - lambda`` with parameter offsets in the NonbondedForce, so the MM electrostatics
between the ML and MM atoms go from full (lambda = 0) to none (lambda = 1). The ML-ML pairs move
to a separate force, as with MLInterpolation, so they do not change with lambda. At lambda = 0 the
System is the MM System; at lambda = 1 the ML-MM electrostatics are EMLE.

With ``lambda_zero="decoupled"``, the MM charges of the ML atoms are zero for all lambda instead,
so lambda = 0 has no ML-MM electrostatics. That decouples the electrostatics of the ML atoms
from EMLE directly, for example for a hydration free energy.

If the group also has an MLPotential with ANI-2x or MACE-OFF23, one combined model of emle-engine
(ANI2xEMLE or MACEEMLE) gives both the in vacuo ML energy and the embedding, in the same force:
``lambda_interpolate * E_vac + lambda * E_EMLE``. MLPotential then adds no force of its own, and
MLInterpolation keeps only the MM terms. The two models share the features of the ML atoms.

With periodic boundary conditions, EMLE sums the electrostatics over all periodic images with PME
(``electrostatics="pme"``, the default). ``electrostatics="cutoff"`` uses a cutoff and a switch.
The force is TorchScript, replayed from a CUDA graph on CUDA devices: no Python runs at each step.
"""

import logging
import warnings
from typing import Any, Dict, List, Optional, Union

import numpy as np
import openmm as _mm
import openmm.unit as _unit

from .base_modification import AlchemicalContext, BaseModification, Phase, nonbonded_force

logger = logging.getLogger(__name__)


# MLPotential names that emle-engine has a combined model for
COMBINED_MODELS = ("ani2x", "mace-off23-small", "mace-off23-medium", "mace-off23-large")


def combined_model(context: Optional[AlchemicalContext], group: str) -> Optional[str]:
    """
    Return the MLPotential name of ``group`` if its EMLEPotential computes the ML energy too, else None.

    That is when the group has an EMLEPotential (without ``combine_ml=False``) and an MLPotential
    on the same atoms, with a model in :data:`COMBINED_MODELS`, and no MLCorrection.

    Parameters
    ----------
    context : AlchemicalContext or None
        The modifications being applied, or None for a modification applied on its own.
    group : str
        The alchemical group.

    Returns
    -------
    str or None
        The name of the ML model, or None if the EMLE force does not compute the ML energy.
    """
    if context is None:
        return None
    emle = context.of_kind("EMLEPotential").get(group)
    potential = context.of_kind("MLPotential").get(group)
    if emle is None or potential is None or group in context.of_kind("MLCorrection"):
        return None
    name = potential.options.get("name", "ani2x")
    if (
        not emle.options.get("combine_ml", True)
        or name not in COMBINED_MODELS
        or potential.options.get("modelPath") is not None
        or potential.options.get("modelIndex") is not None
        or sorted(emle.alchemical_atoms) != sorted(potential.alchemical_atoms)
    ):
        return None
    return str(name)


class EMLEPotentialModification(BaseModification):
    """
    EMLE electrostatic embedding of the alchemical atoms.

    lambda = 1 is electrostatic embedding with EMLE, and lambda = 0 is the MM electrostatics, or no
    ML-MM electrostatics with ``lambda_zero="decoupled"``. Without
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
    _parameter: Optional[str] = None  # set by apply() when lambda comes from MLInterpolation

    @property
    def lambda_parameter(self) -> Optional[str]:
        """The global parameter of lambda: that of the MLInterpolation of the group, if lambda comes from it."""
        return self._parameter or super().lambda_parameter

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
        dense_aev: Optional[bool] = None,
        fused_ops: Optional[bool] = None,
        combine_ml: bool = True,
        lambda_zero: str = "mm",
        model_kwargs: Optional[Dict[str, Any]] = None,
        torch_force: str = "auto",
        forceGroup: Optional[int] = None,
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
        dense_aev : bool, optional
            Compute the EMLE features with emle-engine's dense implementation, which a CUDA graph
            can capture. Its cost grows with the cube of the number of ML atoms. None uses it
            without the fused operators.
        fused_ops : bool, optional
            Use emle-engine's fused CUDA operators, which are faster and which a CUDA graph can
            capture. They are compiled the first time, which needs a CUDA toolkit. None uses them
            if they load.
        combine_ml : bool, optional, default=True
            With an MLPotential of ANI-2x or MACE-OFF23 in the group, compute the ML energy in the
            same force, with one combined model. False keeps the two forces apart.
        lambda_zero : str, optional, default="mm"
            The state at lambda = 0. "mm": the MM electrostatics of the ML atoms, whose MM charges
            are scaled by ``1 - lambda``. "decoupled": no ML-MM electrostatics, with the MM
            charges of the ML atoms zero for all lambda.
        model_kwargs : dict, optional
            Other options of the emle-engine model: ``EMLE``, or ``ANI2xEMLE`` or ``MACEEMLE``
            for a combined model, with the names that model takes. They can't set the options
            that EMLEPotential sets itself.
        torch_force : str, optional, default="auto"
            How OpenMM runs the model: "torchscript" (openmm-torch's ``TorchForce``), "compile"
            (``PythonTorchForce``, from openmm-torch on GitHub, with ``torch.compile``, the
            fastest) or "auto" ("compile" if openmm-torch has
            ``PythonTorchForce``, else "torchscript").
        forceGroup : int, optional
            The force group of the EMLE force. None puts it in group 1, with the other torch forces
            of fes-ml, so that windows that share a Context can reuse its energy.
        *args : Any
            Not used.
        **kwargs : Any
            Other options. Removed options raise an error if set, the inputs of the old Sire EMLE
            path are ignored, and other names give a warning.

        Returns
        -------
        openmm.System
            The modified System, with the EMLE force added.
        """
        import emle.models as emle_models
        import torch

        from ...torch_forces import models
        from ...torch_forces.force import TORCH_FORCE_GROUP, check_dense_aev, fused_ops_available, make_torch_force

        if kwargs:
            warnings.warn(f"EMLEPotential ignores the options {sorted(kwargs)}.", stacklevel=2)
        if topology is None:
            raise ValueError("EMLEPotential needs the topology, for the elements of the ML atoms.")
        if lambda_zero not in ("mm", "decoupled"):
            raise ValueError(f"lambda_zero must be 'mm' or 'decoupled', not {lambda_zero!r}.")
        if not 0.0 < switch_width <= 1.0:
            raise ValueError("switch_width must be more than 0 and at most 1.")
        periodic = system.usesPeriodicBoundaryConditions()
        if electrostatics is None:
            electrostatics = "pme" if periodic else "cutoff"
        if electrostatics not in ("pme", "cutoff"):
            raise ValueError(f"electrostatics must be 'pme' or 'cutoff', not {electrostatics!r}.")
        if electrostatics == "pme" and not periodic:
            raise ValueError("electrostatics='pme' needs periodic boundary conditions.")

        group = self.alchemical_group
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

        nonbonded = nonbonded_force(system, "EMLEPotential")
        ml_atoms = set(alchemical_atoms)
        charges = [nonbonded.getParticleParameters(i)[0].value_in_unit(_unit.elementary_charge) for i in range(system.getNumParticles())]
        for offset in range(nonbonded.getNumParticleParameterOffsets()):
            _, index, charge_scale, _, _ = nonbonded.getParticleParameterOffset(offset)
            if index in ml_atoms and charge_scale != 0.0:
                raise ValueError("EMLEPotential and ChargeScaling cannot both scale the charges of the same atoms.")
            if charge_scale != 0.0 and charges[index] == 0.0:
                # ChargeScaling of another group keeps its charges in offsets, which EMLE cannot follow
                raise ValueError(
                    f"EMLEPotential embeds the ML region in fixed MM charges, but the charge of atom {index} is scaled by "
                    "another modification. Scale the charges of other groups with a separate run, or not at all."
                )
        ml_charges = [charges[i] for i in alchemical_atoms]
        if qm_charge is None:
            qm_charge = round(sum(ml_charges))
        elements = {atom.index: atom.element for atom in topology.atoms()}
        atomic_numbers = [elements[i].atomic_number for i in alchemical_atoms]

        if lambda_zero == "decoupled":
            # No MM charges on the ML atoms: the only ML-MM electrostatics are lambda * E_EMLE
            for index in alchemical_atoms:
                _, sigma, epsilon = nonbonded.getParticleParameters(index)
                nonbonded.setParticleParameters(index, 0.0, sigma, epsilon)
        else:
            # The MM charges of the ML atoms are (1 - lambda) q: no ML-MM MM electrostatics at lambda = 1
            if parameter not in [nonbonded.getGlobalParameterName(i) for i in range(nonbonded.getNumGlobalParameters())]:
                nonbonded.addGlobalParameter(parameter, float(lambda_value))
            for index, charge in zip(alchemical_atoms, ml_charges):
                if charge != 0.0:
                    nonbonded.addParticleParameterOffset(parameter, index, -charge, 0.0, 0.0)

        torch_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if fused_ops is None:
            fused_ops = fused_ops_available(torch_device)
        if dense_aev is None:
            dense_aev = not fused_ops
        check_dense_aev(dense_aev, len(alchemical_atoms))
        options: dict = {"electrostatics": electrostatics}
        if electrostatics == "pme":
            options.update(pme_cutoff=_angstrom(pme_cutoff), pme_tolerance=pme_tolerance)
        elif periodic:
            options.update(cutoff=_angstrom(cutoff), switch_width=switch_width)
        common = dict(
            alpha_mode=alpha_mode,
            qm_charge=qm_charge,
            mm_charges=np.asarray(ml_charges, dtype=np.float64),
            device=torch_device,
            dense_aev=dense_aev,
            use_fused_ops=fused_ops,
            **options,
        )
        model_kwargs = dict(model_kwargs or {})
        reserved = sorted(set(model_kwargs) & (set(common) | {"model", "method", "emle_model", "emle_method", "mace_model", "dtype"}))
        if reserved:
            raise ValueError(f"model_kwargs can't set {reserved}: they are set by EMLEPotential or its own options.")
        common.update(model_kwargs)
        ml_model = combined_model(self.alchemical_context, group) if combine_ml else None
        if ml_model is None:
            emle = emle_models.EMLE(model=model, method=method, **common)
        elif ml_model == "ani2x":
            emle = emle_models.ANI2xEMLE(emle_model=model, emle_method=method, **common)
            models.ANINetworks.install(emle, atomic_numbers)
        else:
            # The precision of the MLPotential: single unless "double" is given
            assert self.alchemical_context is not None  # combined_model needs it
            potential = self.alchemical_context.of_kind("MLPotential")[group]
            dtype = torch.float64 if potential.options.get("precision") == "double" else torch.float32
            emle = emle_models.MACEEMLE(emle_model=model, emle_method=method, mace_model=ml_model, dense_graph=True, dtype=dtype, **common)

        from .ml_interpolation import MLInterpolationModification

        # The lambda of the in vacuo ML energy: that of MLInterpolation, or 1 without it
        interpolation = self.alchemical_context.of_kind("MLInterpolation").get(group) if self.alchemical_context and ml_model else None
        vacuum_parameter = MLInterpolationModification.lambda_parameter_for(group) if interpolation else None
        two_lambdas = vacuum_parameter is not None and vacuum_parameter != parameter
        module_class: type
        if two_lambdas:
            module_class = models.PeriodicCombined if periodic else models.VacuumCombined
        else:
            module_class = models.PeriodicEmbedding if periodic else models.VacuumEmbedding
        module = module_class(
            emle,
            list(alchemical_atoms),
            system.getNumParticles(),
            atomic_numbers,
            charges,
            qm_charge,
            electrostatics == "cutoff" and periodic,
            with_vacuum=ml_model is not None,
            vacuum_uses_lambda=vacuum_parameter is not None,
        ).to(torch_device)
        parameters = [(parameter, float(lambda_value))]
        if two_lambdas:
            # The module takes the lambda of the in vacuo energy first
            assert interpolation is not None and interpolation.lambda_value is not None
            parameters.insert(0, (str(vacuum_parameter), float(interpolation.lambda_value)))
        force = make_torch_force(module, periodic, parameters, torch_force, cuda_graph)
        force.setForceGroup(TORCH_FORCE_GROUP if forceGroup is None else forceGroup)
        force.setName(self.modification_name)
        system.addForce(force)
        if ml_model is not None:
            logger.debug(f"EMLE force also computes the in vacuo energy of '{ml_model}' (lambda in '{vacuum_parameter or 1}')")
        logger.debug(f"EMLE ({method}, {electrostatics}) on {len(alchemical_atoms)} atoms, lambda in '{parameter}' = {lambda_value}")
        return system


def _angstrom(cutoff: Union[str, float]) -> float:
    """
    Return a cutoff in Angstrom, from a number or text such as "12A" or "1.2nm".

    Parameters
    ----------
    cutoff : str or float
        A number in Angstrom, or text with the unit "A", "angstrom" or "nm".

    Returns
    -------
    float
        The cutoff in Angstrom.

    Raises
    ------
    ValueError
        If the text has no known unit.
    """
    if isinstance(cutoff, (int, float)) and not isinstance(cutoff, bool):
        return float(cutoff)
    text = str(cutoff).strip().replace(" ", "")
    for suffix, scale in (("nm", 10.0), ("A", 1.0), ("angstrom", 1.0)):
        if text.lower().endswith(suffix.lower()):
            return float(text[: -len(suffix)]) * scale
    raise ValueError(f"cutoff {cutoff!r} is not a number in Angstrom or text such as '12A'.")
