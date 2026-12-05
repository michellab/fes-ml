"""Module for the MLPotentialModification class and its factory."""

import logging
from typing import Any, List, Optional

import openmm as _mm
import openmm.app as _app

from ..._optional import require
from .base_modification import AlchemicalContext, BaseModification, BaseModificationFactory, Phase
from .intramolecular import (
    IntraMolecularBondedRemovalModification,
    IntraMolecularNonBondedExceptionsModification,
    IntraMolecularNonBondedForcesModification,
)
from .ml_base_modification import MLBaseModification

logger = logging.getLogger(__name__)


# TorchANI models that fes-ml runs itself, as a torch force. openmm-ml 1.6 to 1.8 runs them as a
# PythonForce that gives a tenth of the true forces (openmm/openmm-ml#177).
TORCH_ANI_MODELS = ("ani2x", "ani1ccx")
# MACE models that fes-ml runs itself, with emle-engine, if it is installed
MACE_OFF_MODELS = ("mace-off23-small", "mace-off23-medium", "mace-off23-large")


def torch_implementation(name: str, options: dict) -> Optional[str]:
    """
    How fes-ml runs the ML potential ``name`` itself: "emle", "torchani", or None (openmm-ml).

    emle-engine's models (with no MM atoms) run in a CUDA graph; TorchANI's do not.
    """
    if options.get("modelPath") is not None:
        return None
    if name == "ani2x":
        return "emle" if _has_module("emle.models") else "torchani"
    if name == "ani1ccx":
        return "torchani"
    if name in MACE_OFF_MODELS and _has_module("emle.models"):
        return "emle"
    return None


def scales_itself(context: Optional[AlchemicalContext], group: str) -> bool:
    """
    Whether the ML force of ``group`` multiplies its energy by the MLInterpolation lambda.

    That is when fes-ml runs the ML potential itself, the group has an MLInterpolation, and no
    MLCorrection (whose CustomCVForce scales the ML force).
    """
    if context is None:
        return False
    potential = context.of_kind("MLPotential").get(group)
    if potential is None or group not in context.of_kind("MLInterpolation") or group in context.of_kind("MLCorrection"):
        return False
    return torch_implementation(potential.options.get("name", "ani2x"), dict(potential.options)) is not None


def _has_module(name: str) -> bool:
    import importlib.util

    try:
        return importlib.util.find_spec(name) is not None
    except ModuleNotFoundError:
        return False


def kwargs_without_lambda(kwargs: dict) -> dict:
    return {key: value for key, value in kwargs.items() if key != "lambda_value"}


class MLPotentialModificationFactory(BaseModificationFactory):
    """Factory for creating MLModifaction instances."""

    def create_modification(self, *args, **kwargs) -> BaseModification:
        """
        Create an instance of MLPotentialModification.

        Returns
        -------
        MLPotentialModification
            The modification to be applied.
        """
        return MLPotentialModification(*args, **kwargs)


class MLPotentialModification(MLBaseModification, BaseModification):
    """Class to add a ML potential to the System."""

    NAME = "MLPotential"
    phase = Phase.POTENTIALS
    inputs = ("topology",)
    pre_dependencies: List[str] = [IntraMolecularNonBondedForcesModification.NAME]
    post_dependencies: List[str] = [
        IntraMolecularBondedRemovalModification.NAME,
        IntraMolecularNonBondedExceptionsModification.NAME,
    ]

    LAMBDA_PARAMETER = None  # adds the ML forces; no lambda of its own

    def apply(
        self,
        system: _mm.System,
        alchemical_atoms: List[int],
        topology: _app.Topology,
        name: str = "ani2x",
        modelPath: Optional[str] = None,
        forceGroup: Optional[int] = None,
        *args,
        **kwargs,
    ) -> _mm.System:
        """
        Add a ML potential to the System.

        Parameters
        ----------
        system : openmm.System
            The System to modify.
        alchemical_atoms : list of int
            The indices of the atoms to model with the ML potential.
        topology : openmm.app.Topology
            The Topology of the System.
        name : str
            The name of the ML potential to use.
        modelPath : str
            The path to the deployed model.
        forceGroup : int, optional
            The force group of the ML force. None is group 1 for the models fes-ml runs itself (with
            its other torch forces), and 0 for openmm-ml's.
        kwargs : dict
            For ANI-2x and ANI-1ccx, which fes-ml runs itself: ``device`` (default CUDA if
            available), ``modelIndex`` (one model of the ensemble), ``torch_force`` ("auto",
            "torchscript", "python" or "compile"), ``cuda_graph`` (default True), ``fused_ops``
            (emle-engine's fused CUDA operators; default: if they load) and ``precision`` ("single"
            or "double", for MACE). ANI-2x runs with emle-engine's
            implementation if emle-engine is installed, which a CUDA graph can capture; otherwise
            with TorchANI, without a CUDA graph. For other models, the
            options of openmm-ml.

        Returns
        -------
        system : openmm.System
            The modified System.
        """
        from .emle_potential import combined_model

        group = self.alchemical_group or "default"
        if combined_model(getattr(self, "alchemical_context", None), group) is not None:
            logger.debug(f"'{name}' of group '{group}' is computed by its EMLEPotential")
            return system

        options = kwargs_without_lambda(kwargs)
        implementation = torch_implementation(name, {**options, "modelPath": modelPath})
        if implementation is not None:
            self._add_torch_model(system, alchemical_atoms, topology, name, implementation, forceGroup, options)
            return system

        from openmmml import MLPotential

        kwargs_copy = dict(kwargs)  # shallow: topologies and Sire objects must not be copied
        kwargs_copy.pop("lambda_value", None)

        mlp = MLPotential(name=name, modelPath=modelPath)
        n_forces = system.getNumForces()
        mlp._impl.addForces(topology, system, alchemical_atoms, 0 if forceGroup is None else forceGroup, *args, **kwargs_copy)

        # Give the new forces this group's names, so that each group's CV only takes its own
        for index in range(n_forces, system.getNumForces()):
            force = system.getForce(index)
            if force.getName() in self.ML_FORCE_NAMES and force.getName() not in self.ml_force_names:
                force.setName(self.ml_force_names[self.ML_FORCE_NAMES.index(force.getName())])
        return system

    def _add_torch_model(
        self,
        system: _mm.System,
        alchemical_atoms: List[int],
        topology: _app.Topology,
        name: str,
        implementation: str,
        forceGroup: Optional[int],
        options: dict,
    ) -> None:
        """Add the ML potential as a torch force, named like openmm-ml's (``TorchForce``)."""
        torch = require("MLPotential", "torch")
        from . import _ml_torch
        from ._torch_force import TORCH_FORCE_GROUP, make_torch_force
        from .ml_interpolation import MLInterpolationModification

        device = torch.device(options.get("device") or ("cuda" if torch.cuda.is_available() else "cpu"))
        elements = {atom.index: atom.element for atom in topology.atoms()}
        atomic_numbers = [elements[i].atomic_number for i in alchemical_atoms]
        model_index = options.get("modelIndex")
        energy: Any
        if implementation == "emle":
            import emle.models

            from ._torch_force import fused_ops_available

            fused = options.get("fused_ops")
            fused = fused_ops_available(device) if fused is None else fused
            features = {"use_fused_ops": fused, "dense_aev": not fused}
            if name == "ani2x":
                model = emle.models.ANI2xEMLE(model_index=model_index, device=device, **features)
            else:
                # As openmm-ml: the precision of the model (double for MACE-OFF23), unless given
                dtype = torch.float32 if options.get("precision") == "single" else torch.float64
                model = emle.models.MACEEMLE(mace_model=name, dense_graph=True, device=device, dtype=dtype, **features)
            energy = _ml_torch.EMLEVacuumEnergy(model, atomic_numbers)
            cuda_graph = options.get("cuda_graph", True)
        else:
            torchani = require("MLPotential", "torchani")
            model = (torchani.models.ANI2x if name == "ani2x" else torchani.models.ANI1ccx)(periodic_table_index=True)
            if model_index is not None:
                model = model[model_index]
            energy = _ml_torch.TorchANIEnergy(model, atomic_numbers)
            cuda_graph = False  # TorchANI does not run in a CUDA graph

        group = self.alchemical_group or "default"
        context = getattr(self, "alchemical_context", None)
        periodic = system.usesPeriodicBoundaryConditions()
        parameters = []
        wrapper: type
        if scales_itself(context, group):
            assert context is not None
            interpolation = context.of_kind("MLInterpolation")[group]
            parameters = [(str(MLInterpolationModification.lambda_parameter_for(group)), float(interpolation.lambda_value or 0.0))]
            wrapper = _ml_torch.PeriodicScaled if periodic else _ml_torch.VacuumScaled
        else:
            wrapper = _ml_torch.Periodic if periodic else _ml_torch.Vacuum
        module = wrapper(energy, list(alchemical_atoms)).to(device)
        force = make_torch_force(module, periodic, parameters, options.get("torch_force", "auto"), cuda_graph)
        force.setForceGroup(TORCH_FORCE_GROUP if forceGroup is None else forceGroup)
        force.setName(self.ml_force_names[self.ML_FORCE_NAMES.index("TorchForce")])
        system.addForce(force)
        logger.debug(f"'{name}' on {len(alchemical_atoms)} atoms with {implementation} on {device}, lambda {parameters or 'none'}")
