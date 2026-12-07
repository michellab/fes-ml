"""Module for the MLPotentialModification class."""

import logging
from typing import Any, List, Optional

import openmm as _mm
import openmm.app as _app

from .base_modification import AlchemicalContext, BaseModification, Phase
from .intramolecular import (
    IntraMolecularBondedRemovalModification,
    IntraMolecularNonBondedExceptionsModification,
    IntraMolecularNonBondedForcesModification,
)
from .ml_base_modification import MLBaseModification

logger = logging.getLogger(__name__)


# TorchANI models that fes-ml runs itself, as a torch force. openmm-ml 1.6 to 1.8 runs them as a
# PythonForce that gives a tenth of the true forces (openmm/openmm-ml#177).
# MACE models that fes-ml runs itself, with emle-engine, if it is installed
MACE_OFF_MODELS = ("mace-off23-small", "mace-off23-medium", "mace-off23-large")


# Options of MLPotential that fes-ml reads; the others go to openmm-ml
FES_ML_OPTIONS = ("device", "modelIndex", "modelPath", "torch_force", "cuda_graph", "fused_ops", "precision")

# openmm-ml implementations whose models fes-ml runs itself, as a torch force on the GPU, in place
# of openmm-ml's PythonForce (which copies all positions and forces through the CPU at each step)
OPENMM_ML_IMPLEMENTATIONS = {"TorchMDNetPotentialImpl": "torchmdnet"}


def torch_implementation(name: str, options: dict) -> Optional[str]:
    """
    Return how fes-ml runs the ML potential ``name`` itself: "emle", "torchani", "torchmdnet", or None (openmm-ml).

    emle-engine's models (with no MM atoms) and TorchMD-Net's (such as AceFF) run in a CUDA graph;
    TorchANI's do not.

    Parameters
    ----------
    name : str
        The name of the ML potential, as in openmm-ml.
    options : dict
        The options of the MLPotential. With a ``modelPath``, openmm-ml runs the model, except for TorchMD-Net.

    Returns
    -------
    str or None
        "emle", "torchani", "torchmdnet", or None if openmm-ml runs the model.
    """
    implementation = _openmm_ml_implementation(name, options.get("modelPath"))
    if implementation is not None:
        return implementation
    if options.get("modelPath") is not None:
        return None
    if name == "ani2x":
        return "emle" if _has_module("emle.models") else "torchani"
    if name == "ani1ccx":
        return "torchani"
    if name in MACE_OFF_MODELS and _has_module("emle.models"):
        return "emle"
    return None


def _openmm_ml_implementation(name: str, model_path: Optional[str]) -> Optional[str]:
    """
    Return how fes-ml runs a model that openmm-ml loads, from the class of openmm-ml's implementation.

    Parameters
    ----------
    name : str
        The name of the ML potential, as in openmm-ml.
    model_path : str or None
        The path to the model file, for the names that need one.

    Returns
    -------
    str or None
        A value of :data:`OPENMM_ML_IMPLEMENTATIONS`, or None.
    """
    if not _has_module("openmmml"):
        return None
    from openmmml import MLPotential

    try:
        impl = MLPotential(name=name, modelPath=model_path)._impl
    except Exception:  # an unknown name: openmm-ml reports it when the force is added
        return None
    implementation = OPENMM_ML_IMPLEMENTATIONS.get(type(impl).__name__)
    if implementation is not None and not _python_torch_force():
        # TorchScript cannot compile these models: openmm-ml runs them, through the CPU
        global _told_about_openmm_ml
        if not _told_about_openmm_ml:
            logger.warning(
                f"'{name}' runs with openmm-ml, which is several times slower: fes-ml runs it on the GPU only with "
                "openmm-torch's PythonTorchForce. Build openmm-torch from GitHub "
                "(dev-tools/build_openmm_torch.sh) to get it."
            )
            _told_about_openmm_ml = True
        return None
    return implementation


_told_about_openmm_ml = False


def _python_torch_force() -> bool:
    """Return True if openmm-torch is installed and has PythonTorchForce."""
    if not _has_module("openmmtorch"):
        return False
    from ..._torch.force import has_python_torch_force

    return has_python_torch_force()


def openmm_ml_computation(
    name: str, model_path: Optional[str], topology: _app.Topology, system: _mm.System, atoms: List[int], options: dict
) -> Any:
    """
    Return the computation that openmm-ml gives its PythonForce, without adding the force.

    openmm-ml loads the model with the options as it always does; fes-ml then runs the model itself.

    Parameters
    ----------
    name : str
        The name of the ML potential.
    model_path : str or None
        The path to the model file, for the names that need one.
    topology : openmm.app.Topology
        The Topology of the System.
    system : openmm.System
        The System. It is left as it was.
    atoms : list of int
        The ML atoms.
    options : dict
        The options of openmm-ml's ``addForces``.

    Returns
    -------
    object
        The computation, which holds the model and its settings.
    """
    from openmmml import MLPotential

    recorded: List[Any] = []
    python_force = _mm.PythonForce

    def recording(computation: Any, *args: Any) -> Any:
        """Note the computation, and make the force as openmm.PythonForce does."""
        recorded.append(computation)
        return python_force(computation, *args)

    n_forces = system.getNumForces()
    _mm.PythonForce = recording
    try:
        MLPotential(name=name, modelPath=model_path)._impl.addForces(topology, system, atoms, 0, **options)
    finally:
        _mm.PythonForce = python_force
        for index in reversed(range(n_forces, system.getNumForces())):
            system.removeForce(index)
    if len(recorded) != 1:
        raise RuntimeError(f"openmm-ml added {len(recorded)} PythonForces for '{name}', where fes-ml expects one.")
    return recorded[0]


def scales_itself(context: Optional[AlchemicalContext], group: str) -> bool:
    """
    Return whether the ML force of ``group`` multiplies its energy by its lambda.

    That is when fes-ml runs the ML potential itself, and the group has an MLInterpolation or an
    MLCorrection (not both), whose lambda the force takes.

    Parameters
    ----------
    context : AlchemicalContext or None
        The modifications being applied, or None for a modification applied on its own.
    group : str
        The alchemical group.

    Returns
    -------
    bool
        True if the ML force scales its own energy.
    """
    if context is None:
        return False
    potential = context.of_kind("MLPotential").get(group)
    if potential is None or (group in context.of_kind("MLInterpolation")) == (group in context.of_kind("MLCorrection")):
        return False
    return torch_implementation(potential.options.get("name", "ani2x"), dict(potential.options)) is not None


def _has_module(name: str) -> bool:
    """
    Return True if the module ``name`` can be imported, without importing it.

    Parameters
    ----------
    name : str
        The full name of the module.

    Returns
    -------
    bool
        True if the module is found.
    """
    import importlib.util

    try:
        return importlib.util.find_spec(name) is not None
    except ModuleNotFoundError:
        return False


def kwargs_without_lambda(kwargs: dict) -> dict:
    """
    Return a copy of ``kwargs`` without the ``lambda_value`` key.

    Parameters
    ----------
    kwargs : dict
        The keyword arguments of a modification.

    Returns
    -------
    dict
        The keyword arguments without ``lambda_value``.
    """
    return {key: value for key, value in kwargs.items() if key != "lambda_value"}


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
        *args: Any,
        **kwargs: Any,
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
        *args : Any
            Positional arguments for openmm-ml's ``addForces``.
        **kwargs : Any
            For ANI-2x and ANI-1ccx, which fes-ml runs itself: ``device`` (default CUDA if
            available), ``modelIndex`` (one model of the ensemble), ``torch_force`` ("auto",
            "torchscript" or "compile"), ``cuda_graph`` (default True), ``fused_ops``
            (emle-engine's fused CUDA operators; default: if they load) and ``precision`` ("single",
            the default, or "double", for MACE). ANI-2x runs with emle-engine's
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
            self._add_torch_model(system, alchemical_atoms, topology, name, implementation, forceGroup, {**options, "modelPath": modelPath})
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
        """
        Add the ML potential as a torch force, named like openmm-ml's (``TorchForce``).

        Parameters
        ----------
        system : openmm.System
            The System to modify.
        alchemical_atoms : list of int
            The indices of the ML atoms.
        topology : openmm.app.Topology
            The Topology, for the elements of the ML atoms.
        name : str
            The name of the ML potential: "ani2x", "ani1ccx" or a MACE-OFF23 model.
        implementation : str
            "emle" or "torchani", as given by :func:`torch_implementation`.
        forceGroup : int or None
            The force group of the force. None puts it in group 1, with the other torch forces.
        options : dict
            The other options of the MLPotential, such as ``device``, ``modelIndex``,
            ``torch_force``, ``cuda_graph``, ``fused_ops`` and ``precision``.
        """
        import torch

        from ..._torch import models
        from ..._torch.force import TORCH_FORCE_GROUP, check_dense_aev, fused_ops_available, make_torch_force
        from .ml_interpolation import MLInterpolationModification

        device = torch.device(options.get("device") or ("cuda" if torch.cuda.is_available() else "cpu"))
        elements = {atom.index: atom.element for atom in topology.atoms()}
        atomic_numbers = [elements[i].atomic_number for i in alchemical_atoms]
        model_index = options.get("modelIndex")
        energy: Any
        if implementation == "emle":
            import emle.models

            fused = options.get("fused_ops")
            fused = fused_ops_available(device) if fused is None else fused
            features = {"use_fused_ops": fused, "dense_aev": not fused}
            check_dense_aev(not fused, len(atomic_numbers))
            if name == "ani2x":
                model = emle.models.ANI2xEMLE(model_index=model_index, device=device, **features)
                models.ANINetworks.install(model, atomic_numbers)
            else:
                # Single precision unless "double" is given (openmm-ml runs MACE-OFF23 in double): on
                # GPUs with slow float64, such as an RTX 4090, it is about 3 times faster
                dtype = torch.float64 if options.get("precision") == "double" else torch.float32
                model = emle.models.MACEEMLE(mace_model=name, dense_graph=True, device=device, dtype=dtype, **features)
            energy = models.EMLEVacuumEnergy(model, atomic_numbers)
            cuda_graph = options.get("cuda_graph", True)
        elif implementation == "torchmdnet":
            openmm_ml_options = {key: value for key, value in options.items() if key not in FES_ML_OPTIONS}
            # fes-ml evaluates the ML region without periodic images, so its Coulomb energy needs no
            # cutoff (which openmm-ml uses for periodic Systems, with a reaction field). Without it,
            # the energy is exact, and the model builds no long padded pair list (about 6 times faster)
            openmm_ml_options.setdefault("useCoulombCutoff", False)
            computation = openmm_ml_computation(
                name, options.get("modelPath"), topology, system, list(alchemical_atoms), {**openmm_ml_options, "device": str(device)}
            )
            energy = models.TorchMDNetEnergy(
                computation.model, computation.numbers, computation.charge, computation.lengthScale, computation.energyScale
            )
            cuda_graph = options.get("cuda_graph", True)
        else:
            import torchani

            model = (torchani.models.ANI2x if name == "ani2x" else torchani.models.ANI1ccx)(periodic_table_index=True)
            if model_index is not None:
                model = model[model_index]
            energy = models.TorchANIEnergy(model, atomic_numbers)
            cuda_graph = False  # TorchANI does not run in a CUDA graph

        group = self.alchemical_group or "default"
        context = getattr(self, "alchemical_context", None)
        periodic = system.usesPeriodicBoundaryConditions()
        parameters = []
        wrapper: type
        if scales_itself(context, group):
            assert context is not None
            scaling = context.of_kind("MLInterpolation").get(group) or context.of_kind("MLCorrection")[group]
            parameters = [(str(MLInterpolationModification.lambda_parameter_for(group)), float(scaling.lambda_value or 0.0))]
            wrapper = models.PeriodicScaled if periodic else models.VacuumScaled
        else:
            wrapper = models.Periodic if periodic else models.Vacuum
        module = wrapper(energy, list(alchemical_atoms)).to(device)
        force = make_torch_force(module, periodic, parameters, options.get("torch_force", "auto"), cuda_graph)
        force.setForceGroup(TORCH_FORCE_GROUP if forceGroup is None else forceGroup)
        force.setName(self.ml_force_names[self.ML_FORCE_NAMES.index("TorchForce")])
        system.addForce(force)
        logger.debug(f"'{name}' on {len(alchemical_atoms)} atoms with {implementation} on {device}, lambda {parameters or 'none'}")
