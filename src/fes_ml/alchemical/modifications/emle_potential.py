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
import os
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
    inputs = ("topology", "mm_dispersion")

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
        vdw: Optional[str] = None,
        vdw_cutoff: Union[str, float] = "12A",
        vdw_mm_parameters: Optional[Union[str, Dict[str, Any]]] = None,
        vdw_parameters: Optional[str] = None,
        mm_dispersion: Optional[np.ndarray] = None,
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
        vdw : str, optional
            "contmie": replace the Lennard-Jones energy between the ML and MM atoms by the ContMie-XDM
            energy of emle-engine (``emle.models.ContMieXDM``) at lambda = 1. Its dispersion uses the
            screened Thole polarizabilities and folded C6 of the TensorNet model (which must have
            an XDM head and the constants "wall_n", "wall_a" and "damping_b"), and the
            Lennard-Jones parameters of the System set the wall. The ContMie-XDM energy is scaled
            by lambda with the static and induction energies, and a CustomNonbondedForce
            removes lambda times the Lennard-Jones energy between the ML and MM atoms within the
            cutoff of the NonbondedForce (its long-range correction is kept). Needs a
            ``tensornet_model`` (``emle_tensornet_model`` for a combined model) in
            ``model_kwargs``. None keeps the Lennard-Jones energy at every lambda.
        vdw_cutoff : str or float, optional, default="12A"
            With ``vdw``, an MM molecule takes part if its heavy atom is within this distance of an
            ML atom.
        vdw_mm_parameters : dict or str, optional
            With ``vdw``, the polarizabilities (bohr^3) and folded C6 (atomic units) of the MM atoms,
            in one of two forms:

            - by residue name: ``{"name": {"alpha": [...], "c6": [...]}}``, in the order of the atoms
              of the residue;
            - by atom: a NumPy ``.npz`` file with the arrays ``alpha`` and ``c6``, one value for each
              atom of the System. The values of the ML atoms are not used. Residues with the same
              name can then have different atoms, such as the terminal residues of a protein.

            Rigid three-site water needs none (NaN in a file): its parameters come from the TensorNet
            model at the geometry of its constraints.
        vdw_parameters : str, optional
            With ``vdw``, a NumPy ``.npz`` file with all parameters of the energy, in place of those of the
            TensorNet model and of the force field. Arrays with one value for each atom of the System, ML atoms too:

            - ``alpha`` (bohr^3), ``c6`` (atomic units) and ``ratio`` (bohr): the dispersion, with
              C8_ij = 3 C6_ij ratio_i ratio_j, such as that of D4;
            - ``wall``: the amplitude of the wall of each heavy MM atom;
            - ``group`` (integer): the MM atoms of the three-body dispersion (``emle.models.ThreeBodyDispersion``).
              Trios with two atoms of one group are left out, and atoms with a negative group take no part.

            Numbers: ``n``, ``damping``, ``three_body_damping`` (1 / Angstrom), ``three_body_cutoff`` (Angstrom) and
            ``three_body_atoms``, the length of the list of near MM atoms.
        mm_dispersion : numpy.ndarray, optional
            The same values as ``vdw_mm_parameters``, shape (2, n_atoms), given by the openff strategy if a force field has an
            ``<XDMDispersion>`` section. ``vdw_mm_parameters`` goes before it. A third row has the amplitude
            of the wall of each heavy atom, from an ``<XDMWall>`` section. NaN: "wall_a" of the model.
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
        if vdw not in (None, "contmie"):
            raise ValueError(f"vdw must be None or 'contmie', not {vdw!r}.")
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

        if vdw is not None:
            tensornet = getattr(getattr(emle, "_emle", emle), "_tensornet", None)
            if tensornet is None:
                raise ValueError("vdw='contmie' needs a TensorNet model: set its file in model_kwargs.")
            contmie = _contmie(
                tensornet, system, topology, nonbonded, list(alchemical_atoms), atomic_numbers, qm_charge,
                _angstrom(vdw_cutoff), vdw_mm_parameters if vdw_mm_parameters or mm_dispersion is None else mm_dispersion,
                torch_device, vdw_parameters,
            )
            emle = models.VdWEmbedding(emle, contmie)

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
        if vdw is not None:
            system.addForce(_lennard_jones_removal(nonbonded, list(alchemical_atoms), parameter, float(lambda_value)))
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


def _water_geometry(system: _mm.System, atoms: List[int]) -> np.ndarray:
    """
    Return the positions (Angstrom) of a rigid three-site water (O, H, H) from its constraints.

    Parameters
    ----------
    system : openmm.System
        The System, with the O-H and H-H distances of the water as constraints.
    atoms : list of int
        The indices of O, H and H.

    Returns
    -------
    numpy.ndarray
        The positions, shape (3, 3): O at the origin, the first H on the x axis.
    """
    distances = {}
    members = set(atoms)
    for k in range(system.getNumConstraints()):
        i, j, d = system.getConstraintParameters(k)
        if i in members and j in members:
            distances[frozenset((i, j))] = d.value_in_unit(_unit.angstrom)
    o, h1, h2 = atoms
    try:
        r1, r2, r12 = (distances[frozenset(p)] for p in ((o, h1), (o, h2), (h1, h2)))
    except KeyError:
        raise ValueError(
            f"Water {atoms} is not rigid: give the parameters of its residue in vdw_mm_parameters."
        ) from None
    cos = (r1**2 + r2**2 - r12**2) / (2 * r1 * r2)
    return np.array([[0.0, 0.0, 0.0], [r1, 0.0, 0.0], [r2 * cos, r2 * np.sqrt(1 - cos**2), 0.0]])


def _atom_parameters(path: Union[str, "os.PathLike[str]"], n_atoms: int) -> np.ndarray:
    """
    Read the polarizabilities and C6 of each atom of a System from a file.

    Parameters
    ----------
    path : str or os.PathLike
        A NumPy ``.npz`` file with the arrays ``alpha`` (bohr^3) and ``c6`` (atomic units).
    n_atoms : int
        The number of atoms of the System.

    Returns
    -------
    numpy.ndarray
        alpha and C6, shape (2, n_atoms). NaN: no value for this atom.

    Raises
    ------
    ValueError
        If an array is missing or does not have one value for each atom.
    """
    with np.load(path) as data:
        if not {"alpha", "c6"} <= set(data.files):
            raise ValueError(f"{path} must have the arrays alpha and c6.")
        values = [np.asarray(data[name], dtype=float) for name in ("alpha", "c6")]
    if any(v.shape != (n_atoms,) for v in values):
        raise ValueError(f"alpha and c6 of {path} must have {n_atoms} values, one for each atom of the System.")
    return np.stack(values)


def _all_parameters(path: Union[str, "os.PathLike[str]"], n_atoms: int) -> Dict[str, np.ndarray]:
    """
    Read all parameters of the ContMie-XDM energy from a file (``vdw_parameters`` of EMLEPotential.apply).

    Parameters
    ----------
    path : str or os.PathLike
        The NumPy ``.npz`` file.
    n_atoms : int
        The number of atoms of the System.

    Returns
    -------
    dict of numpy.ndarray
        The arrays of the file.

    Raises
    ------
    ValueError
        If an array is missing or does not have one value for each atom.
    """
    by_atom = ("alpha", "c6", "ratio", "wall", "group")
    numbers = ("n", "damping", "three_body_damping", "three_body_cutoff", "three_body_atoms")
    with np.load(path) as data:
        missing = [k for k in by_atom + numbers if k not in data.files]
        if missing:
            raise ValueError(f"{path} does not have {', '.join(missing)}.")
        values = {k: np.asarray(data[k]) for k in by_atom + numbers}
    wrong = [k for k in by_atom if values[k].shape != (n_atoms,)]
    if wrong:
        raise ValueError(f"{', '.join(wrong)} of {path} must have {n_atoms} values, one for each atom of the System.")
    return values


def _heavy_atom_values(values: np.ndarray, parent: Dict[int, int]) -> np.ndarray:
    """Give each hydrogen the value of its heavy atom (``parent``: the heavy atom of each atom)."""
    return values[[parent[i] for i in range(len(values))]]


def _three_body(values: Dict[str, np.ndarray], ml_atoms: List[int], mm_atoms: List[int], device: Any) -> Any:
    """Return the three-body dispersion for the parameters of ``_all_parameters``, or None if no MM atom takes part."""
    group = values["group"][mm_atoms].astype(int)
    if (group < 0).all():
        return None
    from emle.models import ThreeBodyDispersion

    return ThreeBodyDispersion(
        values["alpha"][ml_atoms],
        values["c6"][ml_atoms],
        values["alpha"][mm_atoms],
        values["c6"][mm_atoms],
        group,
        b=float(values["three_body_damping"]),
        cutoff=float(values["three_body_cutoff"]),
        max_atoms=int(values["three_body_atoms"]),
        device=device,
    )


def _contmie(
    tensornet: Any,
    system: _mm.System,
    topology: _mm.app.Topology,
    nonbonded: _mm.NonbondedForce,
    ml_atoms: List[int],
    atomic_numbers: List[int],
    qm_charge: int,
    cutoff: float,
    mm_parameters: Optional[Union[str, Dict[str, Any], np.ndarray]],
    device: Any,
    parameters: Optional[Union[str, "os.PathLike[str]"]] = None,
) -> Any:
    """
    Return the ContMie-XDM energy of emle-engine between the ML atoms and the MM atoms.

    Parameters
    ----------
    tensornet : emle.models.EMLETensorNet
        The TensorNet model of the EMLE embedding.
    system : openmm.System
        The System.
    topology : openmm.app.Topology
        Its topology: the bonds give the heavy atom of each hydrogen, the residues the MM molecules.
    nonbonded : openmm.NonbondedForce
        The NonbondedForce, for the Lennard-Jones parameters of the wall.
    ml_atoms : list of int
        The ML atoms, in the order of the EMLE model.
    atomic_numbers : list of int
        Their atomic numbers.
    qm_charge : int
        The total charge of the ML atoms.
    cutoff : float
        The cutoff (Angstrom) of the MM molecules.
    mm_parameters : dict, str or numpy.ndarray, optional
        The polarizabilities and C6 of MM residues by residue name, or those of each atom as a file or an
        array (see EMLEPotential.apply).
    device : torch.device
        The device of the model.
    parameters : str or os.PathLike, optional
        A file with all parameters, which goes before the others (``vdw_parameters`` of EMLEPotential.apply).

    Returns
    -------
    emle.models.ContMieXDM
        The module.
    """
    from emle.models import ContMieXDM

    atoms = list(topology.atoms())
    ml_set = set(ml_atoms)
    mm_atoms = [a.index for a in atoms if a.index not in ml_set]
    mm_position = {index: k for k, index in enumerate(mm_atoms)}
    ml_position = {index: k for k, index in enumerate(ml_atoms)}

    # The heavy atom of each hydrogen (itself for a heavy atom)
    parent = {a.index: a.index for a in atoms}
    for bond in topology.bonds():
        for h, x in (bond, bond[::-1]):
            if h.element is not None and h.element.symbol == "H" and x.element is not None and x.element.symbol != "H":
                parent[h.index] = x.index
    for index in ml_atoms:
        if parent[index] not in ml_set:
            raise ValueError(f"The heavy atom of ML atom {index} is not an ML atom.")

    def lennard_jones(index: int) -> tuple:
        _, sigma, epsilon = nonbonded.getParticleParameters(index)
        return sigma.value_in_unit(_unit.angstrom), epsilon.value_in_unit(_unit.kilocalorie_per_mole)

    def build(alpha: Any, c6: Any, **options: Any) -> Any:
        qm_lj = [lennard_jones(i) for i in ml_atoms]
        mm_lj = [lennard_jones(i) for i in mm_atoms]
        return ContMieXDM(
            tensornet,
            atomic_numbers,
            [ml_position[parent[i]] for i in ml_atoms],
            [s for s, _ in qm_lj],
            [e for _, e in qm_lj],
            [mm_position[parent[i]] for i in mm_atoms],
            alpha,
            c6,
            [s for s, _ in mm_lj],
            [e for _, e in mm_lj],
            qm_charge=qm_charge,
            cutoff=cutoff,
            device=device,
            **options,
        )

    if parameters is not None:
        values = _all_parameters(parameters, len(atoms))
        return build(
            values["alpha"][mm_atoms],
            values["c6"][mm_atoms],
            n=float(values["n"]),
            b=float(values["damping"]),
            a=_heavy_atom_values(values["wall"], parent)[mm_atoms],
            qm_dispersion=tuple(values[k][ml_atoms] for k in ("alpha", "c6", "ratio")),
            mm_ratio=values["ratio"][mm_atoms],
            three_body=_three_body(values, ml_atoms, mm_atoms, device),
        )

    by_residue: Dict[str, Any] = mm_parameters if isinstance(mm_parameters, dict) else {}
    by_atom = _atom_parameters(mm_parameters, len(atoms)) if isinstance(mm_parameters, (str, os.PathLike)) else mm_parameters
    if isinstance(by_atom, dict):
        by_atom = None
    alpha = np.zeros(len(mm_atoms))
    c6 = np.zeros(len(mm_atoms))
    wall = np.full(len(mm_atoms), np.nan)
    cache: Dict[tuple, tuple] = {}
    for residue in topology.residues():
        indices = [a.index for a in residue.atoms()]
        if not indices or indices[0] in ml_set:
            if any(i not in ml_set for i in indices) and any(i in ml_set for i in indices):
                raise ValueError(f"Residue {residue.name} is partly ML: vdw needs whole ML residues.")
            continue
        symbols = [a.element.symbol for a in residue.atoms()]
        if by_atom is not None and len(by_atom) > 2:
            wall[[mm_position[i] for i in indices]] = by_atom[2, indices]
        if by_atom is not None and np.isfinite(by_atom[:2, indices]).all():
            a_res, c_res = by_atom[:2, indices]
        elif residue.name in by_residue:
            values = by_residue[residue.name]
            a_res, c_res = np.asarray(values["alpha"], float), np.asarray(values["c6"], float)
            if len(a_res) != len(indices) or len(c_res) != len(indices):
                raise ValueError(f"vdw_mm_parameters of {residue.name} must have {len(indices)} values.")
        elif sorted(symbols) == ["H", "H", "O"]:
            order = [indices[symbols.index("O")]] + [i for i, s in zip(indices, symbols) if s == "H"]
            xyz = _water_geometry(system, order)
            key = tuple(np.round(xyz, 6).ravel())
            if key not in cache:
                a_w, c_w = ContMieXDM.molecule_parameters(tensornet, [8, 1, 1], xyz)
                cache[key] = (a_w.cpu().numpy(), c_w.cpu().numpy())
            a_w, c_w = cache[key]
            a_res, c_res = np.zeros(3), np.zeros(3)
            for k, index in enumerate(order):
                a_res[indices.index(index)], c_res[indices.index(index)] = a_w[k], c_w[k]
        else:
            raise ValueError(
                f"No polarizabilities and C6 for MM residue {residue.name}: give them in vdw_mm_parameters, "
                "or use a force field with an <XDMDispersion> section (openff strategy)."
            )
        for k, index in enumerate(indices):
            alpha[mm_position[index]], c6[mm_position[index]] = a_res[k], c_res[k]

    options = {}
    if np.isfinite(wall).any():
        options["a"] = np.where(np.isfinite(wall), wall, float(tensornet.constants["wall_a"]))
    return build(alpha, c6, **options)


def _lennard_jones_removal(nonbonded: _mm.NonbondedForce, ml_atoms: List[int], parameter: str, lambda_value: float) -> _mm.CustomNonbondedForce:
    """
    Return a force with minus lambda times the Lennard-Jones energy of the NonbondedForce between the ML and MM atoms.

    It has the cutoff and the switch of the NonbondedForce and no long-range correction, so that at
    lambda = 1 it cancels the ML-MM Lennard-Jones energy within the cutoff.

    Parameters
    ----------
    nonbonded : openmm.NonbondedForce
        The NonbondedForce.
    ml_atoms : list of int
        The ML atoms.
    parameter : str
        The global parameter of lambda.
    lambda_value : float
        Its value.

    Returns
    -------
    openmm.CustomNonbondedForce
        The force.
    """
    force = _mm.CustomNonbondedForce(
        f"-{parameter}*4*epsilon*((sigma/r)^12-(sigma/r)^6); sigma=0.5*(sigma1+sigma2); epsilon=sqrt(epsilon1*epsilon2)"
    )
    force.addGlobalParameter(parameter, lambda_value)
    force.addPerParticleParameter("sigma")
    force.addPerParticleParameter("epsilon")
    for index in range(nonbonded.getNumParticles()):
        _, sigma, epsilon = nonbonded.getParticleParameters(index)
        force.addParticle([sigma, epsilon])
    for k in range(nonbonded.getNumExceptions()):
        i, j, _, _, _ = nonbonded.getExceptionParameters(k)
        force.addExclusion(i, j)
    methods = {
        _mm.NonbondedForce.NoCutoff: _mm.CustomNonbondedForce.NoCutoff,
        _mm.NonbondedForce.CutoffNonPeriodic: _mm.CustomNonbondedForce.CutoffNonPeriodic,
    }
    force.setNonbondedMethod(methods.get(nonbonded.getNonbondedMethod(), _mm.CustomNonbondedForce.CutoffPeriodic))
    force.setCutoffDistance(nonbonded.getCutoffDistance())
    force.setUseSwitchingFunction(nonbonded.getUseSwitchingFunction())
    force.setSwitchingDistance(nonbonded.getSwitchingDistance())
    force.setUseLongRangeCorrection(False)
    ml_set = set(ml_atoms)
    force.addInteractionGroup(sorted(ml_set), [i for i in range(nonbonded.getNumParticles()) if i not in ml_set])
    force.setName("EMLEPotentialLennardJones")
    return force
