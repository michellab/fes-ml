"""Module for the MLInterpolationModification class."""

import logging
from copy import deepcopy
from typing import Any, Iterable, List, Optional, Tuple

import openmm as _mm

from .base_modification import BaseModification, Phase
from .intramolecular import IntraMolecularBondedRemovalModification, IntraMolecularNonBondedExceptionsModification
from .ml_base_modification import MLBaseModification
from .ml_potential import MLPotentialModification

logger = logging.getLogger(__name__)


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
        *args: Any,
        **kwargs: Any,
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
        This code is based on https://github.com/openmm/openmm-ml/blob/main/openmmml/mlpotential.py#L190-L351.
        """
        from .emle_potential import combined_model
        from .ml_potential import scales_itself

        group = self.alchemical_group
        context = self.alchemical_context
        lam = str(self.lambda_parameter)
        # The ML energy: in the EMLE force (combined model), in a torch force that scales itself,
        # or in openmm-ml forces, which go in a CustomCVForce
        ml_in_cv = combined_model(context, group) is None and not scales_itself(context, group)
        add_lambda_forces(self, system, alchemical_atoms, lambda_value, ml_in_cv, mm_factor=f"(1-{lam})")
        return system


def add_lambda_forces(
    modification: Any, system: _mm.System, alchemical_atoms: List[int], lambda_value: float, ml_in_cv: bool, mm_factor: str
) -> None:
    """
    Add the forces that give lambda * ML + factor * MM, for the MM bonded terms between ML atoms.

    The MM terms are scaled in copies of their forces, with the factor in the energy expression. A
    CustomCVForce runs its forces in an inner Context at each step, which is slow on a GPU, so only
    the openmm-ml forces and the MM forces that cannot be scaled so go in one.

    Parameters
    ----------
    modification : MLInterpolationModification or MLCorrectionModification
        The modification: it gives the lambda parameter, the names of the ML forces and the name
        of the new forces.
    system : openmm.System
        The system. It is changed in place.
    alchemical_atoms : list of int
        The indices of the ML atoms.
    lambda_value : float
        The value of lambda.
    ml_in_cv : bool
        Move the ML forces into the CustomCVForce and scale them by lambda. If False, the ML energy
        is scaled elsewhere (a torch force that scales itself, or the EMLE force).
    mm_factor : str
        The factor of the MM terms, such as ``"(1-lambda_interpolate)"``.

    Raises
    ------
    ValueError
        If ``ml_in_cv`` is True and the system has no ML forces of the group.
    """
    lam = str(modification.lambda_parameter)
    names = modification.ml_force_names
    ml_forces = [(index, force) for index, force in enumerate(system.getForces()) if force.getName() in names] if ml_in_cv else []
    if ml_in_cv and not ml_forces:
        raise ValueError(f"No ML forces named {list(names)} found; is the matching MLPotential applied?")

    ml_indices = {index for index, _ in ml_forces}
    copies, unscalable = scaled_copies(system, alchemical_atoms, mm_factor, lam, lambda_value, skip=ml_indices)
    for copy in copies:
        copy.setName(f"{modification.modification_name}: {copy.getName()}")  # keeps the suffix of a scaled copy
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
            terms.append(f"{mm_factor}*({'+'.join(mm_vars)})")
        cv.setEnergyFunction(" + ".join(terms))
        cv.setName(modification.modification_name)
        for index in sorted(ml_indices, reverse=True):
            system.removeForce(index)
        system.addForce(cv)
        logger.debug(f"{modification.modification_name} CustomCVForce: {cv.getEnergyFunction()}")
    where = "in a CustomCVForce" if ml_forces else "scaled elsewhere"
    logger.debug(f"{modification.modification_name}: {len(copies)} scaled MM forces, ML energy {where}")


def _restricted(force: _mm.Force, alchemical_atoms: List[int]) -> _mm.Force:
    """
    Return a copy of a bonded force with only its terms between alchemical atoms.

    Parameters
    ----------
    force : openmm.Force
        The bonded force. It is not changed.
    alchemical_atoms : list of int
        The indices of the alchemical atoms.

    Returns
    -------
    openmm.Force
        The copy, with the terms that are not between alchemical atoms set to zero.
    """
    force = deepcopy(force)
    IntraMolecularBondedRemovalModification._remove_bonded_interactions(force, alchemical_atoms, False)
    return force


# MM terms between ML atoms scaled by (1 - lambda) in their own expression. A CustomCVForce runs its
# forces in an inner Context at each step, which costs as much as the ML model on a GPU; a custom
# bonded force with the factor in its expression costs almost nothing.

# The name of each scaled copy ends with this, so that IntraMolecularBondedRemoval leaves it alone
SCALED_SUFFIX = " (scaled by lambda)"

# Bonded force type -> (term kind, number of atoms per term, energy, per-term parameters)
_STANDARD = {
    _mm.HarmonicBondForce: ("Bond", 2, "0.5*k*(r-r0)^2", ("r0", "k")),
    _mm.HarmonicAngleForce: ("Angle", 3, "0.5*k*(theta-theta0)^2", ("theta0", "k")),
    _mm.PeriodicTorsionForce: ("Torsion", 4, "k*(1+cos(n*theta-theta0))", ("n", "theta0", "k")),
    # OpenMM's RB torsions use psi = theta - 180 degrees
    _mm.RBTorsionForce: (
        "Torsion",
        4,
        "(c0+c1*cp+c2*cp^2+c3*cp^3+c4*cp^4+c5*cp^5); cp=cos(theta-pi); pi=3.141592653589793",
        ("c0", "c1", "c2", "c3", "c4", "c5"),
    ),
}
_CUSTOM = {_mm.CustomBondForce: ("Bond", 2), _mm.CustomAngleForce: ("Angle", 3), _mm.CustomTorsionForce: ("Torsion", 4)}


def is_scaled_copy(force: _mm.Force) -> bool:
    """
    Return whether ``force`` is a copy that MLInterpolation scales by (1 - lambda).

    Parameters
    ----------
    force : openmm.Force
        The force.

    Returns
    -------
    bool
        Whether its name ends with :data:`SCALED_SUFFIX`.
    """
    return bool(force.getName().endswith(SCALED_SUFFIX))


class NotScalable(Exception):
    """The force type has no scaled copy: it goes in a CustomCVForce instead."""


def scaled_copy(force: _mm.Force, atoms: Iterable[int], factor: str, parameter: str, value: float) -> Optional[_mm.Force]:
    """
    Return a force with the terms of ``force`` between ``atoms`` only, with energy ``factor * E``.

    Parameters
    ----------
    force : openmm.Force
        A bonded force: harmonic bonds or angles, periodic or RB torsions, or a custom bond, angle
        or torsion force.
    atoms : iterable of int
        The atoms: only terms with all their atoms here are copied.
    factor : str
        The scale factor, an expression of ``parameter`` such as ``"(1-lambda_interpolate)"``.
    parameter : str
        The global parameter in ``factor``.
    value : float
        Its default value.

    Returns
    -------
    openmm.Force or None
        The copy, or None if ``force`` has no such terms.

    Raises
    ------
    NotScalable
        If the force type has no scaled copy.
    """
    if type(force) in _STANDARD:
        kind, n_atoms, energy, names = _STANDARD[type(force)]
        copy = getattr(_mm, f"Custom{kind}Force")(f"{factor}*{energy}")
        custom = False
    elif type(force) in _CUSTOM:
        kind, n_atoms = _CUSTOM[type(force)]
        # "fesml_energy" holds the whole original expression, with its own definitions after ";"
        copy = type(force)(f"{factor}*fesml_energy; fesml_energy={force.getEnergyFunction()}")
        names = tuple(getattr(force, f"getPer{kind}ParameterName")(i) for i in range(getattr(force, f"getNumPer{kind}Parameters")()))
        custom = True
    else:
        raise NotScalable(type(force).__name__)
    for name in names:
        getattr(copy, f"addPer{kind}Parameter")(name)
    atom_set = set(atoms)
    for i in range(getattr(force, f"getNum{kind}s")()):
        term = getattr(force, f"get{kind}Parameters")(i)
        if all(atom in atom_set for atom in term[:n_atoms]):
            getattr(copy, f"add{kind}")(*term[:n_atoms], list(term[n_atoms] if custom else term[n_atoms:]))
    if getattr(copy, f"getNum{kind}s")() == 0:
        return None
    if custom:
        for i in range(force.getNumGlobalParameters()):
            if force.getGlobalParameterName(i) != parameter:
                copy.addGlobalParameter(force.getGlobalParameterName(i), force.getGlobalParameterDefaultValue(i))
        for i in range(force.getNumTabulatedFunctions() if hasattr(force, "getNumTabulatedFunctions") else 0):
            copy.addTabulatedFunction(force.getTabulatedFunctionName(i), deepcopy(force.getTabulatedFunction(i)))
    copy.addGlobalParameter(parameter, value)
    copy.setForceGroup(force.getForceGroup())
    if force.usesPeriodicBoundaryConditions():
        copy.setUsesPeriodicBoundaryConditions(True)
    return copy


def scaled_copies(
    system: _mm.System, atoms: List[int], factor: str, parameter: str, value: float, skip: Iterable[int] = ()
) -> Tuple[List[_mm.Force], List[int]]:
    """
    Return scaled copies of the bonded forces of ``system`` (see :func:`scaled_copy`).

    Parameters
    ----------
    system : openmm.System
        The System.
    atoms : list of int
        The atoms whose terms are copied.
    factor : str
        The scale factor, an expression of ``parameter``.
    parameter : str
        The global parameter in ``factor``.
    value : float
        Its default value.
    skip : iterable of int, optional
        Indices of forces to leave out.

    Returns
    -------
    copies : list of openmm.Force
        The copies, named after their force with :data:`SCALED_SUFFIX`.
    unscalable : list of int
        The indices of the bonded forces that have no scaled copy.
    """
    skip = set(skip)
    copies, unscalable = [], []
    for index, force in enumerate(system.getForces()):
        bonded = hasattr(force, "addBond") or hasattr(force, "addAngle") or hasattr(force, "addTorsion")
        if index in skip or not bonded:
            continue
        try:
            copy = scaled_copy(force, atoms, factor, parameter, value)
        except NotScalable:
            unscalable.append(index)
            continue
        if copy is not None:
            copy.setName(f"{force.getName()}{SCALED_SUFFIX}")
            copies.append(copy)
    return copies, unscalable
