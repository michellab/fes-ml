"""
Copies of bonded terms with their energy scaled by a global parameter, without a CustomCVForce.

A CustomCVForce evaluates its forces in an inner Context at every step, which costs as much as
the ML model on a GPU. A custom force with the factor in its expression costs almost nothing.
"""

from copy import deepcopy
from typing import Iterable, List, Optional

import openmm as _mm

# The name of each scaled copy ends with this, so that IntraMolecularBondedRemoval leaves it alone
SCALED_SUFFIX = " (scaled by lambda)"


def is_scaled_copy(force: _mm.Force) -> bool:
    return bool(force.getName().endswith(SCALED_SUFFIX))


class NotScalable(Exception):
    """The force type has no scaled copy: put it in a CustomCVForce instead."""


def _inside(atoms: Iterable[int], atom_set: set) -> bool:
    return all(atom in atom_set for atom in atoms)


def scaled_copy(force: _mm.Force, atoms: Iterable[int], factor: str, parameter: str, value: float) -> Optional[_mm.Force]:
    """
    A force with the terms of ``force`` between ``atoms`` only, with energy ``factor * E``.

    Parameters
    ----------
    force : openmm.Force
        A bonded force.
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
    atom_set = set(atoms)
    copy: _mm.Force
    if isinstance(force, _mm.HarmonicBondForce):
        copy = _mm.CustomBondForce(f"{factor}*0.5*k*(r-r0)^2")
        copy.addPerBondParameter("r0")
        copy.addPerBondParameter("k")
        copy.addGlobalParameter(parameter, value)
        for i in range(force.getNumBonds()):
            p1, p2, length, k = force.getBondParameters(i)
            if _inside((p1, p2), atom_set):
                copy.addBond(p1, p2, [length, k])
        count = copy.getNumBonds()
    elif isinstance(force, _mm.HarmonicAngleForce):
        copy = _mm.CustomAngleForce(f"{factor}*0.5*k*(theta-theta0)^2")
        copy.addPerAngleParameter("theta0")
        copy.addPerAngleParameter("k")
        copy.addGlobalParameter(parameter, value)
        for i in range(force.getNumAngles()):
            p1, p2, p3, angle, k = force.getAngleParameters(i)
            if _inside((p1, p2, p3), atom_set):
                copy.addAngle(p1, p2, p3, [angle, k])
        count = copy.getNumAngles()
    elif isinstance(force, _mm.PeriodicTorsionForce):
        copy = _mm.CustomTorsionForce(f"{factor}*k*(1+cos(n*theta-theta0))")
        for name in ("n", "theta0", "k"):
            copy.addPerTorsionParameter(name)
        copy.addGlobalParameter(parameter, value)
        for i in range(force.getNumTorsions()):
            p1, p2, p3, p4, periodicity, phase, k = force.getTorsionParameters(i)
            if _inside((p1, p2, p3, p4), atom_set):
                copy.addTorsion(p1, p2, p3, p4, [periodicity, phase, k])
        count = copy.getNumTorsions()
    elif isinstance(force, _mm.RBTorsionForce):
        # OpenMM's RB torsions use psi = theta - 180 degrees
        copy = _mm.CustomTorsionForce(f"{factor}*(c0+c1*cp+c2*cp^2+c3*cp^3+c4*cp^4+c5*cp^5); cp=cos(theta-pi); pi=3.141592653589793")
        for name in ("c0", "c1", "c2", "c3", "c4", "c5"):
            copy.addPerTorsionParameter(name)
        copy.addGlobalParameter(parameter, value)
        for i in range(force.getNumTorsions()):
            p1, p2, p3, p4, *c = force.getTorsionParameters(i)
            if _inside((p1, p2, p3, p4), atom_set):
                copy.addTorsion(p1, p2, p3, p4, list(c))
        count = copy.getNumTorsions()
    elif isinstance(force, (_mm.CustomBondForce, _mm.CustomAngleForce, _mm.CustomTorsionForce)):
        copy = _scaled_custom(force, atom_set, factor, parameter, value)
        count = _num_terms(copy)
    else:
        raise NotScalable(type(force).__name__)
    if count == 0:
        return None
    copy.setForceGroup(force.getForceGroup())
    if hasattr(force, "usesPeriodicBoundaryConditions") and force.usesPeriodicBoundaryConditions():
        copy.setUsesPeriodicBoundaryConditions(True)
    return copy


def _scaled_custom(force: _mm.Force, atom_set: set, factor: str, parameter: str, value: float) -> _mm.Force:
    # "fesml_energy" holds the whole original expression, with its own definitions after ";"
    expression = f"{factor}*fesml_energy; fesml_energy={force.getEnergyFunction()}"
    if isinstance(force, _mm.CustomBondForce):
        copy = _mm.CustomBondForce(expression)
        names = [force.getPerBondParameterName(i) for i in range(force.getNumPerBondParameters())]
        for name in names:
            copy.addPerBondParameter(name)
        for i in range(force.getNumBonds()):
            p1, p2, params = force.getBondParameters(i)
            if _inside((p1, p2), atom_set):
                copy.addBond(p1, p2, params)
    elif isinstance(force, _mm.CustomAngleForce):
        copy = _mm.CustomAngleForce(expression)
        for i in range(force.getNumPerAngleParameters()):
            copy.addPerAngleParameter(force.getPerAngleParameterName(i))
        for i in range(force.getNumAngles()):
            p1, p2, p3, params = force.getAngleParameters(i)
            if _inside((p1, p2, p3), atom_set):
                copy.addAngle(p1, p2, p3, params)
    else:
        copy = _mm.CustomTorsionForce(expression)
        for i in range(force.getNumPerTorsionParameters()):
            copy.addPerTorsionParameter(force.getPerTorsionParameterName(i))
        for i in range(force.getNumTorsions()):
            p1, p2, p3, p4, params = force.getTorsionParameters(i)
            if _inside((p1, p2, p3, p4), atom_set):
                copy.addTorsion(p1, p2, p3, p4, params)
    for i in range(force.getNumGlobalParameters()):
        name = force.getGlobalParameterName(i)
        if name != parameter:
            copy.addGlobalParameter(name, force.getGlobalParameterDefaultValue(i))
    copy.addGlobalParameter(parameter, value)
    for i in range(force.getNumTabulatedFunctions() if hasattr(force, "getNumTabulatedFunctions") else 0):
        copy.addTabulatedFunction(force.getTabulatedFunctionName(i), deepcopy(force.getTabulatedFunction(i)))
    return copy


def _num_terms(force: _mm.Force) -> int:
    for name in ("getNumBonds", "getNumAngles", "getNumTorsions"):
        if hasattr(force, name):
            return int(getattr(force, name)())
    return 0


def is_bonded(force: _mm.Force) -> bool:
    return hasattr(force, "addBond") or hasattr(force, "addAngle") or hasattr(force, "addTorsion")


def scaled_copies(system: _mm.System, atoms: List[int], factor: str, parameter: str, value: float, skip: Iterable[int] = ()):
    """
    Scaled copies of the bonded forces of ``system`` (see :func:`scaled_copy`).

    Returns the copies, and the indices of the bonded forces that have no scaled copy.
    """
    skip = set(skip)
    copies, unscalable = [], []
    for index, force in enumerate(system.getForces()):
        if index in skip or not is_bonded(force):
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
