"""Module for classes related to modifications of the intramolecular terms and their factories."""

import logging
from typing import Any, Callable, List, Sequence, Tuple

import openmm as _mm
import openmm.unit as _unit

from .base_modification import BaseModification, Phase, nonbonded_force

logger = logging.getLogger(__name__)


def is_bonded(force: _mm.Force) -> bool:
    """
    Return True if the force has bonded terms: bonds, angles or torsions.

    Parameters
    ----------
    force : openmm.Force
        The force.

    Returns
    -------
    bool
        True for bond, angle and torsion forces, standard or custom.
    """
    return hasattr(force, "addBond") or hasattr(force, "addAngle") or hasattr(force, "addTorsion")


class IntraMolecularNonBondedExceptionsModification(BaseModification):
    """Class to add zeroed exceptions between alchemical atoms."""

    NAME = "IntraMolecularNonBondedExceptions"
    phase = Phase.CLEANUP

    def apply(self, system: _mm.System, alchemical_atoms: List[int], *args: Any, **kwargs: Any) -> _mm.System:
        """
        Add exceptions to the NonbondedForce and CustomNonbondedForces.

        Prevents the alchemical atoms from interacting as these interactions
        are already taken into account by the CustomBondForce.

        Parameters
        ----------
        system : openmm.System
            The System to modify.
        alchemical_atoms : list of int
            The indices of the alchemical atoms.
        *args : Any
            Not used.
        **kwargs : Any
            Not used.

        Returns
        -------
        system : openmm.System
            The modified System.
        """
        atom_list = list(alchemical_atoms)
        for force in system.getForces():
            if isinstance(force, _mm.NonbondedForce):
                for i in range(len(atom_list)):
                    for j in range(i):
                        force.addException(atom_list[i], atom_list[j], 0, 1, 0, True)
            elif isinstance(force, _mm.CustomNonbondedForce):
                existing = set(tuple(force.getExclusionParticles(i)) for i in range(force.getNumExclusions()))
                for i in range(len(atom_list)):
                    a1 = atom_list[i]
                    for j in range(i):
                        a2 = atom_list[j]
                        if (a1, a2) not in existing and (a2, a1) not in existing:
                            force.addExclusion(a1, a2)
        return system


class IntraMolecularNonBondedForcesModification(BaseModification):
    """Class to add intramolecular nonbonded forces as a CustomBondForce."""

    NAME = "IntraMolecularNonBondedForces"
    phase = Phase.PREPARE

    def apply(self, system: _mm.System, alchemical_atoms: List[int], *args: Any, **kwargs: Any) -> _mm.System:
        """
        Add the nonbonded interactions between the alchemical atoms as a CustomBondForce.

        The copy has the energy that the NonbondedForce gives these pairs. Exceptions (such as 1-4
        pairs) have plain Coulomb and Lennard-Jones terms, with no cutoff. Other pairs have the
        Lennard-Jones term only within the cutoff (with the switching function, if the force uses
        one), and, with a cutoff but no Ewald sum, the reaction-field Coulomb term within the
        cutoff. With PME or Ewald, their Coulomb term is the plain one, as the Ewald sum gives for
        a pair closer than half the box.

        Parameters
        ----------
        system : openmm.System
            The System to modify.
        alchemical_atoms : list of int
            The indices of the alchemical atoms.
        *args : Any
            Not used.
        **kwargs : Any
            Not used.

        Returns
        -------
        system : openmm.System
            The modified System.
        """
        nb_force = nonbonded_force(system, "IntraMolecularNonBondedForces")
        internal_nonbonded = _mm.CustomBondForce(self._energy_expression(nb_force))
        for name in ("chargeProd", "sigma", "epsilon", "exception"):
            internal_nonbonded.addPerBondParameter(name)

        parameters = [nb_force.getParticleParameters(i) for i in range(system.getNumParticles())]
        exceptions = {}
        for i in range(nb_force.getNumExceptions()):
            p1, p2, charge_prod, sigma, epsilon = nb_force.getExceptionParameters(i)
            exceptions[(min(p1, p2), max(p1, p2))] = (charge_prod, sigma, epsilon)
        atoms = list(alchemical_atoms)
        for a, p1 in enumerate(atoms):
            for p2 in atoms[:a]:
                pair = (min(p1, p2), max(p1, p2))
                if pair in exceptions:
                    charge_prod, sigma, epsilon = exceptions[pair]
                    exception = 1.0
                else:
                    (q1, s1, e1), (q2, s2, e2) = parameters[p1], parameters[p2]
                    charge_prod, sigma, epsilon = q1 * q2, 0.5 * (s1 + s2), _unit.sqrt(e1 * e2)
                    exception = 0.0
                if charge_prod._value != 0 or epsilon._value != 0:
                    internal_nonbonded.addBond(p1, p2, [charge_prod, sigma, epsilon, exception])

        system.addForce(internal_nonbonded)

        return system

    @staticmethod
    def _energy_expression(nb_force: _mm.NonbondedForce) -> str:
        """
        Return the energy of a pair as the NonbondedForce computes it.

        Parameters
        ----------
        nb_force : openmm.NonbondedForce
            The force whose rules are copied.

        Returns
        -------
        str
            The energy, with the per-bond parameters ``chargeProd``, ``sigma``, ``epsilon`` and
            ``exception`` (1 for an exception, 0 for another pair).
        """
        coulomb = "138.9354558466661*chargeProd/r"
        lennard_jones = "4*epsilon*((sigma/r)^12-(sigma/r)^6)"
        method = nb_force.getNonbondedMethod()
        if method == _mm.NonbondedForce.NoCutoff:
            return f"{coulomb} + {lennard_jones}"

        cutoff = nb_force.getCutoffDistance().value_in_unit(_unit.nanometer)
        within = f"step({cutoff!r} - r)"
        switch = "1"
        if nb_force.getUseSwitchingFunction():
            start = nb_force.getSwitchingDistance().value_in_unit(_unit.nanometer)
            switch = f"select(step(r - {start!r}), 1 - 6*x^5 + 15*x^4 - 10*x^3, 1); x = (r - {start!r})/{cutoff - start!r}"
        definitions = [f"lj = {lennard_jones}", f"switch = {switch}"]
        if method in (_mm.NonbondedForce.CutoffNonPeriodic, _mm.NonbondedForce.CutoffPeriodic):
            # Reaction field, as in the OpenMM user guide: exceptions do not get it
            dielectric = nb_force.getReactionFieldDielectric()
            krf = (dielectric - 1) / ((2 * dielectric + 1) * cutoff**3)
            crf = 3 * dielectric / ((2 * dielectric + 1) * cutoff)
            normal = f"{within}*(138.9354558466661*chargeProd*(1/r + {krf!r}*r^2 - {crf!r}) + switch*lj)"
        else:
            normal = f"138.9354558466661*chargeProd/r + {within}*switch*lj"
        return f"select(exception, {coulomb} + lj, {normal}); " + "; ".join(reversed(definitions))


class IntraMolecularBondedRemovalModification(BaseModification):
    """Class to remove bonded interactions (by zeroing them) between alchemical atoms."""

    NAME = "IntraMolecularBondedRemoval"
    phase = Phase.CLEANUP

    @staticmethod
    def _should_remove(term_atoms: tuple, atom_set: set, remove_in_set: bool) -> bool:
        """
        Determine if a bonded term should be removed based on the atoms it connects.

        Parameters
        ----------
        term_atoms: tuple
            The atoms that the term connects.
        atom_set: set
            The set of atoms to remove the bonded interactions between.
        remove_in_set: bool
            If True, any bonded term connecting atoms in the specified set is removed.  If False,
            any term that does *not* connect atoms in the specified set is removed

        Returns
        -------
        bool
            True if the term should be removed, False otherwise.
        """
        return all(a in atom_set for a in term_atoms) == remove_in_set

    _KEEP_PARAMETER = "fes_ml_keep"

    @staticmethod
    def _remove_custom_terms(force: _mm.Force, remove: Callable[[Sequence[int]], bool]) -> None:
        """
        Remove terms of a custom bonded force by multiplying its energy by a per-term 0/1 parameter.

        Zeroing the term's own parameters does not remove a general energy expression, so the
        expression becomes ``fes_ml_keep * (E)``. The force is only changed if a term is removed.

        Parameters
        ----------
        force : openmm.Force
            A CustomBondForce, CustomAngleForce, CustomTorsionForce or CustomCompoundBondForce.
        remove : callable
            Takes the atoms of a term and returns True if the term must be removed.
        """
        if isinstance(force, _mm.CustomCompoundBondForce):
            n_terms, get, set_, add = force.getNumBonds(), force.getBondParameters, force.setBondParameters, force.addPerBondParameter
            n_params, get_name = force.getNumPerBondParameters, force.getPerBondParameterName

            def split(term: Any) -> Tuple[List[Any], List[Any]]:
                """
                Split the parameters of a compound bond into its atoms and its per-bond parameters.

                Parameters
                ----------
                term : Any
                    The result of ``getBondParameters``: (atoms, parameters).

                Returns
                -------
                tuple of (list, list)
                    A list holding the list of atoms, and the list of parameters.
                """
                return [list(term[0])], list(term[1])
        else:
            if isinstance(force, _mm.CustomBondForce):
                n_terms, get, set_, add = force.getNumBonds(), force.getBondParameters, force.setBondParameters, force.addPerBondParameter
                n_params, get_name = force.getNumPerBondParameters, force.getPerBondParameterName
            elif isinstance(force, _mm.CustomAngleForce):
                n_terms, get, set_, add = force.getNumAngles(), force.getAngleParameters, force.setAngleParameters, force.addPerAngleParameter
                n_params, get_name = force.getNumPerAngleParameters, force.getPerAngleParameterName
            else:
                n_terms, get, set_ = force.getNumTorsions(), force.getTorsionParameters, force.setTorsionParameters
                add, n_params, get_name = force.addPerTorsionParameter, force.getNumPerTorsionParameters, force.getPerTorsionParameterName

            def split(term: Any) -> Tuple[List[Any], List[Any]]:
                """
                Split the parameters of a bond, angle or torsion into its atoms and its per-term parameters.

                Parameters
                ----------
                term : Any
                    The result of the ``get...Parameters`` method: the atoms, then the parameters.

                Returns
                -------
                tuple of (list, list)
                    The atoms, and the list of parameters.
                """
                return list(term[:-1]), list(term[-1])

        terms = [split(get(i)) for i in range(n_terms)]
        to_remove = [remove(atoms[0] if isinstance(force, _mm.CustomCompoundBondForce) else atoms) for atoms, _ in terms]
        if not any(to_remove):
            return

        names = [get_name(j) for j in range(n_params())]
        keep_name = IntraMolecularBondedRemovalModification._KEEP_PARAMETER
        if keep_name in names:
            keep_index = names.index(keep_name)
        else:
            main, _, definitions = force.getEnergyFunction().partition(";")
            force.setEnergyFunction(f"{keep_name}*({main})" + (f";{definitions}" if definitions else ""))
            add(keep_name)
            keep_index = len(names)
            terms = [(atoms, params + [1.0]) for atoms, params in terms]

        for i, ((atoms, params), drop) in enumerate(zip(terms, to_remove)):
            if drop:
                params[keep_index] = 0.0
            set_(i, *atoms, params)

    @staticmethod
    def _remove_bonded_interactions(force: _mm.Force, alchemical_atoms: List[int], remove_in_set: bool) -> _mm.Force:
        """
        Remove all bonded interactions between atoms in a particular set.

        Parameters
        ----------
        force: _mm.Force
            The force to remove the bonded interactions from.
        alchemical_atoms: List[int]
            The indices of the alchemical atoms.
        remove_in_set: bool
            If True, any bonded term connecting atoms in the specified set is removed.  If False,
            any term that does *not* connect atoms in the specified set is removed

        Returns
        -------
        openmm.Force
            The same force, changed in place.

        Raises
        ------
        NotImplementedError
            If the force has bonded terms of a type that is not supported.
        """
        atom_set = set(alchemical_atoms)

        def remove(atoms: Sequence[int]) -> bool:
            """
            Return True if the term between ``atoms`` must be removed.

            Parameters
            ----------
            atoms : sequence of int
                The atoms of the term.

            Returns
            -------
            bool
                True if the term must be removed.
            """
            return IntraMolecularBondedRemovalModification._should_remove(tuple(atoms), atom_set, remove_in_set)

        if isinstance(force, _mm.HarmonicBondForce):
            for i in range(force.getNumBonds()):
                p1, p2, length, k = force.getBondParameters(i)
                if remove((p1, p2)):
                    force.setBondParameters(i, p1, p2, length, 0)
        elif isinstance(force, _mm.HarmonicAngleForce):
            for i in range(force.getNumAngles()):
                p1, p2, p3, angle, k = force.getAngleParameters(i)
                if remove((p1, p2, p3)):
                    force.setAngleParameters(i, p1, p2, p3, angle, 0)
        elif isinstance(force, _mm.PeriodicTorsionForce):
            for i in range(force.getNumTorsions()):
                p1, p2, p3, p4, periodicity, phase, k = force.getTorsionParameters(i)
                if remove((p1, p2, p3, p4)):
                    force.setTorsionParameters(i, p1, p2, p3, p4, periodicity, phase, 0)
        elif isinstance(force, _mm.RBTorsionForce):
            for i in range(force.getNumTorsions()):
                p1, p2, p3, p4, *_ = force.getTorsionParameters(i)
                if remove((p1, p2, p3, p4)):
                    force.setTorsionParameters(i, p1, p2, p3, p4, 0, 0, 0, 0, 0, 0)
        elif isinstance(force, _mm.CMAPTorsionForce):
            zero_maps = {}
            for i in range(force.getNumTorsions()):
                map_index, *atoms = force.getTorsionParameters(i)
                if remove(atoms):
                    size = force.getMapParameters(map_index)[0]
                    if size not in zero_maps:
                        zero_maps[size] = force.addMap(size, [0.0] * size * size)
                    force.setTorsionParameters(i, zero_maps[size], *atoms)
        elif isinstance(force, (_mm.CustomBondForce, _mm.CustomAngleForce, _mm.CustomTorsionForce, _mm.CustomCompoundBondForce)):
            IntraMolecularBondedRemovalModification._remove_custom_terms(force, remove)
        elif is_bonded(force):
            raise NotImplementedError(f"Removing bonded terms from a {type(force).__name__} ('{force.getName()}') is not supported.")

        return force

    def apply(
        self,
        system: _mm.System,
        alchemical_atoms: List[int],
        remove_in_set: bool = True,
        remove_constraints: bool = True,
        *args: Any,
        **kwargs: Any,
    ) -> _mm.System:
        """
        Remove all bonded interactions between atoms in a particular set.

        Parameters
        ----------
        system: System
            The system to remove the bonded interactions from.
        alchemical_atoms: List[int]
            The indices of the alchemical atoms.
        remove_in_set: bool
            If True, any bonded term connecting atoms in the specified set is removed.  If False,
            any term that does *not* connect atoms in the specified set is removed
        remove_constraints: bool
            If True, remove constraints between pairs of atoms in the set
        *args : Any
            Not used.
        **kwargs : Any
            Not used.

        Returns
        -------
        mm.System
            A new System with the specified interactions removed.
        """
        from .ml_interpolation import is_scaled_copy

        # Remove bonded interactions between atoms in the set, but not from the copies that
        # MLInterpolation scales by (1 - lambda): they are the MM terms it keeps
        for force in system.getForces():
            if not is_scaled_copy(force):
                IntraMolecularBondedRemovalModification._remove_bonded_interactions(force, alchemical_atoms, remove_in_set)

        if remove_constraints:
            for i in range(system.getNumConstraints(), 0, -1):
                p1, p2, length = system.getConstraintParameters(i - 1)
                if IntraMolecularBondedRemovalModification._should_remove((p1, p2), set(alchemical_atoms), remove_in_set):
                    system.removeConstraint(i - 1)

        return system
