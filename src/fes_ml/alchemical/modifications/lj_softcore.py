"""Module for the LJSoftCoreModification class."""

import logging
from typing import Any, Dict, List, Optional, Union

import openmm as _mm
import openmm.unit as _unit

from .base_modification import BaseModification, Phase, boundary_exceptions, copy_nonbonded_exclusions, nonbonded_force
from .intramolecular import IntraMolecularNonBondedExceptionsModification, IntraMolecularNonBondedForcesModification

logger = logging.getLogger(__name__)


class LJSoftCoreModification(BaseModification):
    """Class to add a softcore Lennard-Jones potential to the System."""

    NAME = "LJSoftCore"
    phase = Phase.PARAMETERS
    requires_lambda = True

    pre_dependencies: List[str] = [IntraMolecularNonBondedForcesModification.NAME]
    post_dependencies: List[str] = [IntraMolecularNonBondedExceptionsModification.NAME]

    def apply(
        self,
        system: _mm.System,
        alchemical_atoms: List[int],
        lambda_value: Union[float, int] = 1.0,
        include_repulsion: bool = True,
        include_attraction: bool = True,
        useSwitchingFunction: Optional[bool] = None,
        useLongRangeCorrection: Optional[bool] = None,
        *args: Any,
        **kwargs: Any,
    ) -> _mm.System:
        """
        Apply the LJ soft core modification to the system.

        Parameters
        ----------
        system : openmm.System
            The system to be modified.
        alchemical_atoms : list of int
            The indices of the alchemical atoms in the system.
        lambda_value : float
            The value of the alchemical state parameter.
        include_repulsion : bool, optional
            Whether to include the short-range repulsive term (r^-12 component).
            Default is True.
        include_attraction : bool, optional
            Whether to include the long-range attractive term (r^-6 component).
            Default is True.
        useSwitchingFunction : bool, optional
            Whether to use a switching function for the softcore LJ interactions.
            If None, the value from the original NonbondedForce will be used.
        useLongRangeCorrection : bool, optional
            Whether to use long-range dispersion correction for the softcore LJ interactions.
            If None, the value from the original NonbondedForce will be used.
        args : tuple
            Additional arguments to be passed to the modification.
        kwargs : dict
            Additional keyword arguments to be passed to the modification.

        Returns
        -------
        openmm.System
            The modified system.
        """
        nb_force = nonbonded_force(system, "LJSoftCore")
        self._check_vdw_layout(system, alchemical_atoms)

        if not include_repulsion and not include_attraction:
            raise ValueError("At least one of include_repulsion or include_attraction must be True.")
        options = (include_repulsion, include_attraction, useSwitchingFunction, useLongRangeCorrection)

        # Other LJSoftCore groups: their atoms are not part of this group's environment.
        # Pairs between two groups get lambda_a * lambda_b, like ChargeScaling gives for Coulomb.
        own_atoms = list(alchemical_atoms)
        other_groups = {}
        if self.alchemical_context is not None:
            other_groups = {g: m for g, m in self.alchemical_context.of_kind(self.NAME).items() if g != self.alchemical_group}
        other_atoms = {atom for m in other_groups.values() for atom in m.alchemical_atoms}
        environment = set(range(system.getNumParticles())) - set(own_atoms) - other_atoms

        # Read sigma and epsilon before this group's epsilon is zeroed in the NonbondedForce
        parameters = [nb_force.getParticleParameters(index)[1:] for index in range(system.getNumParticles())]
        # sigma = 0 (hydroxyl hydrogens of ff14SB, always with epsilon = 0) gives NaN in the long-range correction
        none = 0.0 * _unit.kilojoule_per_mole
        parameters = [(sigma if epsilon > none else 1.0 * _unit.angstrom, epsilon) for sigma, epsilon in parameters]

        own_parameter = str(self.lambda_parameter)
        soft_core_force = self._softcore_force(nb_force, {own_parameter: lambda_value}, *options)
        for sigma, epsilon in parameters:
            soft_core_force.addParticle([sigma, epsilon])
        soft_core_force.addInteractionGroup(own_atoms, environment)
        copy_nonbonded_exclusions(system, soft_core_force)
        soft_core_force.setName(self.modification_name)

        # Cross-group forces are made by whichever group of the pair is applied second
        own_set = set(own_atoms)
        for group, other in sorted(other_groups.items()):
            other_force = self._find_softcore_force(system, other.name)
            if other_force is None:
                continue
            other_parameter = str(self.lambda_parameter_for(group))
            if other_force.getEnergyFunction() != self._energy_expression(other_parameter, include_repulsion, include_attraction):
                raise ValueError(
                    f"'{self.modification_name}' and '{other.name}' use different softcore options; "
                    "interactions between LJSoftCore groups need the same options."
                )
            cross_force = self._softcore_force(nb_force, {own_parameter: lambda_value, other_parameter: float(other.lambda_value)}, *options)  # type: ignore[arg-type]
            for index, (sigma, epsilon) in enumerate(parameters):
                if index in own_set:
                    cross_force.addParticle([sigma, epsilon])
                else:
                    cross_force.addParticle(list(other_force.getParticleParameters(index)))
            cross_force.addInteractionGroup(own_atoms, other.alchemical_atoms)
            copy_nonbonded_exclusions(system, cross_force)
            first, second = sorted([self.alchemical_group, group])
            cross_force.setName(f"{self.NAME}Cross:{first}+{second}")
            system.addForce(cross_force)

        # Exceptions with one atom in the group (1-4 pairs when the group is part of a molecule)
        # scale linearly: bonded atoms never overlap, so they need no soft core
        for index, p1, p2, charge_prod, sigma, epsilon in boundary_exceptions(
            nb_force, own_atoms, sorted(other_atoms), "epsilon", self.modification_name
        ):
            if own_parameter not in [nb_force.getGlobalParameterName(i) for i in range(nb_force.getNumGlobalParameters())]:
                nb_force.addGlobalParameter(own_parameter, float(lambda_value))
            nb_force.setExceptionParameters(index, p1, p2, charge_prod, sigma, 0.0)
            nb_force.addExceptionParameterOffset(own_parameter, index, 0.0, 0.0, epsilon)

        # Remove the LJ 12-6 interaction of this group from the NonbondedForce: epsilon exactly 0, not a small value
        for index in own_atoms:
            charge, sigma, _ = nb_force.getParticleParameters(index)
            nb_force.setParticleParameters(index, charge, sigma, 0.0)

        system.addForce(soft_core_force)

        return system

    LAMBDA_PARAMETER = "lambda_sterics"

    @classmethod
    def _check_vdw_layout(cls, system: _mm.System, alchemical_atoms: List[int]) -> None:
        """
        Refuse a System whose vdW interactions of the alchemical atoms are not all in the NonbondedForce.

        LJSoftCore turns off the LJ terms of the NonbondedForce only. Force fields with other vdW
        forms (OpenFF's non-LJ potentials, CHARMM's NBFIX) put them in a CustomNonbondedForce,
        whose interactions would stay on without an error.

        Parameters
        ----------
        system : openmm.System
            The System.
        alchemical_atoms : list of int
            The indices of the alchemical atoms.

        Raises
        ------
        ValueError
            If a CustomNonbondedForce that fes-ml did not add acts on the alchemical atoms.
        """
        atoms = set(alchemical_atoms)
        for force in system.getForces():
            if not isinstance(force, _mm.CustomNonbondedForce) or force.getName().startswith(cls.NAME):
                continue
            groups = [force.getInteractionGroupParameters(i) for i in range(force.getNumInteractionGroups())]
            if groups and not any(atoms & set(set1) or atoms & set(set2) for set1, set2 in groups):
                continue
            raise ValueError(
                f"The CustomNonbondedForce '{force.getName()}' ({force.getEnergyFunction()[:80]}) acts on the alchemical atoms. "
                "LJSoftCore only decouples the LJ terms of the NonbondedForce, so it cannot decouple this force field."
            )

    @staticmethod
    def _find_softcore_force(system: _mm.System, name: str) -> Optional[_mm.CustomNonbondedForce]:
        """
        Return the CustomNonbondedForce called ``name``, if the system has one.

        Parameters
        ----------
        system : openmm.System
            The system to search.
        name : str
            The name of the force.

        Returns
        -------
        openmm.CustomNonbondedForce or None
            The first CustomNonbondedForce with that name, or None.
        """
        for force in system.getForces():
            if isinstance(force, _mm.CustomNonbondedForce) and force.getName() == name:
                return force
        return None

    @staticmethod
    def _energy_expression(lambda_value: str, include_repulsion: bool, include_attraction: bool) -> str:
        """
        Return the softcore LJ energy expression; ``lambda_value`` is a global parameter name or a product of them.

        Parameters
        ----------
        lambda_value : str
            The lambda in the expression: a global parameter name, or a product of them in brackets.
        include_repulsion : bool
            Include the repulsive (x^2) term.
        include_attraction : bool
            Include the attractive (x) term. Without the repulsion, it is damped with a
            Tang-Toennies function.

        Returns
        -------
        str
            The energy expression for a CustomNonbondedForce.
        """
        # Standard LJ: 4*epsilon*(x^2 - x) where x = (sigma/r)^6
        # Softcore LJ: 4*epsilon*(x_soft^2 - x_soft) where x_soft = (sigma/reff)^6
        terms = []
        if include_repulsion:
            terms.append(f"{lambda_value}*4*epsilon*x*x")
        if include_attraction:
            terms.append(f"-{lambda_value}*4*epsilon*x*fdamp")

        expr = (
            f"{' + '.join(terms)}; "
            "x=(sigma/reff)^6; "
            f"reff=sigma*(0.5*(1.0-{lambda_value})+(r/sigma)^6)^(1/6); "
            "sigma=0.5*(sigma1+sigma2); "
            "epsilon=sqrt(epsilon1*epsilon2); "
        )
        if include_attraction and not include_repulsion:
            expr += (
                # Tang-Toennies f6(b*r) expansion, truncated to 6th order
                "fdamp=1.0 - exp(-xdamp)*(1.0 + xdamp + 0.5*xdamp^2 + "
                "(1.0/6.0)*xdamp^3 + (1.0/24.0)*xdamp^4 + "
                "(1.0/120.0)*xdamp^5 + (1.0/720.0)*xdamp^6);"
                "xdamp=bdamp*r; "
                "bdamp=1/0.021; "
            )
        else:
            expr += "fdamp=1.0;"
        return expr

    def _softcore_force(
        self,
        nb_force: _mm.NonbondedForce,
        parameters: Dict[str, float],
        include_repulsion: bool,
        include_attraction: bool,
        useSwitchingFunction: Optional[bool],
        useLongRangeCorrection: Optional[bool],
    ) -> _mm.CustomNonbondedForce:
        """
        Return a softcore CustomNonbondedForce with the NonbondedForce's cutoff settings and no particles yet.

        ``parameters`` maps global parameter names to their values; the force's lambda is their product.

        Parameters
        ----------
        nb_force : openmm.NonbondedForce
            The NonbondedForce whose cutoff settings are copied. Ewald and PME become CutoffPeriodic.
        parameters : dict of str to float
            The global parameters of the force and their values.
        include_repulsion : bool
            Include the repulsive term.
        include_attraction : bool
            Include the attractive term.
        useSwitchingFunction : bool or None
            Use a switching function. None takes the setting of ``nb_force``.
        useLongRangeCorrection : bool or None
            Use the long-range correction. None takes the dispersion correction setting of ``nb_force``.

        Returns
        -------
        openmm.CustomNonbondedForce
            The new force, with the per-particle parameters ``sigma`` and ``epsilon`` but no particles.
        """
        lambda_expression = "*".join(sorted(parameters)) if len(parameters) == 1 else "(" + "*".join(sorted(parameters)) + ")"
        expr = self._energy_expression(lambda_expression, include_repulsion, include_attraction)
        logger.debug(f"Softcore LJ expression: {expr}")

        soft_core_force = _mm.CustomNonbondedForce(expr)

        method = nb_force.getNonbondedMethod()
        if method == _mm.NonbondedForce.LJPME:
            raise ValueError("LJSoftCore does not support LJPME: use PME, with a cutoff for the Lennard-Jones interactions.")
        if method in (_mm.NonbondedForce.Ewald, _mm.NonbondedForce.PME):
            # Ewald and PME only change the electrostatics: Lennard-Jones has a periodic cutoff
            soft_core_force.setNonbondedMethod(_mm.CustomNonbondedForce.CutoffPeriodic)
        else:
            soft_core_force.setNonbondedMethod(method)

        soft_core_force.setCutoffDistance(nb_force.getCutoffDistance())
        soft_core_force.setUseSwitchingFunction(nb_force.getUseSwitchingFunction() if useSwitchingFunction is None else useSwitchingFunction)
        soft_core_force.setSwitchingDistance(nb_force.getSwitchingDistance())

        # Lambda is a global parameter, so the energy depends on r even at lambda = 0 (where the correction is 0)
        soft_core_force.setUseLongRangeCorrection(
            nb_force.getUseDispersionCorrection() if useLongRangeCorrection is None else useLongRangeCorrection
        )
        for name, value in sorted(parameters.items()):
            soft_core_force.addGlobalParameter(name, float(value))

        # https://github.com/openmm/openmm/issues/1877
        soft_core_force.addPerParticleParameter("sigma")
        soft_core_force.addPerParticleParameter("epsilon")
        return soft_core_force
