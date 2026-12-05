"""Helpers for integration tests: build states with fes-ml and base systems with Sire alone."""

from copy import deepcopy

import openmm as mm


def alchemical_state(top, crd, groups, dynamics_kwargs, strategy_name="sire", **kwargs):
    """Build a single alchemical state of the alchemical groups with fes-ml (the code under test)."""
    from fes_ml import FES

    fes = FES(restart=False)
    states = fes.create_alchemical_states(
        groups=groups,
        strategy_name=strategy_name,
        top_file=top,
        crd_file=crd,
        dynamics_kwargs=deepcopy(dynamics_kwargs),
        minimise_iterations=0,
        **kwargs,
    )
    assert len(states) == 1
    return states[0]


def sire_base_system(top, crd, dynamics_kwargs) -> mm.System:
    """The unmodified OpenMM System that Sire builds for these settings (no fes-ml involved)."""
    import sire as sr

    mols = sr.load(top, crd, show_warnings=False)
    dynamics = mols.dynamics(**deepcopy(dynamics_kwargs))
    context = dynamics._d._omm_mols  # Sire's OpenMM context; same object fes-ml starts from
    return mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(context.getSystem()))


class Builder:
    """
    Builds alchemical states with one strategy, and the plain MM System they start from.

    The settings are the same for both strategies: PME with a 10 A cutoff (no cutoff in the gas
    phase), no constraints and no dispersion correction.
    """

    def __init__(self, strategy, platform):
        self.strategy, self.platform = strategy, platform

    def _sire_dynamics(self, gas):
        from .conftest import DYNAMICS_PME

        dynamics = {**DYNAMICS_PME, "platform": self.platform}
        if gas:
            dynamics["cutoff_type"] = "no_cutoff"
            dynamics.pop("cutoff")
        return dynamics

    def states(self, top, crd, groups, gas=False, **kwargs):
        """All the windows of the groups."""
        from fes_ml import FES

        if self.strategy == "sire":
            arguments = {"top_file": top, "crd_file": crd, "dynamics_kwargs": self._sire_dynamics(gas), "minimise_iterations": 0}
        else:
            import openmm.unit as unit

            arguments = {
                "topology_file": top,
                "coordinates_file": crd,
                "nonbonded_method": "none" if gas else "pme",
                "cutoff": 1.0 * unit.nanometer,
                "constraints": "none",
                "dispersion_correction": False,
                "platform": self.platform,
            }
        return FES(restart=False).create_alchemical_states(groups=groups, strategy_name=self.strategy, **arguments, **kwargs)

    def state(self, top, crd, groups, gas=False, **kwargs):
        """The single window of the groups."""
        states = self.states(top, crd, groups, gas, **kwargs)
        assert len(states) == 1
        return states[0]

    def base(self, top, crd, gas=False) -> mm.System:
        """The unmodified MM System of the strategy (built without fes-ml)."""
        if self.strategy == "sire":
            return sire_base_system(top, crd, self._sire_dynamics(gas))
        import openmm.app as app
        import openmm.unit as unit

        prmtop, inpcrd = app.AmberPrmtopFile(top), app.AmberInpcrdFile(crd)
        options = {"nonbondedMethod": app.NoCutoff} if gas else {"nonbondedMethod": app.PME, "nonbondedCutoff": 1.0 * unit.nanometer}
        system = prmtop.createSystem(constraints=None, rigidWater=False, **options)
        for force in system.getForces():
            if isinstance(force, mm.NonbondedForce):
                force.setUseDispersionCorrection(False)
        if inpcrd.boxVectors is not None:
            system.setDefaultPeriodicBoxVectors(*inpcrd.boxVectors)
        return system
