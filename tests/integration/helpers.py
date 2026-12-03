"""Helpers for integration tests: build states with fes-ml and base systems with Sire alone."""

from copy import deepcopy

import openmm as mm


def alchemical_state(top, crd, alchemical_atoms, lambda_schedule, dynamics_kwargs, strategy_name="sire", **kwargs):
    """Build a single alchemical state with fes-ml (the code under test)."""
    from fes_ml import FES

    fes = FES(restart=False)
    states = fes.create_alchemical_states(
        strategy_name=strategy_name,
        top_file=top,
        crd_file=crd,
        alchemical_atoms=alchemical_atoms,
        lambda_schedule=lambda_schedule,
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


def sire_context_energy(top, crd, dynamics_kwargs) -> float:
    """Total potential energy (kJ/mol) as evaluated in Sire's own OpenMM context (no fes-ml involved)."""
    import openmm.unit as unit
    import sire as sr

    mols = sr.load(top, crd, show_warnings=False)
    context = mols.dynamics(**deepcopy(dynamics_kwargs))._d._omm_mols
    return context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
