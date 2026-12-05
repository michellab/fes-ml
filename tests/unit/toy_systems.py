"""Small OpenMM systems with closed-form energies, used as independent references."""

from typing import List, Tuple

import numpy as np
import openmm as mm
import openmm.unit as unit


def harmonic_pair(k: float, r0: float = 0.1, name: str = "HarmonicBondForce") -> mm.System:
    """Two particles joined by one harmonic bond: E = 0.5 * k * (r - r0)^2 (kJ/mol, nm)."""
    system = mm.System()
    system.addParticle(12.0)
    system.addParticle(12.0)
    bond = mm.HarmonicBondForce()
    bond.addBond(0, 1, r0, k)
    bond.setName(name)
    system.addForce(bond)
    return system


def harmonic_pair_energy(k: float, r: float, r0: float = 0.1) -> float:
    """Closed-form energy of ``harmonic_pair`` at separation ``r``."""
    return 0.5 * k * (r - r0) ** 2


def pair_positions(r: float) -> List[mm.Vec3]:
    """Positions of two particles separated by ``r`` nm along x."""
    return [mm.Vec3(0.0, 0.0, 0.0), mm.Vec3(r, 0.0, 0.0)] * unit.nanometer


def make_context(system: mm.System, platform: mm.Platform, positions, temperature: float = 300.0) -> Tuple[mm.Context, mm.Integrator]:
    """Create a context with a seeded Langevin integrator."""
    integrator = mm.LangevinMiddleIntegrator(temperature * unit.kelvin, 1.0 / unit.picosecond, 0.001 * unit.picoseconds)
    integrator.setRandomNumberSeed(2026)
    context = mm.Context(system, integrator, platform)
    context.setPositions(positions)
    context.setVelocitiesToTemperature(temperature * unit.kelvin, 2026)
    return context, integrator


def kT(temperature: float) -> float:
    """k_B T in kJ/mol."""
    return float((unit.MOLAR_GAS_CONSTANT_R * temperature * unit.kelvin).value_in_unit(unit.kilojoule_per_mole))


def distance(positions) -> float:
    """Distance between the first two particles, in nm."""
    xyz = np.asarray(positions.value_in_unit(unit.nanometer))
    return float(np.linalg.norm(xyz[1] - xyz[0]))


def toy_alchemical_state(system: mm.System, platform: mm.Platform, positions, modifications=None, temperature: float = 300.0, integrator=None):
    """Wrap a toy system in an AlchemicalState without going through any fes-ml strategy (default: a seeded Langevin integrator)."""
    import openmm.app as app

    from fes_ml.alchemical import AlchemicalState

    topology = app.Topology()
    chain = topology.addChain()
    residue = topology.addResidue("TOY", chain)
    for i in range(system.getNumParticles()):
        topology.addAtom(f"C{i}", app.element.carbon, residue)

    if integrator is None:
        integrator = mm.LangevinMiddleIntegrator(temperature * unit.kelvin, 1.0 / unit.picosecond, 0.001 * unit.picoseconds)
        integrator.setRandomNumberSeed(2026)
    simulation = app.Simulation(topology, system, integrator, platform)
    simulation.context.setPositions(positions)
    simulation.context.setVelocitiesToTemperature(temperature * unit.kelvin, 2026)
    return AlchemicalState(
        system=system,
        integrator=integrator,
        context=simulation.context,
        simulation=simulation,
        topology=topology,
        modifications=modifications or {},
    )
