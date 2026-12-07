"""
Unit tests for Boresch restraints (fes_ml.alchemical.modifications.boresch_restraint).

References: the restraint energy is written out here with NumPy from the six coordinates; the
standard-state correction is checked against the configurational integral of the restraint,
computed by numerical quadrature (one integral per coordinate, in spherical coordinates), not
against the formula it uses.
"""

import math

import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as unit
import pytest
from scipy import integrate

from fes_ml.alchemical.modifications.boresch_restraint import BoreschRestraintModification

KT_300 = 8.314462618e-3 * 300.0
RNG = np.random.default_rng(7)
# Receptor P3, P2, P1 then ligand L1, L2, L3 (atoms 0-5), in nm
REFERENCE = np.array([[0.0, 0.0, 0.0], [0.38, 0.0, 0.0], [0.5, 0.36, 0.0], [0.62, 0.55, 0.45], [0.75, 0.52, 0.58], [0.79, 0.66, 0.65]])
RECEPTOR, LIGAND = (2, 1, 0), (3, 4, 5)


def _angle(a, b, c):
    u, v = a - b, c - b
    return math.acos(np.dot(u, v) / np.linalg.norm(u) / np.linalg.norm(v))


def _dihedral(a, b, c, d):
    # Praxeolitic formula, then OpenMM's sign: positive for a right-handed turn
    b0, b1, b2 = -(b - a), c - b, d - c
    b1n = b1 / np.linalg.norm(b1)
    v = b0 - np.dot(b0, b1n) * b1n
    w = b2 - np.dot(b2, b1n) * b1n
    return math.atan2(np.dot(np.cross(b1n, v), w), np.dot(v, w))


def _reference_energy(xyz, receptor, ligand, k, lam):
    """lam * the six harmonic terms, with the reference values taken from REFERENCE."""
    k_r, k_angle, k_dihedral = k

    def coordinates(x):
        p1, p2, p3 = (x[i] for i in receptor)
        l1, l2, l3 = (x[i] for i in ligand)
        return (
            np.linalg.norm(l1 - p1),
            _angle(p2, p1, l1),
            _angle(p1, l1, l2),
            _dihedral(p3, p2, p1, l1),
            _dihedral(p2, p1, l1, l2),
            _dihedral(p1, l1, l2, l3),
        )

    def wrap(x):
        return (x + math.pi) % (2 * math.pi) - math.pi

    now, ref = coordinates(xyz), coordinates(REFERENCE)
    energy = 0.5 * k_r * (now[0] - ref[0]) ** 2
    energy += sum(0.5 * k_angle * (now[i] - ref[i]) ** 2 for i in (1, 2))
    energy += sum(0.5 * k_dihedral * wrap(now[i] - ref[i]) ** 2 for i in (3, 4, 5))
    return lam * energy


def _openmm_energy(system, xyz, parameter=None, value=None):
    context = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
    context.setPositions(xyz * unit.nanometer)
    if parameter is not None:
        context.setParameter(parameter, value)
    return context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)


def _system(n=6):
    system = mm.System()
    for _ in range(n):
        system.addParticle(12.0)
    return system


def _apply(lam=1.0, k=(4184.0, 41.84, 41.84), **kwargs):
    modification = BoreschRestraintModification()
    options = {"receptor_anchors": RECEPTOR, "ligand_anchors": LIGAND, "positions": REFERENCE * unit.nanometer, **kwargs}
    system = modification.apply(_system(), list(LIGAND), lam, k_distance=k[0], k_angle=k[1], k_dihedral=k[2], **options)
    return modification, system


def test_reference_values_are_measured():
    modification, _ = _apply()
    p1, p2, p3 = (REFERENCE[i] for i in RECEPTOR)
    l1, l2, l3 = (REFERENCE[i] for i in LIGAND)
    restraint = modification.restraint
    assert restraint["receptor_anchors"] == list(RECEPTOR) and restraint["ligand_anchors"] == list(LIGAND)
    assert restraint["r"] == pytest.approx(np.linalg.norm(l1 - p1))
    assert restraint["theta_a"] == pytest.approx(_angle(p2, p1, l1))
    assert restraint["theta_b"] == pytest.approx(_angle(p1, l1, l2))
    assert restraint["phi_a"] == pytest.approx(_dihedral(p3, p2, p1, l1))
    assert restraint["phi_b"] == pytest.approx(_dihedral(p2, p1, l1, l2))
    assert restraint["phi_c"] == pytest.approx(_dihedral(p1, l1, l2, l3))


@pytest.mark.parametrize("lam", [0.0, 0.4, 1.0])
def test_energy_matches_the_six_harmonic_terms(lam):
    k = (2000.0, 30.0, 50.0)
    _, system = _apply(lam, k)
    assert system.getForce(0).getName().startswith("BoreschRestraint")
    assert _openmm_energy(system, REFERENCE) == pytest.approx(0.0, abs=1e-9)
    for _ in range(5):
        xyz = REFERENCE + RNG.normal(scale=0.05, size=REFERENCE.shape)
        assert _openmm_energy(system, xyz) == pytest.approx(_reference_energy(xyz, RECEPTOR, LIGAND, k, lam), rel=1e-6, abs=1e-8)


def test_dihedral_differences_wrap_around_pi():
    # Rotate L3 about the L1-L2 bond by almost a full turn: the energy is that of a small angle
    k = (4184.0, 41.84, 41.84)
    _, system = _apply(1.0, k)
    xyz = REFERENCE.copy()
    axis = (xyz[4] - xyz[3]) / np.linalg.norm(xyz[4] - xyz[3])
    v = xyz[5] - xyz[4]
    turn = 2 * math.pi - 0.2
    xyz[5] = xyz[4] + v * math.cos(turn) + np.cross(axis, v) * math.sin(turn) + axis * np.dot(axis, v) * (1 - math.cos(turn))
    energy = _openmm_energy(system, xyz)
    assert energy == pytest.approx(_reference_energy(xyz, RECEPTOR, LIGAND, k, 1.0), rel=1e-6)
    assert energy < 0.5 * 41.84 * 0.25


def test_lambda_is_a_global_parameter():
    _, system = _apply(1.0)
    xyz = REFERENCE + 0.03
    xyz[3:] += 0.05
    full = _openmm_energy(system, xyz)
    assert full > 0.0
    assert _openmm_energy(system, xyz, "lambda_restraints", 0.25) == pytest.approx(0.25 * full)


def test_ligand_anchors_must_be_alchemical():
    with pytest.raises(ValueError, match="alchemical"):
        BoreschRestraintModification().apply(_system(), [3, 4], 1.0, receptor_anchors=RECEPTOR, ligand_anchors=LIGAND, positions=REFERENCE)


@pytest.mark.parametrize("k, tolerance", [((4184.0, 41.84, 41.84), 0.2), ((41840.0, 1000.0, 1000.0), 0.01)])
def test_standard_state_correction_matches_the_configurational_integral(k, tolerance):
    """
    -kT ln(Z_restrained / Z_free), with Z_free = 8 pi^2 V0 (three rotations and the standard
    volume) and Z_restrained the integral of exp(-U/kT) over the six coordinates, with the
    Jacobian r^2 sin(theta_a) sin(theta_b) of spherical coordinates.
    """
    k_r, k_angle, k_dihedral = k
    restraint = {"r": 0.6, "theta_a": 1.2, "theta_b": 1.9, "phi_a": 0.5, "phi_b": -2.0, "phi_c": 2.8}
    restraint.update({"k_r": k_r, "k_theta_a": k_angle, "k_theta_b": k_angle})
    restraint.update({"k_phi_a": k_dihedral, "k_phi_b": k_dihedral, "k_phi_c": k_dihedral})
    beta = 1.0 / KT_300
    z_r = integrate.quad(lambda r: r**2 * math.exp(-beta * 0.5 * k_r * (r - 0.6) ** 2), 0.0, 3.0, points=[0.6])[0]
    z_ta = integrate.quad(lambda t: math.sin(t) * math.exp(-beta * 0.5 * k_angle * (t - 1.2) ** 2), 0.0, math.pi)[0]
    z_tb = integrate.quad(lambda t: math.sin(t) * math.exp(-beta * 0.5 * k_angle * (t - 1.9) ** 2), 0.0, math.pi)[0]
    z_phi = integrate.quad(lambda p: math.exp(-beta * 0.5 * k_dihedral * p**2), -math.pi, math.pi)[0]
    standard_volume = 1.0 / (6.02214076e23 * 1e-24)  # nm^3 at 1 mol/L
    expected = -KT_300 * math.log(8 * math.pi**2 * standard_volume / (z_r * z_ta * z_tb * z_phi**3))
    # The analytical result takes sin(theta) as constant over each angle's spread: off by about
    # 0.15 kJ/mol at the default constants, and exact in the stiff limit
    assert BoreschRestraintModification.standard_state_correction(restraint, 300.0) == pytest.approx(expected, abs=tolerance)


def _host_guest_topology():
    """A 'receptor' of 12 C-alpha atoms on a ring around a 4-atom ligand, with water."""
    topology = app.Topology()
    chain = topology.addChain()
    carbon, hydrogen, oxygen = (app.Element.getBySymbol(s) for s in ("C", "H", "O"))
    positions = []
    for i in range(12):
        residue = topology.addResidue("ALA", chain)
        topology.addAtom("CA", carbon, residue)
        angle = 2 * math.pi * i / 12
        positions.append([0.7 * math.cos(angle), 0.7 * math.sin(angle), 0.15 * (i % 3)])
    residue = topology.addResidue("LIG", chain)
    ligand_atoms = [
        topology.addAtom(name, element, residue) for name, element in (("C1", carbon), ("C2", carbon), ("O1", oxygen), ("H1", hydrogen))
    ]
    topology.addBond(ligand_atoms[0], ligand_atoms[1])
    topology.addBond(ligand_atoms[1], ligand_atoms[2])
    topology.addBond(ligand_atoms[0], ligand_atoms[3])
    positions += [[0.0, 0.0, 0.0], [0.15, 0.0, 0.02], [0.2, 0.13, 0.0], [-0.1, 0.0, 0.0]]
    water = topology.addResidue("HOH", chain)
    topology.addAtom("O", oxygen, water)
    positions.append([0.0, 0.0, 0.6])
    return topology, np.array(positions)


def test_select_anchors_picks_heavy_atoms_in_good_geometry():
    topology, xyz = _host_guest_topology()
    ligand = [12, 13, 14, 15]
    receptor_anchors, ligand_anchors = BoreschRestraintModification.select_anchors(topology, xyz, ligand)
    assert set(ligand_anchors) <= {12, 13, 14}  # heavy ligand atoms only
    assert set(receptor_anchors) <= set(range(12))  # C-alpha atoms, not the water
    modification = BoreschRestraintModification()
    system = modification.apply(_system(len(xyz)), ligand, 1.0, topology=topology, positions=xyz)
    restraint = modification.restraint
    assert restraint["receptor_anchors"] == receptor_anchors and restraint["ligand_anchors"] == ligand_anchors
    assert 0.3 <= restraint["r"] <= 1.2
    for name in ("theta_a", "theta_b"):
        assert math.radians(30) <= restraint[name] <= math.radians(150)
    assert _openmm_energy(system, xyz) == pytest.approx(0.0, abs=1e-9)


def test_a_ligand_across_the_box_edge_gets_the_periodic_reference():
    """The reference values use the nearest image, as the restraint does: the structure is at the minimum."""
    box = 3.0
    system = mm.System()
    system.setDefaultPeriodicBoxVectors(mm.Vec3(box, 0, 0), mm.Vec3(0, box, 0), mm.Vec3(0, 0, box))
    periodic = mm.NonbondedForce()
    periodic.setNonbondedMethod(mm.NonbondedForce.CutoffPeriodic)
    for _ in range(6):
        system.addParticle(12.0)
        periodic.addParticle(0.0, 0.3, 0.0)
    system.addForce(periodic)
    # Receptor near x = 0, ligand near x = 3: 0.4 nm apart through the box edge
    xyz = np.array([[0.1, 0.0, 0.0], [0.25, 0.0, 0.0], [0.3, 0.14, 0.0], [2.9, 0.3, 0.1], [2.78, 0.35, 0.2], [2.7, 0.5, 0.15]])
    modification = BoreschRestraintModification()
    modification.apply(system, [3, 4, 5], 1.0, positions=xyz, receptor_anchors=[2, 1, 0], ligand_anchors=[3, 4, 5])
    assert modification.restraint["r"] < 1.0

    context = mm.Context(system, mm.VerletIntegrator(1.0), mm.Platform.getPlatformByName("Reference"))
    context.setPositions(xyz * unit.nanometer)
    assert context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole) == pytest.approx(0.0, abs=1e-6)
