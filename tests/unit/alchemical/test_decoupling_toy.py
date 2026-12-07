"""
LJSoftCore and ChargeScaling on small toy systems, checked against independent references.

The modifications are applied through the real Alchemist and entry points, but the
expected energies come only from ``tests/reference/oracle.py`` (plain OpenMM on the
unmodified system plus textbook pair sums).
"""

import numpy as np
import openmm as mm
import openmm.unit as unit
import pytest

from fes_ml.alchemical.alchemist import Alchemist

from ...reference import oracle

LIGAND = [0, 1, 2]
# (charge e, sigma nm, epsilon kJ/mol)
PARTICLES = [
    (0.40, 0.32, 0.65),  # ligand
    (-0.25, 0.30, 0.45),  # ligand
    (-0.15, 0.25, 0.10),  # ligand
    (-0.80, 0.315, 0.64),  # environment
    (0.40, 0.11, 0.08),  # environment
    (0.40, 0.11, 0.08),  # environment
    (0.25, 0.34, 0.36),  # environment (lone ion)
]
POSITIONS = [
    (1.00, 1.00, 1.00),
    (1.14, 1.02, 1.00),
    (1.20, 1.15, 1.05),
    (1.45, 1.30, 1.20),
    (1.52, 1.36, 1.25),
    (1.40, 1.38, 1.14),
    (0.70, 0.72, 0.95),
]
BOX = 3.0


def _toy_system(periodic: bool, cutoff: float = 1.2, switching: bool = False, dispersion: bool = False) -> mm.System:
    system = mm.System()
    for _ in PARTICLES:
        system.addParticle(12.0)
    nb = mm.NonbondedForce()
    for q, s, e in PARTICLES:
        nb.addParticle(q, s, e)
    # Ligand: 0-1 excluded (bonded), 0-2 scaled 1-4-like pair, 1-2 excluded.
    nb.addException(0, 1, 0.0, 1.0, 0.0)
    nb.addException(1, 2, 0.0, 1.0, 0.0)
    nb.addException(0, 2, 0.5 * PARTICLES[0][0] * PARTICLES[2][0], 0.285, 0.5 * np.sqrt(0.65 * 0.10))
    # Environment water-like molecule: all internal pairs excluded.
    for i, j in [(3, 4), (3, 5), (4, 5)]:
        nb.addException(i, j, 0.0, 1.0, 0.0)
    if periodic:
        system.setDefaultPeriodicBoxVectors(mm.Vec3(BOX, 0, 0), mm.Vec3(0, BOX, 0), mm.Vec3(0, 0, BOX))
        nb.setNonbondedMethod(mm.NonbondedForce.PME)
        nb.setCutoffDistance(cutoff)
        nb.setEwaldErrorTolerance(1e-6)
        nb.setUseDispersionCorrection(dispersion)
        nb.setUseSwitchingFunction(switching)
        if switching:
            nb.setSwitchingDistance(cutoff - 0.2)
    else:
        nb.setNonbondedMethod(mm.NonbondedForce.NoCutoff)
    system.addForce(nb)
    bond = mm.HarmonicBondForce()
    bond.addBond(0, 1, 0.14, 2e5)
    bond.addBond(1, 2, 0.15, 2e5)
    system.addForce(bond)
    return system


def _positions():
    return [mm.Vec3(*p) for p in POSITIONS] * unit.nanometer


def _box_vectors():
    return (mm.Vec3(BOX, 0, 0), mm.Vec3(0, BOX, 0), mm.Vec3(0, 0, BOX)) * unit.nanometer


def _apply(system: mm.System, schedule, kwargs=None) -> mm.System:
    system = oracle.copy_system(system)
    alchemist = Alchemist()
    alchemist.create_alchemical_graph(schedule)
    alchemist.apply_modifications(system, LIGAND, kwargs or {})
    return system


def _schedule(lambda_q, lambda_lj):
    schedule = {}
    if lambda_q is not None:
        schedule["ChargeScaling"] = lambda_q
    if lambda_lj is not None:
        schedule["LJSoftCore"] = lambda_lj
    return schedule


LAMBDA_GRID = [
    (1.0, None),
    (0.5, None),
    (0.0, None),
    (None, 1.0),
    (None, 0.6),
    (None, 0.2),
    (None, 0.0),
    (1.0, 1.0),
    (0.0, 0.5),
    (0.0, 0.0),
    (0.3, 0.8),
]


# --------------------------------------------------------------------------- #
# The references themselves
# --------------------------------------------------------------------------- #
def test_oracle_nocutoff_reproduces_full_coupling(reference_platform):
    system = _toy_system(periodic=False)
    e_base = oracle.potential_energy(system, _positions(), reference_platform)

    e_ref = oracle.decoupling_reference_nocutoff(system, _positions(), LIGAND, 1.0, 1.0, reference_platform)

    assert e_ref == pytest.approx(e_base, rel=1e-7, abs=1e-6)


@pytest.mark.parametrize("switching", [False, True])
def test_oracle_pme_reproduces_full_coupling(reference_platform, switching):
    system = _toy_system(periodic=True, switching=switching)
    e_base = oracle.potential_energy(system, _positions(), reference_platform, _box_vectors())

    e_ref = oracle.decoupling_reference_pme(system, _positions(), _box_vectors(), LIGAND, 1.0, 1.0, reference_platform)

    assert e_ref == pytest.approx(e_base, rel=1e-6, abs=1e-4)


def test_softcore_reduces_to_lj_at_full_coupling():
    xyz = np.asarray(POSITIONS)
    q, s, e = (np.array(c) for c in zip(*PARTICLES))
    r = np.linalg.norm(xyz[3] - xyz[0])
    sigma, eps = 0.5 * (s[0] + s[3]), np.sqrt(e[0] * e[3])

    assert oracle.softcore_lj_between(xyz, s, e, [0], [3], 1.0) == pytest.approx(4 * eps * ((sigma / r) ** 12 - (sigma / r) ** 6), rel=1e-12)


@pytest.mark.parametrize("cutoff", [0.9, 1.2])
def test_softcore_long_range_correction_reduces_to_lj_tail(cutoff):
    """At lambda = 1 the quadrature must give the analytic LJ tail, 4 pi / V * 4 eps (s^12 / 9 rc^9 - s^6 / 3 rc^3)."""
    s, e = np.array([0.32, 0.30]), np.array([0.65, 0.45])
    sigma, eps, volume = 0.31, np.sqrt(0.65 * 0.45), 27.0
    analytic = 4 * np.pi / volume * 4 * eps * (sigma**12 / (9 * cutoff**9) - sigma**6 / (3 * cutoff**3))

    assert oracle.softcore_long_range_correction(s, e, [0], [1], 1.0, volume, cutoff) == pytest.approx(analytic, rel=1e-10)


def test_softcore_is_finite_at_zero_distance_and_zero_when_decoupled():
    xyz = np.zeros((2, 3))
    s, e = np.array([0.3, 0.3]), np.array([0.5, 0.5])
    assert np.isfinite(oracle.softcore_lj_between(xyz, s, e, [0], [1], 0.5))
    assert oracle.softcore_lj_between(xyz + [[0, 0, 0], [0.2, 0, 0]], s, e, [0], [1], 0.0) == 0.0


# --------------------------------------------------------------------------- #
# fes-ml against the references
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(("lambda_q", "lambda_lj"), LAMBDA_GRID)
def test_decoupling_nocutoff(reference_platform, lambda_q, lambda_lj):
    base = _toy_system(periodic=False)
    modified = _apply(base, _schedule(lambda_q, lambda_lj))

    energy = oracle.potential_energy(modified, _positions(), reference_platform)
    reference = oracle.decoupling_reference_nocutoff(
        base, _positions(), LIGAND, 1.0 if lambda_q is None else lambda_q, 1.0 if lambda_lj is None else lambda_lj, reference_platform
    )

    assert energy == pytest.approx(reference, rel=1e-6, abs=1e-5)


@pytest.mark.parametrize("switching", [False, True])
@pytest.mark.parametrize(("lambda_q", "lambda_lj"), LAMBDA_GRID)
def test_decoupling_pme(reference_platform, lambda_q, lambda_lj, switching):
    base = _toy_system(periodic=True, switching=switching)
    modified = _apply(base, _schedule(lambda_q, lambda_lj))

    energy = oracle.potential_energy(modified, _positions(), reference_platform, _box_vectors())
    reference = oracle.decoupling_reference_pme(
        base,
        _positions(),
        _box_vectors(),
        LIGAND,
        1.0 if lambda_q is None else lambda_q,
        1.0 if lambda_lj is None else lambda_lj,
        reference_platform,
    )

    assert energy == pytest.approx(reference, rel=1e-6, abs=1e-4)


@pytest.mark.parametrize("switching", [False, True])
@pytest.mark.parametrize(("lambda_q", "lambda_lj"), [g for g in LAMBDA_GRID if g[1] is not None])
def test_decoupling_pme_with_dispersion_correction(reference_platform, lambda_q, lambda_lj, switching):
    """The long-range correction must follow lambda: E-E from the NonbondedForce, L-E from the softcore tail."""
    base = _toy_system(periodic=True, switching=switching, dispersion=True)
    modified = _apply(base, _schedule(lambda_q, lambda_lj))

    energy = oracle.potential_energy(modified, _positions(), reference_platform, _box_vectors())
    reference = oracle.decoupling_reference_pme(
        base, _positions(), _box_vectors(), LIGAND, 1.0 if lambda_q is None else lambda_q, lambda_lj, reference_platform
    )

    assert energy == pytest.approx(reference, rel=1e-6, abs=1e-4)


def test_fully_decoupled_equals_separated_molecules(reference_platform):
    """Physical check: at lambda = 0 the ligand does not feel the environment at all."""
    base = _toy_system(periodic=False)
    modified = _apply(base, _schedule(0.0, 0.0))
    far = oracle.translate(_positions(), LIGAND)

    assert oracle.potential_energy(modified, _positions(), reference_platform) == pytest.approx(
        oracle.potential_energy(base, far, reference_platform), rel=1e-7, abs=1e-6
    )


@pytest.mark.parametrize("periodic", [False, True])
def test_softcore_system_runs_on_cpu_platform(periodic):
    modified = _apply(_toy_system(periodic=periodic), _schedule(None, 0.5))

    mm.Context(modified, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("CPU"))


def test_softcore_skips_excluded_ligand_environment_pairs(reference_platform):
    """A ligand-environment pair excluded in the NonbondedForce (e.g. a covalent link) must get no softcore LJ."""
    base = _toy_system(periodic=False)
    oracle.nonbonded_force(base).addException(2, 3, 0.0, 1.0, 0.0)
    xyz = np.asarray(POSITIONS)
    _, sig, eps = oracle.particle_parameters(base)
    included = [(i, j) for i in LIGAND for j in range(len(PARTICLES)) if j not in LIGAND and (i, j) != (2, 3)]

    def softcore(lam):
        return sum(oracle.softcore_lj_between(xyz, sig, eps, [i], [j], lam) for i, j in included)

    energies = {lam: oracle.potential_energy(_apply(base, _schedule(None, lam)), _positions(), reference_platform) for lam in (1.0, 0.4)}

    assert energies[1.0] - energies[0.4] == pytest.approx(softcore(1.0) - softcore(0.4), rel=1e-7, abs=1e-7)


def test_per_group_alchemical_atoms(reference_platform):
    """The README's per-group ``alchemical_atoms`` must be used for the group and its dependencies."""
    base = _toy_system(periodic=False)
    kwargs = {"LJSoftCore:lig": {"alchemical_atoms": LIGAND}, "ChargeScaling:lig": {"alchemical_atoms": LIGAND}}
    alchemist = Alchemist()
    alchemist.create_alchemical_graph({"LJSoftCore:lig": 0.4, "ChargeScaling:lig": 0.3}, modifications_kwargs=kwargs)
    modified = alchemist.apply_modifications(oracle.copy_system(base), [6], kwargs)  # the global atoms must not be used

    energy = oracle.potential_energy(modified, _positions(), reference_platform)
    reference = oracle.decoupling_reference_nocutoff(base, _positions(), LIGAND, 0.3, 0.4, reference_platform)

    assert energy == pytest.approx(reference, rel=1e-6, abs=1e-5)


# --------------------------------------------------------------------------- #
# Several alchemical groups: ligand and ion decoupled independently
# --------------------------------------------------------------------------- #
ION = [6]
GROUP_GRID = [
    # (lambda_q ligand, lambda_lj ligand, lambda_q ion, lambda_lj ion)
    (1.0, 1.0, 1.0, 1.0),
    (1.0, 1.0, 0.0, 0.0),
    (0.0, 0.0, 1.0, 1.0),
    (0.5, 0.7, 0.3, 0.4),
    (0.0, 0.6, 0.8, 0.0),
]


def _apply_groups(base, names, lambdas, kwargs=None):
    """Decouple LIGAND as group names[0] and ION as group names[1], through the real Alchemist."""
    (lig, ion), (q_l, lj_l, q_i, lj_i) = names, lambdas
    schedule = {f"ChargeScaling:{lig}": q_l, f"LJSoftCore:{lig}": lj_l, f"ChargeScaling:{ion}": q_i, f"LJSoftCore:{ion}": lj_i}
    alchemist = Alchemist()
    alchemist.create_alchemical_graph(schedule, alchemical_groups={lig: LIGAND, ion: ION})
    return alchemist.apply_modifications(oracle.copy_system(base), LIGAND + ION, kwargs or {})


def _group_reference(base, lambdas, platform, periodic):
    q_l, lj_l, q_i, lj_i = lambdas
    groups = {"ligand": (LIGAND, q_l, lj_l), "ion": (ION, q_i, lj_i)}
    if periodic:
        return oracle.decoupling_reference_groups_pme(base, _positions(), _box_vectors(), groups, platform)
    return oracle.decoupling_reference_groups_nocutoff(base, _positions(), groups, platform)


def test_group_oracle_reduces_to_single_group(reference_platform):
    base = _toy_system(periodic=False)
    two = oracle.decoupling_reference_groups_nocutoff(base, _positions(), {"l": (LIGAND, 0.4, 0.3), "i": (ION, 1.0, 1.0)}, reference_platform)
    one = oracle.decoupling_reference_nocutoff(base, _positions(), LIGAND, 0.4, 0.3, reference_platform)
    assert two == pytest.approx(one, rel=1e-7, abs=1e-6)


@pytest.mark.parametrize("names", [("ligand", "ion"), ("aaa", "zzz"), ("zzz", "aaa")])
@pytest.mark.parametrize("lambdas", GROUP_GRID)
def test_two_groups_nocutoff(reference_platform, names, lambdas):
    """Pairs between the groups use lambda_ligand * lambda_ion, whatever the groups are called."""
    base = _toy_system(periodic=False)
    energy = oracle.potential_energy(_apply_groups(base, names, lambdas), _positions(), reference_platform)

    assert energy == pytest.approx(_group_reference(base, lambdas, reference_platform, periodic=False), rel=1e-6, abs=1e-5)


@pytest.mark.parametrize(("switching", "dispersion"), [(False, False), (True, False), (False, True)])
@pytest.mark.parametrize("lambdas", GROUP_GRID)
def test_two_groups_pme(reference_platform, lambdas, switching, dispersion):
    base = _toy_system(periodic=True, switching=switching, dispersion=dispersion)
    energy = oracle.potential_energy(_apply_groups(base, ("ligand", "ion"), lambdas), _positions(), reference_platform, _box_vectors())

    assert energy == pytest.approx(_group_reference(base, lambdas, reference_platform, periodic=True), rel=1e-6, abs=1e-4)


def test_two_groups_run_on_cpu_platform():
    modified = _apply_groups(_toy_system(periodic=True), ("ligand", "ion"), (0.5, 0.5, 0.5, 0.5))
    mm.Context(modified, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("CPU"))


# --------------------------------------------------------------------------- #
# Lambda as global parameters: one System, other lambdas by setParameter
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("built_at", [(1.0, 1.0, 1.0, 1.0), (0.0, 0.0, 0.0, 0.0), (0.5, 0.7, 0.3, 0.4)])
@pytest.mark.parametrize(("periodic", "switching", "dispersion"), [(False, False, False), (True, False, False), (True, True, True)])
def test_changing_lambda_parameters_matches_reference(reference_platform, built_at, periodic, switching, dispersion):
    """A System built at one set of lambdas gives the reference energy at any other, by Context.setParameter."""
    base = _toy_system(periodic=periodic, switching=switching, dispersion=dispersion)
    as_parameter = {"use_global_parameter": True}
    system = _apply_groups(base, ("ligand", "ion"), built_at, {"ChargeScaling:ligand": as_parameter, "ChargeScaling:ion": as_parameter})
    context = mm.Context(system, mm.VerletIntegrator(0.001), reference_platform)
    context.setPositions(_positions())
    if periodic:
        context.setPeriodicBoxVectors(*_box_vectors())
    names = ("lambda_electrostatics_ligand", "lambda_sterics_ligand", "lambda_electrostatics_ion", "lambda_sterics_ion")

    for lambdas in GROUP_GRID:
        for name, value in zip(names, lambdas):
            context.setParameter(name, value)
        energy = context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
        assert energy == pytest.approx(_group_reference(base, lambdas, reference_platform, periodic), rel=1e-6, abs=1e-4), lambdas


def test_default_group_parameter_names(reference_platform):
    system = _apply(_toy_system(periodic=False), _schedule(0.3, 0.6), {"ChargeScaling": {"use_global_parameter": True}})
    context = mm.Context(system, mm.VerletIntegrator(0.001), reference_platform)
    assert context.getParameter("lambda_electrostatics") == pytest.approx(0.3)
    assert context.getParameter("lambda_sterics") == pytest.approx(0.6)


def test_charge_scaling_uses_a_parameter_by_default(reference_platform):
    system = _apply(_toy_system(periodic=False), _schedule(0.3, None))
    force = next(f for f in system.getForces() if isinstance(f, mm.NonbondedForce))
    assert force.getNumParticleParameterOffsets() == len(LIGAND) and force.getGlobalParameterName(0) == "lambda_electrostatics"


def test_charge_scaling_can_build_lambda_in(reference_platform):
    """With use_global_parameter=False the charges are scaled in place and there is no parameter."""
    system = _apply(_toy_system(periodic=False), _schedule(0.3, None), {"ChargeScaling": {"use_global_parameter": False}})
    force = next(f for f in system.getForces() if isinstance(f, mm.NonbondedForce))
    assert force.getNumParticleParameterOffsets() == 0 and force.getNumGlobalParameters() == 0
    base_system = _toy_system(periodic=False)  # keep a reference: the force belongs to it
    base = next(f for f in base_system.getForces() if isinstance(f, mm.NonbondedForce))
    for index in LIGAND:
        charge = force.getParticleParameters(index)[0].value_in_unit(unit.elementary_charge)
        assert charge == pytest.approx(0.3 * base.getParticleParameters(index)[0].value_in_unit(unit.elementary_charge))


@pytest.mark.parametrize("periodic", [False, True])
def test_a_group_that_is_part_of_a_molecule_also_decouples_its_exceptions(reference_platform, periodic):
    """Atoms 0 and 1 only: the 1-4-like exception 0-2 crosses the group boundary and must turn off with it."""
    system = _toy_system(periodic=periodic)
    group = [0, 1]
    box = _box_vectors() if periodic else None

    def apply(lambda_q, lambda_lj):
        modified = oracle.copy_system(system)
        alchemist = Alchemist()
        alchemist.create_alchemical_graph({"ChargeScaling": lambda_q, "LJSoftCore": lambda_lj})
        alchemist.apply_modifications(modified, group, {})
        return oracle.potential_energy(modified, _positions(), reference_platform, box)

    reference = oracle.copy_system(system)
    nb = next(f for f in reference.getForces() if isinstance(f, mm.NonbondedForce))
    for atom in group:
        nb.setParticleParameters(atom, 0.0, 1.0, 0.0)
    for index in range(nb.getNumExceptions()):
        p1, p2, _, sigma, _ = nb.getExceptionParameters(index)
        if (p1 in group) != (p2 in group):
            nb.setExceptionParameters(index, p1, p2, 0.0, sigma, 0.0)

    assert apply(1.0, 1.0) == pytest.approx(oracle.potential_energy(system, _positions(), reference_platform, box), abs=1e-4)
    assert apply(0.0, 0.0) == pytest.approx(oracle.potential_energy(reference, _positions(), reference_platform, box), abs=1e-4)


def test_an_exception_between_two_groups_is_refused():
    from fes_ml import Group
    from fes_ml.alchemical.groups import schedule_from_groups

    system = _toy_system(periodic=False)

    groups, schedule, kwargs = schedule_from_groups(
        [Group("a", atoms=[0, 1]).add("ChargeScaling", [0.0]), Group("b", atoms=[2]).add("ChargeScaling", [0.0])]
    )
    alchemist = Alchemist()
    alchemist.create_alchemical_graph({k: v[0] for k, v in schedule.items()}, modifications_kwargs=kwargs, alchemical_groups=groups)
    with pytest.raises(ValueError, match="in two alchemical groups"):
        alchemist.apply_modifications(oracle.copy_system(system), [0, 1, 2], kwargs)
