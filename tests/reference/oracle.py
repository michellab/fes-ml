"""
Independent reference energies for alchemical states.

Nothing in this module imports or calls fes-ml. References come from:

- plain OpenMM evaluations of the *unmodified* system (with parameters edited
  explicitly where a decoupled state needs it), and
- NumPy pair sums of the textbook energy expressions.

Conventions (OpenMM units): kJ/mol, nm, elementary charge.

Model being checked (decoupling of an alchemical region L from its environment E):

- intramolecular L-L and E-E interactions are unchanged;
- L-E Coulomb is scaled linearly: lambda_q * ONE_4PI_EPS0 * q_i * q_j / r
  (ligand charges multiplied by lambda_q);
- L-E Lennard-Jones is replaced by the Beutler et al. (1994) softcore potential
  with alpha = 0.5 and lambda exponent 1:

      U = lambda * 4 * eps * (1 / s^2 - 1 / s),   s = alpha * (1 - lambda) + (r / sigma)^6

  with Lorentz-Berthelot combination rules (sigma arithmetic, eps geometric).

Reference: T. C. Beutler, A. E. Mark, R. C. van Schaik, P. R. Gerber, W. F. van Gunsteren,
Chem. Phys. Lett. 222, 529-539 (1994).
"""

from typing import Callable, Dict, Iterable, Optional, Sequence, Tuple

import numpy as np
import openmm as mm
import openmm.unit as unit

ONE_4PI_EPS0 = 138.935456  # kJ mol^-1 nm e^-2, same constant OpenMM uses
SOFTCORE_ALPHA = 0.5


# --------------------------------------------------------------------------- #
# Plain OpenMM helpers
# --------------------------------------------------------------------------- #
def copy_system(system: mm.System) -> mm.System:
    """Deep copy of an OpenMM System through XML (no shared state)."""
    return mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(system))


def nonbonded_force(system: mm.System) -> mm.NonbondedForce:
    """The single NonbondedForce of a system."""
    forces = [f for f in system.getForces() if isinstance(f, mm.NonbondedForce)]
    assert len(forces) == 1, f"expected one NonbondedForce, found {len(forces)}"
    return forces[0]


def potential_energy(system: mm.System, positions, platform, box_vectors=None, parameters: Optional[Dict[str, float]] = None) -> float:
    """
    Potential energy (kJ/mol) of a system at the given positions, from a fresh context.

    ``platform`` is an ``openmm.Platform`` or a ``(platform, properties)`` tuple.
    """
    platform, properties = platform if isinstance(platform, tuple) else (platform, {})
    integrator = mm.VerletIntegrator(0.001)
    context = mm.Context(system, integrator, platform, properties)
    if box_vectors is not None:
        context.setPeriodicBoxVectors(*box_vectors)
    context.setPositions(positions)
    for name, value in (parameters or {}).items():
        context.setParameter(name, value)
    energy = context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    del context, integrator
    return float(energy)


def as_array(positions) -> np.ndarray:
    """Positions as an (N, 3) array in nm."""
    if unit.is_quantity(positions):
        positions = positions.value_in_unit(unit.nanometer)
    return np.asarray([[v[0], v[1], v[2]] for v in positions], dtype=float)


def translate(positions, atoms: Iterable[int], shift_nm: float = 1.0e5):
    """Copy of the positions with ``atoms`` moved ``shift_nm`` along x (far enough that a net-charged
    environment interacting with the region's dipole contributes < 1e-10 kJ/mol)."""
    xyz = as_array(positions)
    xyz[list(atoms), 0] += shift_nm
    return xyz * unit.nanometer


# --------------------------------------------------------------------------- #
# Parameters
# --------------------------------------------------------------------------- #
def particle_parameters(system: mm.System) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Charges (e), sigmas (nm) and epsilons (kJ/mol) from the NonbondedForce."""
    nb = nonbonded_force(system)
    q, sig, eps = [], [], []
    for i in range(nb.getNumParticles()):
        qi, si, ei = nb.getParticleParameters(i)
        q.append(qi.value_in_unit(unit.elementary_charge))
        sig.append(si.value_in_unit(unit.nanometer))
        eps.append(ei.value_in_unit(unit.kilojoule_per_mole))
    return np.array(q), np.array(sig), np.array(eps)


def exceptions(system: mm.System) -> Dict[Tuple[int, int], Tuple[float, float, float]]:
    """Exceptions of the NonbondedForce as {(i, j): (chargeProd, sigma, epsilon)} with i < j."""
    nb = nonbonded_force(system)
    out = {}
    for k in range(nb.getNumExceptions()):
        i, j, qq, s, e = nb.getExceptionParameters(k)
        out[(min(i, j), max(i, j))] = (
            qq.value_in_unit(unit.elementary_charge**2),
            s.value_in_unit(unit.nanometer),
            e.value_in_unit(unit.kilojoule_per_mole),
        )
    return out


def assert_no_cross_exceptions(system: mm.System, region: Sequence[int]) -> None:
    """The decoupling references assume no exceptions between the region and the rest."""
    region = set(region)
    crossing = [p for p in exceptions(system) if (p[0] in region) != (p[1] in region)]
    assert not crossing, f"exceptions cross the alchemical region boundary: {crossing[:5]}"


# --------------------------------------------------------------------------- #
# Pair energies (NumPy)
# --------------------------------------------------------------------------- #
def _pair_vectors(xyz: np.ndarray, a: Sequence[int], b: Sequence[int], box: Optional[np.ndarray]) -> np.ndarray:
    d = xyz[np.asarray(b)][None, :, :] - xyz[np.asarray(a)][:, None, :]
    if box is not None:
        d -= box * np.round(d / box)  # minimum image, rectangular box
    return np.linalg.norm(d, axis=-1)


def _switch(r: np.ndarray, cutoff: Optional[float], switch_distance: Optional[float]) -> np.ndarray:
    """OpenMM's switching function S(r) (1 below switch_distance, 0 beyond the cutoff)."""
    s = np.ones_like(r)
    if cutoff is None:
        return s
    if switch_distance is not None and switch_distance < cutoff:
        x = np.clip((r - switch_distance) / (cutoff - switch_distance), 0.0, 1.0)
        s = 1 - 10 * x**3 + 15 * x**4 - 6 * x**5
    s[r >= cutoff] = 0.0
    return s


def coulomb_between(xyz, q, a, b) -> float:
    """Plain Coulomb energy between groups ``a`` and ``b`` (no cutoff, no periodicity)."""
    r = _pair_vectors(xyz, a, b, None)
    return float(ONE_4PI_EPS0 * np.sum(np.outer(q[a], q[b]) / r))


def softcore_lj_between(xyz, sig, eps, a, b, lam: float, box=None, cutoff=None, switch_distance=None, alpha: float = SOFTCORE_ALPHA) -> float:
    """
    Beutler softcore LJ between groups ``a`` and ``b``.

    At ``lam = 1`` this is the ordinary 12-6 LJ potential.
    """
    r = _pair_vectors(xyz, a, b, box)
    sigma = 0.5 * (sig[a][:, None] + sig[b][None, :])
    epsilon = np.sqrt(eps[a][:, None] * eps[b][None, :])
    with np.errstate(divide="ignore", invalid="ignore"):
        s = alpha * (1.0 - lam) + (r / sigma) ** 6
        u = lam * 4.0 * epsilon * (1.0 / s**2 - 1.0 / s)
    u = np.where(epsilon == 0.0, 0.0, u)
    return float(np.sum(u * _switch(r, cutoff, switch_distance)))


def intramolecular_nonbonded_vacuum(system: mm.System, positions, region: Sequence[int]) -> float:
    """
    Vacuum (no cutoff) Coulomb + LJ energy of all pairs inside ``region``.

    Pairs with a NonbondedForce exception use the exception parameters (excluded
    pairs have zero chargeProd and epsilon); all other pairs use the particle
    parameters with Lorentz-Berthelot mixing.
    """
    xyz = as_array(positions)
    q, sig, eps = particle_parameters(system)
    exc = exceptions(system)
    region = sorted(region)
    energy = 0.0
    for ii, i in enumerate(region):
        for j in region[ii + 1 :]:
            r = float(np.linalg.norm(xyz[j] - xyz[i]))
            if (i, j) in exc:
                qq, s, e = exc[(i, j)]
            else:
                qq, s, e = q[i] * q[j], 0.5 * (sig[i] + sig[j]), np.sqrt(eps[i] * eps[j])
            energy += ONE_4PI_EPS0 * qq / r
            if e != 0.0:
                energy += 4.0 * e * ((s / r) ** 12 - (s / r) ** 6)
    return energy


# --------------------------------------------------------------------------- #
# References for decoupling states
# --------------------------------------------------------------------------- #
def decoupling_reference_nocutoff(
    base_system: mm.System, positions, region: Sequence[int], lambda_q: float, lambda_lj: float, platform
) -> float:
    """
    Reference energy of a decoupling state for a non-periodic, no-cutoff system.

    E(lambda_q, lambda_lj) = E_base(region moved 1e5 nm away)
                           + lambda_q * Coulomb(L, E)
                           + softcore_LJ(L, E; lambda_lj)

    The first term is the unmodified system with no L-E interactions at all,
    which is exactly the fully decoupled state.
    """
    return decoupling_reference_groups_nocutoff(base_system, positions, {"L": (region, lambda_q, lambda_lj)}, platform)


def decoupling_reference_groups_nocutoff(
    base_system: mm.System, positions, groups: Dict[str, Tuple[Sequence[int], float, float]], platform
) -> float:
    """
    Reference energy with several decoupled groups ``{name: (atoms, lambda_q, lambda_lj)}``, no cutoff.

    Each group is moved far from everything else (group k by k * 1e5 nm), which removes every
    interaction that involves two different groups or a group and the environment. Those are added back:

    - group g and the environment: lambda_q_g * Coulomb, softcore LJ at lambda_lj_g;
    - groups g and h: lambda_q_g * lambda_q_h * Coulomb, softcore LJ at lambda_lj_g * lambda_lj_h.
    """
    nb = nonbonded_force(base_system)
    assert nb.getNonbondedMethod() == mm.NonbondedForce.NoCutoff, "use decoupling_reference_groups_pme for periodic systems"
    names = list(groups)
    in_groups = {atom for atoms, _, _ in groups.values() for atom in atoms}
    environment = [i for i in range(base_system.getNumParticles()) if i not in in_groups]
    for atoms, _, _ in groups.values():
        assert_no_cross_exceptions(base_system, atoms)
    xyz = as_array(positions)
    q, sig, eps = particle_parameters(base_system)

    far = positions
    for k, name in enumerate(names, start=1):
        far = translate(far, groups[name][0], shift_nm=k * 1.0e5)
    energy = potential_energy(base_system, far, platform)
    for k, g in enumerate(names):
        atoms_g, q_g, lj_g = groups[g]
        energy += q_g * coulomb_between(xyz, q, list(atoms_g), environment)
        energy += softcore_lj_between(xyz, sig, eps, list(atoms_g), environment, lj_g)
        for h in names[k + 1 :]:
            atoms_h, q_h, lj_h = groups[h]
            energy += q_g * q_h * coulomb_between(xyz, q, list(atoms_g), list(atoms_h))
            energy += softcore_lj_between(xyz, sig, eps, list(atoms_g), list(atoms_h), lj_g * lj_h)
    return energy


def decoupling_reference_pme(
    base_system: mm.System, positions, box_vectors, region: Sequence[int], lambda_q: float, lambda_lj: float, platform
) -> float:
    """
    Reference energy of a decoupling state for a periodic PME system.

    The L-L nonbonded interactions are taken out of the NonbondedForce (exceptions
    zeroed, ligand epsilon zeroed, ligand charges scaled by lambda_q) and added
    back as a vacuum pair sum with the original parameters. L-E LJ is added as a
    minimum-image softcore pair sum with the system's cutoff and switching.

    With the dispersion correction on, the NonbondedForce correction (computed by OpenMM with
    the ligand epsilon zeroed) covers E-E pairs, and the L-E softcore correction is added from
    :func:`softcore_long_range_correction`. L-L pairs get no correction (they are a vacuum sum).
    """
    return decoupling_reference_groups_pme(base_system, positions, box_vectors, {"L": (region, lambda_q, lambda_lj)}, platform)


def decoupling_reference_groups_pme(
    base_system: mm.System, positions, box_vectors, groups: Dict[str, Tuple[Sequence[int], float, float]], platform
) -> float:
    """
    Reference energy with several decoupled groups ``{name: (atoms, lambda_q, lambda_lj)}``, PME.

    As :func:`decoupling_reference_pme`, per group. Charges are scaled per group, so Coulomb
    between groups g and h is scaled by lambda_q_g * lambda_q_h through PME itself. LJ between
    g and h is a softcore pair sum at lambda_lj_g * lambda_lj_h.
    """
    system = copy_system(base_system)
    nb = nonbonded_force(system)
    assert nb.getNonbondedMethod() in (mm.NonbondedForce.PME, mm.NonbondedForce.Ewald)
    names = list(groups)
    in_groups = {atom for atoms, _, _ in groups.values() for atom in atoms}
    environment = [i for i in range(system.getNumParticles()) if i not in in_groups]
    for atoms, _, _ in groups.values():
        assert_no_cross_exceptions(base_system, atoms)

    xyz = as_array(positions)
    q, sig, eps = particle_parameters(base_system)
    for atoms, lambda_q, _ in groups.values():
        region = list(atoms)
        in_region = set(region)
        for i in region:
            nb.setParticleParameters(i, q[i] * lambda_q, sig[i], 0.0)
        for k in range(nb.getNumExceptions()):
            i, j, _, s, _ = nb.getExceptionParameters(k)
            if i in in_region and j in in_region:
                nb.setExceptionParameters(k, i, j, 0.0, s, 0.0)
        for ii, i in enumerate(region):  # make every L-L pair an exception so it is removed from direct space
            for j in region[ii + 1 :]:
                nb.addException(i, j, 0.0, 1.0, 0.0, True)

    box = np.diag(np.asarray([[v[0], v[1], v[2]] for v in box_vectors.value_in_unit(unit.nanometer)]))
    cutoff = nb.getCutoffDistance().value_in_unit(unit.nanometer)
    switch = nb.getSwitchingDistance().value_in_unit(unit.nanometer) if nb.getUseSwitchingFunction() else None
    volume = float(np.prod(box))
    n_particles = system.getNumParticles()

    def lj(a, b, lam):
        energy = softcore_lj_between(xyz, sig, eps, a, b, lam, box=box, cutoff=cutoff, switch_distance=switch)
        if nb.getUseDispersionCorrection():
            energy += softcore_long_range_correction(sig, eps, a, b, lam, volume, cutoff, switch, n_particles=n_particles)
        return energy

    energy = potential_energy(system, positions, platform, box_vectors)
    for k, g in enumerate(names):
        atoms_g, _, lj_g = groups[g]
        energy += intramolecular_nonbonded_vacuum(base_system, positions, list(atoms_g))
        energy += lj(list(atoms_g), environment, lj_g)
        for h in names[k + 1 :]:
            atoms_h, _, lj_h = groups[h]
            energy += lj(list(atoms_g), list(atoms_h), lj_g * lj_h)
    return energy


def softcore_long_range_correction(
    sig,
    eps,
    a,
    b,
    lam: float,
    volume: float,
    cutoff: float,
    switch_distance: Optional[float] = None,
    alpha: float = SOFTCORE_ALPHA,
    n_particles: Optional[int] = None,
) -> float:
    """
    Long-range correction of the softcore LJ between groups ``a`` and ``b`` (uniform density beyond the cutoff).

        E = sum_{i in a, j in b} (4 pi / V) [ int_rs^rc U_ij(r) (1 - S(r)) r^2 dr + int_rc^inf U_ij(r) r^2 dr ]

    The integrals are evaluated with Gauss-Legendre quadrature (the tail after substituting x = rc / r).

    If ``n_particles`` is given, the result is multiplied by N / (N + 1). That is OpenMM's convention for
    ``CustomNonbondedForce`` (``CustomNonbondedForceImpl::calcLongRangeCorrection`` divides the pair sum by
    N (N + 1) / 2 and multiplies by N^2 / 2), and differs from the exact pair count by 1 / (N + 1).
    """
    if lam == 0.0:
        return 0.0
    sigma = 0.5 * (sig[list(a)][:, None] + sig[list(b)][None, :])
    epsilon = np.sqrt(eps[list(a)][:, None] * eps[list(b)][None, :])
    pairs, counts = np.unique(np.stack([sigma.ravel(), epsilon.ravel()], axis=1), axis=0, return_counts=True)

    nodes, weights = np.polynomial.legendre.leggauss(400)
    x = 0.5 * (nodes + 1.0)  # (0, 1)
    w = 0.5 * weights

    def u(r, s_ij, e_ij):
        s = alpha * (1.0 - lam) + (r / s_ij) ** 6
        return lam * 4.0 * e_ij * (1.0 / s**2 - 1.0 / s)

    total = 0.0
    for (s_ij, e_ij), n in zip(pairs, counts):
        if e_ij == 0.0:
            continue
        r = cutoff / x
        integral = np.sum(w * u(r, s_ij, e_ij) * cutoff**3 / x**4)
        if switch_distance is not None and switch_distance < cutoff:
            r = switch_distance + (cutoff - switch_distance) * x
            one_minus_s = 1.0 - _switch(r, cutoff, switch_distance)
            integral += (cutoff - switch_distance) * np.sum(w * u(r, s_ij, e_ij) * one_minus_s * r**2)
        total += n * integral
    convention = 1.0 if n_particles is None else n_particles / (n_particles + 1.0)
    return float(4.0 * np.pi * total / volume * convention)


def without_dispersion_correction(system: mm.System) -> mm.System:
    """Copy of the system with the NonbondedForce dispersion correction switched off."""
    system = copy_system(system)
    nonbonded_force(system).setUseDispersionCorrection(False)
    return system


def edit_copy(system: mm.System, edit: Callable[[mm.System], None]) -> mm.System:
    """Copy a system and apply an explicit edit to the copy."""
    system = copy_system(system)
    edit(system)
    return system
