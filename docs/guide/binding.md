# Binding free energies with Boresch restraints

An absolute binding free energy decouples the ligand twice: in the complex and in solvent. In
the complex, a decoupled ligand would drift out of the binding site, so a Boresch restraint holds
it there. The restraint is the `BoreschRestraint` modification, with its own λ
(`lambda_restraints`): λ = 1 turns it on, λ = 0 off.

## The restraint

Three receptor atoms (P1, P2, P3) and three ligand atoms (L1, L2, L3) define six coordinates
(Boresch et al., *J. Phys. Chem. B* 107, 9535 (2003)): the distance P1-L1, the angles P2-P1-L1
and P1-L1-L2, and the dihedrals P3-P2-P1-L1, P2-P1-L1-L2 and P1-L1-L2-L3. Each has a harmonic
restraint to its value in the reference structure (the starting positions).

If you do not give the anchor atoms, fes-ml chooses them from the starting structure:

- ligand: three bonded heavy atoms, starting from the one nearest the ligand's centre;
- receptor: C-alpha atoms (heavy atoms if there are none, as in a host), with P1-L1 near 0.6 nm
  and every angle between 30 and 150 degrees, near 90.

A structure from equilibrated dynamics gives a better restraint than a crystal structure. To
choose the atoms yourself, give `receptor_anchors` and `ligand_anchors` (P1, P2, P3 and L1, L2,
L3; the ligand atoms must be alchemical).

| Option | Default | Meaning |
|---|---|---|
| `receptor_anchors` | chosen | receptor atoms P1, P2, P3 |
| `ligand_anchors` | chosen | ligand atoms L1, L2, L3 |
| `receptor_atoms` | not ligand, water or ions | atoms the receptor anchors may be chosen from |
| `k_distance` | 4184 kJ/mol/nm² (10 kcal/mol/Å²) | force constant of the distance |
| `k_angle` | 41.84 kJ/mol/rad² (10 kcal/mol/rad²) | force constant of each angle |
| `k_dihedral` | 41.84 kJ/mol/rad² | force constant of each dihedral |
| `forceGroup` | 0 | force group of the restraint |

## The complex leg

Turn the restraint on first, with the ligand fully coupled, then decouple the ligand with the
restraint on:

```python
lambda_schedule = {
    "BoreschRestraint": [0.0, 0.25, 0.5, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
    "ChargeScaling":    [1.0, 1.0, 1.0, 1.0, 0.66, 0.33, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    "LJSoftCore":       [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.8, 0.6, 0.4, 0.2, 0.1, 0.0],
}
```

The solvent leg is the same schedule without `BoreschRestraint`.

## Putting the legs together

With `dG_complex` and `dG_solvent` the free energies of the two legs, from the first window to
the last (from MBAR), the standard binding free energy is

    dG_bind = dG_solvent - dG_complex - dG_release

where `dG_release` is the free energy of releasing the restrained, decoupled ligand into the
standard volume (1 mol/L). It is analytical:
`BoreschRestraintModification.standard_state_correction(restraint, temperature)`. It is usually
negative. The window files record the restraint (anchors, reference values and force constants),
so the analysis adds `dG_release` to the complex leg by itself. With the solvent leg first and the
complex leg second, two [legs](protocol.md#two-legs) in a protocol file, or
`fes-ml-analyse --leg solvent ... --leg complex ...`, give `dG_bind` directly. It treats each angle's
`sin(theta)` as constant over its spread, which is off by about 0.15 kJ/mol (0.04 kcal/mol) at
the default force constants; stiffer restraints make this smaller.
