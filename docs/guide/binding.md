# Binding free energies with Boresch restraints

An absolute binding free energy decouples the ligand two times: in the complex and in solvent.
In the complex, a decoupled ligand drifts out of the binding site. A Boresch restraint holds it
there. The restraint is the `BoreschRestraint` modification, with its own lambda
(`lambda_restraints`): lambda = 1 turns the restraint on, and lambda = 0 turns it off.

## The restraint

Three receptor atoms (P1, P2, P3) and three ligand atoms (L1, L2, L3) define six coordinates
(Boresch et al., J. Phys. Chem. B 107, 9535 (2003)): the distance P1-L1, the angles P2-P1-L1
and P1-L1-L2, and the dihedrals P3-P2-P1-L1, P2-P1-L1-L2 and P1-L1-L2-L3. Each coordinate has a
harmonic restraint to its value in the reference structure (the starting positions).

If you do not give the anchor atoms, fes-ml chooses them from the starting structure:

- ligand: three bonded heavy atoms, starting from the atom nearest the centre of the ligand.
- receptor: C-alpha atoms (heavy atoms if there are none, as in a host), with P1-L1 near 0.6 nm
  and each angle between 30 and 150 degrees, near 90.

A structure from equilibrated dynamics gives a better restraint than a crystal structure. To
choose the atoms yourself, give `receptor_anchors` (P1, P2, P3) and `ligand_anchors` (L1, L2,
L3). The ligand atoms must be alchemical.

| Option | Default | Meaning |
|---|---|---|
| `receptor_anchors` | chosen | receptor atoms P1, P2, P3 |
| `ligand_anchors` | chosen | ligand atoms L1, L2, L3 |
| `receptor_atoms` | not ligand, water or ions | the atoms from which fes-ml chooses the receptor anchors |
| `k_distance` | 4184 kJ/mol/nm^2 (10 kcal/mol/A^2) | force constant of the distance |
| `k_angle` | 41.84 kJ/mol/rad^2 (10 kcal/mol/rad^2) | force constant of each angle |
| `k_dihedral` | 41.84 kJ/mol/rad^2 | force constant of each dihedral |
| `forceGroup` | 0 | force group of the restraint |

## The complex leg

Turn the restraint on first, with the ligand fully coupled. Then decouple the ligand with the
restraint on:

```python
from fes_ml import Group

ligand = Group("ligand", atoms="4000-4029")
ligand.add("BoreschRestraint", [0.0, 0.25, 0.5, 1.0, 1.0,  1.0,  1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
ligand.add("ChargeScaling",    [1.0, 1.0,  1.0, 1.0, 0.66, 0.33, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
ligand.add("LJSoftCore",       [1.0, 1.0,  1.0, 1.0, 1.0,  1.0,  1.0, 0.8, 0.6, 0.4, 0.2, 0.1, 0.0])
```

To choose the anchor atoms, give them as options:
`ligand.add("BoreschRestraint", [...], receptor_anchors=[1500, 1498, 1520], ligand_anchors=[4005, 4006, 4010])`.

The solvent leg is the same, without `BoreschRestraint`.

## Putting the legs together

`dG_complex` and `dG_solvent` are the free energies of the two legs, from the first window to the
last window (from MBAR). The standard binding free energy is

    dG_bind = dG_solvent - dG_complex - dG_release

`dG_release` is the free energy of the release of the restrained, decoupled ligand into the
standard volume (1 mol/L). It is analytical:
`BoreschRestraintModification.standard_state_correction(restraint, temperature)`. In most cases,
it is negative.

The window files record the restraint (anchors, reference values and force constants). So the
analysis adds `dG_release` to the complex leg. It releases the restraint as it is in the last
state, where the ligand is decoupled: with λ below 1 there, the force constants are multiplied by
λ, and with λ = 0 there is no correction. Put the solvent leg first and the complex leg
second: then two [legs](protocol.md#two-legs) in a protocol file, or
`fes-ml-analyse --leg solvent ... --leg complex ...`, give `dG_bind` directly.

The correction treats the `sin(theta)` of each angle as constant over its spread. At the default
force constants, this gives an error of about 0.15 kJ/mol (0.04 kcal/mol). Stiffer restraints
make the error smaller.

## A protocol file

A protocol file with two legs does the full calculation. The solvent leg is the protocol itself.
The complex leg changes the input files and the atoms of the ligand, and adds the restraint to
the modifications of the ligand:

```yaml
system:
  strategy: openmm
  topology: solvent/ligand.prm7
  coordinates: solvent/ligand.rst7

alchemical_groups:
  ligand:
    atoms: "0-29"
    modifications:
      ChargeScaling:
        lambdas: [1.0, 1.0, 1.0, 1.0, 0.66, 0.33, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
      LJSoftCore:
        lambdas: [1.0, 1.0, 1.0, 1.0, 1.0,  1.0,  1.0, 0.8, 0.6, 0.4, 0.2, 0.1, 0.0]

legs:
  solvent: {}
  complex:
    system: {topology: complex/complex.prm7, coordinates: complex/complex.rst7}
    alchemical_groups:
      ligand:
        atoms: "4000-4029"
        modifications:
          BoreschRestraint:
            lambdas: [0.0, 0.25, 0.5, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
```

The leg keeps the modifications of the protocol and adds `BoreschRestraint`, because fes-ml
updates the sections of a leg key by key.

If the ligand has the same residue name in both files, give `selection: resname LIG` in place
of `atoms` (see [selections](groups.md#atom-selections)). Then the complex leg needs no atoms.

[`binding_boresch_template.yaml`](https://github.com/michellab/fes-ml/blob/main/examples/protocols/binding_boresch_template.yaml)
is a complete template. You supply the input files.

## A complex with the openff strategy

The openff strategy also builds a complex. Give the PDB file of the full system (ligand, protein, water and ions, with
a box) as the option `topology_pdb`, and a protein force field:

```yaml
system:
  strategy: openff
  ligand: {sdf: ligand.sdf}
  solvent: {smiles: "[H:2][O:1][H:3]"}
  force_fields: [openff_unconstrained-2.0.0.offxml, ff14sb_off_impropers_0.0.4.offxml, tip3p.offxml]
  options: {topology_pdb: /path/to/complex.pdb}
```

The order matters: the last match wins. With ff14SB before OpenFF, the protein has the charges of ff14SB, but the
Lennard-Jones and bonded terms of OpenFF.

`atoms` of the alchemical group are the atoms of the ligand in the PDB file. For `EMLEPotential` with `vdw: contmie`,
add a force field with an `<XDMDispersion>` section: it gives the polarizability and C6 of each protein atom. An
`<XDMWall>` section gives the height of the ContMie wall for each atom type.
