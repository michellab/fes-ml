# Alchemical groups and dependencies

## Groups

A group is a named set of alchemical atoms. It holds the modifications that change these atoms.
Each modification has one lambda value for each window, and its options. Most runs have one
group, for example `ligand`.

In a [protocol file](protocol.md), the groups are the `alchemical_groups` section. Each group
has its `atoms` (or a [selection](#atom-selections)) and its `modifications`:

```yaml
alchemical_groups:
  ligand1:
    atoms: "1-5"
    modifications:
      LJSoftCore:    {lambdas: [1.0, 0.8, 0.6, 0.4, 0.2, 0.0, 0.0, 0.0]}
      ChargeScaling: {lambdas: [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.5, 0.0]}
  ligand2:
    atoms: "20-24"
    modifications:
      LJSoftCore:    {lambdas: [1.0, 1.0, 0.8, 0.6, 0.4, 0.2, 0.0,  0.0]}
      ChargeScaling: {lambdas: [1.0, 1.0, 1.0, 1.0, 1.0, 0.5, 0.33, 0.0]}
  cofactor:
    atoms: [40, 41, 42, 43]
    modifications:
      MLInterpolation: {lambdas: [0.0, 0.0, 0.0, 0.2, 0.4, 0.6, 0.8, 1.0]}
      MLPotential: {name: ani2x}
```

In Python, `fes_ml.Group` is a group. `add` gives it a modification, with the lambda values
first and then the options as keyword arguments. `add` returns the group, so you can chain the
calls. Give the groups to `create_alchemical_states`:

```python
from fes_ml import Group

ligand1 = Group("ligand1", atoms="1-5")
ligand1.add("LJSoftCore", [1.0, 0.8, 0.6, 0.4, 0.2, 0.0, 0.0, 0.0])
ligand1.add("ChargeScaling", [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.5, 0.0])

ligand2 = Group("ligand2", atoms="20-24")
ligand2.add("LJSoftCore", [1.0, 1.0, 0.8, 0.6, 0.4, 0.2, 0.0, 0.0])
ligand2.add("ChargeScaling", [1.0, 1.0, 1.0, 1.0, 1.0, 0.5, 0.33, 0.0])

cofactor = Group("cofactor", atoms=[40, 41, 42, 43])
cofactor.add("MLInterpolation", [0.0, 0.0, 0.0, 0.2, 0.4, 0.6, 0.8, 1.0]).add("MLPotential", name="ani2x")

fes.create_alchemical_states(groups=[ligand1, ligand2, cofactor], strategy_name="openff", ...)
```

The atoms are a list of indices, or text with indices and ranges, such as `"0-11, 20"`. A range
includes both ends.

A modification without lambda values gets only options. Use this for a modification that
another modification adds. For example, `MLInterpolation` and `MLCorrection` add `MLPotential`,
and the `name` option of `MLPotential` selects the ML model.

Rules:

- A group name has letters, digits, `_`, `.` and `-`. The name is part of the names of the
  global parameters and the forces of its modifications, for example `lambda_sterics_ligand1`
  and `LJSoftCore:ligand1`. A group named `default` gives global parameters without a suffix,
  for example `lambda_sterics`.
- A group has each modification at most one time.
- All modifications with lambda values have the same number of values: one for each window.
  `None` (`null` in YAML) in a window leaves the modification out of that window.
- Two groups are identical or have no atoms in common. One kind of modification cannot act on
  the same atom in two groups.
- The product of the lambda values of two decoupled groups scales the interactions between
  them. `ChargeScaling` does this for Coulomb, and `LJSoftCore` uses softcore LJ at
  `lambda_a * lambda_b`. The interactions with the rest of the system use the lambda of each
  group.
- Each ML group has its own ML forces and its own global parameter, `lambda_interpolate_<group>`.

fes-ml checks the names of the modifications and the number of lambda values before it builds
anything.

## Atom selections

In a protocol file, a group can give a `selection` in place of `atoms`. A group gives one of
the two.

| Selection | Strategy | Atoms |
|---|---|---|
| `ligand` | openff | All atoms of the ligand, hydrogens included. The openff strategy puts the ligand first, so these are atoms 0 to n - 1. |
| `resname LIG` | openmm, sire | All atoms of the residues with this name. Give one or more names, for example `resname LIG COF`. The openmm strategy reads the name from any of its topology formats. The sire strategy reads it from an Amber topology. |

```yaml
alchemical_groups:
  ligand:
    selection: resname LIG
    modifications:
      ChargeScaling: {lambdas: [1.0, 0.5, 0.0, 0.0]}
      LJSoftCore:    {lambdas: [1.0, 1.0, 1.0, 0.0]}
```

fes-ml reads the topology once, when it builds the groups. A selection that matches no atom
gives an error.

In Python, give the atoms. To find the atoms of a residue, read the topology with OpenMM:

```python
from fes_ml.alchemical.strategies.openmm_strategy import read_topology

topology = read_topology("system.prm7")
atoms = [atom.index for atom in topology.atoms() if atom.residue.name == "LIG"]
ligand = Group("ligand", atoms=atoms)
```

## Moving from fes-ml 0.4

In fes-ml 0.4, a run gave three separate dictionaries with `"Name:group"` keys:
`alchemical_atoms`, `lambda_schedule` and `modifications_kwargs` (and `emle_kwargs` for EMLE).
fes-ml 1.0 does not accept them. If you give them, fes-ml stops with a `TypeError` that tells
you to give groups. Change your code as follows:

| fes-ml 0.4 | fes-ml 1.0 |
|---|---|
| `alchemical_atoms={"ligand": [0, 1, 2]}` | `ligand = Group("ligand", atoms=[0, 1, 2])` |
| `lambda_schedule={"LJSoftCore:ligand": [1.0, 0.0]}` | `ligand.add("LJSoftCore", [1.0, 0.0])` |
| `modifications_kwargs={"LJSoftCore:ligand": {"alpha": 0.5}}` | `ligand.add("LJSoftCore", [1.0, 0.0], alpha=0.5)` |
| `emle_kwargs={"method": "mechanical"}` | `ligand.add("EMLEPotential", [...], method="mechanical")` |
| a plain list of atoms, and keys without a group (`"LJSoftCore"`) | the group `default`: `Group("default", atoms)` |
| an options key without a group, for all groups | the options in each group |

A group named `default` keeps the names of the global parameters and the forces of 0.4, for
example `lambda_sterics`.

Protocol files of version 1 had the sections `lambda_schedule` and `modifications`, with the
same `"Name:group"` keys. fes-ml 1.0 reads only version 2, and stops with an error for a file of
version 1. Move each lambda row and its options under the modifications of its group, in
`alchemical_groups`, and set `schema_version: 2`:

```yaml
# Version 1
alchemical_groups:
  ligand: {atoms: "0-11"}
lambda_schedule:
  "LJSoftCore:ligand": [1.0, 0.0]
modifications:
  "LJSoftCore:ligand": {alpha: 0.5}
```

```yaml
# Version 2
schema_version: 2
alchemical_groups:
  ligand:
    atoms: "0-11"
    modifications:
      LJSoftCore: {lambdas: [1.0, 0.0], alpha: 0.5}
```

## Dependencies

Each modification class declares how it relates to other modifications:

| Attribute | Meaning |
|---|---|
| `pre_dependencies` | modifications to apply before this one. fes-ml adds them. |
| `post_dependencies` | modifications to apply after this one. fes-ml adds them. |
| `excludes` | modifications not to apply to this group, also if another modification requires them |
| `phase` | the stage that orders modifications with no dependency between them |
| `requires_lambda` | the modification needs lambda values. If they are missing, fes-ml raises a `ValueError` before it applies a modification. |
| `inputs` | keyword arguments that the creation strategy gives, such as `topology` |

A dependency belongs to the group of the modification that requires it, and acts on the same
atoms. For example, `LJSoftCore` in the group `ligand1` requires
`IntraMolecularNonBondedForces` in the group `ligand1`. If several modifications require a
dependency with the same atoms, fes-ml applies it one time. Do not add these dependencies to a
group yourself.

fes-ml applies the modifications in the topological order of this graph. The phase, then the
name, decide between modifications with no order in the graph. So the result does not depend on
the order of the modifications or on the group names:

| Phase | What happens |
|---|---|
| `PREPARE` | read the unmodified system (copy the intramolecular nonbonded terms) |
| `PARAMETERS` | change nonbonded parameters or add nonbonded forces |
| `POTENTIALS` | add ML or embedding potentials |
| `INTERPOLATION` | combine forces |
| `CLEANUP` | remove the terms that other modifications replaced |

To see the graph for the lambda values of one window:

```python
from fes_ml.alchemical import Alchemist

alchemist = Alchemist()
alchemist.create_alchemical_graph({"LJSoftCore": 0.5, "MLInterpolation": 0.5})
print(alchemist.application_order())
```
