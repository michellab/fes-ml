# Alchemical groups and dependencies

## Groups

A group is a named set of alchemical atoms with its own lambda values. Give the atoms of each
group one time, as a dictionary. Then add the group name after a colon in the schedule keys:

```python
alchemical_atoms = {
    "ligand1": [1, 2, 3, 4, 5],
    "ligand2": [20, 21, 22, 23, 24],
    "cofactor": [40, 41, 42, 43],
}

lambda_schedule = {
    "LJSoftCore:ligand1":    [1.0, 0.8, 0.6, 0.4, 0.2, 0.0, 0.0, 0.0],
    "ChargeScaling:ligand1": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.5, 0.0],
    "LJSoftCore:ligand2":    [1.0, 1.0, 0.8, 0.6, 0.4, 0.2, 0.0, 0.0],
    "ChargeScaling:ligand2": [1.0, 1.0, 1.0, 1.0, 1.0, 0.5, 0.33, 0.0],
    "MLInterpolation:cofactor": [0.0, 0.0, 0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
}
```

In a [protocol file](protocol.md), the groups are the `alchemical_groups` section, and the keys
are the same: `LJSoftCore:ligand1`.

Rules:

- A plain list of atoms is the `default` group. A schedule key without a group (`"LJSoftCore"`)
  means `"LJSoftCore:default"`. You must declare each group that the schedule uses.
- Two groups are identical or have no atoms in common. One kind of modification cannot act on
  the same atom in two groups.
- The product of the lambda values of two decoupled groups scales the interactions between
  them. `ChargeScaling` does this for Coulomb, and `LJSoftCore` uses softcore LJ at
  `lambda_a * lambda_b`. The interactions with the rest of the system use the lambda of each
  group.
- Each ML group has its own ML forces and its own global parameter, `lambda_interpolate_<group>`.
- fes-ml looks up `modifications_kwargs` by `Name:group` first, then by `Name`.

## Dependencies

Each modification class declares how it relates to other modifications:

| Attribute | Meaning |
|---|---|
| `pre_dependencies` | modifications to apply before this one. fes-ml adds them. |
| `post_dependencies` | modifications to apply after this one. fes-ml adds them. |
| `excludes` | modifications not to apply to this group, also if another modification requires them |
| `phase` | the stage that orders modifications with no dependency between them |
| `requires_lambda` | the modification needs a lambda value. If one is missing, fes-ml raises a `ValueError` before it applies a modification. |
| `inputs` | keyword arguments that the creation strategy gives, such as `topology` |

A dependency belongs to the group of the modification that requires it, and acts on the same
atoms. For example, `LJSoftCore:ligand1` requires `IntraMolecularNonBondedForces:ligand1`. If
several modifications require a dependency with the same atoms, fes-ml applies it one time.

fes-ml applies the modifications in the topological order of this graph. The phase, then the
name, decide between modifications with no order in the graph. So the result does not depend on
the order of the schedule keys or on the group names:

| Phase | What happens |
|---|---|
| `PREPARE` | read the unmodified system (copy the intramolecular nonbonded terms) |
| `PARAMETERS` | change nonbonded parameters or add nonbonded forces |
| `POTENTIALS` | add ML or embedding potentials |
| `INTERPOLATION` | combine forces |
| `CLEANUP` | remove the terms that other modifications replaced |

To see the graph for a schedule:

```python
from fes_ml.alchemical import Alchemist

alchemist = Alchemist()
alchemist.create_alchemical_graph({"LJSoftCore": 0.5, "MLInterpolation": 0.5})
print(alchemist.application_order())
```
