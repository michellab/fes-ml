# Lambda schedules and modifications

A modification changes the alchemical atoms of a [group](groups.md) between the end states. It
has one lambda value for each window. Together, the lambda values of all modifications are the
lambda schedule. All modifications have the same number of values.

In a [protocol file](protocol.md), the lambda values go under the modification, in its group:

```yaml
alchemical_groups:
  ligand:
    atoms: "0-11"
    modifications:
      ChargeScaling: {lambdas: [1.0, 0.66, 0.33, 0.0, 0.0,  0.0, 0.0,  0.0, 0.0,  0.0, 0.0]}
      LJSoftCore:    {lambdas: [1.0, 1.0,  1.0,  1.0, 0.85, 0.7, 0.55, 0.4, 0.25, 0.1, 0.0]}
```

In Python, they are the second argument of `Group.add`:

```python
from fes_ml import Group

ligand = Group("ligand", atoms="0-11")
ligand.add("ChargeScaling", [1.0, 0.66, 0.33, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
ligand.add("LJSoftCore", [1.0, 1.0, 1.0, 1.0, 0.85, 0.7, 0.55, 0.4, 0.25, 0.1, 0.0])
```

This schedule has 11 windows. It first turns off the charges of the ligand, in steps of a third.
Then it turns off their Lennard-Jones interactions with the environment. Lambda = 1 is the fully
interacting end state.

fes-ml checks the schedule before it builds a state. These schedules raise a `ValueError`: no
modification with lambda values, modifications with different numbers of values, values that
are not finite numbers, and a window where all values are `None`. A value outside [0, 1] gives a
warning. `None` (`null` in YAML) in a window leaves that modification out of that window.

## Presets

A preset gives the lambda values of a common schedule. In a protocol file, give `preset` under
the group, in place of the lambda values:

```yaml
alchemical_groups:
  ligand:
    atoms: "0-11"
    preset: {name: decoupling, charge_windows: 4, vdw_windows: 8}
    modifications:
      LJSoftCore: {include_attraction: true, include_repulsion: true}   # options, no lambdas
```

In Python, use `Group.preset`. Its `options` give the options of the modifications:

```python
ligand = Group("ligand", atoms="0-11")
ligand.preset("decoupling", charge_windows=4, vdw_windows=8,
              options={"LJSoftCore": {"include_attraction": True, "include_repulsion": True}})
```

| Preset | Modifications | Windows |
|---|---|---|
| `decoupling` | `ChargeScaling` from 1 to 0, then `LJSoftCore` from 1 to 0, each in equal steps | `charge_windows` (default 4) + `vdw_windows` (default 8) - 1. The window where the charges reach 0 is the first window of `LJSoftCore`. |
| `ml-interpolation` | `MLInterpolation` from 0 (MM) to 1 (ML/MM) in equal steps | `windows` (default 6) |

The window counts include both ends. For example, `decoupling` with the default counts gives
11 windows:

```
ChargeScaling: [1.0, 0.6667, 0.3333, 0.0, 0.0,    0.0,    0.0,    0.0,    0.0,    0.0,    0.0]
LJSoftCore:    [1.0, 1.0,    1.0,    1.0, 0.8571, 0.7143, 0.5714, 0.4286, 0.2857, 0.1429, 0.0]
```

A modification of the preset can have options in the group, but not lambda values. To see the
lambda values of a protocol file, run `fes-ml validate --resolved`: it shows the lambda values
in place of the preset. Other modifications of the group, for example `MLPotential` with
`ml-interpolation`, go in `modifications` as usual.

## Modifications

| Name | Lambda = 1 | Lambda = 0 | Needs |
|---|---|---|---|
| `LJSoftCore` | LJ 12-6 with the environment | no LJ with the environment (Beutler softcore in between) | |
| `ChargeScaling` | full charges | zero charges (intermolecular electrostatics only) | |
| `MLInterpolation` | ML potential for the alchemical region | MM potential | `ml` extra |
| `MLCorrection` | MM + (ML - MM) delta-learning correction | MM | `ml` extra |
| `EMLEPotential` | EMLE electrostatic embedding ([EMLE](emle.md)) | MM electrostatics | `emle` extra |
| `CustomLJ` | optimised LJ parameters (from an offxml) | original LJ parameters | `openff` extra |
| `BoreschRestraint` | ligand restrained to the receptor ([binding](binding.md)) | no restraint | |

Decoupling keeps the intramolecular interactions of the alchemical region. It removes only the
interactions with the rest of the system. fes-ml adds the modifications that these need, such as
`IntraMolecularNonBondedForces`, by itself. Do not add them to a group (see
[dependencies](groups.md#dependencies)).

## Options

The options of a modification go next to its lambda values. In a protocol file:

```yaml
    modifications:
      LJSoftCore:
        lambdas: [1.0, 1.0, 1.0, 1.0, 0.85, 0.7, 0.55, 0.4, 0.25, 0.1, 0.0]
        include_attraction: true
        include_repulsion: true
      MLPotential: {name: ani2x}
```

In Python, they are keyword arguments of `Group.add`:

```python
ligand.add("LJSoftCore", [1.0, 1.0, 1.0, 1.0, 0.85, 0.7, 0.55, 0.4, 0.25, 0.1, 0.0],
           include_attraction=True, include_repulsion=True)
ligand.add("MLPotential", name="ani2x")
```

The options of each modification are the keyword arguments of its `apply` method. See the
[modification reference](../api/modifications.md).

`MLPotential` has no lambda values, only options. `MLInterpolation` and `MLCorrection` apply it
to the same atoms, and its `name` option selects the model, for example `ani2x`, `ani1ccx` or
`mace-off23-small`.

fes-ml runs ANI, MACE-OFF and AceFF (`aceff-1.1`, `aceff-2.0`) as torch forces on the GPU, in a
CUDA graph. Other options go to openmm-ml. AceFF computes its Coulomb energy without a cutoff
here, which is exact for the ML region and about 6 times faster than openmm-ml's periodic cutoff;
`useCoulombCutoff=True` keeps the cutoff. Other openmm-ml models run as openmm-ml makes them.

If a model cannot run in a CUDA graph (it copies data from the CPU or waits for the GPU during a
step), fes-ml logs a warning and runs it compiled, without the graph, which is slower.

## Lambda as OpenMM global parameters

`LJSoftCore`, `ChargeScaling`, `BoreschRestraint`, `MLInterpolation`, `MLCorrection` and
`EMLEPotential` keep lambda in an OpenMM global parameter. So `context.setParameter(...)` moves
an existing Context to another lambda value. Windows can then [share one
Context](running.md#one-context-for-all-windows), and
[non-equilibrium switches](running.md#non-equilibrium-switching) can change lambda during the
dynamics.

| Modification | Parameter |
|---|---|
| `LJSoftCore` | `lambda_sterics` |
| `ChargeScaling` | `lambda_electrostatics` (NonbondedForce parameter offsets) |
| `MLInterpolation`, `MLCorrection` | `lambda_interpolate` |
| `BoreschRestraint` | `lambda_restraints` |
| `EMLEPotential` | `lambda_emle` (or `lambda_interpolate`, without its own lambda) |

The name gets the suffix `_<group>`, for example `lambda_sterics_ligand` for the
[group](groups.md) `ligand`. The group `default` gives no suffix. `CustomLJ` builds its lambda
into the System.

The option `use_global_parameter: false` of `ChargeScaling` writes the scaled charges into the
System instead. The two forms agree exactly on the Reference platform. On CUDA, the PME of
OpenMM takes a different code path when parameter offsets exist. This shifts the energies by
about 4e-4 kJ/mol (double precision, 5,000 atoms). On the same system, CUDA differs from the
Reference platform by 1e-2 to 6e-2 kJ/mol.
