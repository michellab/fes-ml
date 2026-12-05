# Writing a modification

A modification is a subclass of `BaseModification`, with a `NAME` and an `apply` method that
changes an OpenMM System. This modification scales the masses of the alchemical atoms:

```python
from typing import List

import openmm as mm

from fes_ml.alchemical.modifications.base_modification import BaseModification, Phase


class MassScalingModification(BaseModification):
    NAME = "MassScaling"
    phase = Phase.PARAMETERS
    requires_lambda = True  # the modification needs lambda values

    def apply(self, system: mm.System, alchemical_atoms: List[int], lambda_value: float,
              factor: float = 2.0, *args, **kwargs) -> mm.System:
        for index in alchemical_atoms:
            mass = system.getParticleMass(index)
            system.setParticleMass(index, mass * (1 + (factor - 1) * lambda_value))
        return system
```

`apply` gets the System, the atoms of its group, its lambda value, its options, and the inputs
that it declares. It must accept `**kwargs`, because the strategies give extra keyword
arguments.

## Registering it

In a script, register the class before you create the states:

```python
from fes_ml.alchemical import Alchemist

Alchemist.register_modification("MassScaling", MassScalingModification)
```

In a package, use an entry point. fes-ml then finds the modification when you import it:

```toml
[project.entry-points."alchemical.modifications"]
MassScaling = "my_package.mass_scaling:MassScalingModification"
```

Then use it as a built-in modification, with its lambda values and options:
`ligand.add("MassScaling", [0.0, 0.5, 1.0], factor=3.0)`. A modification from an entry point also
works in [protocol files](protocol.md):
`MassScaling: {lambdas: [0.0, 0.5, 1.0], factor: 3.0}` under the modifications of a group.

## Dependencies and inputs

- Put the modifications that must run before or after yours in `pre_dependencies` and
  `post_dependencies`. Put the modifications that must not run with yours in `excludes`. See
  [groups and dependencies](groups.md#dependencies).
- If `apply` needs data that only the creation strategy has, declare it:
  `inputs = ("topology",)`. The strategy then gives it as a keyword argument, computed one time
  for each group. Both strategies give `topology` (OpenMM). The OpenFF strategy also gives
  `positions`, `topology_off` and `original_offxml`.
- To let a Context change your lambda without a new System, keep lambda in an OpenMM global
  parameter with the name `self.lambda_parameter`, and set the class attribute
  `LAMBDA_PARAMETER` (for example `"lambda_mass"`). fes-ml adds the suffix `_<group>` for named
  groups. Windows can then [share one Context](running.md#one-context-for-all-windows), and
  [switches](running.md#non-equilibrium-switching) can change lambda.
- In a group, `self.alchemical_group` is the group name, and `self.alchemical_context` gives
  access to the modifications of the other groups (see `LJSoftCoreModification` for an example).

## Testing it

Test against an independent reference, not against fes-ml itself: a closed-form energy, or plain
OpenMM on the unmodified system with the parameters changed by hand. `tests/reference/oracle.py`
has helpers for this. See
[CONTRIBUTING](https://github.com/michellab/fes-ml/blob/main/CONTRIBUTING.md).
