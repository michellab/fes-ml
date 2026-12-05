# Creation strategies

A creation strategy builds the unmodified OpenMM System from your input. Then the modifications
change it. To choose a strategy, give `strategy_name` to `create_alchemical_states`, and give
the options of the strategy as keyword arguments to the same call. In a
[protocol file](protocol.md), the strategy is `system.strategy`, and the `dynamics` section
gives the common options for both strategies.

| `strategy_name` | Input | Extra |
|---|---|---|
| `"openff"` (default) | SMILES or SDF files and a force field. Packmol builds the box. | `openff` |
| `"sire"` | Amber topology and coordinates, or other files that Sire reads: `top_file`, `crd_file` | `sire` |

Before 0.3.0, the default was `"sire"`. If you give `top_file` or `crd_file` without
`strategy_name`, fes-ml stops with an error that tells you to give `strategy_name="sire"`.

## OpenFF

The OpenFF strategy builds the system with the OpenFF toolkit and Interchange:

```python
import openmm.unit as unit

from fes_ml import Group

ligand = Group("ligand", atoms="0-11")
ligand.add("ChargeScaling", [1.0, 0.5, 0.0, 0.0, 0.0])
ligand.add("LJSoftCore", [1.0, 1.0, 1.0, 0.5, 0.0])

fes.create_alchemical_states(
    groups=[ligand],
    strategy_name="openff",
    smiles_ligand="c1ccccc1",
    smiles_solvent="O",
    packmol_kwargs={"number_of_copies": {"solvent": 1000}},
    forcefields=["openff_unconstrained-2.0.0.offxml", "tip3p.offxml"],
    temperature=298.15 * unit.kelvin,
    pressure=1.0 * unit.atmosphere,
    timestep=2.0 * unit.femtosecond,
)
```

Without `smiles_solvent` (or `sdf_file_solvent`), the ligand is in vacuum. The dynamics settings
are those of the Interchange
[`MDConfig`](https://docs.openforcefield.org/projects/interchange/en/stable/_autosummary/openff.interchange.components.mdconfig.MDConfig.html).
These are the defaults:

```python
from openff.units import unit as offunit

mdconfig_dict = {
    "periodic": True,
    "constraints": "h-bonds",
    "vdw_method": "cutoff",
    "vdw_cutoff": offunit.Quantity(12.0, "angstrom"),
    "mixing_rule": "lorentz-berthelot",
    "switching_function": True,
    "switching_distance": offunit.Quantity(11.0, "angstrom"),
    "coul_method": "pme",
    "coul_cutoff": offunit.Quantity(12.0, "angstrom"),
}
```

The solvation options go in `packmol_kwargs`, which fes-ml gives to the `pack_box` function of
Interchange. For example, a ligand in a cubic box of cyclohexane:

```python
packmol_kwargs = {"mass_density": 0.779 * offunit.gram / offunit.milliliter}
```

The OpenFF strategy uses the fastest OpenMM platform. To choose the GPU, set
`CUDA_VISIBLE_DEVICES`. For all the options, including `partial_charges_method`,
`hydrogen_mass` and `integrator`, see the [strategy reference](../api/strategies.md).

## Sire

The dynamics options follow the
[conventions of Sire](https://sire.openbiosim.org/cheatsheet/openmm.html#choosing-options):

```python
dynamics_kwargs = {
    "timestep": "1fs",
    "cutoff_type": "PME",
    "cutoff": "12A",
    "constraint": "h_bonds",
    "integrator": "langevin_middle",
    "temperature": "298.15K",
    "pressure": "1atm",
    "platform": "cuda",
    "map": {"use_dispersion_correction": True, "tolerance": 0.0005},
}

fes.create_alchemical_states(
    groups=[ligand],
    strategy_name="sire",
    top_file="system.prm7",
    crd_file="system.rst7",
    dynamics_kwargs=dynamics_kwargs,
)
```

The results can depend on the Sire version that built the system. The
[provenance records](running.md#provenance) of each window give this version.

## EMLE

`EMLEPotential` works with both strategies, and does not need Sire. See
[EMLE embedding](emle.md):

```python
ligand.add("EMLEPotential", [0.0, 0.5, 1.0], method="electrostatic")
```

fes-ml 1.0 does not accept the `emle_kwargs` argument of 0.4. Give the options to
`EMLEPotential` instead (see [Moving from fes-ml 0.4](groups.md#moving-from-fes-ml-04)).
