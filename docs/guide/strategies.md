# Creation strategies

A creation strategy builds the unmodified OpenMM System from your input. Then the modifications
change it. In a [protocol file](protocol.md), the strategy is `system.strategy`, and the
`dynamics` section gives the common options of all strategies. In Python, give `strategy_name`
to `create_alchemical_states`, and give the options of the strategy as keyword arguments to the
same call.

| Strategy | Input | Extra |
|---|---|---|
| `openmm` | Topology and coordinate files: Amber, GROMACS, CHARMM, or PDB with OpenMM force fields | none |
| `openff` (default) | SMILES or SDF files and a force field. Packmol builds the box. | `openff` |
| `sire` | Amber topology and coordinates, or other files that Sire reads | `sire` |

To start from files that you prepared, use the `openmm` strategy. Sire is optional: only the
`sire` strategy needs it.

Before 0.3.0, the default was `"sire"`. If you give `top_file` or `crd_file` without
`strategy_name`, fes-ml stops with an error that tells you to give `strategy_name="sire"`.

## OpenMM

The openmm strategy reads the files with the readers of OpenMM. The extension of the topology
file chooses the reader:

| Format | Topology | Coordinates | Parameters |
|---|---|---|---|
| Amber | `.prm7`, `.parm7`, `.prmtop` | `.rst7`, `.inpcrd`, `.crd`, `.ncrst` | in the topology |
| GROMACS | `.top` | `.gro` | in the topology, and the files it includes (`include_dir`) |
| CHARMM | `.psf` | `.crd`, `.cor` or `.pdb` | `parameter_files` (`.prm`, `.rtf`, `.str`) |
| PDB, PDBx | `.pdb`, `.cif` | the same file | `force_fields` (OpenMM XML files) |

The box comes from the coordinates file. A system without a box has no periodic boundaries and
no barostat.

In a protocol file:

```yaml
system:
  strategy: openmm
  topology: system.prm7
  coordinates: system.rst7

dynamics:
  temperature: 298.15 K
  pressure: 1 atm
  timestep: 2 fs
  nonbonded: {method: pme, cutoff: 10 A}
```

A PDB file needs OpenMM force fields, in `system.force_fields`. The coordinates are in the PDB
file:

```yaml
system:
  strategy: openmm
  topology: system.pdb
  force_fields: [amber14-all.xml, amber14/tip3p.xml]
```

The other options of the strategy go in `system.options`. For example, the include directory of
a GROMACS topology, or the parameter files of CHARMM:

```yaml
system:
  strategy: openmm
  topology: system.psf
  coordinates: system.crd
  options:
    parameter_files: [par_all36_cgenff.prm, top_all36_cgenff.rtf, toppar_water_ions.str]
```

In Python:

```python
import openmm.unit as unit

fes.create_alchemical_states(
    groups=[ligand],
    strategy_name="openmm",
    topology_file="system.prm7",
    coordinates_file="system.rst7",
    temperature=298.15 * unit.kelvin,
    pressure=1.0 * unit.atmosphere,
    timestep=2.0 * unit.femtosecond,
    cutoff=1.0 * unit.nanometer,
    constraints="h-bonds",
)
```

These are the options, with their defaults:

| Option | Default | Meaning |
|---|---|---|
| `temperature`, `pressure` | `298.15 K`, `None` | `None` gives no barostat. |
| `timestep`, `friction` | `1 fs`, `1 /ps` | Of the `LangevinMiddleIntegrator`. |
| `nonbonded_method` | `"pme"` | `"pme"`, `"reaction-field"` or `"none"`. |
| `cutoff` | `1 nm` | The nonbonded cutoff. |
| `constraints` | `"h-bonds"` | `"h-bonds"` (and rigid water) or `"none"`. |
| `dispersion_correction` | `True` | The long-range dispersion correction of the LJ terms. |
| `ewald_error_tolerance` | `5e-4` | The error tolerance of PME. |
| `hydrogen_mass` | `None` | Repartition the mass of the hydrogens to this value. |
| `force_fields` | `None` | OpenMM XML files, for a PDB or PDBx topology. |
| `parameter_files` | `None` | CHARMM parameter files, for a `.psf` topology. |
| `include_dir` | `None` | The include directory of a GROMACS topology. |
| `platform` | fastest | The name of an OpenMM platform, for example `"CUDA"`. |

A plain number is in the units of OpenMM: K, bar, ps, nm, amu. In a protocol file,
`ewald_error_tolerance` is `dynamics.nonbonded.ewald_error_tolerance`, `hydrogen_mass` is
`dynamics.hydrogen_mass` (such as `3 amu`), and `parameter_files` and `include_dir` go in
`system.options`.

The dispersion correction is on by default. The protocol default of the sire strategy has it
off. With the same settings, the two strategies give the same nonbonded energy for benzene in
water. To turn it off in a protocol file, set `dynamics.nonbonded.dispersion_correction: false`.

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

The sire strategy needs the `sire` extra. In a protocol file, give `strategy: sire`, with
`topology` and `coordinates`. In Python, the dynamics options follow the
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

`EMLEPotential` works with all strategies, and does not need Sire. See
[EMLE embedding](emle.md):

```python
ligand.add("EMLEPotential", [0.0, 0.5, 1.0], method="electrostatic")
```

fes-ml 1.0 does not accept the `emle_kwargs` argument of 0.4. Give the options to
`EMLEPotential` instead (see [Moving from fes-ml 0.4](groups.md#moving-from-fes-ml-04)).
