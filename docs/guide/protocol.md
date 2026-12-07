# Protocol files

A protocol file describes a complete run in YAML: the system, the alchemical groups with their
modifications and lambda values, the dynamics, the sampling and the output. Use protocol
files first. Use the [Python API](running.md) when you need more control, for example your own
integrator or reporters.

The `fes-ml` command checks and runs a protocol file. It needs the `protocol` extra (PyYAML and pydantic).

```bash
fes-ml validate protocol.yaml               # check the file, and show a summary
fes-ml validate protocol.yaml --resolved    # show the file with every default
fes-ml run protocol.yaml                    # run all windows, then MBAR
fes-ml run protocol.yaml --window 3         # run one window (one job per window)
fes-ml analyse protocol.yaml                # MBAR on the windows that ran
fes-ml schema > fes-ml-protocol.schema.json # the JSON Schema of protocol files
```

`fes-ml validate` reports all the problems in the file at once, each with its place in the file.
For example: `dynamics.temprature: unknown key. Did you mean 'temperature'?`. Run it before you
submit jobs.

Pydantic models define the format (`fes_ml.protocol.ProtocolModel`): the keys of each section,
their types and their defaults. `fes-ml schema` prints the JSON Schema of the format. Editors with
YAML support (for example VS Code with the YAML extension) use it to complete keys and to mark
errors while you type. Add this line at the top of a protocol file:

```yaml
# yaml-language-server: $schema=fes-ml-protocol.schema.json
```

fes-ml 1.0 reads only version 2. A file of version 1, with the sections `lambda_schedule` and
`modifications`, gives an error. See [Moving from fes-ml 0.4](groups.md#moving-from-fes-ml-04)
to change it.

A protocol file gives the same arguments as the Python API. To see the arguments of
`FES.create_alchemical_states` that a file gives, use
`fes_ml.protocol.load(path).create_kwargs()`.

## Example

This file decouples benzene from water. The
[examples](https://github.com/michellab/fes-ml/tree/main/examples/protocols) have a protocol
file for each task.

```yaml
schema_version: 2
name: benzene

system:
  strategy: openff
  ligand: {smiles: "c1ccccc1"}
  solvent: {smiles: "O", count: 1000}

alchemical_groups:
  ligand:
    atoms: "0-11"                   # benzene is the first molecule
    modifications:                  # 11 windows: the charges first, then the LJ terms
      ChargeScaling:
        lambdas: [1.0, 0.66, 0.33, 0.0, 0.0,  0.0, 0.0,  0.0, 0.0,  0.0, 0.0]
      LJSoftCore:
        lambdas: [1.0, 1.0,  1.0,  1.0, 0.85, 0.7, 0.55, 0.4, 0.25, 0.1, 0.0]
        include_attraction: true
        include_repulsion: true

dynamics:
  temperature: 298.15 K
  pressure: 1 atm
  timestep: 2 fs

sampling:
  equilibration: {steps: 50_000}
  production: {iterations: 1000, steps_per_iteration: 500}

output: {directory: results}
```

## Sections

A quantity is text with a unit, for example `298.15 K`, `1 fs` or `0.002 ps`, `10 A` or `1 nm`,
`1 atm` or `1 bar`, and `1 /ps`. A path is relative to the directory of the protocol file.

| Key | Default | Meaning |
|---|---|---|
| `schema_version` | `2` | The version of the format. fes-ml reads only version 2. |
| `name` | `fes` | Names the output files. |
| `description` | `""` | Free text. |
| `system.strategy` | `openff` | `openmm`, `openff` or `sire` (see [strategies](strategies.md)). |
| `system.topology`, `system.coordinates` | | openmm: Amber, GROMACS, CHARMM, PDB or PDBx files (a PDB or PDBx file needs no coordinates). sire: Amber files, or other files that Sire reads. |
| `system.ligand` | | openff: `{smiles: ...}` or `{sdf: path}`. |
| `system.solvent` | none (vacuum) | openff: `{smiles: ..., count: n}` or `{sdf: path, count: n}`. |
| `system.force_fields` | strategy default | openff: force field files. openmm: OpenMM XML files, only for a PDB or PDBx topology. |
| `system.options` | `{}` | Other options of the strategy, passed as they are. For example, `include_dir` (GROMACS) or `parameter_files` (CHARMM) of the openmm strategy. |
| `alchemical_groups.<group>.atoms` | | Atom indices: a list, or text such as `"0-11, 20"` (see [groups](groups.md)). Give `atoms` or `selection`. |
| `alchemical_groups.<group>.selection` | | In place of `atoms`: `ligand` (openff: all atoms of the ligand), or `resname LIG` (openmm and sire: all atoms of the residues with these names). See [selections](groups.md#atom-selections). |
| `alchemical_groups.<group>.preset` | | A lambda schedule preset, in place of the lambda values, for example `{name: decoupling, charge_windows: 4, vdw_windows: 8}` (see [presets](schedules.md#presets)). |
| `alchemical_groups.<group>.modifications.<Name>` | `{}` | A modification of the group, for example `LJSoftCore`: its lambda values and its options. |
| `...modifications.<Name>.lambdas` | | One lambda value (or `null`) for each window. All modifications have the same number of values. At least one modification has them. Without them, the modification gets only options, for example `MLPotential: {name: ani2x}`. |
| `...modifications.<Name>.<option>` | | An option of the modification (see [options](schedules.md#options)). |
| `dynamics.temperature` | required | Temperature of the Langevin integrator. |
| `dynamics.pressure` | `null` | Pressure of the barostat. `null` gives NVT. |
| `dynamics.timestep`, `dynamics.friction` | `1 fs`, `1 /ps` | Of the `LangevinMiddleIntegrator`. |
| `dynamics.constraints` | `h-bonds` | `none` or `h-bonds`. |
| `dynamics.nonbonded.method` | `pme` | `pme`, `reaction-field` or `none` (no periodic boundaries). |
| `dynamics.nonbonded.cutoff` | `10 A` | With OpenFF, the LJ switch starts 1 A before the cutoff. |
| `dynamics.nonbonded.switching_distance` | `null` | openff only: where the LJ switch starts. `null` is 1 A before the cutoff. |
| `dynamics.nonbonded.dispersion_correction` | strategy default | openmm (default `true`) and sire (default off). |
| `dynamics.nonbonded.ewald_error_tolerance` | OpenMM default (`0.0005`) | openmm. The error tolerance of PME. |
| `dynamics.hydrogen_mass` | none | openmm and openff. Move mass from heavy atoms to their hydrogens, such as `3 amu`, for a longer time step. |
| `dynamics.platform` | fastest | openmm and sire. The OpenMM platform, for example `CUDA`, in any case. With openff, choose the GPU with `CUDA_VISIBLE_DEVICES`. |
| `dynamics.shared_context` | `false` | Run all windows in one Context (see [running](running.md#one-context-for-all-windows)). |
| `dynamics.mts.slow` | | Multiple time stepping: the modifications whose forces run once per time step, for example `[MLCorrection]` (see [below](#multiple-time-stepping)). |
| `dynamics.mts.inner_steps` | `2` | How many times the other forces run in one time step. |
| `sampling.minimisation.max_iterations` | `1000` | `0` minimises until the energy converges. |
| `sampling.minimisation.tolerance` | `null` | The largest force at the end, in kJ/mol/nm. `null` is 10. |
| `sampling.equilibration.steps` | `0` | Steps of equilibration of each window. |
| `sampling.production.method` | `independent` | `independent`, `replica-exchange` or `switching` (see below). |
| `sampling.production.iterations` | required | Samples in each window. With `switching`: switches in each direction. |
| `sampling.production.steps_per_iteration` | required | Steps between samples. With `switching`: equilibrium steps before each switch. |
| `sampling.switching.steps` | | With `switching`: the steps of each switch. |
| `sampling.switching.directions` | `both` | With `switching`: `both`, `forward` or `reverse`. |
| `sampling.switching.lambda_interval` | `1` | With `switching`: the steps between changes of lambda. |
| `execution.windows` | `all` | The windows that `fes-ml run` runs: `all`, or a list. |
| `checkpoint.every` | `10` | Iterations between checkpoints. `0` turns them off. |
| `checkpoint.restart` | `true` | Continue windows from their checkpoints, and skip complete windows. |
| `output.directory` | `.` | Where the run writes its files. |
| `output.trajectory_every` | `0` | Steps between trajectory frames. `0` writes no trajectory. A restart appends to the trajectory, so frames written after the last checkpoint appear twice. |
| `analysis.discard`, `analysis.decorrelate` | `0`, `true` | The samples that MBAR uses (see [analysis](analysis.md#free-energies-with-mbar)). |
| `legs` | `{}` | Two legs, each with its changes to the protocol (see below). |
| `sampling.seed` | none | An integer from 1 makes the run reproducible: integrator, velocities and swaps. |

## Start from your own files

The openmm strategy reads topology and coordinate files: Amber, GROMACS, CHARMM, or PDB with
OpenMM force fields (see [strategies](strategies.md#openmm)). A group can select the ligand by
its residue name, and a preset can give the lambda values:

```yaml
system:
  strategy: openmm
  topology: ligand_in_water.prm7
  coordinates: ligand_in_water.rst7

alchemical_groups:
  ligand:
    selection: resname LIG            # all atoms of the residues named LIG
    preset: {name: decoupling, charge_windows: 4, vdw_windows: 8}    # 11 windows
    modifications:
      LJSoftCore: {include_attraction: true}                         # options only

dynamics:
  temperature: 298.15 K
  pressure: 1 atm
  timestep: 2 fs
  nonbonded: {method: pme, cutoff: 10 A}
```

`fes-ml validate --resolved` shows the lambda values of the preset.

## Multiple time stepping

`dynamics.mts` runs the expensive forces, for example an ML correction, less often than the MM
forces. `timestep` is the outer time step. The forces of the modifications in `slow` run once
per time step. All other forces run `inner_steps` times per time step:

```yaml
dynamics:
  temperature: 298.15 K
  timestep: 2 fs                    # the outer time step
  mts:
    slow: [MLCorrection]            # once per time step
    inner_steps: 2                  # all other forces: every 1 fs
```

`MLPotential` or `MLInterpolation` in `slow` also puts the forces of the ML model in the slow
group. Multiple time stepping does not work with `dynamics.shared_context` yet. See
[running](running.md#multiple-time-stepping) for the Python form.

## Output files

`fes-ml run` writes these files to the output directory:

- `resolved.yaml`: the protocol with every default, and the fes-ml version.
- `window_<k>/`: one directory for each window. It holds the checkpoint (`<name>.pickle`), the
  OpenMM state, the [window output file](analysis.md#window-output-files)
  (`<name>_window_<k>.h5`), the provenance and the trajectory.
- `result.json`: the MBAR result, when all windows are complete.

## One window per job

Each window has its own directory, so separate jobs can run windows at the same time. For
example, with a Slurm array:

```bash
#SBATCH --array=0-10
fes-ml run protocol.yaml --window $SLURM_ARRAY_TASK_ID --no-analysis
```

When all jobs are complete, run `fes-ml analyse protocol.yaml`. If you run a window again, it
continues from its checkpoint. A complete window does not run again.
[`submit_windows.slurm`](https://github.com/michellab/fes-ml/blob/main/examples/protocols/submit_windows.slurm)
is a complete script.

## Two legs

A transfer or binding free energy needs two runs, or legs: the solute decoupled in two
environments. `legs` gives both legs in one file. Each leg is the protocol with the changes of
the leg. fes-ml updates each section key by key. Each leg runs in `<output.directory>/<leg>/`.
The result is the free energy of the first leg minus that of the second leg. The uncertainties
add in quadrature. The result is in `result.json` in the output directory.

For a hydration free energy, decouple in vacuum first and in water second:

```yaml
legs:
  vacuum:
    system: {solvent: null}
    dynamics: {pressure: null, nonbonded: {method: none}}
  water: {}
```

For a binding free energy, put the solvent leg first and the complex leg second (see
[binding](binding.md#a-protocol-file)). The analysis adds the standard-state correction of the
restraint to the complex leg. `fes-ml run --window k` runs window k of both legs, so one Slurm
array runs both legs.

## Replica exchange

With `sampling.production.method: replica-exchange`, all windows run together in one job, with
swaps of configurations between neighbour windows (see
[replica exchange](running.md#replica-exchange)). `--window` and `execution.windows` cannot
select windows.

The checkpoint (`<name>.pickle`), the window output files (`<name>_window_<k>.h5`), the
provenance and the swap statistics (`<name>_replica_exchange.json`) are in the output directory.
`result.json` has the acceptance rates of the swaps too.
The trajectories are in the window directories. If you run the protocol again, it continues from
the checkpoint.

```yaml
sampling:
  production: {method: replica-exchange, iterations: 1000, steps_per_iteration: 500}
```

## Non-equilibrium switching

With `sampling.production.method: switching`, `fes-ml run` runs
[non-equilibrium switches](running.md#non-equilibrium-switching) between the first and the last
window. It does not sample the windows between them. It needs `dynamics.shared_context: true`,
and runs in one job. For example, MM to ML/MM and back:

```yaml
alchemical_groups:
  ligand:
    atoms: "0-11"
    modifications:
      MLInterpolation: {lambdas: [0.0, 1.0]}

dynamics:
  temperature: 298.15 K
  shared_context: true

sampling:
  equilibration: {steps: 100_000}               # of each end state
  production: {method: switching, iterations: 100, steps_per_iteration: 2_000}
  switching: {steps: 5_000, directions: both}
```

The run minimises and equilibrates the end states that start switches. Then it runs `iterations`
switches of `switching.steps` steps in each direction, with `steps_per_iteration` steps of
equilibrium dynamics before each switch. It writes `<name>_switching.h5` and `result.json`
(Jarzynski and BAR, see [analysis](analysis.md#free-energies-from-switches)) to the output
directory.

If you run the protocol again, a complete run does not run again. An incomplete run minimises
and equilibrates the end states again, and adds the missing switches to the works file.
`analysis.discard` and `analysis.decorrelate` do not apply. With `legs`, each leg runs its
switches, and the result is the first leg minus the second, as for windows.
