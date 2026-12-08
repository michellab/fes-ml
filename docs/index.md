# fes-ml

fes-ml runs alchemical free energy calculations on [OpenMM](https://openmm.org), with MM and
hybrid machine learning / molecular mechanics (ML/MM) potentials.

You choose [groups](guide/groups.md) of alchemical atoms. Each group gets the
[modifications](guide/schedules.md) that change it between the end states, with one lambda value
for each window: decoupling (`LJSoftCore`, `ChargeScaling`), MM to ML
interpolation (`MLInterpolation`, `MLCorrection`), electrostatic embedding (`EMLEPotential`), a
binding restraint (`BoreschRestraint`), and others. fes-ml builds one state for each lambda
window, samples the windows, and computes the free energy.

## Quick start

A [protocol file](guide/protocol.md) describes the run. This one decouples benzene from water:

```yaml
name: benzene

system:
  strategy: openff
  ligand: {smiles: "c1ccccc1"}
  solvent: {smiles: "O", count: 1000}

alchemical_groups:
  ligand:
    atoms: "0-11"                     # benzene is the first molecule
    modifications:                    # lambda values: one for each window
      ChargeScaling: {lambdas: [1.0, 0.5, 0.0, 0.0,  0.0, 0.0,  0.0]}
      LJSoftCore:    {lambdas: [1.0, 1.0, 1.0, 0.75, 0.5, 0.25, 0.0]}

dynamics:
  temperature: 298.15 K
  pressure: 1 atm
  timestep: 1 fs
  shared_context: true              # one System and Context for all windows: much faster

sampling:
  equilibration: {steps: 100_000}
  production: {iterations: 1000, steps_per_iteration: 1000}

output: {directory: results}
```

Check it, run it, and compute the free energy with MBAR:

```bash
fes-ml validate benzene.yaml
fes-ml run benzene.yaml               # all windows, then MBAR
fes-ml run benzene.yaml --window 3    # or one window in each job
fes-ml analyse benzene.yaml
```

The result is the free energy of the decoupled state minus that of the coupled state. The
[examples](https://github.com/michellab/fes-ml/tree/main/examples) have a protocol file for
each task: a hydration free energy with two legs, an MM to ML/MM correction with EMLE, the same
with non-equilibrium switching, replica exchange, multiple time stepping, and a binding free
energy template.

## Python API

The same calculation from Python:

```python
import glob

from fes_ml import FES, Group, analysis, config_logger

config_logger()  # print the progress messages of fes-ml

ligand = Group("ligand", atoms="0-11")
ligand.add("ChargeScaling", [1.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0])
ligand.add("LJSoftCore", [1.0, 1.0, 1.0, 0.75, 0.5, 0.25, 0.0])

fes = FES(output_prefix="benzene")
fes.create_alchemical_states(
    groups=[ligand],
    smiles_ligand="c1ccccc1",
    smiles_solvent="O",
    shared_context=True,   # one System and Context for all windows: much faster
)
fes.minimize(max_iterations=1000)
fes.equilibrate(100_000)
fes.run_production_batch(niterations=1000, nsteps=1000)   # writes benzene_window_<k>.h5

result = analysis.mbar(analysis.load_windows(glob.glob("benzene_window_*.h5")), decorrelate=True)
print(result.free_energy(unit="kcal/mol"), result.uncertainty(unit="kcal/mol"))
```

## User guide

- [Installation](installation.md): the extras that each feature needs.
- [Protocol files](guide/protocol.md): describe a run in YAML, and run it with `fes-ml`.
- [Running simulations](guide/running.md): the Python API, one window per job, one Context for
  all windows, replica exchange, non-equilibrium switching, multiple time stepping, restarts
  and provenance.
- [Output files and analysis](guide/analysis.md): window files, MBAR, two legs, BAR and
  Jarzynski.
- [Lambda schedules and modifications](guide/schedules.md): what each modification does, and
  schedule presets.
- [EMLE embedding](guide/emle.md): electrostatic embedding of the ML region.
- [Binding free energies](guide/binding.md): Boresch restraints and the standard-state
  correction.
- [Creation strategies](guide/strategies.md): build the system from Amber, GROMACS, CHARMM or
  PDB files, from SMILES with OpenFF, or with Sire.
- [Alchemical groups and dependencies](guide/groups.md): the atoms that change, atom
  selections, and several regions in one run.
- [Writing a modification](guide/extending.md): add your own.
- [Logging](guide/logging.md).
- [API reference](api/fes.md).
