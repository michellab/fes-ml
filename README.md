# fes-ml

![Continuous Integration](https://github.com/michellab/fes-ml/actions/workflows/main.yaml/badge.svg)
![Test Coverage](https://img.shields.io/endpoint?url=https://gist.githubusercontent.com/JMorado/4e01061daef80d7212844cc9cd272a01/raw/fes_ml_pytest_coverage_report_main.json)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE.md)

fes-ml runs alchemical free energy calculations on [OpenMM](https://openmm.org), with MM and
hybrid machine learning / molecular mechanics (ML/MM) potentials. You choose groups of
alchemical atoms. Each group gets the modifications that change it between the end states, with
one lambda value for each window. fes-ml builds one state for each lambda window, samples the
windows, and computes the free energy.

Documentation: <https://michellab.github.io/fes-ml> (source in [`docs/`](docs/)).

## Quick start

Write a protocol file, `benzene.yaml`. This one decouples benzene from water:

```yaml
schema_version: 2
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
  timestep: 2 fs

sampling:
  equilibration: {steps: 50_000}
  production: {iterations: 1000, steps_per_iteration: 500}

output: {directory: results}
```

Check it, run it, and compute the free energy with MBAR:

```bash
fes-ml validate benzene.yaml
fes-ml run benzene.yaml               # all windows, then MBAR
fes-ml run benzene.yaml --window 3    # or one window in each job
fes-ml analyse benzene.yaml
```

## Python API

The same calculation from Python:

```python
import glob

from fes_ml import FES, Group, analysis, config_logger

config_logger()

ligand = Group("ligand", atoms="0-11")
ligand.add("ChargeScaling", [1.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0])
ligand.add("LJSoftCore", [1.0, 1.0, 1.0, 0.75, 0.5, 0.25, 0.0])

fes = FES(output_prefix="benzene")
fes.create_alchemical_states(
    groups=[ligand],
    smiles_ligand="c1ccccc1",
    smiles_solvent="O",
)
fes.minimize(max_iterations=1000)
fes.equilibrate(50_000)
fes.run_production_batch(niterations=1000, nsteps=500)   # writes benzene_window_<k>.h5

result = analysis.mbar(analysis.load_windows(glob.glob("benzene_window_*.h5")), decorrelate=True)
print(result.free_energy(unit="kcal/mol"), result.uncertainty(unit="kcal/mol"))
```

## Features

- Systems from Amber, GROMACS, CHARMM or PDB files (the `openmm` strategy), or from SMILES with
  OpenFF. Sire is optional.
- Decoupling of a solute from its environment, with softcore Lennard-Jones and charge scaling.
- MM to ML/MM corrections: interpolation to an ML potential (ANI-2x, MACE-OFF23 and other
  openmm-ml models), or a delta-learning correction.
- EMLE electrostatic embedding of the ML region, with PME, inside OpenMM.
- Boresch restraints and absolute binding free energies, with the standard-state correction.
- Two legs in one run, for hydration, transfer and binding free energies.
- Lambda schedule presets, and selection of the alchemical atoms by residue name.
- Independent windows (one job per window), Hamiltonian replica exchange, and non-equilibrium
  switching. Multiple time stepping for ML forces.
- Analysis with MBAR, BAR and Jarzynski's equality, with checks that the windows belong to one
  run.
- Provenance records of each run (package versions, platform, integrator, forces), and restarts
  from checkpoints.

## Installation

```bash
micromamba env create -f environment.yaml
micromamba activate fes-ml
pip install -e .
```

The core needs OpenMM, NumPy, networkx, h5py, PyYAML and pydantic, and reads Amber, GROMACS,
CHARMM and PDB files. Sire, OpenFF, the ML packages and EMLE are optional extras, for example
`pip install -e ".[openff,ml,analysis]"`. The environment has no Sire (only the sire strategy
needs it). For the fastest ML forces, build openmm-torch from GitHub with
`dev-tools/build_openmm_torch.sh`. See [Installation](https://michellab.github.io/fes-ml/installation/).

## Learn more

- [Examples](examples/): protocol files for each task, and Python scripts.
- [User guide](https://michellab.github.io/fes-ml/guide/protocol/): protocol files, running,
  analysis, lambda schedules, EMLE, binding free energies.
- [API reference](https://michellab.github.io/fes-ml/api/fes/).
- [CONTRIBUTING.md](CONTRIBUTING.md) and [CHANGELOG.md](CHANGELOG.md).
