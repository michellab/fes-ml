<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="dev-tools/figures/fes-ml-logo-dark.svg">
    <img alt="fes-ml" src="dev-tools/figures/fes-ml-logo.svg" width="400">
  </picture>
</p>

<p align="center">
  <b>Alchemical free energies with ML/MM potentials</b><br>
</p>

<p align="center">
  <a href="https://github.com/michellab/fes-ml/actions/workflows/main.yaml"><img src="https://github.com/michellab/fes-ml/actions/workflows/main.yaml/badge.svg" alt="CI"></a>
  <a href="https://michellab.github.io/fes-ml"><img src="https://github.com/michellab/fes-ml/actions/workflows/docs.yaml/badge.svg" alt="Documentation"></a>
  <img src="https://img.shields.io/endpoint?url=https://gist.githubusercontent.com/JMorado/4e01061daef80d7212844cc9cd272a01/raw/fes_ml_pytest_coverage_report_main.json" alt="Test coverage">
  <a href="https://anaconda.org/jmorado/fes-ml"><img src="https://img.shields.io/conda/vn/jmorado/fes-ml.svg?label=conda" alt="Conda version"></a>
  <a href="LICENSE.md"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="License: MIT"></a>
  <img src="https://img.shields.io/badge/python-3.11%2B-blue.svg" alt="Python 3.11+">
  <img src="https://img.shields.io/badge/platform-Linux-lightgrey.svg" alt="Platform: Linux">
</p>

fes-ml runs alchemical free energy calculations on [OpenMM](https://openmm.org), with MM and
hybrid machine learning / molecular mechanics (ML/MM) potentials. You choose groups of
alchemical atoms. Each group gets the modifications that change it between the end states, with
one lambda value for each window. fes-ml builds one state for each lambda window, samples the
windows, and computes the free energy.

Documentation: <https://michellab.github.io/fes-ml>.

## Quick start

Write a protocol file, `benzene.yaml`. This one decouples benzene from water:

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
    shared_context=True,   # one System and Context for all windows: much faster
)
fes.minimize(max_iterations=1000)
fes.equilibrate(100_000)
fes.run_production_batch(niterations=1000, nsteps=1000)   # writes benzene_window_<k>.h5

result = analysis.mbar(analysis.load_windows(glob.glob("benzene_window_*.h5")), decorrelate=True)
print(result.free_energy(unit="kcal/mol"), result.uncertainty(unit="kcal/mol"))
```

## Installation

```bash
conda install -c conda-forge -c chemle -c jmorado fes-ml
```

The package has the core and emle-engine. Install the other packages you use, such as
`openmm-torch` (for EMLE and the ML potentials), `openff-toolkit` or `pymbar`, from conda-forge.
To work on fes-ml itself:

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

## Speed

For ML potentials on CUDA, set `FES_ML_SHARED_CUDA_CONTEXT=1`. It runs the ML model without
Python at each step, and at the same time as the MM forces. Use 2 fs steps with heavier
hydrogens (`hydrogen_mass` 3 amu). See [Speed with an ML region](https://michellab.github.io/fes-ml/guide/running/#speed-with-an-ml-region).

## Learn more

- [Examples](examples/): protocol files for each task, and Python scripts.
- [User guide](https://michellab.github.io/fes-ml/guide/protocol/): protocol files, running,
  analysis, lambda schedules, EMLE, binding free energies.
- [API reference](https://michellab.github.io/fes-ml/api/fes/).
- [CONTRIBUTING.md](CONTRIBUTING.md) and [CHANGELOG.md](CHANGELOG.md).
