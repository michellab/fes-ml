# Examples

There are two ways to use fes-ml:

- A protocol file (`protocols/`). One YAML file describes the run, and the `fes-ml` command
  runs it. Use this way first. It checks the file before the run, continues windows from their
  checkpoints, and runs two legs in one run.
- The Python API (`python/`). Short scripts that call `FES` and `fes_ml.analysis` directly. Use
  this way when you need something that protocol files do not support, for example your own
  integrator or reporters.

All examples use benzene (atoms 0 to 11) and the OpenFF strategy, except the binding template.
The binding template reads Amber files with the openmm strategy.
Each example has one alchemical group, `ligand`, with its modifications and their lambda values.
The ANI-2x and EMLE examples need the `ml` and `emle` extras, and a GPU.

## Protocol files

| Example | What it computes | How to run it |
|---|---|---|
| [`hydration_benzene.yaml`](protocols/hydration_benzene.yaml) | Hydration free energy of benzene with MM: two legs, vacuum minus water. | `fes-ml run hydration_benzene.yaml` |
| [`mm_to_emle_windows.yaml`](protocols/mm_to_emle_windows.yaml) | MM to ML/MM correction in water (ANI-2x and EMLE), with 6 lambda windows and MBAR. | `fes-ml run mm_to_emle_windows.yaml` |
| [`mm_to_emle_switching.yaml`](protocols/mm_to_emle_switching.yaml) | The same correction, with non-equilibrium switches, BAR and Jarzynski. | `fes-ml run mm_to_emle_switching.yaml` |
| [`mm_to_ml_mts.yaml`](protocols/mm_to_ml_mts.yaml) | MM to ANI-2x correction in water with `MLCorrection` and multiple time stepping (`dynamics.mts`). | `fes-ml run mm_to_ml_mts.yaml` |
| [`decoupling_replica_exchange.yaml`](protocols/decoupling_replica_exchange.yaml) | Decoupling of benzene from water, with Hamiltonian replica exchange. | `fes-ml run decoupling_replica_exchange.yaml` |
| [`binding_boresch_template.yaml`](protocols/binding_boresch_template.yaml) | Template: absolute binding free energy with a Boresch restraint, legs solvent and complex. You supply the input files. | `fes-ml run binding_boresch_template.yaml` |
| [`submit_windows.slurm`](protocols/submit_windows.slurm) | Runs one window in each job of a Slurm array. | `sbatch --array=0-10 submit_windows.slurm hydration_benzene.yaml` |

Before you run a protocol, check it:

```bash
fes-ml validate hydration_benzene.yaml
```

`fes-ml run` runs all windows, then MBAR. To run one window, add `--window k`. Then
`fes-ml analyse hydration_benzene.yaml` gives the free energy from the windows that ran. See
[Protocol files](https://michellab.github.io/fes-ml/guide/protocol/) in the user guide.

## Python API

| Example | What it computes | How to run it |
|---|---|---|
| [`decoupling.py`](python/decoupling.py) | Decoupling of benzene from water with MBAR. All windows in one process, or one window in each job. | `python decoupling.py`, or `python decoupling.py --window 3` |
| [`ml_mm_emle.py`](python/ml_mm_emle.py) | MM to ML/MM correction in water, with ANI-2x and EMLE. | `python ml_mm_emle.py` |
| [`replica_exchange.py`](python/replica_exchange.py) | Decoupling with Hamiltonian replica exchange (`FES.run_replica_exchange`). | `python replica_exchange.py` |
| [`switching.py`](python/switching.py) | MM to ANI-2x correction from non-equilibrium switches (`FES.run_switching`, `fes_ml.analysis.neq`). | `python switching.py` |
| [`mts.py`](python/mts.py) | MM to ML/MM correction with `MLCorrection` and a multiple time step integrator (`fes_ml.MTS`). | `python mts.py` |

Each script writes its files to a directory with its own name. Change the constants at the top
of a script to change the run.
