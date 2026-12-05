# fes-ml

![Continuous Integration](https://github.com/michellab/fes-ml/actions/workflows/main.yaml/badge.svg)
![Test Coverage](https://img.shields.io/endpoint?url=https://gist.githubusercontent.com/JMorado/4e01061daef80d7212844cc9cd272a01/raw/fes_ml_pytest_coverage_report_main.json)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)

Alchemical free-energy simulations with hybrid machine-learning / molecular-mechanics (ML/MM)
potentials on [OpenMM](https://openmm.org): decoupling, MM → ML interpolation, Δ-learning
corrections and EMLE electrostatic embedding, combined freely in one λ schedule and applied to any
number of alchemical groups.

**Documentation:** <https://michellab.github.io/fes-ml> (source in [`docs/`](docs/))

## Installation

```bash
micromamba env create -f environment.yaml
micromamba activate fes-ml
pip install -e .
```

The core needs only OpenMM, NumPy and networkx. Sire, OpenFF, the ML packages and EMLE are optional
extras (`pip install -e ".[openff,ml]"`); see [Installation](https://michellab.github.io/fes-ml/installation/).

## Quick start

```python
from fes_ml import FES, config_logger

config_logger()

lambda_schedule = {
    "LJSoftCore":    [1.0, 0.8, 0.6, 0.4, 0.2, 0.0, 0.0, 0.0, 0.0],
    "ChargeScaling": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.66, 0.33, 0.0],
}

fes = FES(output_prefix="benzene_water")
fes.create_alchemical_states(
    lambda_schedule=lambda_schedule,
    alchemical_atoms=list(range(12)),  # benzene is the first molecule: atoms 0 to 11
    smiles_ligand="c1ccccc1",
    smiles_solvent="O",
)
fes.minimize(max_iterations=1000)
fes.equilibrate(100_000)
fes.run_production_batch(1000, 1000)   # writes benzene_water_window_<k>.h5
```

Then compute the free energy with MBAR:

```bash
fes-ml-analyse benzene_water_window_*.h5 --decorrelate
```

More in the user guide:
[λ schedules and modifications](https://michellab.github.io/fes-ml/guide/schedules/),
[running simulations](https://michellab.github.io/fes-ml/guide/running/) (one window per job, restarts),
[Sire and OpenFF strategies](https://michellab.github.io/fes-ml/guide/strategies/),
[EMLE embedding](https://michellab.github.io/fes-ml/guide/emle/),
[alchemical groups](https://michellab.github.io/fes-ml/guide/groups/),
[writing a modification](https://michellab.github.io/fes-ml/guide/extending/),
[logging](https://michellab.github.io/fes-ml/guide/logging/).
Examples are in [`examples/`](examples/).

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) and [CHANGELOG.md](CHANGELOG.md).
