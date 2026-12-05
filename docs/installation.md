# Installation

fes-ml needs Python 3.10 or later. Its core (`import fes_ml`) needs only OpenMM, NumPy and
networkx. The core includes the openmm creation strategy, which reads Amber, GROMACS, CHARMM
and PDB files. The other system builders, the potentials and the tools are optional extras.
Install only the extras that you use.

| Extra | Gives you | Packages |
|---|---|---|
| `openff` | the OpenFF creation strategy (the default), `CustomLJ` | `openff-toolkit`, `openff-interchange` |
| `sire` | the sire creation strategy (Amber files). Only this strategy needs Sire. | `sire` |
| `ml` | `MLPotential`, `MLInterpolation`, `MLCorrection` | `openmm-ml`, `openmm-torch`, `torch`, `torchani` |
| `emle` | `EMLEPotential` (electrostatic embedding) | `emle-engine`, `openmm-torch`, `torch` |
| `protocol` | protocol files and the `fes-ml` command | `pyyaml`, `pydantic` |
| `analysis` | MBAR and BAR | `pymbar` |
| `viz` | plots | `matplotlib` |
| `dev` | tests, linting, type checks | `pytest`, `ruff`, `mypy`, `pre-commit` |
| `docs` | this site | `mkdocs-material`, `mkdocstrings` |

`MLPotential` runs ANI-2x and ANI-1ccx itself, with TorchANI. The reason is that openmm-ml 1.6
to 1.8 gives a tenth of the true ANI forces (openmm/openmm-ml#177). The other models come from
openmm-ml.

## With conda or mamba

Install Sire, OpenMM with CUDA, PyTorch and the OpenFF toolkit with conda or mamba. The
environment file installs all the packages:

```bash
micromamba env create -f environment.yaml
micromamba activate fes-ml
pip install -e .
```

The environment installs the CUDA builds of PyTorch and OpenMM. Conda selects the CUDA build
only if it finds a GPU driver. On a login node without a GPU, set the CUDA version before you
create the environment:

```bash
CONDA_OVERRIDE_CUDA=12.9 micromamba env create -f environment.yaml
```

## With pip

If the large packages are already in your environment, use pip for the extras:

```bash
pip install -e ".[openff,ml,protocol,analysis]"
```

If you use a feature and its extra is missing, fes-ml raises an `ImportError` that names the
extra to install.

The EMLE embedding has more requirements. See [EMLE embedding](guide/emle.md#installation).
