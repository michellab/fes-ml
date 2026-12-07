# Installation

fes-ml needs Python 3.11 or later. Its core (`import fes_ml`) needs OpenMM, NumPy, networkx,
h5py, PyYAML and pydantic. The core includes the openmm creation strategy, which reads Amber, GROMACS, CHARMM
and PDB files. The other system builders, the potentials and the tools are optional extras.
Install only the extras that you use.

| Extra | Gives you | Packages |
|---|---|---|
| `openff` | the OpenFF creation strategy (the default), `CustomLJ` | `openff-toolkit`, `openff-interchange` |
| `sire` | the sire creation strategy (Amber files). Only this strategy needs Sire. | `sire` |
| `ml` | `MLPotential`, `MLInterpolation`, `MLCorrection` | `openmm-ml`, `openmmtorch`, `torch`, `torchani` |
| `emle` | `EMLEPotential` (electrostatic embedding) | `emle-engine`, `openmmtorch`, `torch` |
| `analysis` | MBAR and BAR | `pymbar` |
| `viz` | plots | `matplotlib` |
| `dev` | tests, linting, type checks | `pytest`, `ruff`, `mypy`, `pre-commit` |
| `docs` | this site | `mkdocs-material`, `mkdocstrings` |

`MLPotential` runs ANI-2x and ANI-1ccx itself, with TorchANI. The reason is that openmm-ml 1.6
to 1.8 gives a tenth of the true ANI forces (openmm/openmm-ml#177). The other models come from
openmm-ml.

## The conda package

```bash
conda install -c conda-forge -c chemle -c jmorado fes-ml
```

The package has the core and emle-engine, from the `chemle` channel. Add the packages of the
extras you use from conda-forge. EMLE and the ML potentials need openmm-torch, for example
`conda install -c conda-forge openmm-torch openmm-ml openff-toolkit pymbar`.

## From source, with conda or mamba

Install OpenMM with CUDA, PyTorch and the OpenFF toolkit with conda or mamba. The
environment file installs all the packages but Sire:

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

Only the sire creation strategy needs Sire. Add it to the environment when you use that strategy:

```bash
micromamba install -n fes-ml -c openbiosim sire
```

Sire is built for older PyTorch versions than the newest, so conda may change PyTorch to fit it.

### openmm-torch from GitHub

fes-ml runs the ML potentials and EMLE as openmm-torch forces on the GPU. openmm-torch 1.5, on
conda-forge and PyPI, runs them with TorchScript, which works for ANI and EMLE. Its
`PythonTorchForce`, on GitHub but in no release yet, lets fes-ml use `torch.compile`, and run
AceFF on the GPU much faster than openmm-ml, which runs AceFF without it. To build it into the
active environment:

```bash
bash dev-tools/build_openmm_torch.sh
```

It needs cmake, make, swig, a C++20 compiler and `nvcc` of the CUDA version of PyTorch. With
PyTorch 2.13 or later, fes-ml also compiles AceFF with `torch.compile`; older versions give it a
wrong energy, so fes-ml does not compile it there.

## With pip

If the large packages are already in your environment, use pip for the extras:

```bash
pip install -e ".[openff,ml,analysis]"
```

If you use a feature and its extra is missing, fes-ml raises an `ImportError` that names the
extra to install.

The EMLE embedding has more requirements. See [EMLE embedding](guide/emle.md#installation).
