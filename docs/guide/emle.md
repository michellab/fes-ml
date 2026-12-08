# EMLE embedding

`EMLEPotential` gives the ML region an electrostatic embedding with
[EMLE](https://github.com/chemle/emle-engine): the MM charges polarise the ML region (static and
induced terms). It runs inside OpenMM as one openmm-torch force. It does not need Sire.

The [examples](https://github.com/michellab/fes-ml/tree/main/examples) compute an MM to ML/MM
correction with ANI-2x and EMLE, with lambda windows (`mm_to_emle_windows.yaml`,
`ml_mm_emle.py`) and with non-equilibrium switching (`mm_to_emle_switching.yaml`). In a
[protocol file](protocol.md), the options below go with the lambda values of `EMLEPotential`,
under the modifications of its group, for example
`EMLEPotential: {lambdas: [0.0, 0.5, 1.0], method: electrostatic}`. In Python, they are keyword
arguments of `Group.add`.

## The energy

```
E(lambda) = E_MM[ML charges (1 - lambda) q] + lambda E_EMLE
```

- Parameter offsets in the NonbondedForce scale the MM charges of the ML atoms by
  `1 - lambda`. So the MM electrostatics between the ML and MM atoms go from full at lambda = 0
  to none at lambda = 1, through the PME of OpenMM.
- `E_EMLE` is the EMLE embedding energy of the ML atoms in the field of the MM charges.
- The ML-ML pairs move to a separate force, as with `MLInterpolation`, so they do not change
  with lambda.

At lambda = 0, the System is the MM System. At lambda = 1, the ML-MM electrostatics are EMLE.
Between them, the energy is linear in lambda. The exception is the interaction of the ML region
with its own periodic images in the MM term, which changes as (1 - lambda)^2.

### Decoupling

With `lambda_zero: decoupled`, the MM charges of the ML atoms are zero for all lambda:

```
E(lambda) = E_MM[ML charges 0] + lambda E_EMLE
```

At lambda = 0 the ML atoms have no electrostatics with the MM atoms, so the EMLE embedding is
decoupled directly, without the MM charges as an intermediate state. For a hydration free
energy, take lambda from 1 to 0 with `LJSoftCore` at 1, then the Lennard-Jones terms to 0:

```yaml
alchemical_groups:
  ligand:
    atoms: "0-5"
    modifications:
      MLInterpolation:
        lambdas: [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
      EMLEPotential:
        lambdas: [1.0, 0.8, 0.6, 0.4, 0.2, 0.0, 0.0, 0.0, 0.0]
        lambda_zero: decoupled
      LJSoftCore:
        lambdas: [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.7, 0.4, 0.0]
      MLPotential: {name: ani2x}
```

`MLInterpolation` at 1 in all windows keeps the ML energy of the solute, so its in vacuo energy
is the same in all windows. `ChargeScaling` is not needed, and it cannot act on the same atoms.

With periodic boundary conditions, EMLE sums the electrostatics over all periodic images with
PME (`electrostatics="pme"`, the default). `electrostatics="cutoff"` uses a cutoff and a smooth
switch. Without periodic boundary conditions, EMLE uses all MM atoms.

Lambda is the OpenMM global parameter `lambda_emle` (`lambda_emle_<group>` for a named group).
Without its own lambda, `EMLEPotential` uses the lambda of the `MLInterpolation` of its group
(`lambda_interpolate`). So windows can [share one Context](running.md#one-context-for-all-windows).

An MM to ML/MM change with ANI-2x and EMLE, in a protocol file:

```yaml
alchemical_groups:
  ligand:
    atoms: "0-11"
    modifications:
      MLInterpolation: {lambdas: [0.0, 0.5, 1.0]}
      EMLEPotential: {lambdas: [0.0, 0.5, 1.0], method: electrostatic}
      MLPotential: {name: ani2x}
```

The same in Python:

```python
from fes_ml import Group

ligand = Group("ligand", atoms="0-11")
ligand.add("MLInterpolation", [0.0, 0.5, 1.0])
ligand.add("EMLEPotential", [0.0, 0.5, 1.0], method="electrostatic")
ligand.add("MLPotential", name="ani2x")
```

## ANI2xEMLE and MACEEMLE

The group can also have an `MLPotential` with `ani2x` or a MACE-OFF23 model (`mace-off23-small`,
`-medium` or `-large`), on the same atoms and with no `MLCorrection`. Then one emle-engine model
(`ANI2xEMLE` or `MACEEMLE`) computes the in vacuo ML energy and the embedding, in the EMLE
force:

```
E = lambda_interpolate E_vac + lambda_emle E_EMLE
```

`MLPotential` then adds no force, and `MLInterpolation` adds only the MM terms between ML
atoms, `(1 - lambda_interpolate) E_MM`. The energy is the same as with two forces, but the two
models share their work. Without `MLInterpolation`, `E_vac` has weight 1. `combine_ml=False`
keeps two forces.

## TorchForce or PythonTorchForce

The force is a `torch.nn.Module`. openmm-torch runs it in one of two ways (`torch_force`):

- `"torchscript"`: `TorchForce`, compiled with TorchScript and run from C++, with no Python at
  each step. PyTorch deprecates TorchScript.
- `"compile"`: `PythonTorchForce`, which calls the module from Python. The module runs through
  `torch.compile`, which fuses its many small kernels, and a CUDA graph replays it. This is the
  fastest form for the EMLE embedding. If the model does not compile, it runs without
  `torch.compile`, with a warning.

`PythonTorchForce` needs openmm-torch from GitHub. Release 1.5.1 does not have it. `"auto"`
uses `"compile"` if openmm-torch has `PythonTorchForce`, and `"torchscript"` if not.

PyTorch deprecates TorchScript, so `"compile"` is the way forward. With `"auto"` and openmm-torch
1.5.1, fes-ml says once in the log that it uses TorchScript, and hides PyTorch's warnings about
it. If PyTorch cannot compile the force with TorchScript, fes-ml stops and says to install
openmm-torch with `PythonTorchForce`.

On CUDA, the fused operators of emle-engine (`fused_ops`) replace many small kernels with a
few. emle-engine compiles them the first time that it uses them. This needs nvcc and
`CUDA_HOME`. By default, fes-ml uses them if they load, and the dense implementation of
emle-engine if not.

The dense implementation is as fast as the fused operators for a small ML region, such as
alanine dipeptide (22 atoms). Its cost grows with the cube of the number of ML atoms, so it is
much slower for large regions. fes-ml writes a warning when a region of more than 50 atoms uses
it.

## Shared CUDA context

OpenMM creates a CUDA context of its own, and PyTorch uses another. So at each step, each torch
force switches between the two contexts, and the CPU waits for the GPU.
`fes_ml.share_cuda_context()`, or `FES_ML_SHARED_CUDA_CONTEXT=1` in the environment, makes the
OpenMM Contexts created after the call use the context of PyTorch (Linux x86-64 only). In a
protocol file, use the environment variable. OpenMM has no option for this, so fes-ml replaces
the CUDA function that OpenMM calls to create its context, in the running process only.

This is not `shared_context`, which runs all windows in one OpenMM Context (see
[running](running.md#one-context-for-all-windows)). You can use either, or both.

With a shared context, `"compile"` forces also skip Python. After PyTorch captures the CUDA
graph of the module, a small CUDA kernel of fes-ml replays the graph at each step, in place of
the kernel of openmm-torch. There is no Python call, and the CPU does not wait for the GPU. fes-ml compiles the
kernel the first time that it uses it. This needs nvcc and `CUDA_HOME`, as for the fused
operators. If the kernel does not build, the force calls Python at each step, with a warning.

The kernel also runs the ML model at the same time as the MM forces. At the start of each force
evaluation, it starts the graph on a CUDA stream of its own. OpenMM then runs the MM forces
(bonds, PME, nonbonded pairs) on its own stream, alongside the model. At the end of the
evaluation, OpenMM's stream waits for the graph and adds its forces and energy. This changes no
result. `FES_ML_OVERLAP=0` turns it off. Each OpenMM Context has its own stream and graph, so
this also works with several Contexts in one process.

## Energies across windows

When the windows share one Context, fes-ml evaluates each configuration in all windows for
MBAR. The torch forces are linear in their lambda parameters (`lambda_emle E_EMLE`,
`lambda_interpolate E_vac`). So fes-ml runs them once for each lambda parameter, not once for
each window, and multiplies. It evaluates the other forces in each window. This is exact. It
needs the torch forces in force groups of their own, which is the default (group 1).

## Options

| Option | Default | Meaning |
|---|---|---|
| `method` | `"electrostatic"` | EMLE method: `"electrostatic"`, `"mechanical"` or `"nonpol"` |
| `model` | `None` | EMLE model file. `None` is the default model of emle-engine. |
| `alpha_mode` | `"fixed"` | how emle-engine computes the polarisabilities |
| `qm_charge` | sum of the MM charges | total charge of the ML region |
| `electrostatics` | `"pme"` if periodic | `"pme"` or `"cutoff"` |
| `pme_cutoff` | `"10A"` | real-space cutoff of PME. It must be shorter than half the box width minus the size of the ML region. |
| `pme_tolerance` | `2e-5` | Ewald error tolerance, as in OpenMM |
| `cutoff` | `"12A"` | cutoff with `electrostatics="cutoff"` |
| `switch_width` | `0.2` | part of the cutoff over which the switch goes from 1 to 0 |
| `device` | CUDA if available | device of the EMLE model |
| `cuda_graph` | `True` | replay the force from a CUDA graph (`useCUDAGraphs` of openmm-torch) |
| `fused_ops` | if they load | the fused CUDA operators of emle-engine |
| `dense_aev` | `not fused_ops` | the dense features of emle-engine, which a CUDA graph can capture (the cost increases with the cube of the number of ML atoms) |
| `combine_ml` | `True` | compute the ML energy in the same force, with ANI2xEMLE or MACEEMLE |
| `lambda_zero` | `"mm"` | the state at lambda = 0: `"mm"`, the MM electrostatics, or `"decoupled"`, no ML-MM electrostatics |
| `model_kwargs` | `None` | other options of the emle-engine model (`EMLE`, `ANI2xEMLE` or `MACEEMLE`), with the names that model takes |
| `torch_force` | `"auto"` | `"torchscript"`, `"compile"` or `"auto"` |
| `forceGroup` | `1` | force group of the EMLE force |

`EMLEPotential` and `ChargeScaling` cannot both scale the charges of the same atoms.

In float32 on CUDA, two evaluations at the same positions differ by up to about 4e-3 kJ/mol.
Without a CUDA graph, a step is several times slower.

## Installation

The `emle` extra installs emle-engine and openmm-torch. PME needs a version of emle-engine with
`electrostatics="pme"`. `torch_force="compile"` needs openmm-torch built from GitHub, a C
compiler and the CUDA runtime headers (`cuda-cudart-dev`). The fused operators need nvcc
(`cuda-nvcc`). Use the CUDA version of PyTorch for these packages.
