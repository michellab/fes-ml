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
it. If a PyTorch cannot compile the force with TorchScript, fes-ml stops and says to install
openmm-torch with `PythonTorchForce`.

On CUDA, the fused operators of emle-engine (`fused_ops`) replace many small kernels with a
few. emle-engine compiles them the first time that it uses them. This needs nvcc and
`CUDA_HOME`. By default, fes-ml uses them if they load, and the dense implementation of
emle-engine if not.

The dense implementation is as fast as the fused operators for a small ML region, such as
alanine dipeptide (22 atoms). Its cost grows with the cube of the number of ML atoms. On an RTX
4090 it is 3 times slower at 100 atoms and 20 times slower at 300 atoms. fes-ml writes a warning
when a region of more than 50 atoms uses it.

## Shared CUDA context

OpenMM creates a CUDA context of its own, and PyTorch uses another. So each torch force
switches between the two at each step, and the host waits for the GPU.
`fes_ml.share_cuda_context()`, or `FES_ML_SHARED_CUDA_CONTEXT=1` in the environment, makes the
OpenMM Contexts created after the call use the context of PyTorch (Linux x86-64 only). OpenMM
has no option for this. So fes-ml changes, in the running process, the CUDA function that the
CUDA plugin of OpenMM calls to create its context.

With a shared context, `"compile"` forces also skip Python. After PyTorch captures the CUDA
graph of the module, a small CUDA kernel of fes-ml replays the graph at each step, in place of
the kernel of openmm-torch. There is no Python call and no wait on the host. fes-ml compiles the
kernel the first time that it uses it. This needs nvcc and `CUDA_HOME`, as for the fused
operators. If the kernel does not build, the force calls Python at each step, with a warning.

The kernel also runs the ML model at the same time as the MM forces. At the start of each force
evaluation, it starts the graph on a CUDA stream of its own. OpenMM then runs the MM forces
(bonds, PME, nonbonded pairs) on its own stream, alongside the model. At the end of the
evaluation, OpenMM's stream waits for the graph and adds its forces and energy. This changes no
result. `FES_ML_OVERLAP=0` turns it off. For ANI-2x in 1000 waters on an RTX 4090, the step
takes 0.30 ms in place of 0.35 ms.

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
| `torch_force` | `"auto"` | `"torchscript"`, `"compile"` or `"auto"` |
| `forceGroup` | `1` | force group of the EMLE force |

`EMLEPotential` and `ChargeScaling` cannot both scale the charges of the same atoms.

## Speed

Alanine dipeptide in 630 waters (1912 atoms), 1 fs steps, one RTX 4090, PME, fused operators,
in ns/day. "Shared" is with `fes_ml.share_cuda_context()`.

| Model | `"torchscript"` | `"torchscript"`, shared | `"compile"` | `"compile"`, shared |
|---|---|---|---|---|
| MM | 803 | 954 | | |
| MM + EMLE, mechanical | 81 | 93 | 121 | 188 |
| MM + EMLE, electrostatic | 66 | 73 | 105 | 153 |
| ANI-2x (`MLInterpolation`, no EMLE) | 118 | 145 | 123 | 193 |
| ANI2xEMLE, electrostatic | 52 | 56 | 77 | 99 |
| MACEEMLE small, electrostatic | | | 40 | 46 |
| MACEEMLE medium, electrostatic | | | 27 | 30 |

Without a CUDA graph, a step is several times slower. In float32 on CUDA, two evaluations at
the same positions differ by up to about 4e-3 kJ/mol.

## Installation

The `emle` extra installs emle-engine and openmm-torch. PME needs a version of emle-engine with
`electrostatics="pme"`. `torch_force="compile"` needs openmm-torch built from GitHub, a C
compiler and the CUDA runtime headers (`cuda-cudart-dev`). The fused operators need nvcc
(`cuda-nvcc`). Use the CUDA version of PyTorch for these packages.

## Changes from fes-ml 0.4

Earlier versions ran EMLE through Sire and a Python `EMLECalculator`, with a cutoff. So
lambda = 0 was not the PME MM System, and the ML region lost the electrostatics beyond the
cutoff. The options `backend`, `torch_model`, `neighbour_list_frequency`, `lambda_interpolate`,
`interpolate_steps` and `dispersion_mode` are removed. The ML energy comes from `MLPotential` or
`MLInterpolation`, and lambda comes from the schedule.
