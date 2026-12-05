# EMLE embedding

`EMLEPotential` gives the ML region an electrostatic embedding with
[EMLE](https://github.com/chemle/emle-engine): the MM charges polarise the ML region (static and
induced terms). It runs inside OpenMM as one openmm-torch `TorchForce`, with no Sire and no Python
at each step.

## The energy

```
E(λ) = E_MM[ML charges (1 − λ) q] + λ E_EMLE
```

- The MM charges of the ML atoms are scaled by `1 − λ` with parameter offsets in the
  NonbondedForce. So the MM electrostatics between the ML and MM atoms go from full at λ = 0 to
  none at λ = 1, through OpenMM's own PME.
- `E_EMLE` is the EMLE embedding energy of the ML atoms in the field of the MM charges.
- The ML-ML pairs move to a separate force, as with `MLInterpolation`, so they do not change
  with λ.

At λ = 0 the System is the MM System; at λ = 1 the ML-MM electrostatics are EMLE. In between, the
energy is linear in λ, except for the interaction of the ML region with its own periodic images in
the MM term, which goes as (1 − λ)².

With periodic boundary conditions, EMLE sums the electrostatics over all periodic images with PME
(`electrostatics="pme"`, the default). `electrostatics="cutoff"` uses a cutoff and a smooth switch
instead. Without periodic boundary conditions, EMLE uses all MM atoms.

λ is the OpenMM global parameter `lambda_emle` (`lambda_emle_<group>` for a named group). Without
its own λ, `EMLEPotential` uses the λ of the `MLInterpolation` of its group (`lambda_interpolate`).
So windows can share one Context.

```python
schedule = {"MLInterpolation": [1.0, 0.5, 0.0], "EMLEPotential": [1.0, 0.5, 0.0]}
modifications_kwargs = {"MLPotential": {"name": "ani2x"}}
```

## ANI2xEMLE and MACEEMLE

If the group also has an `MLPotential` with `ani2x` or a MACE-OFF23 model (`mace-off23-small`,
`-medium` or `-large`), on the same atoms and with no `MLCorrection`, one emle-engine model
(`ANI2xEMLE` or `MACEEMLE`) computes both the in vacuo ML energy and the embedding, in the
EMLE force:

```
E = λ_interpolate E_vac + λ_emle E_EMLE
```

`MLPotential` then adds no force, and `MLInterpolation` adds only the MM terms between ML
atoms, `(1 − λ_interpolate) E_MM`. The energy is the same as with two forces, but the two models share
their work. Without `MLInterpolation`, `E_vac` has weight 1. `combine_ml=False` keeps two forces.

## TorchForce or PythonTorchForce

The force is a `torch.nn.Module`, which openmm-torch runs in one of two ways (`torch_force`):

- `"torchscript"`: `TorchForce`, compiled with TorchScript and run from C++, with no Python at
  each step. PyTorch deprecates TorchScript.
- `"compile"`: `PythonTorchForce`, which calls the module from Python, run through
  `torch.compile` (which fuses its many small kernels) and replayed from a CUDA graph. It is the
  fastest for the EMLE embedding. If the model fails to compile, it runs without `torch.compile`,
  with a warning.

`PythonTorchForce` needs openmm-torch from GitHub; release 1.5.1 does not have it. `"auto"`
uses `"compile"` if openmm-torch has `PythonTorchForce`, and `"torchscript"` if not.

On CUDA, emle-engine's fused operators (`fused_ops`) replace many small kernels with a few.
They are compiled the first time they are used, which needs nvcc and `CUDA_HOME`. By default,
fes-ml uses them if they load, and emle-engine's dense implementation if not.

## Shared CUDA context

OpenMM creates a CUDA context of its own, and PyTorch uses another, so each torch force switches
between the two at each step, and the host waits for the GPU. `fes_ml.share_cuda_context()`, or
`FES_ML_SHARED_CUDA_CONTEXT=1` in the environment, makes the OpenMM Contexts created afterwards
use PyTorch's context (Linux x86-64 only). OpenMM has no option for this, so fes-ml changes, in
the running process, which CUDA function OpenMM's CUDA plugin calls to create its context.

With a shared context, `"compile"` forces also skip Python: once the module's CUDA graph is
captured, a small CUDA kernel of fes-ml replays it at each step, in place of openmm-torch's,
with no Python call and no wait on the host. The kernel is compiled the first time it is used,
which needs nvcc and `CUDA_HOME`, as the fused operators do. If it cannot be built, the force
calls Python at each step, with a warning.

## Energies across windows

When λ windows share one Context, fes-ml evaluates each configuration in every window for MBAR.
The torch forces are linear in their λ parameters (`λ_emle E_EMLE`, `λ_interpolate E_vac`), so
fes-ml runs them once per λ parameter, not once per window, and multiplies. The other forces
are evaluated in each window. This is exact, and it needs the torch forces in force groups of
their own, which is the default (group 1).

## Options

| Option | Default | Meaning |
|---|---|---|
| `method` | `"electrostatic"` | EMLE method: `"electrostatic"`, `"mechanical"` or `"nonpol"` |
| `model` | `None` | EMLE model file; `None` is the default model of emle-engine |
| `alpha_mode` | `"fixed"` | how emle-engine computes the polarisabilities |
| `qm_charge` | sum of the MM charges | total charge of the ML region |
| `electrostatics` | `"pme"` if periodic | `"pme"` or `"cutoff"` |
| `pme_cutoff` | `"10A"` | real-space cutoff of PME; shorter than half the box width minus the size of the ML region |
| `pme_tolerance` | `2e-5` | Ewald error tolerance, as in OpenMM |
| `cutoff` | `"12A"` | cutoff with `electrostatics="cutoff"` |
| `switch_width` | `0.2` | part of the cutoff over which the switch goes from 1 to 0 |
| `device` | CUDA if available | device of the EMLE model |
| `cuda_graph` | `True` | replay the force from a CUDA graph (openmm-torch's `useCUDAGraphs`) |
| `fused_ops` | if they load | emle-engine's fused CUDA operators |
| `dense_aev` | `not fused_ops` | emle-engine's dense features, which a CUDA graph can capture (cost grows with the cube of the number of ML atoms) |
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

Without a CUDA graph, a step is several times slower. In float32 on CUDA, two evaluations at the
same positions differ by up to about 4e-3 kJ/mol.

## Installation

The `emle` extra installs emle-engine and openmm-torch. PME needs an emle-engine with
`electrostatics="pme"`. `torch_force="compile"` needs openmm-torch built from GitHub. `"compile"` also needs a C compiler and the CUDA runtime headers (`cuda-cudart-dev`), and
the fused operators need nvcc (`cuda-nvcc`), of the CUDA version of PyTorch.

## Changes from fes-ml 0.4

Earlier versions ran EMLE through Sire and a Python `EMLECalculator`, with a cutoff, so λ = 0 was
not the PME MM System and the ML region lost the electrostatics beyond the cutoff. The options
`backend`, `torch_model`, `neighbour_list_frequency`, `lambda_interpolate`, `interpolate_steps` and
`dispersion_mode` are gone: the ML energy comes from `MLPotential` or `MLInterpolation`, and λ
comes from the schedule.
