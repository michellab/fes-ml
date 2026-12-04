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
| `dense_aev` | `True` | emle-engine's dense features, which a CUDA graph can capture (cost grows with the cube of the number of ML atoms) |
| `forceGroup` | `0` | force group of the EMLE force |

`EMLEPotential` and `ChargeScaling` cannot both scale the charges of the same atoms.

## Speed

Ethanol in 1000 waters (3009 atoms), 1 fs steps, one RTX 4090, EMLE with a CUDA graph: about
1.3 ms per step with PME, against 0.1 ms for MM alone. Without the CUDA graph, a step is 6 to 8
times slower. In float32 on CUDA, two evaluations at the same positions differ by up to about
4e-3 kJ/mol.

## Installation

The `emle` extra installs emle-engine and openmm-torch. PME needs an emle-engine with
`electrostatics="pme"`.

## Changes from fes-ml 0.4

Earlier versions ran EMLE through Sire and a Python `EMLECalculator`, with a cutoff, so λ = 0 was
not the PME MM System and the ML region lost the electrostatics beyond the cutoff. The options
`backend`, `torch_model`, `neighbour_list_frequency`, `lambda_interpolate`, `interpolate_steps` and
`dispersion_mode` are gone: the ML energy comes from `MLPotential` or `MLInterpolation`, and λ
comes from the schedule.
