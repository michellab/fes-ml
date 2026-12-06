# Benchmark results

Timings and checks of fes-ml with ML potentials, for developers. This file is not part of the
documentation site. One RTX 4090, CUDA platform, mixed precision, PME, unless a section says
otherwise. Speeds are in ns/day.

Packages for the December 2026 runs: PyTorch 2.14.1 (CUDA 12.9), OpenMM 8.5.2, openmm-torch
built from GitHub (`dev-tools/build_openmm_torch.sh`), TorchANI 2.15.1, TorchMD-Net 3.1.0,
mace-torch 0.3.17, emle-engine 17af21f.

"Shared" means the shared CUDA context (`FES_ML_SHARED_CUDA_CONTEXT=1` or
`fes_ml.share_cuda_context()`). The script is `ml_speed.py` in this folder, for example:

```bash
python dev-tools/benchmarks/ml_speed.py aceff-2.0 end --steps 4000 --shared-context --timestep 2 --hmr 3
```

## ML end state: alanine dipeptide in 1000 waters

3022 atoms, 22 ML atoms, `MLInterpolation` at lambda = 1, 4000 steps (2026-12-06). All runs were
stable over 4 ps.

| Dynamics | AceFF 2.0 | AceFF 2.0, shared | ANI-2x | ANI-2x, shared |
|---|---|---|---|---|
| 1 fs | 66 | 103 | 110 | 290 |
| MTS: `MLCorrection` every 2 fs, the MM forces every 1 fs | 110 | 153 | 166 | 301 |
| 2 fs, `hydrogen_mass` 3 amu | 132 | 205 | 219 | 577 |

- ANI-2x with electrostatic EMLE, shared: 289 at 1 fs, 546 at 2 fs with `hydrogen_mass` 3 amu.
- AceFF 2.0 with MTS, `MLCorrection` every 4 fs and the MM forces every 2 fs (`hydrogen_mass`
  3 amu): blew up.
- MACE-OFF23 small: 1.2 (1.3 shared), with or without EMLE. emle-engine's MACE makes a zero
  tensor from the CPU when there are no MM charges, so PyTorch cannot capture it in a CUDA graph.
  With `torch.zeros` in its place (a two-line change in `emle/models/_mace.py`), about 48.
- Before the first call of a torch force ran without `torch.compile`, AceFF 2.0 failed to compile
  with TorchMDNet 3.1 and ran uncompiled: 47 (55 shared).

## ML model alongside the MM forces

With a shared context, fes-ml's kernel starts the ML graph on its own CUDA stream while OpenMM
computes the MM forces. `FES_ML_OVERLAP=0` turns this off ("serial"). 1 fs, same system.

| Model | Shared, serial | Shared, alongside |
|---|---|---|
| ANI-2x | 244 | 289 |
| ANI-2x with electrostatic EMLE | 248 | 289 |
| AceFF 2.0 (uncompiled, before the fix above) | 55 | 57 |

Two EMLE Contexts in one process, stepped in turn (lambda 1.0 and 0.5): the same energies (difference
0.0 kJ/mol) and forces (largest difference 2e-6 kJ/mol/nm) with and without the overlap, 0.553 ms
against 0.579 ms per step of both. The small system has little MM work to hide.

## Tuned kernels (`TORCHINDUCTOR_MAX_AUTOTUNE=1`)

Shared, 1 fs.

| Model | Without | With | First compilation |
|---|---|---|---|
| AceFF 2.0 | 103 | 119 | 11 minutes longer |
| ANI-2x | 290 | 290 | about the same |

AceFF 2.0, shared, autotune, 2 fs with `hydrogen_mass` 3 amu: 232. The tuned kernels are kept in
`TORCHINDUCTOR_CACHE_DIR`, so a second run costs nothing extra.

Rejected: TF32 matrix products (`TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1`) give AceFF 2.0 121 at 1 fs,
but change its energies by 0.26 kJ/mol on average and up to 0.62 kJ/mol, against 0.004 kJ/mol of
float32 noise.

## Several simulations on one GPU

Separate processes, shared, 1 fs, ns/day of each process. No gain: run one simulation per GPU.

| Processes | ANI-2x | AceFF 2.0 |
|---|---|---|
| 1 | 287 | 56 |
| 2 | 282 | 55 |
| 4 | 236 | 52 |

## Hydrogen mass repartitioning

2 fs with `hydrogen_mass` 3 amu against 1 fs with normal masses, 2 ns of Langevin dynamics each,
then 20 ps of NVE from the last state (2026-12-06). Mean ± standard error from 10 blocks.

| | ANI-2x, 1 fs | ANI-2x, 2 fs HMR | AceFF 2.0, 1 fs | AceFF 2.0, 2 fs HMR |
|---|---|---|---|---|
| Potential energy, relative to 1 fs (kJ/mol) | 0 ± 7 | +7 ± 7 | 0 ± 8 | −5 ± 7 |
| Temperature: ML H / ML heavy / water (K) | 297 / 296 / 298 | 298 / 299 / 299 | 299 / 297 / 298 | 300 / 298 / 298 |
| Mean X-H bond length (Å) | 1.0833 | 1.0834 | 1.0781 | 1.0781 |
| Fraction β/PPII, αR, αL | 0.902, 0.095, 0.003 | 0.907, 0.089, 0.004 | 0.858, 0.124, 0.018 | 0.883, 0.093, 0.024 |
| φ/ψ overlap with 1 fs (Bhattacharyya) | 0.983 between its two halves | 0.996 | 0.989 between its two halves | 0.990 |
| NVE drift (kJ/mol/ns) | 831 | 760 | 2536 | −1064 |

- 2 fs with normal masses blew up in the first 20 ps, for both models.
- The NVE drift is about the same at both time steps, so it comes from the forces (float32),
  not from the time step.
- The AceFF basin fractions differ by 2.3 standard errors; the φ/ψ overlap is at the noise level.

## EMLE: alanine dipeptide in 630 waters

1912 atoms, 1 fs, fused operators (2026-12-05, before the ML model ran alongside the MM forces).

| Model | `"torchscript"` | `"torchscript"`, shared | `"compile"` | `"compile"`, shared |
|---|---|---|---|---|
| MM | 803 | 954 | | |
| MM + EMLE, mechanical | 81 | 93 | 121 | 188 |
| MM + EMLE, electrostatic | 66 | 73 | 105 | 153 |
| ANI-2x (`MLInterpolation`, no EMLE) | 118 | 145 | 123 | 193 |
| ANI2xEMLE, electrostatic | 52 | 56 | 77 | 99 |
| MACEEMLE small, electrostatic | | | 40 | 46 |
| MACEEMLE medium, electrostatic | | | 27 | 30 |

The MACEEMLE rows do not hold with PyTorch 2.14 and the current emle-engine (see MACE above).

Against Sire, on Sire's alanine dipeptide tutorial system (1912 atoms, 1 fs, 2026-12-05): ANI-2x
without EMLE (mechanical embedding) 300 against 188, with electrostatic EMLE 127 against 70.

## Dense features against fused operators

ANI-2x features of emle-engine, compiled, ms per call (2026-12-05).

| ML atoms | Dense | Fused |
|---|---|---|
| 22 | 0.357 | 0.352 |
| 100 | 1.51 | 0.49 |
| 300 | 30.3 | 1.35 |

fes-ml warns when more than 50 ML atoms use the dense features.

## Other measurements

- AceFF through `PythonTorchForce` and a CUDA graph is about 6 times faster than through
  openmm-ml.
- AceFF's Coulomb energy without a cutoff (exact for the ML region) is about 6 times faster than
  openmm-ml's periodic cutoff.
- The changelog gives the speed of some changes when they were made.
