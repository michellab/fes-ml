# fes-ml tests

## Principle: never test fes-ml against itself

Every expected value in this suite comes from something other than fes-ml:

| Source | Used for |
|---|---|
| Closed-form energies (harmonic bonds, Coulomb, Lennard-Jones, Beutler softcore) | toy systems in `tests/unit` |
| Plain OpenMM on the **unmodified** system, with parameters edited explicitly | decoupled-state references |
| Moving the alchemical region 10⁵ nm away (no cutoff) | the fully decoupled state, exactly, with no model assumptions |
| Sire's own system and context (no fes-ml involved) | base systems and Sire's dispersion correction |
| `openmmml.MLPotential.createMixedSystem` | MLInterpolation and MLCorrection |
| The specification in docstrings | graph, MTS, checkpoint and utility behaviour |

All reference code lives in `tests/reference/oracle.py` and does not import fes-ml.
`tests/unit/alchemical/test_decoupling_toy.py` also checks the references against each other
(e.g. the reference at λ = 1 must reproduce the unmodified system).

## Layout

```
tests/
  reference/oracle.py      independent reference energies (no fes-ml imports)
  unit/                    fast; OpenMM only; toy systems on the Reference platform
    alchemical/            modifications, strategies, the alchemist
    torch_forces/          ML potentials and EMLE as torch forces, CUDA context
    sampling/              shared Context, replica exchange, switching, MTS
    analysis/              output files, MBAR, legs, switching estimators
    io/                    provenance
    protocol/              protocol files and the fes-ml command
  integration/             full benzene-in-water systems via the Sire strategy (GPU if available)
  test_alchemical_states.py  original tests (energies recorded with older Sire)
```

## Known bugs

Tests for known bugs are marked `xfail(strict=True, raises=...)` with a bug ID.
They fail with exactly the documented error today. When a bug is
fixed, its test starts passing, the strict xfail turns that into a failure, and the marker must be removed.

## Running

```bash
micromamba activate fes-ml-test          # see dev-tools/conda-envs/test_env.yaml
pytest tests/unit                        # ~15 s
pytest tests                             # ~10 min on one RTX 3090
pytest -m "not slow"                     # skip the full-system tests
```

Tests that need optional packages (`requires_sire`, `requires_openff`, `requires_ml`, `requires_emle`)
are skipped automatically when those packages are missing.

Energies of full systems are evaluated on CUDA in double precision when a GPU is present, otherwise on
the Reference platform. The CPU platform is avoided because it rejects fes-ml softcore systems.
