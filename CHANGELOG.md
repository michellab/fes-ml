# Changelog

All notable changes to fes-ml are listed here.

## Unreleased

### Changed

- **λ is an OpenMM global parameter** for LJSoftCore (`lambda_sterics`), ChargeScaling
  (`lambda_electrostatics`, via NonbondedForce parameter offsets) and ChargeTransfer
  (`lambda_charge_transfer`); names are suffixed `_<group>` for named groups. A state's Context can
  move to another λ with `context.setParameter(...)`; `modification.lambda_parameter` gives the
  name. Energies are unchanged on the Reference platform; on CUDA, OpenMM's PME path for parameter
  offsets shifts them by ~4e-4 kJ/mol (double precision). `{"ChargeScaling":
  {"use_global_parameter": False}}` scales the charges in place, as before.
- **`shared_context=True`** in `FES.create_alchemical_states` builds one System and Context for
  all windows; each window is a set of λ parameter values and keeps its own coordinates.
- **Checkpoints store plain data** (counters, reduced potentials, positions and box in nm, the
  arguments that created the states) instead of pickling the `FES` object. Checkpoints written by
  earlier versions are still read.
- **Modifications can be registered by class**: `Alchemist.register_modification(name, cls)`, and
  entry points may point to the class. Factories still work.
- **Modifications declare the inputs they need** (`inputs = ("topology",)`, ...), and the creation
  strategies provide them by name. A new modification that needs, for example, the topology no
  longer requires changes to the strategies.
- **Importing fes-ml no longer configures logging** or prints the banner. Call
  `fes_ml.config_logger()` in scripts to print progress messages; it no longer hides other
  packages' messages unless `FES_ML_FILTER_LOGGERS=1`.
- Invalid arguments raise `TypeError`, `ValueError` or `RuntimeError` instead of `AssertionError`
  (asserts are removed under `python -O`).
- The λ schedule is checked before any state is built: empty schedules, rows of different lengths,
  non-numeric or non-finite values and windows with only `None` raise `ValueError`; values outside
  [0, 1] warn.
- **Sire, OpenFF, EMLE and the ML packages are optional.** `import fes_ml` needs only OpenMM, NumPy
  and networkx; each strategy or modification imports its packages when used and says what to
  install if they are missing. A missing package now raises when the feature is used, not on import.
- `pyproject.toml` declares the core dependencies and extras (`sire`, `openff`, `ml`, `emle`, `viz`,
  `analysis`, `tests`, `dev`). `environment.yaml` drops unused packages and pins `emle-engine`.
- **Each alchemical state writes its files to its own directory** (`tmp_fes_ml_sire_*` or
  `tmp_fes_ml_openff_*` in the current directory), or to `work_dir=` if given. Before, all states
  shared `tmp_fes_ml_sire` / `tmp_fes_ml_openmm`, so parallel windows overwrote or deleted each
  other's files (B19). The directory is `AlchemicalState.work_dir`; a given `work_dir` is never deleted.
- The Sire strategy computes energy decompositions only with `FES_ML_LOG_DEVEL=1`, as OpenFF does (B12).
- A modification that needs a lambda but has none (added as a dependency or through
  `additional_modifications`) raises a clear `ValueError` before anything is applied (B17).
- Extra positional arguments to `FES.create_alchemical_states` and `Alchemist.apply_modifications`
  raise `TypeError` instead of a confusing "multiple values" error (B28).
- **Alchemical groups are declared once**: pass `alchemical_atoms={"ligand1": [...], "ligand2": [...]}`
  (a list is still the `default` group). Undeclared groups, partly overlapping groups, and one kind
  of modification acting twice on an atom raise `ValueError`.
- **Interactions between two decoupled groups use the product of their lambdas.** Before, the LJ
  between two LJSoftCore groups took the lambda of whichever group was applied first, so renaming a
  group could change the energy. Single-group energies are unchanged.
- **Each ML group has its own ML forces and its own `lambda_interpolate_<group>` parameter (B14).**
  The default group keeps `TorchForce`, `PythonForce` and `lambda_interpolate`.
- EMLEPotential without a lambda takes it from the MLInterpolation of its own group (B2).
- **Modification order is deterministic.** Each modification declares a `phase`, and modifications
  with no dependency between them are ordered by phase, then by name, instead of by the order of
  the keys in the lambda schedule. `Alchemist.application_order()` returns the order.
- **Dependencies belong to their group's atoms.** A dependency gets the `alchemical_atoms` of the
  modification that requires it, unless it has its own entry in `modifications_kwargs`.
- `excludes` replaces `skip_dependencies` (still accepted). Excluded modifications are left out
  before the graph is built, and requesting one explicitly raises `ValueError`.
- `pre_dependencies`, `post_dependencies` and `excludes` are tuples; `add_pre_dependency` and
  related methods no longer change other classes (B26).
- `Alchemist.add_modification_to_graph` was removed; use `create_alchemical_graph`.

### Added

- **Documentation site** (MkDocs, `docs/`, `pip install -e ".[docs]"`; `mkdocs serve`) with a user
  guide and an API reference generated from the docstrings, and `CONTRIBUTING.md`. The README is
  now short. Its examples `fes.minimize(1000)` (which set the tolerance, not the iterations) and
  `run_single_state(1000, 1000, 6)` (which passed 6 as a state) are corrected.

### Fixed

- `ChargeTransfer` failed in vacuum (hard-coded periodic cutoff) and had no force name (B23).
- `MLPotential` deep-copied all its keyword arguments, including topologies and Sire objects (B18).
- **OpenFF ignored `partial_charges_method` (B36).** The force field always assigned its own
  AM1-BCC charges. The ligand's charges are now used; with the default (AM1-BCC) they are identical.
- **`emle_kwargs` was silently ignored (B35).** It is now passed to `EMLEPotential`, with a
  `DeprecationWarning`; use `modifications_kwargs={"EMLEPotential": {...}}`.
- EMLEPotential added only as a dependency (for example of MLInterpolation) did not get its inputs
  from the strategy; the strategies now prepare every planned modification (B2).
- OpenFF: `hydrogen_mass=None` raised, and the virtual-site fallback failed for a float mass (B4);
  a temporary `Context` was always created (B13); `_get_openmm_charges` returned the `System` (B20);
  packmol copies were looked up by position (B21).

- **Per-group `alchemical_atoms` in `modifications_kwargs` crashed (B34)**, the multi-group example
  in the README included.

- **Dispersion correction lost with recent Sire releases (B33).** Sire 2026 keeps the long-range
  dispersion correction in a context parameter (`lrc_background`), which the `Simulation` built by
  the Sire strategy did not inherit, so every state lost the correction (about -207 kJ/mol for
  benzene in water at a 10 Å cutoff). The strategy now removes Sire's `BackgroundLRCForce` and
  switches on the `NonbondedForce` dispersion correction, as older Sire releases did, so the
  correction again follows lambda through `LJSoftCore`. Energies match those produced with older
  Sire releases (the original tests in `tests/test_alchemical_states.py` pass unchanged). Results
  computed with Sire 2026 or later and the dispersion correction on should be recomputed.
- **MLCorrection crashed while building its dependency graph (B1).** Skipped dependencies are now
  removed by their full `Name:group` node name. MLCorrection energies match openmm-ml.
- **Shared dependencies could run in the wrong order with several alchemical groups (B32).**
- `create_alchemical_graph` no longer changes the caller's `modifications_kwargs` (B16). Keyword
  arguments given under both `Name` and `Name:group` now raise `ValueError`.
- Modifications can be created without a name (B24), and `repr(Alchemist())` works (B25).
- **Checkpoints were written every `checkpoint_frequency - 1` iterations (B6)**, and
  `checkpoint_frequency=1` raised `ZeroDivisionError`. A value of 0 now turns checkpoints off.
- **Restarts with `recreate_alchemical_states=True` used the `sire` strategy and no
  modification arguments (B5).** They now reuse the original ones.
- `FES.set_velocities(window=0)` changed every state instead of state 0 (B11).
- Integer temperatures, frictions, timesteps, pressures and hydrogen masses are accepted (B29).
- **Bonded-term removal failed or was incomplete for `CustomAngleForce`, `CustomTorsionForce`,
  `RBTorsionForce`, `CMAPTorsionForce` and `CustomCompoundBondForce` (B3).** This affected
  `IntraMolecularBondedRemoval` and every ML modification. Custom expressions are now removed
  exactly; unsupported bonded forces raise `NotImplementedError` instead of failing silently.
- **Softcore systems failed on OpenMM's CPU platform (B31)**, and a ligand-environment pair
  excluded in the `NonbondedForce` still got softcore LJ.
- `energy_decomposition` failed on duplicate force names or more than 32 forces, and left the
  force groups changed (B10).
- `MTS.set_force_groups` crashed without a `force_group_dict`, only set the reciprocal-space group
  if the `NonbondedForce` was the last force, and failed on duplicate force names (B7-B9).
