# Changelog

All notable changes to fes-ml are listed here.

## Unreleased

### Fixed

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
