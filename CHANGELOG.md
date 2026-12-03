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
