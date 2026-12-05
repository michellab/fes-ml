"""
fes-ml's commands.

- ``fes-ml`` (:mod:`fes_ml.cli.main`): ``validate``, ``run`` and ``analyse`` a protocol file.
- ``fes-ml-analyse`` (:mod:`fes_ml.cli.analyse`): free energies of window output files.
"""

from .main import main

__all__ = ["main"]
