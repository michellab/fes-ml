"""
fes-ml's torch forces: the OpenMM forces that run torch modules, the modules, and their CUDA path.

It imports torch only in the modules that need it: ``force`` and ``cuda`` import it when used,
``models`` when imported.
"""
