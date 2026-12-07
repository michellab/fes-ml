"""The base class of the ML modifications: the names of the ML forces of each group."""

from typing import Optional, Tuple

from .base_modification import ModificationName


class MLBaseModification:
    """
    The base class of the ML modifications. It is not a modification by itself.

    Each alchemical group has its own ML forces and its own lambda parameter. The default group
    keeps the names used by openmm-ml (``TorchForce``, ``PythonForce``, ``lambda_interpolate``);
    group ``g`` uses ``TorchForce:g``, ``PythonForce:g`` and ``lambda_interpolate_g``.
    """

    alchemical_group: str  # provided by BaseModification

    ML_FORCE_NAMES: Tuple[str, ...] = ("TorchForce", "PythonForce")

    LAMBDA_PARAMETER: Optional[str] = "lambda_interpolate"

    @property
    def ml_force_names(self) -> Tuple[str, ...]:
        """Names of this group's ML forces."""
        group = self.alchemical_group
        if group in ("", ModificationName.DEFAULT_GROUP):
            return self.ML_FORCE_NAMES
        return tuple(str(ModificationName(name, group)) for name in self.ML_FORCE_NAMES)
