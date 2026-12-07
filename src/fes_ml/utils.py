"""Module with utility functions."""

import numbers
from typing import Any, Dict, Optional

import openmm as _mm
import openmm.unit as _unit


def is_number(value: Any) -> bool:
    """
    Return True for real numbers (int, float, NumPy scalars), but not for booleans.

    Parameters
    ----------
    value : Any
        The value to check.

    Returns
    -------
    bool
        True if ``value`` is a real number and not a bool.
    """
    return isinstance(value, numbers.Real) and not isinstance(value, bool)


def in_unit(value: Any, unit: _unit.Unit, name: str) -> float:
    """
    Return a number, or a Quantity in ``unit``, as a float in ``unit``.

    Parameters
    ----------
    value : float or openmm.unit.Quantity
        The value. A number is taken to be in ``unit`` already.
    unit : openmm.unit.Unit
        The unit.
    name : str
        The name of the value, for the error message.

    Returns
    -------
    float
        The value in ``unit``.

    Raises
    ------
    ValueError
        If the value is neither a number nor a Quantity.
    """
    if isinstance(value, _unit.Quantity):
        return float(value.value_in_unit(unit))
    if is_number(value):
        return float(value)
    raise ValueError(f"The {name} must be a number or a Quantity, not {value!r}.")


def energy_decomposition(system: _mm.System, context: _mm.Context) -> dict:
    """
    Compute the energy decomposition of the system.

    Notes
    -----
    The force groups are changed while the energies are computed and restored afterwards.
    Forces that share a name are reported as ``name``, ``name_2``, ``name_3``, ...

    Parameters
    ----------
    system : openmm.System
        The OpenMM System.
    context : openmm.Context
        The OpenMM Context.

    Returns
    -------
    energy_decomposition : dict
        Dictionary with the energy decomposition.
    """
    forces = system.getForces()
    original_groups = [force.getForceGroup() for force in forces]

    # OpenMM has 32 force groups: evaluate up to 31 forces at a time, with all other forces in group 31
    batch_size = 31
    energies = [None] * len(forces)
    try:
        for start in range(0, len(forces), batch_size):
            batch = range(start, min(start + batch_size, len(forces)))
            for i, force in enumerate(forces):
                force.setForceGroup(i - start if i in batch else batch_size)
            context.reinitialize(preserveState=True)
            for i in batch:
                energies[i] = context.getState(getEnergy=True, groups={i - start}).getPotentialEnergy()
    finally:
        for force, group in zip(forces, original_groups):
            force.setForceGroup(group)
        context.reinitialize(preserveState=True)

    energy_decomposition: Dict[str, Any] = {}
    for force, energy in zip(forces, energies):
        key, copy = force.getName(), 1
        while key in energy_decomposition:
            copy += 1
            key = f"{force.getName()}_{copy}"
        energy_decomposition[key] = energy

    return energy_decomposition


def write_system_to_xml(system: _mm.System, filename: str) -> None:
    """
    Write the System to an XML file.

    Parameters
    ----------
    system : openmm.System
        The System to write.
    filename : str
        The name of the file to write.
    """
    with open(filename, "w") as outfile:
        outfile.write(_mm.XmlSerializer.serialize(system))


def plot_lambda_schedule(lambda_schedule: dict, output_file: Optional[str] = None, *args: Any, **kwargs: Any) -> None:
    """
    Plot the lambda schedule.

    Parameters
    ----------
    lambda_schedule : dict
        Dictionary with the λ values for the alchemical states.
        The keys of the dictionary are the λ parameters and the values are lists of λ values.
    output_file : str, optional, default=None
        The name of the output file to save the plot. If None, the plot is shown.
    *args : Any
        Positional arguments for ``Axes.plot``.
    **kwargs : Any
        Keyword arguments for ``Axes.plot``.
    """
    import matplotlib.pyplot as plt

    if not lambda_schedule:
        raise ValueError("The lambda schedule is empty.")
    n_windows = max(len(values) for values in lambda_schedule.values())
    fig, ax = plt.subplots(figsize=(8, 6))

    for lambda_param, lambda_values in lambda_schedule.items():
        ax.plot(lambda_values, "-o", label=lambda_param, *args, **kwargs)

    ax.set_ylim(-0.05, 1.05)
    ax.set_xlim(-0.5, n_windows - 0.5)
    ax.set_xticks(list(range(n_windows)))
    ax.set_title(r"$\lambda$ schedule")
    ax.set_xlabel(r"$\lambda$ windows")
    ax.set_ylabel(r"$\lambda$ values")
    ax.grid(True)
    ax.legend()

    if output_file:
        fig.savefig(output_file, dpi=300, bbox_inches="tight")
    else:
        plt.show()
