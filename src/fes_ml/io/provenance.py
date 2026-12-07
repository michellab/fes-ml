"""
Provenance: how a result was made.

A free energy depends on more than the input files: the versions of fes-ml, OpenMM, Sire and the
ML packages, the platform and its precision, the integrator and its seed, and the settings of the
forces in the System. :func:`collect` records these as plain JSON data, so that you can find the
results that a bug in one version changes, and so that windows from different setups are not mixed.
"""

import datetime
import json
import os
import platform as _platform
import socket
import subprocess
import sys
from importlib import metadata
from typing import Any, Dict, Iterable, List, Optional

import openmm as _mm

# Distributions whose version can change an energy. The ones that are not installed are left out.
PACKAGES = (
    "fes-ml",
    "openmm",
    "numpy",
    "sire",
    "openff-toolkit",
    "openff-interchange",
    "openmmml",
    "openmm-ml",
    "openmmtorch",
    "openmm-torch",
    "torch",
    "torchani",
    "mace-torch",
    "emle-engine",
    "torchmd-net",
)

# Version of the provenance record
FORMAT = 1


def package_versions(packages: Iterable[str] = PACKAGES) -> Dict[str, str]:
    """
    Return the installed version of each package in ``packages``.

    Parameters
    ----------
    packages : iterable of str, optional, default=PACKAGES
        The distribution names. Packages that are not installed are left out.

    Returns
    -------
    dict of str to str
        The version of each installed package, by distribution name.
    """
    versions = {}
    for name in packages:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    # The running code, not the metadata of an older install of the same checkout
    from .. import __version__

    if "fes-ml" in packages:
        versions["fes-ml"] = __version__
    # Conda builds of OpenMM and Sire have no distribution metadata
    versions.setdefault("openmm", _mm.version.full_version)
    for name in ("sire",):
        module = sys.modules.get(name)  # only if the run imported it: importing Sire is slow
        version = getattr(module, "__version__", None)
        if name in packages and name not in versions and version:
            versions[name] = str(version)
    return versions


def git_commit(path: Optional[str] = None) -> Optional[str]:
    """
    Return the commit of the git checkout that holds ``path`` (fes-ml by default), with ``+dirty`` for local changes.

    Parameters
    ----------
    path : str, optional, default=None
        A directory in the checkout. If None, the directory of fes-ml is used.

    Returns
    -------
    str or None
        The commit hash, or None if ``path`` is not in a git checkout or git is not installed.
    """
    path = path or os.path.dirname(os.path.abspath(__file__))
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=path, capture_output=True, text=True, timeout=10, check=True).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"], cwd=path, capture_output=True, text=True, timeout=10, check=True
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None  # not a git checkout, or git is not installed
    return commit + ("+dirty" if dirty else "")


def _quantity(value: Any, unit: Any) -> Any:
    """
    Return ``value`` in ``unit`` as a float, or None.

    Parameters
    ----------
    value : Any
        A quantity, a plain number (taken as already in ``unit``), or None.
    unit : Any
        The OpenMM unit.

    Returns
    -------
    Any
        The value in ``unit`` as a float, or None if ``value`` is None.
    """
    if value is None:
        return None
    return float(value.value_in_unit(unit)) if hasattr(value, "value_in_unit") else float(value)


def force_summary(force: _mm.Force) -> Dict[str, Any]:
    """
    Return the settings of a force that change its energy.

    Parameters
    ----------
    force : openmm.Force
        The force.

    Returns
    -------
    dict of str to Any
        The type, name and force group, the settings that depend on the type of force, and the
        default values of the global parameters.
    """
    summary: Dict[str, Any] = {"type": type(force).__name__, "name": force.getName(), "group": force.getForceGroup()}
    if isinstance(force, _mm.NonbondedForce):
        summary.update(
            method=force.getNonbondedMethod(),
            cutoff_nm=_quantity(force.getCutoffDistance(), _mm.unit.nanometer),
            dispersion_correction=force.getUseDispersionCorrection(),
            switching_distance_nm=_quantity(force.getSwitchingDistance(), _mm.unit.nanometer) if force.getUseSwitchingFunction() else None,
            ewald_error_tolerance=force.getEwaldErrorTolerance(),
            particles=force.getNumParticles(),
            exceptions=force.getNumExceptions(),
        )
    elif isinstance(force, _mm.CustomNonbondedForce):
        summary.update(
            method=force.getNonbondedMethod(),
            cutoff_nm=_quantity(force.getCutoffDistance(), _mm.unit.nanometer),
            long_range_correction=force.getUseLongRangeCorrection(),
            switching_distance_nm=_quantity(force.getSwitchingDistance(), _mm.unit.nanometer) if force.getUseSwitchingFunction() else None,
            energy=force.getEnergyFunction(),
        )
    elif isinstance(force, (_mm.MonteCarloBarostat,)):
        summary.update(pressure_bar=_quantity(force.getDefaultPressure(), _mm.unit.bar), frequency=force.getFrequency())
    if hasattr(force, "getNumGlobalParameters"):
        summary["global_parameters"] = {
            force.getGlobalParameterName(i): force.getGlobalParameterDefaultValue(i) for i in range(force.getNumGlobalParameters())
        }
    return summary


def system_summary(system: _mm.System) -> Dict[str, Any]:
    """
    Return the size of a System and the settings of its forces.

    Parameters
    ----------
    system : openmm.System
        The System.

    Returns
    -------
    dict of str to Any
        The numbers of particles, constraints and virtual sites, whether the System is periodic,
        and the :func:`force_summary` of each force.
    """
    return {
        "particles": system.getNumParticles(),
        "constraints": system.getNumConstraints(),
        "virtual_sites": sum(system.isVirtualSite(i) for i in range(system.getNumParticles())),
        "periodic": system.usesPeriodicBoundaryConditions(),
        "forces": [force_summary(force) for force in system.getForces()],
    }


def integrator_summary(integrator: _mm.Integrator) -> Dict[str, Any]:
    """
    Return the type, step size, temperature, friction and seed of an integrator.

    Parameters
    ----------
    integrator : openmm.Integrator
        The integrator.

    Returns
    -------
    dict of str to Any
        The type and step size, and the temperature, friction and random seed if the integrator
        has them.
    """
    summary: Dict[str, Any] = {"type": type(integrator).__name__, "step_size_ps": _quantity(integrator.getStepSize(), _mm.unit.picosecond)}
    for key, getter, unit in (
        ("temperature_K", "getTemperature", _mm.unit.kelvin),
        ("friction_per_ps", "getFriction", _mm.unit.picosecond**-1),
    ):
        if hasattr(integrator, getter):
            summary[key] = _quantity(getattr(integrator, getter)(), unit)
    if hasattr(integrator, "getRandomNumberSeed"):
        summary["random_seed"] = integrator.getRandomNumberSeed()
    return summary


def platform_summary(context: _mm.Context) -> Dict[str, Any]:
    """
    Return the platform of a Context and the values of its properties, such as the precision and the device.

    Parameters
    ----------
    context : openmm.Context
        The Context.

    Returns
    -------
    dict of str to Any
        The name of the platform, and the value of each property that has one for this Context.
    """
    platform = context.getPlatform()
    properties = {}
    for name in platform.getPropertyNames():
        try:
            properties[name] = platform.getPropertyValue(context, name)
        except Exception:  # some properties have no value for a Context
            continue
    return {"name": platform.getName(), "properties": properties}


def jsonable(value: Any) -> Any:
    """
    Convert ``value`` to JSON data. Quantities keep their unit, and other objects become their repr.

    Parameters
    ----------
    value : Any
        The value to convert.

    Returns
    -------
    Any
        The value as JSON data: None, a bool, number, str, list or dict.
    """
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [jsonable(item) for item in value]
    if hasattr(value, "value_in_unit") and hasattr(value, "unit"):  # OpenMM quantities
        return {"value": jsonable(value._value), "unit": str(value.unit)}
    if hasattr(value, "magnitude") and hasattr(value, "units"):  # pint quantities, as in OpenFF
        return {"value": jsonable(value.magnitude), "unit": str(value.units)}
    if hasattr(value, "tolist"):  # NumPy arrays and scalars
        try:
            return jsonable(value.tolist())
        except (AttributeError, TypeError, ValueError):
            pass
    return repr(value)


def collect(alchemical_states: Optional[List[Any]] = None, settings: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Record how a result is made.

    Parameters
    ----------
    alchemical_states : list of AlchemicalState, optional
        The states of the run. The record has the platform, the integrator and a summary of the
        System of each state.
    settings : dict, optional
        The settings of the run, for example the arguments of ``create_alchemical_states``.

    Returns
    -------
    dict
        JSON data. With a Boresch restraint, ``boresch_restraints`` has its anchors, reference
        values and force constants, for the standard-state correction of the analysis.
    """
    record: Dict[str, Any] = {
        "format": FORMAT,
        "created": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "host": socket.gethostname(),
        "python": _platform.python_version(),
        "packages": package_versions(),
        "fes_ml_git_commit": git_commit(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
    }
    if settings is not None:
        record["settings"] = jsonable(settings)
    if alchemical_states:
        from ..alchemical.modifications.boresch_restraint import BoreschRestraintModification

        restraints = BoreschRestraintModification.read_restraints(alchemical_states[0].system)
        if restraints:
            record["boresch_restraints"] = restraints
        record["states"] = [
            {
                "label": str(state),
                "platform": platform_summary(state.context),
                "integrator": integrator_summary(state.integrator),
                "system": system_summary(state.system),
            }
            for state in alchemical_states
        ]
    return record


def differences(old: Dict[str, Any], new: Dict[str, Any]) -> Dict[str, Any]:
    """
    Return the differences between two records that can change energies.

    These are the package versions, the fes-ml commit, the platform and integrator of each state,
    and the settings that define the Hamiltonian: the strategy, the alchemical atoms, the
    modifications and their options, and the λ schedule. For two records of the same window, the
    System is also compared: its size and the settings and energy expressions of its forces.
    Hosts, dates and run lengths are not compared.

    Parameters
    ----------
    old : dict of str to Any
        The first provenance record.
    new : dict of str to Any
        The second provenance record.

    Returns
    -------
    dict of str to Any
        For each value that differs, the pair ``[old value, new value]``. Empty if the records agree.
    """
    changed: Dict[str, Any] = {}
    for name in sorted(set(old.get("packages", {})) | set(new.get("packages", {}))):
        before, after = old.get("packages", {}).get(name), new.get("packages", {}).get(name)
        if before != after:
            changed[name] = [before, after]
    if old.get("fes_ml_git_commit") != new.get("fes_ml_git_commit"):
        changed["fes_ml_git_commit"] = [old.get("fes_ml_git_commit"), new.get("fes_ml_git_commit")]
    for key in ("platform", "integrator"):
        before = [_without_seed(state.get(key)) for state in old.get("states", [])][:1]
        after = [_without_seed(state.get(key)) for state in new.get("states", [])][:1]
        if before and after and before != after:
            changed[key] = [before[0], after[0]]
    old_settings, new_settings = old.get("settings", {}), new.get("settings", {})
    for key in HAMILTONIAN_SETTINGS:
        if key in old_settings and key in new_settings and old_settings[key] != new_settings[key]:
            changed[key] = [old_settings[key], new_settings[key]]
    if "window" in old_settings and old_settings.get("window") == new_settings.get("window"):
        before = [_without_lambdas(state.get("system")) for state in old.get("states", [])][:1]
        after = [_without_lambdas(state.get("system")) for state in new.get("states", [])][:1]
        if before and after and before != after:
            changed["system"] = [before[0], after[0]]
    return changed


# The settings of a run that change its Hamiltonian
HAMILTONIAN_SETTINGS = ("strategy_name", "alchemical_atoms", "modifications_kwargs", "lambda_schedule")


def _without_lambdas(summary: Any) -> Any:
    """
    Return a System summary with the names of the global parameters of its forces, without their values.

    The values are the λ values of the window, which a restart may set again.

    Parameters
    ----------
    summary : Any
        A :func:`system_summary`, or another value, which is returned as it is.

    Returns
    -------
    Any
        The summary.
    """
    if not isinstance(summary, dict):
        return summary
    forces = [
        {**force, "global_parameters": sorted(force["global_parameters"])}
        if isinstance(force, dict) and "global_parameters" in force
        else force
        for force in summary.get("forces", [])
    ]
    return {**summary, "forces": forces}


def _without_seed(summary: Any) -> Any:
    """
    Return a platform or integrator summary without the values that change between runs of one setup.

    Parameters
    ----------
    summary : Any
        A platform or integrator summary, or another value, which is returned as it is.

    Returns
    -------
    Any
        The summary without the random seed and the device index properties.
    """
    if not isinstance(summary, dict):
        return summary
    summary = {key: value for key, value in summary.items() if key != "random_seed"}
    if "properties" in summary:
        summary["properties"] = {
            k: v for k, v in summary["properties"].items() if k not in ("DeviceIndex", "CudaDeviceIndex", "OpenCLDeviceIndex")
        }
    return summary


def write(records: Any, path: str) -> None:
    """
    Write provenance records as JSON. The file is replaced in one step, so a crash does not leave half a file.

    Parameters
    ----------
    records : Any
        The provenance records, as JSON data.
    path : str
        The path of the JSON file.
    """
    tmp = f"{path}.tmp"
    with open(tmp, "w") as handle:
        json.dump(records, handle, indent=1, sort_keys=True)
        handle.write("\n")
    os.replace(tmp, path)
