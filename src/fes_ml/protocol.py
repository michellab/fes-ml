"""
Protocol files: a complete run in one YAML file.

A protocol file gives the system, the alchemical groups, the modifications, the lambda schedule,
the dynamics, the sampling and the output of a run. :func:`load` reads and checks it, and gives a
:class:`Protocol` with every default filled in. :func:`run` runs it, and ``fes-ml run`` does the
same from the shell. See the "Protocol files" page of the user guide for the format.
"""

import copy
import difflib
import glob
import json
import logging
import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import openmm as _mm
import openmm.unit as _unit

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1


class ProtocolError(ValueError):
    """A protocol file is not valid. The message lists every problem."""


# --------------------------------------------------------------------------------------------
# The format: defaults, and the keys each section accepts
# --------------------------------------------------------------------------------------------

_REQUIRED = object()

# Each section maps a key to its default. A dict is a subsection. _REQUIRED marks required keys.
SCHEMA: Dict[str, Any] = {
    "schema_version": SCHEMA_VERSION,
    "name": "fes",
    "description": "",
    "system": {
        "strategy": "openff",
        # sire
        "topology": None,
        "coordinates": None,
        # openff
        "ligand": None,  # {smiles: ...} or {sdf: ...}
        "solvent": None,  # {smiles: ..., count: ...}, {sdf: ..., count: ...}, or null for vacuum
        "force_fields": None,
        # passed to the strategy as they are
        "options": {},
    },
    "alchemical_groups": _REQUIRED,  # {name: {atoms: ...}}
    "modifications": {},  # {Name or Name:group: {options}}
    "lambda_schedule": _REQUIRED,  # {windows: n, Name or Name:group: [...]}
    "dynamics": {
        "temperature": _REQUIRED,
        "pressure": None,
        "timestep": "1 fs",
        "friction": "1 /ps",
        "constraints": "h-bonds",
        "nonbonded": {"method": "pme", "cutoff": "10 A", "dispersion_correction": None},
        "platform": None,
        "shared_context": False,
    },
    "sampling": {
        "minimisation": {"max_iterations": 1000},
        "equilibration": {"steps": 0},
        "production": {"method": "independent", "iterations": _REQUIRED, "steps_per_iteration": _REQUIRED},
        # production.method "switching": non-equilibrium switches between the end states
        "switching": {"steps": None, "directions": "both"},
    },
    "execution": {"windows": "all"},
    "checkpoint": {"every": 10, "restart": True},
    "output": {"directory": ".", "trajectory_every": 0},
    "analysis": {"discard": 0, "decorrelate": True},
    "legs": {},  # {name: {changes to the protocol}}: two legs, the result is the first minus the second
}

# Keys of the design draft that need features that do not exist yet
_NOT_YET = {
    "lambda_schedule.preset": "lambda schedule presets",
    "sampling.seed": "random seeds",
    "dynamics.mts": "multiple time stepping in protocol files (use fes_ml.MTS from Python)",
}

_UNITS = {
    "temperature": {"K": _unit.kelvin},
    "time": {"fs": _unit.femtosecond, "ps": _unit.picosecond},
    "length": {"A": _unit.angstrom, "nm": _unit.nanometer},
    "pressure": {"atm": _unit.atmosphere, "bar": _unit.bar},
    "rate": {"/ps": _unit.picosecond**-1, "1/ps": _unit.picosecond**-1, "/fs": _unit.femtosecond**-1, "1/fs": _unit.femtosecond**-1},
}

_NONBONDED_METHODS = ("pme", "reaction-field", "none")
_CONSTRAINTS = ("none", "h-bonds")
_PRODUCTION_METHODS = ("independent", "replica-exchange", "switching")
_DIRECTIONS = {"both": ("forward", "reverse"), "forward": ("forward",), "reverse": ("reverse",)}


@dataclass
class Protocol:
    """
    A checked protocol, with every default filled in (``data``), and the file it came from.

    A protocol with ``legs`` has one protocol for each leg in ``legs``: the protocol file with the
    changes of the leg, and the output in ``<output.directory>/<leg>``.
    """

    data: Dict[str, Any]
    path: Optional[str] = None
    legs: Dict[str, "Protocol"] = field(default_factory=dict)

    @property
    def base_dir(self) -> str:
        """Relative paths in the protocol are relative to the directory of the file."""
        return os.path.dirname(os.path.abspath(self.path)) if self.path else os.getcwd()

    def resolve_path(self, path: Optional[str]) -> Optional[str]:
        """
        Return ``path`` relative to the directory of the protocol file.

        Parameters
        ----------
        path : str or None
            A path. An absolute path is returned as it is.

        Returns
        -------
        str or None
            The path, or None if ``path`` is None.
        """
        if path is None:
            return None
        return path if os.path.isabs(path) else os.path.normpath(os.path.join(self.base_dir, path))

    @property
    def output_dir(self) -> str:
        """The output directory of the protocol."""
        return str(self.resolve_path(self.data["output"]["directory"]))

    @property
    def n_windows(self) -> int:
        """The number of windows in the lambda schedule."""
        return len(next(iter(self.lambda_schedule.values())))

    @property
    def lambda_schedule(self) -> Dict[str, List[Optional[float]]]:
        """The lambda values of each modification, without the ``windows`` entry."""
        return {key: value for key, value in self.data["lambda_schedule"].items() if key != "windows"}

    @property
    def alchemical_atoms(self) -> Union[List[int], Dict[str, List[int]]]:
        """The atoms of each alchemical group, or a list of atoms if there is only the ``default`` group."""
        groups = {name: _atoms(group["atoms"], f"alchemical_groups.{name}.atoms") for name, group in self.data["alchemical_groups"].items()}
        return groups["default"] if list(groups) == ["default"] else groups

    def window_dir(self, window: int) -> str:
        """
        Return the output directory of a window.

        Parameters
        ----------
        window : int
            The index of the window.

        Returns
        -------
        str
            The directory ``window_<window>`` in the output directory.
        """
        return os.path.join(self.output_dir, f"window_{window}")

    def window_prefix(self, window: int) -> str:
        """
        Return the output prefix of a window.

        Parameters
        ----------
        window : int
            The index of the window.

        Returns
        -------
        str
            The protocol name in the output directory of the window.
        """
        return os.path.join(self.window_dir(window), self.data["name"])

    @property
    def replica_exchange(self) -> bool:
        """Whether the production runs all windows together, with replica exchange."""
        return bool(self.data["sampling"]["production"]["method"] == "replica-exchange")

    @property
    def prefix(self) -> str:
        """The output prefix of a replica-exchange or switching run: the protocol name in the output directory."""
        return os.path.join(self.output_dir, self.data["name"])

    def window_files(self) -> List[str]:
        """
        Return the output files of the windows that exist.

        Returns
        -------
        list of str
            The sorted paths of the window output files in the output directory.
        """
        pattern = os.path.join(self.output_dir, "window_*", f"{self.data['name']}_window_*.h5")
        if self.replica_exchange:
            pattern = f"{self.prefix}_window_*.h5"
        return sorted(glob.glob(pattern))

    def windows(self) -> List[int]:
        """
        Return the windows that ``execution.windows`` selects.

        Returns
        -------
        list of int
            The indices of the selected windows: all windows for ``"all"``.
        """
        selected = self.data["execution"]["windows"]
        return list(range(self.n_windows)) if selected == "all" else list(selected)

    def to_yaml(self) -> str:
        """
        Return the protocol data as YAML text.

        Returns
        -------
        str
            The YAML text of the protocol, with every default.
        """
        import yaml

        return str(yaml.safe_dump(self.data, sort_keys=False, default_flow_style=None, width=110))

    # ----------------------------------------------------------------------------------------
    # Translation to the Python API
    # ----------------------------------------------------------------------------------------

    def integrator(self) -> _mm.Integrator:
        """
        Return a LangevinMiddleIntegrator with the temperature, friction and time step of ``dynamics``.

        Returns
        -------
        openmm.Integrator
            A new LangevinMiddleIntegrator.
        """
        dynamics = self.data["dynamics"]
        return _mm.LangevinMiddleIntegrator(
            quantity(dynamics["temperature"], "temperature"),
            quantity(dynamics["friction"], "rate"),
            quantity(dynamics["timestep"], "time"),
        )

    def create_kwargs(self) -> Dict[str, Any]:
        """
        Return the arguments of ``FES.create_alchemical_states`` for this protocol.

        Returns
        -------
        dict of str to Any
            The keyword arguments: the strategy, schedule, groups, modification options, integrator,
            the arguments of the strategy, and ``system.options``.
        """
        system, dynamics = self.data["system"], self.data["dynamics"]
        kwargs: Dict[str, Any] = {
            "strategy_name": system["strategy"],
            "lambda_schedule": self.lambda_schedule,
            "alchemical_atoms": self.alchemical_atoms,
            "modifications_kwargs": copy.deepcopy(self.data["modifications"]) or None,
            "integrator": self.integrator(),
        }
        if dynamics["shared_context"]:
            kwargs["shared_context"] = True
        kwargs.update(self._sire_kwargs() if system["strategy"] == "sire" else self._openff_kwargs())
        kwargs.update(copy.deepcopy(system["options"]))
        return kwargs

    def _sire_kwargs(self) -> Dict[str, Any]:
        """
        Return the arguments of the sire strategy for this protocol.

        Returns
        -------
        dict of str to Any
            The topology and coordinate files, and the Sire ``dynamics_kwargs``.
        """
        system, dynamics = self.data["system"], self.data["dynamics"]
        nonbonded = dynamics["nonbonded"]
        temperature = quantity(dynamics["temperature"], "temperature").value_in_unit(_unit.kelvin)
        dynamics_kwargs: Dict[str, Any] = {
            "timestep": f"{quantity(dynamics['timestep'], 'time').value_in_unit(_unit.femtosecond):g}fs",
            "temperature": f"{temperature:g}K",
            "integrator": "langevin_middle",
            "constraint": {"none": "none", "h-bonds": "h_bonds"}[dynamics["constraints"]],
            "cutoff_type": {"pme": "PME", "reaction-field": "RF", "none": "none"}[nonbonded["method"]],
        }
        if nonbonded["method"] != "none":
            dynamics_kwargs["cutoff"] = f"{quantity(nonbonded['cutoff'], 'length').value_in_unit(_unit.angstrom):g}A"
        if dynamics["pressure"] is not None:
            dynamics_kwargs["pressure"] = f"{quantity(dynamics['pressure'], 'pressure').value_in_unit(_unit.atmosphere):g}atm"
        if dynamics["platform"] is not None:
            dynamics_kwargs["platform"] = dynamics["platform"]
        if nonbonded["dispersion_correction"] is not None:
            dynamics_kwargs["map"] = {"use_dispersion_correction": bool(nonbonded["dispersion_correction"])}
        return {
            "top_file": self.resolve_path(system["topology"]),
            "crd_file": self.resolve_path(system["coordinates"]),
            "dynamics_kwargs": dynamics_kwargs,
        }

    def _openff_kwargs(self) -> Dict[str, Any]:
        """
        Return the arguments of the openff strategy for this protocol.

        Returns
        -------
        dict of str to Any
            The temperature, pressure, time step and friction, the ligand and solvent, the force
            fields, and the ``mdconfig_dict``.
        """
        from openff.units import unit as offunit

        system, dynamics = self.data["system"], self.data["dynamics"]
        nonbonded = dynamics["nonbonded"]
        kwargs: Dict[str, Any] = {
            "temperature": quantity(dynamics["temperature"], "temperature"),
            "pressure": None if dynamics["pressure"] is None else quantity(dynamics["pressure"], "pressure"),
            "timestep": quantity(dynamics["timestep"], "time"),
            "friction": quantity(dynamics["friction"], "rate"),
        }
        ligand, solvent = system["ligand"], system["solvent"]
        kwargs["smiles_ligand"], kwargs["sdf_file_ligand"] = ligand.get("smiles"), self.resolve_path(ligand.get("sdf"))
        if solvent is not None:
            kwargs["smiles_solvent"], kwargs["sdf_file_solvent"] = solvent.get("smiles"), self.resolve_path(solvent.get("sdf"))
            if solvent.get("count") is not None:
                kwargs["packmol_kwargs"] = {"number_of_copies": {"solvent": int(solvent["count"])}}
        if system["force_fields"] is not None:
            kwargs["forcefields"] = list(system["force_fields"])
        constraints = {"none": "none", "h-bonds": "h-bonds"}[dynamics["constraints"]]
        if nonbonded["method"] == "none":
            kwargs["mdconfig_dict"] = {"periodic": False, "constraints": constraints, "vdw_method": "no-cutoff", "coul_method": "no-cutoff"}
        else:
            cutoff = quantity(nonbonded["cutoff"], "length").value_in_unit(_unit.angstrom)
            kwargs["mdconfig_dict"] = {
                "periodic": True,
                "constraints": constraints,
                "vdw_method": "cutoff",
                "vdw_cutoff": offunit.Quantity(cutoff, "angstrom"),
                "mixing_rule": "lorentz-berthelot",
                "switching_function": True,
                "switching_distance": offunit.Quantity(cutoff - 1.0, "angstrom"),
                "coul_method": nonbonded["method"],
                "coul_cutoff": offunit.Quantity(cutoff, "angstrom"),
            }
        return kwargs


# --------------------------------------------------------------------------------------------
# Reading and checking
# --------------------------------------------------------------------------------------------


def quantity(text: Any, kind: str) -> _unit.Quantity:
    """
    Return an OpenMM quantity from text such as ``"298.15 K"``, ``"1 fs"``, ``"10 A"`` or ``"1 /ps"``.

    Parameters
    ----------
    text : Any
        The value and its unit. It is converted to str first.
    kind : str
        The kind of quantity: "temperature", "time", "length", "pressure" or "rate".

    Returns
    -------
    openmm.unit.Quantity
        The quantity.

    Raises
    ------
    ValueError
        If the text is not a number with a unit, or the unit is not known for ``kind``.
    """
    match = re.fullmatch(r"\s*([-+]?[0-9][0-9_]*\.?[0-9_]*(?:[eE][-+]?[0-9]+)?)\s*(\S.*?)?\s*", str(text))
    units = _UNITS[kind]
    if not match or not match.group(2):
        raise ValueError(f"{text!r} is not a {kind} with a unit, for example '{_example(kind)}'.")
    unit = match.group(2).replace(" ", "")
    if unit not in units:
        raise ValueError(f"{text!r} has the unit {unit!r}. Use one of {sorted(units)}.")
    return float(match.group(1).replace("_", "")) * units[unit]


def _example(kind: str) -> str:
    """
    Return an example of a quantity of ``kind``, for error messages.

    Parameters
    ----------
    kind : str
        The kind of quantity: "temperature", "time", "length", "pressure" or "rate".

    Returns
    -------
    str
        An example value with its unit.
    """
    return {"temperature": "298.15 K", "time": "1 fs", "length": "10 A", "pressure": "1 atm", "rate": "1 /ps"}[kind]


def _atoms(value: Any, where: str) -> List[int]:
    """
    Return atom indices from a list of integers, or text with ranges such as ``"0-11, 20"``.

    Parameters
    ----------
    value : Any
        A list of int, or text with indices and ranges separated by commas.
    where : str
        The place of the value in the protocol, for error messages.

    Returns
    -------
    list of int
        The atom indices.

    Raises
    ------
    ProtocolError
        If the value is not valid, a range goes down, or an atom is given more than once.
    """
    if isinstance(value, list) and all(isinstance(i, int) and not isinstance(i, bool) for i in value):
        atoms = list(value)
    elif isinstance(value, str):
        atoms = []
        for part in value.split(","):
            part = part.strip()
            match = re.fullmatch(r"(\d+)\s*-\s*(\d+)|(\d+)", part)
            if not match:
                raise ProtocolError(f"{where}: {part!r} is not an atom index or a range such as '0-11'.")
            if match.group(3) is not None:
                atoms.append(int(match.group(3)))
            else:
                first, last = int(match.group(1)), int(match.group(2))
                if last < first:
                    raise ProtocolError(f"{where}: the range {part!r} goes down.")
                atoms.extend(range(first, last + 1))
    else:
        raise ProtocolError(f"{where}: give a list of atom indices, or text such as '0-11'.")
    if len(set(atoms)) != len(atoms):
        raise ProtocolError(f"{where}: some atoms are given more than once.")
    return atoms


def _merge(defaults: Dict[str, Any], given: Any, where: str, problems: List[str]) -> Dict[str, Any]:
    """
    Fill the defaults of one section, and note unknown, missing and misplaced keys.

    Parameters
    ----------
    defaults : dict of str to Any
        The default values of the section. Nested non-empty dicts are sections too.
    given : Any
        The section as given in the file, or None.
    where : str
        The path of the section in the protocol, such as ``"dynamics.nonbonded"``. Empty for the top.
    problems : list of str
        The list of problems. A problem found here is appended to it.

    Returns
    -------
    dict of str to Any
        The section with the given values and the defaults.
    """
    if given is None:
        given = {}
    if not isinstance(given, dict):
        problems.append(f"{where or 'the file'}: expected a mapping of keys to values.")
        return copy.deepcopy({k: v for k, v in defaults.items() if v is not _REQUIRED})
    merged: Dict[str, Any] = {}
    for key, default in defaults.items():
        path = f"{where}.{key}" if where else key
        if path in _NOT_YET and key in given:
            continue
        if isinstance(default, dict) and default and key in given and isinstance(given[key], dict) is False and given[key] is not None:
            problems.append(f"{path}: expected a mapping.")
        elif isinstance(default, dict) and default:
            merged[key] = _merge(default, given.get(key), path, problems)
        elif key in given:
            merged[key] = copy.deepcopy(given[key])
        elif default is _REQUIRED:
            problems.append(f"{path}: required.")
        else:
            merged[key] = copy.deepcopy(default)
    for key in given:
        path = f"{where}.{key}" if where else key
        if path in _NOT_YET:
            problems.append(f"{path}: {_NOT_YET[path]} are not supported yet.")
        elif key not in defaults:
            close = difflib.get_close_matches(str(key), list(defaults), n=1)
            hint = f" Did you mean '{close[0]}'?" if close else f" Known keys: {', '.join(defaults)}."
            problems.append(f"{path}: unknown key.{hint}")
    return merged


def check(data: Any, path: Optional[str] = None) -> Protocol:
    """
    Check the content of a protocol file, fill in the defaults, and return the protocol.

    Parameters
    ----------
    data : Any
        The content of the protocol file, as read from YAML.
    path : str, optional, default=None
        The path of the protocol file, for error messages and relative paths.

    Returns
    -------
    Protocol
        The checked protocol, with every default.

    Raises
    ------
    ProtocolError
        If the schema version is not supported, or the protocol has problems.
    """
    problems: List[str] = []
    if isinstance(data, dict) and data.get("schema_version", SCHEMA_VERSION) != SCHEMA_VERSION:
        raise ProtocolError(f"schema_version: this fes-ml reads version {SCHEMA_VERSION}, not {data.get('schema_version')}.")
    merged = _merge(SCHEMA, data, "", problems)
    try:
        _check_values(merged, problems)
    except (KeyError, TypeError, AttributeError, StopIteration):
        if not problems:  # a structure problem stops some value checks; it is reported already
            raise
    if problems:
        source = f"{path}: " if path else ""
        raise ProtocolError(f"{source}{len(problems)} problem(s) in the protocol:\n" + "\n".join(f"  - {problem}" for problem in problems))
    return Protocol(merged, path, _legs(data, merged, path))


def _legs(data: Dict[str, Any], merged: Dict[str, Any], path: Optional[str]) -> Dict[str, Protocol]:
    """
    Return the protocol of each leg: the protocol file with the changes of the leg.

    Parameters
    ----------
    data : dict of str to Any
        The content of the protocol file.
    merged : dict of str to Any
        The checked protocol, with every default.
    path : str or None
        The path of the protocol file.

    Returns
    -------
    dict of str to Protocol
        The protocol of each leg, in the order of the file. Empty if the protocol has no legs.

    Raises
    ------
    ProtocolError
        If there are not two legs, or the protocol of a leg has problems.
    """
    legs = merged["legs"]
    if not legs:
        return {}
    valid = isinstance(legs, dict) and len(legs) == 2 and all(isinstance(changes, (dict, type(None))) for changes in legs.values())
    if not valid:
        raise ProtocolError(f"{path or 'the protocol'}: legs: give two legs, each a mapping of changes to the protocol (or null).")
    protocols = {}
    for name, changes in legs.items():
        if changes and "legs" in changes:
            raise ProtocolError(f"{path or 'the protocol'}: legs.{name}: a leg cannot have legs.")
        leg = _update(
            {k: v for k, v in data.items() if k != "legs"}, {"output": {"directory": os.path.join(merged["output"]["directory"], str(name))}}
        )
        try:
            protocols[str(name)] = check(_update(leg, changes or {}), path)
        except ProtocolError as error:
            raise ProtocolError(f"legs.{name}: {error}") from error
    return protocols


def _update(data: Dict[str, Any], changes: Dict[str, Any]) -> Dict[str, Any]:
    """
    Return a copy of ``data`` with ``changes``: mappings are updated key by key, other values replaced.

    Parameters
    ----------
    data : dict of str to Any
        The data to change.
    changes : dict of str to Any
        The changes.

    Returns
    -------
    dict of str to Any
        The changed copy.
    """
    result = copy.deepcopy(data)
    for key, value in changes.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _update(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _check_values(data: Dict[str, Any], problems: List[str]) -> None:
    """
    Check the values of a merged protocol, and note the problems.

    Parameters
    ----------
    data : dict of str to Any
        The protocol data, with the defaults filled in.
    problems : list of str
        The list of problems. A problem found here is appended to it.
    """
    system, dynamics, sampling = data["system"], data["dynamics"], data["sampling"]

    # System
    strategy = system["strategy"]
    if strategy == "sire":
        for key in ("topology", "coordinates"):
            if not system[key]:
                problems.append(f"system.{key}: required by the sire strategy.")
        for key in ("ligand", "solvent", "force_fields"):
            if system[key] is not None:
                problems.append(f"system.{key}: used only by the openff strategy.")
    elif strategy == "openff":
        for key in ("topology", "coordinates"):
            if system[key] is not None:
                problems.append(f"system.{key}: used only by the sire strategy.")
        _check_molecule(system["ligand"], "system.ligand", problems, required=True)
        _check_molecule(system["solvent"], "system.solvent", problems, required=False)
        if dynamics["platform"] is not None:
            problems.append(
                "dynamics.platform: the openff strategy uses the fastest OpenMM platform. Choose the GPU with CUDA_VISIBLE_DEVICES."
            )
        if dynamics["nonbonded"]["dispersion_correction"] is not None:
            problems.append("dynamics.nonbonded.dispersion_correction: the openff strategy takes it from the force field. Remove the key.")
    else:
        problems.append(f"system.strategy: {strategy!r} is not a strategy. Use 'openff' or 'sire'.")
    if not isinstance(system["options"], dict):
        problems.append("system.options: expected a mapping of strategy options.")

    # Groups and schedule
    groups = data["alchemical_groups"]
    if not isinstance(groups, dict) or not groups:
        problems.append("alchemical_groups: give at least one group, for example {ligand: {atoms: '0-11'}}.")
        groups = {}
    for name, group in groups.items():
        if not isinstance(group, dict) or set(group) - {"atoms", "selection"}:
            problems.append(f"alchemical_groups.{name}: expected {{atoms: ...}}.")
        elif "selection" in group:
            problems.append(f"alchemical_groups.{name}.selection: selections are not supported yet. Give atoms.")
        elif "atoms" not in group:
            problems.append(f"alchemical_groups.{name}.atoms: required.")
        else:
            try:
                _atoms(group["atoms"], f"alchemical_groups.{name}.atoms")
            except ProtocolError as error:
                problems.append(str(error))

    schedule = data["lambda_schedule"]
    if not isinstance(schedule, dict):
        problems.append("lambda_schedule: expected a mapping of modifications to lists of lambda values.")
        schedule = {}
    if "preset" in schedule or "groups" in schedule:
        problems.append(f"lambda_schedule.preset: {_NOT_YET['lambda_schedule.preset']} are not supported yet. Give the rows.")
        schedule = {key: value for key, value in schedule.items() if key not in ("preset", "groups")}
    rows = {key: value for key, value in schedule.items() if key != "windows"}
    if not rows:
        problems.append("lambda_schedule: give at least one modification.")
    lengths = set()
    for key, row in rows.items():
        group = _group_of(key)
        if group not in groups and groups:
            problems.append(f"lambda_schedule.{key}: the group '{group}' is not in alchemical_groups.")
        if not isinstance(row, list) or not all(v is None or (isinstance(v, (int, float)) and not isinstance(v, bool)) for v in row):
            problems.append(f"lambda_schedule.{key}: expected a list of numbers (or null).")
            continue
        lengths.add(len(row))
    if len(lengths) > 1:
        problems.append(f"lambda_schedule: the rows have different lengths {sorted(lengths)}.")
    windows = schedule.get("windows")
    if windows is not None and lengths and lengths != {windows}:
        problems.append(f"lambda_schedule.windows: is {windows}, but the rows have {sorted(lengths)} values.")
    for key in data["modifications"]:
        if _group_of(key) not in groups and groups:
            problems.append(f"modifications.{key}: the group '{_group_of(key)}' is not in alchemical_groups.")
        if not isinstance(data["modifications"][key], dict):
            problems.append(f"modifications.{key}: expected a mapping of options (use {{}} for none).")

    # Dynamics
    for key, kind in (("temperature", "temperature"), ("timestep", "time"), ("friction", "rate"), ("pressure", "pressure")):
        if dynamics[key] is not None:
            _check_quantity(dynamics[key], kind, f"dynamics.{key}", problems)
    if dynamics["constraints"] not in _CONSTRAINTS:
        problems.append(f"dynamics.constraints: use one of {list(_CONSTRAINTS)}.")
    nonbonded = dynamics["nonbonded"]
    if nonbonded["method"] not in _NONBONDED_METHODS:
        problems.append(f"dynamics.nonbonded.method: use one of {list(_NONBONDED_METHODS)}.")
    elif nonbonded["method"] != "none":
        _check_quantity(nonbonded["cutoff"], "length", "dynamics.nonbonded.cutoff", problems)
    if nonbonded["method"] == "none" and dynamics["pressure"] is not None:
        problems.append("dynamics.pressure: a system without periodic boundaries cannot use a barostat.")
    if not isinstance(dynamics["shared_context"], bool):
        problems.append("dynamics.shared_context: expected true or false.")

    # Sampling, execution, checkpoint, output, analysis
    production = sampling["production"]
    if production["method"] not in _PRODUCTION_METHODS:
        problems.append(f"sampling.production.method: {production['method']!r} is not supported yet. Use one of {list(_PRODUCTION_METHODS)}.")
    elif production["method"] == "replica-exchange" and data["execution"]["windows"] != "all":
        problems.append("execution.windows: replica exchange runs all windows together. Use 'all'.")
    _check_int(production["iterations"], "sampling.production.iterations", problems, minimum=1)
    _check_int(production["steps_per_iteration"], "sampling.production.steps_per_iteration", problems, minimum=1)
    switching = sampling["switching"]
    if production["method"] == "switching":
        if switching["steps"] is None:
            problems.append("sampling.switching.steps: required by the switching method: the number of steps of each switch.")
        else:
            _check_int(switching["steps"], "sampling.switching.steps", problems, minimum=1)
        if switching["directions"] not in _DIRECTIONS:
            problems.append(f"sampling.switching.directions: use one of {list(_DIRECTIONS)}.")
        if dynamics["shared_context"] is not True:
            problems.append("dynamics.shared_context: the switching method needs true: a switch changes the parameters of one Context.")
        if data["execution"]["windows"] != "all":
            problems.append("execution.windows: the switching method runs all windows in one job. Use 'all'.")
        if data.get("legs"):
            problems.append("legs: the switching method does not combine legs yet. Run each leg as its own protocol.")
    elif switching["steps"] is not None:
        problems.append("sampling.switching.steps: used only by the switching method (sampling.production.method: switching).")
    _check_int(sampling["minimisation"]["max_iterations"], "sampling.minimisation.max_iterations", problems, minimum=0)
    _check_int(sampling["equilibration"]["steps"], "sampling.equilibration.steps", problems, minimum=0)
    _check_int(data["checkpoint"]["every"], "checkpoint.every", problems, minimum=0)
    _check_int(data["output"]["trajectory_every"], "output.trajectory_every", problems, minimum=0)
    _check_int(data["analysis"]["discard"], "analysis.discard", problems, minimum=0)
    selected = data["execution"]["windows"]
    n_windows = next(iter(lengths)) if len(lengths) == 1 else None
    if production["method"] == "switching" and n_windows is not None and n_windows < 2:
        problems.append("lambda_schedule: the switching method needs at least two windows: the two end states.")
    if selected != "all":
        if not isinstance(selected, list) or not all(isinstance(w, int) and not isinstance(w, bool) for w in selected):
            problems.append("execution.windows: use 'all' or a list of window indices.")
        elif n_windows is not None and any(w < 0 or w >= n_windows for w in selected):
            problems.append(f"execution.windows: the schedule has windows 0 to {n_windows - 1}.")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", str(data["name"])):
        problems.append("name: use letters, digits, '_', '.' and '-' only: it names the output files.")


def _group_of(key: str) -> str:
    """
    Return the alchemical group of a ``"Name:group"`` key.

    Parameters
    ----------
    key : str
        A key of the lambda schedule or of the modifications.

    Returns
    -------
    str
        The part after the first colon, or ``"default"`` if there is no colon.
    """
    return key.split(":", 1)[1] if ":" in key else "default"


def _check_molecule(value: Any, where: str, problems: List[str], required: bool) -> None:
    """
    Check a molecule of the openff strategy (``{smiles: ...}`` or ``{sdf: ...}``, with an optional count).

    Parameters
    ----------
    value : Any
        The molecule as given, or None.
    where : str
        The place of the value in the protocol, for error messages.
    problems : list of str
        The list of problems. A problem found here is appended to it.
    required : bool
        Note a problem if ``value`` is None.
    """
    if value is None:
        if required:
            problems.append(f"{where}: required by the openff strategy, for example {{smiles: 'c1ccccc1'}}.")
        return
    if not isinstance(value, dict) or len({"smiles", "sdf"} & set(value)) != 1 or set(value) - {"smiles", "sdf", "count"}:
        problems.append(f"{where}: give one of smiles or sdf, for example {{smiles: 'O', count: 1000}}.")
    elif "count" in value:
        _check_int(value["count"], f"{where}.count", problems, minimum=1)


def _check_quantity(value: Any, kind: str, where: str, problems: List[str]) -> None:
    """
    Check that a value is a quantity of ``kind`` with a known unit.

    Parameters
    ----------
    value : Any
        The value as given.
    kind : str
        The kind of quantity, as for :func:`quantity`.
    where : str
        The place of the value in the protocol, for error messages.
    problems : list of str
        The list of problems. A problem found here is appended to it.
    """
    try:
        quantity(value, kind)
    except ValueError as error:
        problems.append(f"{where}: {error}")


def _check_int(value: Any, where: str, problems: List[str], minimum: int) -> None:
    """
    Check that a value is an integer (not a bool) of ``minimum`` or more.

    Parameters
    ----------
    value : Any
        The value as given.
    where : str
        The place of the value in the protocol, for error messages.
    problems : list of str
        The list of problems. A problem found here is appended to it.
    minimum : int
        The smallest allowed value.
    """
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        problems.append(f"{where}: expected an integer of {minimum} or more.")


def load(path: str) -> Protocol:
    """
    Read and check a protocol file.

    Parameters
    ----------
    path : str
        The path of the YAML protocol file.

    Returns
    -------
    Protocol
        The checked protocol, with every default.

    Raises
    ------
    ProtocolError
        If the file is not valid YAML, or the protocol has problems.
    """
    import yaml

    with open(path) as handle:
        try:
            data = yaml.safe_load(handle)
        except yaml.YAMLError as error:
            raise ProtocolError(f"{path}: not valid YAML: {error}") from error
    return check(data, path)


# --------------------------------------------------------------------------------------------
# Running
# --------------------------------------------------------------------------------------------


def run(protocol: Protocol, windows: Optional[Sequence[int]] = None, analyse: bool = True) -> Optional[Any]:
    """
    Run the windows of a protocol.

    Each window runs in ``<output.directory>/window_<k>/``, with its own checkpoint, window output
    file and trajectory, so that windows can also run as separate jobs. The states are created
    once. ``resolved.yaml`` in the output directory records the protocol with every default. With
    the production method ``replica-exchange``, all windows run together in one job instead (see
    ``FES.run_replica_exchange``), and their files are in the output directory.

    With ``sampling.production.method: switching``, the run is one job instead: it equilibrates the
    end states and runs non-equilibrium switches between them (see :func:`_run_switching`).

    Parameters
    ----------
    protocol : Protocol
        The protocol to run.
    windows : list of int, optional
        The windows to run. The default is ``execution.windows``.
    analyse : bool, optional, default=True
        When the window files of all windows exist after the run, compute the free energies with
        MBAR and write ``result.json`` to the output directory.

    Returns
    -------
    MBARResult, LegsResult, NEQResult or None
        The analysis, if it ran. For a protocol with legs, a LegsResult, the first leg minus the
        second, also written to ``result.json`` in the output directory. For a switching run, a
        NEQResult.
    """
    from . import __version__
    from .fes import FES

    if protocol.legs:
        results = [run(leg, windows, analyse) for leg in protocol.legs.values()]
        if all(result is not None for result in results):
            return _combine_legs(protocol, results)
        return None

    windows = protocol.windows() if windows is None else list(windows)
    bad = [w for w in windows if not 0 <= w < protocol.n_windows]
    if bad:
        raise ProtocolError(f"Windows {bad} are not in the schedule (0 to {protocol.n_windows - 1}).")
    if protocol.replica_exchange and sorted(windows) != list(range(protocol.n_windows)):
        raise ProtocolError("Replica exchange runs all windows together: do not select windows.")
    switching = protocol.data["sampling"]["production"]["method"] == "switching"
    if switching and sorted(windows) != list(range(protocol.n_windows)):
        raise ProtocolError("The switching method runs all windows in one job: do not select windows.")
    os.makedirs(protocol.output_dir, exist_ok=True)
    resolved = os.path.join(protocol.output_dir, "resolved.yaml")
    with open(resolved, "w") as handle:
        handle.write(f"# Written by fes-ml {__version__} from {protocol.path or 'a protocol'}, with every default.\n")
        handle.write(protocol.to_yaml())

    if protocol.replica_exchange:
        _run_replica_exchange(protocol)
        return analyse_protocol(protocol) if analyse else None
    if switching:
        return _run_switching(protocol, analyse)

    sampling, checkpoint = protocol.data["sampling"], protocol.data["checkpoint"]
    fes = FES(output_prefix=protocol.window_prefix(windows[0]), checkpoint_frequency=checkpoint["every"], restart=False)
    fes.create_alchemical_states(**protocol.create_kwargs())

    for window in windows:
        os.makedirs(protocol.window_dir(window), exist_ok=True)
        if checkpoint["restart"] and _window_complete(protocol, window):
            logger.info(f"Window {window} is complete: not run again")
            continue
        restarted = _select_window(fes, protocol.window_prefix(window), restart=checkpoint["restart"])
        if not restarted:
            fes.minimize(max_iterations=sampling["minimisation"]["max_iterations"], window=window)
            if sampling["equilibration"]["steps"]:
                fes.equilibrate(sampling["equilibration"]["steps"], window=window)
        production = sampling["production"]
        fes.run_single_state(
            production["iterations"],
            production["steps_per_iteration"],
            window=window,
            reporters=_trajectory_reporters(protocol, append=restarted),
        )

    if analyse and len(protocol.window_files()) == protocol.n_windows:
        return analyse_protocol(protocol)
    return None


def _run_replica_exchange(protocol: Protocol) -> None:
    """
    Run all windows of a protocol together, with replica exchange.

    The checkpoint, the window output files, the provenance and the swap statistics are written in
    the output directory, with the protocol name as prefix. Trajectories go to the window
    directories. A rerun continues from the checkpoint.

    Parameters
    ----------
    protocol : Protocol
        The protocol to run. Its production method is ``replica-exchange``.
    """
    from .fes import FES

    sampling, checkpoint = protocol.data["sampling"], protocol.data["checkpoint"]
    restart = checkpoint["restart"] and os.path.exists(f"{protocol.prefix}.pickle")
    fes = FES(output_prefix=protocol.prefix, checkpoint_frequency=checkpoint["every"], restart=restart)
    restarted = bool(fes._U_kln)
    fes.create_alchemical_states(**protocol.create_kwargs())
    if restarted:
        logger.info(f"Restarting replica exchange from iteration {fes._iter}")
    else:
        fes.minimize(max_iterations=sampling["minimisation"]["max_iterations"])
        if sampling["equilibration"]["steps"]:
            fes.equilibrate(sampling["equilibration"]["steps"])
    if protocol.data["output"]["trajectory_every"]:
        for window in range(protocol.n_windows):
            os.makedirs(protocol.window_dir(window), exist_ok=True)
    production = sampling["production"]
    fes.run_replica_exchange(
        production["iterations"],
        production["steps_per_iteration"],
        reporters=_trajectory_reporters(protocol, append=restarted),
    )


def _window_complete(protocol: Protocol, window: int) -> bool:
    """
    Return True if the output file of ``window`` has all the samples of the production.

    Parameters
    ----------
    protocol : Protocol
        The protocol.
    window : int
        The index of the window.

    Returns
    -------
    bool
        True if the window file exists and has at least ``sampling.production.iterations`` samples.
    """
    from .output import read_window, window_file

    path = window_file(protocol.window_prefix(window), window)
    if not os.path.exists(path):
        return False
    return bool(read_window(path).u_kn.shape[1] >= protocol.data["sampling"]["production"]["iterations"])


def _run_switching(protocol: Protocol, analyse: bool) -> Optional[Any]:
    """
    Run the non-equilibrium switches of a protocol, in one job.

    The end states that start switches are minimised and equilibrated, then
    :meth:`fes_ml.FES.run_switching` runs ``sampling.production.iterations`` switches of
    ``sampling.switching.steps`` steps in each direction, with
    ``sampling.production.steps_per_iteration`` steps of equilibrium dynamics before each. The
    works go to ``<output.directory>/<name>_switching.h5``. There are no checkpoints: a rerun skips
    a complete run, and starts an incomplete one again.

    Parameters
    ----------
    protocol : Protocol
        The protocol to run.
    analyse : bool
        Compute the free energies and write ``result.json`` to the output directory.

    Returns
    -------
    NEQResult or None
        The analysis, if it ran.
    """
    from .fes import FES
    from .output import read_switching, switching_file

    sampling = protocol.data["sampling"]
    production, switching = sampling["production"], sampling["switching"]
    directions = _DIRECTIONS[switching["directions"]]
    path = switching_file(protocol.prefix)
    done = os.path.exists(path) and protocol.data["checkpoint"]["restart"]
    if done:
        data = read_switching(path)
        done = all(getattr(data, f"{d}_work").size >= production["iterations"] for d in directions)
    if done:
        logger.info(f"{path} is complete: not run again")
    else:
        fes = FES(output_prefix=protocol.prefix, checkpoint_frequency=0, restart=False)
        fes.create_alchemical_states(**protocol.create_kwargs())
        for direction in directions:
            window = 0 if direction == "forward" else protocol.n_windows - 1
            fes.minimize(max_iterations=sampling["minimisation"]["max_iterations"], window=window)
            if sampling["equilibration"]["steps"]:
                fes.equilibrate(sampling["equilibration"]["steps"], window=window)
        fes.run_switching(production["iterations"], switching["steps"], production["steps_per_iteration"], directions)
    return analyse_protocol(protocol) if analyse else None


def _select_window(fes: Any, prefix: str, restart: bool) -> bool:
    """
    Point ``fes`` at the files of one window, and load its checkpoint.

    Parameters
    ----------
    fes : FES
        The FES object that runs the windows.
    prefix : str
        The output prefix of the window.
    restart : bool
        Load the checkpoint of the window if it exists.

    Returns
    -------
    bool
        True if the window restarts from a checkpoint with samples.
    """
    fes.output_prefix = prefix
    fes.checkpoint_file = f"{prefix}.pickle"
    fes._U_kl, fes._iter, fes._provenance = None, 0, []
    if restart and os.path.exists(fes.checkpoint_file):
        fes._load_state(recreate_alchemical_states=False)
        if fes._U_kl:
            logger.info(f"Restarting {prefix} from iteration {fes._iter}")
            return True
    return False


def _trajectory_reporters(protocol: Protocol, append: bool) -> Any:
    """
    Return a function that makes the trajectory reporters of a window.

    Parameters
    ----------
    protocol : Protocol
        The protocol.
    append : bool
        Append to an existing trajectory file (for a restart).

    Returns
    -------
    Any
        A function that takes a window index and returns a list with one DCDReporter, or None if
        ``output.trajectory_every`` is 0.
    """
    every = protocol.data["output"]["trajectory_every"]
    if not every:
        return None

    def reporters(window: int) -> List[Any]:
        """
        Return the trajectory reporters of one window.

        Parameters
        ----------
        window : int
            The index of the window.

        Returns
        -------
        list of Any
            One DCDReporter that writes ``trajectory.dcd`` in the window directory.
        """
        path = os.path.join(protocol.window_dir(window), "trajectory.dcd")
        return [_mm.app.DCDReporter(path, every, append=append and os.path.exists(path))]

    return reporters


def analyse_protocol(protocol: Protocol) -> Any:
    """
    Compute the free energies of a protocol run with MBAR, and write ``result.json``.

    A switching run gives the free energies from its works instead (:func:`fes_ml.analysis.neq`).

    Parameters
    ----------
    protocol : Protocol
        The protocol whose windows have run.

    Returns
    -------
    MBARResult, LegsResult or NEQResult
        The result of the analysis. For a protocol with legs, a LegsResult: the first leg minus
        the second. For a switching run, a NEQResult.
    """
    from . import analysis
    from .output import read_switching, switching_file

    if protocol.legs:
        return _combine_legs(protocol, [analyse_protocol(leg) for leg in protocol.legs.values()])
    settings = protocol.data["analysis"]
    if protocol.data["sampling"]["production"]["method"] == "switching":
        data = read_switching(switching_file(protocol.prefix))
        result: Any = analysis.neq(data.forward_work, data.reverse_work, data.temperature_K)
    else:
        windows = analysis.load_windows(protocol.window_files())
        result = analysis.mbar(windows, discard=settings["discard"], decorrelate=settings["decorrelate"])
    with open(os.path.join(protocol.output_dir, "result.json"), "w") as handle:
        json.dump(result.summary(), handle, indent=1)
    logger.info(f"f(last state) - f(first state) = {result.free_energy():.3f} +- {result.uncertainty():.3f} kJ/mol")
    return result


def _combine_legs(protocol: Protocol, results: List[Any]) -> Any:
    """
    Combine the analyses of the legs of a protocol, and write ``result.json``.

    Parameters
    ----------
    protocol : Protocol
        The protocol with legs.
    results : list of MBARResult
        The analysis of each leg, in the order of the legs.

    Returns
    -------
    LegsResult
        The free energy of the first leg minus that of the second.
    """
    from . import analysis

    combined = analysis.combine_legs(list(protocol.legs), results)
    os.makedirs(protocol.output_dir, exist_ok=True)
    with open(os.path.join(protocol.output_dir, "result.json"), "w") as handle:
        json.dump(combined.summary(), handle, indent=1)
    names = " minus ".join(combined.names)
    logger.info(f"{names} = {combined.free_energy_kj_mol:.3f} +- {combined.uncertainty_kj_mol:.3f} kJ/mol")
    return combined


def describe(protocol: Protocol) -> List[Tuple[str, str]]:
    """
    Return a short summary of a protocol, for ``fes-ml validate``.

    Parameters
    ----------
    protocol : Protocol
        The protocol.

    Returns
    -------
    list of tuple of (str, str)
        Pairs of (key, value) text: name, strategy, windows, groups, temperature, production and output.
    """
    data = protocol.data
    if protocol.legs:
        rows = [("legs", " minus ".join(protocol.legs))]
        for name, leg in protocol.legs.items():
            rows += [(f"{name}: {key}", value) for key, value in describe(leg) if key != "name"]
        return [("name", data["name"]), *rows]
    production, switching = data["sampling"]["production"], data["sampling"]["switching"]
    if production["method"] == "switching":
        sampling = (
            f"{production['iterations']} switches of {switching['steps']} steps ({switching['directions']}),"
            f" {production['steps_per_iteration']} steps before each"
        )
    else:
        sampling = f"{production['iterations']} x {production['steps_per_iteration']} steps per window"
        sampling += ", replica exchange" if protocol.replica_exchange else ""
    return [
        ("name", data["name"]),
        ("strategy", data["system"]["strategy"]),
        ("windows", f"{protocol.n_windows} ({', '.join(protocol.lambda_schedule)})"),
        ("groups", ", ".join(f"{name}: {len(_atoms(g['atoms'], name))} atoms" for name, g in data["alchemical_groups"].items())),
        ("temperature", str(data["dynamics"]["temperature"])),
        ("production", sampling),
        ("output", protocol.output_dir),
    ]
