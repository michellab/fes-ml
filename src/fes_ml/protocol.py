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
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import openmm as _mm
import openmm.unit as _unit

from ._optional import require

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
    },
    "execution": {"windows": "all"},
    "checkpoint": {"every": 10, "restart": True},
    "output": {"directory": ".", "trajectory_every": 0},
    "analysis": {"discard": 0, "decorrelate": True},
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


@dataclass
class Protocol:
    """A checked protocol, with every default filled in (``data``), and the file it came from."""

    data: Dict[str, Any]
    path: Optional[str] = None

    @property
    def base_dir(self) -> str:
        """Relative paths in the protocol are relative to the directory of the file."""
        return os.path.dirname(os.path.abspath(self.path)) if self.path else os.getcwd()

    def resolve_path(self, path: Optional[str]) -> Optional[str]:
        if path is None:
            return None
        return path if os.path.isabs(path) else os.path.normpath(os.path.join(self.base_dir, path))

    @property
    def output_dir(self) -> str:
        return str(self.resolve_path(self.data["output"]["directory"]))

    @property
    def n_windows(self) -> int:
        return len(next(iter(self.lambda_schedule.values())))

    @property
    def lambda_schedule(self) -> Dict[str, List[Optional[float]]]:
        return {key: value for key, value in self.data["lambda_schedule"].items() if key != "windows"}

    @property
    def alchemical_atoms(self) -> Union[List[int], Dict[str, List[int]]]:
        groups = {name: _atoms(group["atoms"], f"alchemical_groups.{name}.atoms") for name, group in self.data["alchemical_groups"].items()}
        return groups["default"] if list(groups) == ["default"] else groups

    def window_dir(self, window: int) -> str:
        return os.path.join(self.output_dir, f"window_{window}")

    def window_prefix(self, window: int) -> str:
        return os.path.join(self.window_dir(window), self.data["name"])

    def window_files(self) -> List[str]:
        """The output files of the windows that exist."""
        pattern = os.path.join(self.output_dir, "window_*", f"{self.data['name']}_window_*.h5")
        return sorted(glob.glob(pattern))

    def windows(self) -> List[int]:
        """The windows that ``execution.windows`` selects."""
        selected = self.data["execution"]["windows"]
        return list(range(self.n_windows)) if selected == "all" else list(selected)

    def to_yaml(self) -> str:
        yaml = require("Protocol files", "yaml")
        return str(yaml.safe_dump(self.data, sort_keys=False, default_flow_style=None, width=110))

    # ----------------------------------------------------------------------------------------
    # Translation to the Python API
    # ----------------------------------------------------------------------------------------

    def integrator(self) -> _mm.Integrator:
        dynamics = self.data["dynamics"]
        return _mm.LangevinMiddleIntegrator(
            quantity(dynamics["temperature"], "temperature"),
            quantity(dynamics["friction"], "rate"),
            quantity(dynamics["timestep"], "time"),
        )

    def create_kwargs(self) -> Dict[str, Any]:
        """The arguments of ``FES.create_alchemical_states`` for this protocol."""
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
        offunit = require("The OpenFF strategy", "openff.units").unit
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
    """An OpenMM quantity from text such as ``"298.15 K"``, ``"1 fs"``, ``"10 A"`` or ``"1 /ps"``."""
    match = re.fullmatch(r"\s*([-+]?[0-9][0-9_]*\.?[0-9_]*(?:[eE][-+]?[0-9]+)?)\s*(\S.*?)?\s*", str(text))
    units = _UNITS[kind]
    if not match or not match.group(2):
        raise ValueError(f"{text!r} is not a {kind} with a unit, for example '{_example(kind)}'.")
    unit = match.group(2).replace(" ", "")
    if unit not in units:
        raise ValueError(f"{text!r} has the unit {unit!r}. Use one of {sorted(units)}.")
    return float(match.group(1).replace("_", "")) * units[unit]


def _example(kind: str) -> str:
    return {"temperature": "298.15 K", "time": "1 fs", "length": "10 A", "pressure": "1 atm", "rate": "1 /ps"}[kind]


def _atoms(value: Any, where: str) -> List[int]:
    """Atom indices from a list of integers, or text with ranges such as ``"0-11, 20"``."""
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
    """Fill the defaults of one section, and note unknown, missing and misplaced keys."""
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
    """Check the content of a protocol file, fill in the defaults, and return the protocol."""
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
    return Protocol(merged, path)


def _check_values(data: Dict[str, Any], problems: List[str]) -> None:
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
    if production["method"] != "independent":
        problems.append(f"sampling.production.method: {production['method']!r} is not supported yet. Use 'independent'.")
    _check_int(production["iterations"], "sampling.production.iterations", problems, minimum=1)
    _check_int(production["steps_per_iteration"], "sampling.production.steps_per_iteration", problems, minimum=1)
    _check_int(sampling["minimisation"]["max_iterations"], "sampling.minimisation.max_iterations", problems, minimum=0)
    _check_int(sampling["equilibration"]["steps"], "sampling.equilibration.steps", problems, minimum=0)
    _check_int(data["checkpoint"]["every"], "checkpoint.every", problems, minimum=0)
    _check_int(data["output"]["trajectory_every"], "output.trajectory_every", problems, minimum=0)
    _check_int(data["analysis"]["discard"], "analysis.discard", problems, minimum=0)
    selected = data["execution"]["windows"]
    n_windows = next(iter(lengths)) if len(lengths) == 1 else None
    if selected != "all":
        if not isinstance(selected, list) or not all(isinstance(w, int) and not isinstance(w, bool) for w in selected):
            problems.append("execution.windows: use 'all' or a list of window indices.")
        elif n_windows is not None and any(w < 0 or w >= n_windows for w in selected):
            problems.append(f"execution.windows: the schedule has windows 0 to {n_windows - 1}.")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", str(data["name"])):
        problems.append("name: use letters, digits, '_', '.' and '-' only: it names the output files.")


def _group_of(key: str) -> str:
    return key.split(":", 1)[1] if ":" in key else "default"


def _check_molecule(value: Any, where: str, problems: List[str], required: bool) -> None:
    if value is None:
        if required:
            problems.append(f"{where}: required by the openff strategy, for example {{smiles: 'c1ccccc1'}}.")
        return
    if not isinstance(value, dict) or len({"smiles", "sdf"} & set(value)) != 1 or set(value) - {"smiles", "sdf", "count"}:
        problems.append(f"{where}: give one of smiles or sdf, for example {{smiles: 'O', count: 1000}}.")
    elif "count" in value:
        _check_int(value["count"], f"{where}.count", problems, minimum=1)


def _check_quantity(value: Any, kind: str, where: str, problems: List[str]) -> None:
    try:
        quantity(value, kind)
    except ValueError as error:
        problems.append(f"{where}: {error}")


def _check_int(value: Any, where: str, problems: List[str], minimum: int) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        problems.append(f"{where}: expected an integer of {minimum} or more.")


def load(path: str) -> Protocol:
    """Read and check a protocol file."""
    yaml = require("Protocol files", "yaml")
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
    once. ``resolved.yaml`` in the output directory records the protocol with every default.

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
    MBARResult or None
        The analysis, if it ran.
    """
    from . import __version__
    from .fes import FES

    windows = protocol.windows() if windows is None else list(windows)
    bad = [w for w in windows if not 0 <= w < protocol.n_windows]
    if bad:
        raise ProtocolError(f"Windows {bad} are not in the schedule (0 to {protocol.n_windows - 1}).")
    os.makedirs(protocol.output_dir, exist_ok=True)
    resolved = os.path.join(protocol.output_dir, "resolved.yaml")
    with open(resolved, "w") as handle:
        handle.write(f"# Written by fes-ml {__version__} from {protocol.path or 'a protocol'}, with every default.\n")
        handle.write(protocol.to_yaml())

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


def _window_complete(protocol: Protocol, window: int) -> bool:
    """True if the output file of ``window`` has all the samples of the production."""
    from .output import read_window, window_file

    path = window_file(protocol.window_prefix(window), window)
    if not os.path.exists(path):
        return False
    return bool(read_window(path).u_kn.shape[1] >= protocol.data["sampling"]["production"]["iterations"])


def _select_window(fes: Any, prefix: str, restart: bool) -> bool:
    """Point ``fes`` at the files of one window, and load its checkpoint. True if it restarts."""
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
    every = protocol.data["output"]["trajectory_every"]
    if not every:
        return None

    def reporters(window: int) -> List[Any]:
        path = os.path.join(protocol.window_dir(window), "trajectory.dcd")
        return [_mm.app.DCDReporter(path, every, append=append and os.path.exists(path))]

    return reporters


def analyse_protocol(protocol: Protocol) -> Any:
    """Compute the free energies of a protocol run with MBAR, and write ``result.json``."""
    from . import analysis

    settings = protocol.data["analysis"]
    windows = analysis.load_windows(protocol.window_files())
    result = analysis.mbar(windows, discard=settings["discard"], decorrelate=settings["decorrelate"])
    with open(os.path.join(protocol.output_dir, "result.json"), "w") as handle:
        json.dump(result.summary(), handle, indent=1)
    logger.info(f"f(last state) - f(first state) = {result.free_energy():.3f} +- {result.uncertainty():.3f} kJ/mol")
    return result


def describe(protocol: Protocol) -> List[Tuple[str, str]]:
    """A short summary of a protocol, for ``fes-ml validate``."""
    data = protocol.data
    return [
        ("name", data["name"]),
        ("strategy", data["system"]["strategy"]),
        ("windows", f"{protocol.n_windows} ({', '.join(protocol.lambda_schedule)})"),
        ("groups", ", ".join(f"{name}: {len(_atoms(g['atoms'], name))} atoms" for name, g in data["alchemical_groups"].items())),
        ("temperature", str(data["dynamics"]["temperature"])),
        (
            "production",
            f"{data['sampling']['production']['iterations']} x {data['sampling']['production']['steps_per_iteration']} steps per window",
        ),
        ("output", protocol.output_dir),
    ]
