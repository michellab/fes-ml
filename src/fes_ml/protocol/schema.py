"""
The format of protocol files: defaults, checks, and the :class:`Protocol` they give.

:func:`load` reads and checks a protocol file, and gives a :class:`Protocol` with every default
filled in. See the "Protocol files" page of the user guide for the format.
"""

import copy
import difflib
import glob
import logging
import os
import re
import types
from dataclasses import dataclass, field
from typing import Annotated, Any, Dict, List, Optional, Tuple, Type, Union, get_args, get_origin

import openmm as _mm
import openmm.unit as _unit
from pydantic import BaseModel, ValidationError

from ..alchemical.groups import Group
from ..alchemical.modifications.base_modification import ModificationName
from . import models
from .models import SCHEMA_VERSION, ProtocolModel

logger = logging.getLogger(__name__)


class ProtocolError(ValueError):
    """A protocol file is not valid. The message lists every problem."""


# --------------------------------------------------------------------------------------------
# The format: the pydantic models of .models, and the defaults they give
# --------------------------------------------------------------------------------------------

_REQUIRED = object()


def _unwrap(annotation: Any) -> Any:
    """
    Return the type of a field without its Annotated metadata and without None.

    Parameters
    ----------
    annotation : Any
        The annotation of a field.

    Returns
    -------
    Any
        The inner type.
    """
    while get_origin(annotation) is Annotated:
        annotation = get_args(annotation)[0]
    if get_origin(annotation) in (Union, types.UnionType):
        others = [arg for arg in get_args(annotation) if arg is not type(None)]
        if len(others) == 1:
            return _unwrap(others[0])
    return annotation


def _defaults(model: Type[BaseModel]) -> Dict[str, Any]:
    """
    Return the defaults of a model as a dict, with _REQUIRED for required keys and a dict for each section.

    Parameters
    ----------
    model : type of pydantic.BaseModel
        The model of a section.

    Returns
    -------
    dict of str to Any
        The default of each key.
    """
    defaults: Dict[str, Any] = {}
    for name, info in model.model_fields.items():
        inner = _unwrap(info.annotation)
        # A section without a default (None) is left out unless the file gives it
        if isinstance(inner, type) and issubclass(inner, models._Section) and not (not info.is_required() and info.default is None):
            defaults[name] = _defaults(inner)
        elif info.is_required():
            defaults[name] = _REQUIRED
        else:
            defaults[name] = info.get_default(call_default_factory=True)
    return defaults


# Each section maps a key to its default. A dict is a subsection. _REQUIRED marks required keys.
SCHEMA: Dict[str, Any] = _defaults(ProtocolModel)

# Keys of the design draft that need features that do not exist yet
_NOT_YET: Dict[str, str] = {}

_UNITS = {
    "temperature": {"K": _unit.kelvin},
    "time": {"fs": _unit.femtosecond, "ps": _unit.picosecond},
    "length": {"A": _unit.angstrom, "nm": _unit.nanometer},
    "pressure": {"atm": _unit.atmosphere, "bar": _unit.bar},
    "rate": {"/ps": _unit.picosecond**-1, "1/ps": _unit.picosecond**-1, "/fs": _unit.femtosecond**-1, "1/fs": _unit.femtosecond**-1},
}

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

    def groups(self) -> List[Group]:
        """
        Return the alchemical groups of the protocol, with their modifications.

        Returns
        -------
        list of fes_ml.Group
            One group per entry of ``alchemical_groups``, in the order of the file.
        """
        groups = []
        for name, data in self.data["alchemical_groups"].items():
            group = Group(name, self.group_atoms(name))
            for modification, entry in data["modifications"].items():
                options = {key: copy.deepcopy(value) for key, value in (entry or {}).items() if key != "lambdas"}
                group.add(modification, (entry or {}).get("lambdas"), **options)
            groups.append(group)
        return groups

    def group_atoms(self, name: str) -> List[int]:
        """
        Return the atoms of an alchemical group, from its ``atoms`` or its ``selection``.

        A selection reads the ligand or the topology file once; the atoms are kept.

        Parameters
        ----------
        name : str
            The name of the group.

        Returns
        -------
        list of int
            The atom indices.

        Raises
        ------
        ProtocolError
            If the selection cannot be resolved.
        """
        from .selection import SelectionError, select_atoms

        group = self.data["alchemical_groups"][name]
        if group.get("atoms") is not None:
            return _atoms(group["atoms"], f"alchemical_groups.{name}.atoms")
        cache: Dict[str, List[int]] = self.__dict__.setdefault("_selected", {})
        if name not in cache:
            try:
                cache[name] = select_atoms(group["selection"].strip(), self.data["system"], self.resolve_path)
            except SelectionError as error:
                raise ProtocolError(f"alchemical_groups.{name}.selection: {error}") from error
        return list(cache[name])

    @property
    def lambda_schedule(self) -> Dict[str, List[Optional[float]]]:
        """The lambda values of each modification with lambda values, keyed by its full name."""
        return {
            str(ModificationName(modification, group)): list(entry["lambdas"])
            for group, data in self.data["alchemical_groups"].items()
            for modification, entry in data["modifications"].items()
            if isinstance(entry, dict) and entry.get("lambdas") is not None
        }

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
        Return the integrator of ``dynamics``.

        It is a LangevinMiddleIntegrator, or an MTSLangevinIntegrator with ``dynamics.mts``.
        With ``sampling.seed``, the integrator has that random number seed. Window k of a run
        with one Context per window uses the seed plus k.

        Returns
        -------
        openmm.Integrator
            A new integrator.
        """
        dynamics = self.data["dynamics"]
        arguments = (
            quantity(dynamics["temperature"], "temperature"),
            quantity(dynamics["friction"], "rate"),
            quantity(dynamics["timestep"], "time"),
        )
        if dynamics["mts"] is not None:
            from openmm.mtsintegrator import MTSLangevinIntegrator

            integrator = MTSLangevinIntegrator(*arguments, self._mts_groups())
        else:
            integrator = _mm.LangevinMiddleIntegrator(*arguments)
        if self.data["sampling"]["seed"] is not None:
            integrator.setRandomNumberSeed(self.data["sampling"]["seed"])
        return integrator

    def set_force_groups(self, alchemical_states: List[Any]) -> None:
        """
        Put the forces of the slow modifications of ``dynamics.mts`` in force group 0.

        The other forces go in force group 1, which the integrator runs ``inner_steps`` times per
        time step. ``MLPotential`` and ``MLInterpolation`` also cover the forces of the ML model
        that they add (named ``TorchForce`` or ``PythonForce``). Without ``dynamics.mts`` nothing
        changes.

        Parameters
        ----------
        alchemical_states : list of AlchemicalState
            The states made from :meth:`create_kwargs`.
        """
        mts = self.data["dynamics"]["mts"]
        if mts is None:
            return
        from ..alchemical.modifications.ml_base_modification import MLBaseModification
        from ..sampling.mts import MTS

        slow = set(mts["slow"])
        if slow & {"MLPotential", "MLInterpolation"}:
            slow.update(MLBaseModification.ML_FORCE_NAMES)
        # Each force by its own name, so that kinds no state has are not reported as missing
        names = {force.getName() for state in alchemical_states for force in state.system.getForces()}
        force_group_dict = {name: 0 for name in names if ModificationName.parse(name)[0] in slow}
        MTS(alchemical_states, groups=self._mts_groups()).set_force_groups(force_group_dict=force_group_dict)

    def _mts_groups(self) -> List[Tuple[int, int]]:
        """Return the force groups of ``dynamics.mts``: group 0 (slow) once, group 1 ``inner_steps`` times."""
        return [(0, 1), (1, self.data["dynamics"]["mts"]["inner_steps"])]

    def create_kwargs(self) -> Dict[str, Any]:
        """
        Return the arguments of ``FES.create_alchemical_states`` for this protocol.

        Returns
        -------
        dict of str to Any
            The keyword arguments: the strategy, the alchemical groups, the integrator, the
            arguments of the strategy, and ``system.options``.
        """
        system, dynamics = self.data["system"], self.data["dynamics"]
        kwargs: Dict[str, Any] = {
            "strategy_name": system["strategy"],
            "groups": self.groups(),
            "integrator": self.integrator(),
        }
        if dynamics["shared_context"]:
            kwargs["shared_context"] = True
        builders = {"sire": self._sire_kwargs, "openff": self._openff_kwargs, "openmm": self._openmm_kwargs}
        kwargs.update(builders[system["strategy"]]())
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

    def _openmm_kwargs(self) -> Dict[str, Any]:
        """
        Return the arguments of the openmm strategy for this protocol.

        Returns
        -------
        dict of str to Any
            The files, and the settings of ``dynamics``.
        """
        system, dynamics = self.data["system"], self.data["dynamics"]
        nonbonded = dynamics["nonbonded"]
        kwargs: Dict[str, Any] = {
            "topology_file": self.resolve_path(system["topology"]),
            "coordinates_file": self.resolve_path(system["coordinates"]),
            "temperature": quantity(dynamics["temperature"], "temperature"),
            "pressure": None if dynamics["pressure"] is None else quantity(dynamics["pressure"], "pressure"),
            "timestep": quantity(dynamics["timestep"], "time"),
            "friction": quantity(dynamics["friction"], "rate"),
            "nonbonded_method": nonbonded["method"],
            "cutoff": quantity(nonbonded["cutoff"], "length"),
            "constraints": dynamics["constraints"],
            "dispersion_correction": nonbonded["dispersion_correction"] is not False,
            "platform": dynamics["platform"],
        }
        if system["force_fields"] is not None:
            kwargs["force_fields"] = [self._force_field_path(name) for name in system["force_fields"]]
        return kwargs

    def _force_field_path(self, name: str) -> str:
        """Return a force field file next to the protocol, or the name for one that OpenMM has."""
        path = str(self.resolve_path(name))
        return path if os.path.exists(path) else name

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


def _atoms_text(group: Dict[str, Any]) -> str:
    """Return the atoms of a group for a summary: their number, or the selection."""
    if group.get("atoms") is None:
        return f"selection '{group.get('selection')}'"
    return f"{len(_atoms(group['atoms'], ''))} atoms"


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


def _fill(defaults: Dict[str, Any], given: Any) -> Dict[str, Any]:
    """
    Return a section with the given values and the defaults of the keys not given.

    Unknown keys are left out: the validation reports them.

    Parameters
    ----------
    defaults : dict of str to Any
        The default values of the section. Nested non-empty dicts are sections too.
    given : Any
        The section as given in the file, or None.

    Returns
    -------
    dict of str to Any
        The section with the given values and the defaults.
    """
    given = given if isinstance(given, dict) else {}
    filled: Dict[str, Any] = {}
    for key, default in defaults.items():
        if isinstance(default, dict) and default:
            filled[key] = _fill(default, given.get(key))
        elif key in given:
            filled[key] = copy.deepcopy(given[key])
        elif default is not _REQUIRED:
            filled[key] = copy.deepcopy(default)
    return filled


def _known_keys(path: Tuple[Any, ...]) -> List[str]:
    """
    Return the keys that the section at ``path`` accepts.

    Parameters
    ----------
    path : tuple
        The place of the section in the protocol, as pydantic gives it.

    Returns
    -------
    list of str
        The keys of the section, or an empty list if it has no fixed keys.
    """
    current: Any = ProtocolModel
    for part in path:
        current = _unwrap(current)
        if isinstance(current, type) and issubclass(current, BaseModel) and part in current.model_fields:
            current = current.model_fields[part].annotation
        elif get_origin(current) is dict:
            current = get_args(current)[1]
        else:
            return []
    current = _unwrap(current)
    return list(current.model_fields) if isinstance(current, type) and issubclass(current, BaseModel) else []


def _validation_problems(data: Any) -> List[str]:
    """
    Validate a protocol with :class:`ProtocolModel`, and return its problems in the words of the guide.

    Parameters
    ----------
    data : Any
        The content of the protocol file.

    Returns
    -------
    list of str
        One problem per invalid value, unknown key or missing key, with its place.
    """
    try:
        ProtocolModel.model_validate(data)
    except ValidationError as error:
        errors = error.errors()
    else:
        return []
    problems = []
    for item in errors:
        loc = tuple(item["loc"])
        where = ".".join(str(part) for part in loc)
        kind = item["type"]
        if kind == "protocol":
            problems.append(f"{where or 'the file'}: {item['msg']}")
        elif kind == "missing":
            problems.append(f"{where}: required.")
        elif kind == "extra_forbidden":
            if where in _NOT_YET:
                problems.append(f"{where}: {_NOT_YET[where]} are not supported yet.")
                continue
            if where in ("lambda_schedule", "modifications"):
                problems.append(
                    f"{where}: not in protocol files since fes-ml 1.0. Give each modification under its group, with its lambdas and options:"
                    " alchemical_groups: {ligand: {atoms: '0-11', modifications: {LJSoftCore: {lambdas: [1.0, 0.0]}}}}."
                )
                continue
            known = _known_keys(loc[:-1])
            close = difflib.get_close_matches(str(loc[-1]), known, n=1)
            hint = f" Did you mean '{close[0]}'?" if close else f" Known keys: {', '.join(known)}."
            problems.append(f"{where}: unknown key.{hint}")
        elif kind == "string_type":
            problems.append(f"{where}: expected text.")
        elif kind in ("model_type", "dict_type", "model_attributes_type"):
            problems.append(f"{where}: expected a mapping." if where else "the file: expected a mapping of keys to values.")
        else:
            problems.append(f"{where}: {item['msg']}.")
    return problems


def check(data: Any, path: Optional[str] = None) -> Protocol:
    """
    Check the content of a protocol file, fill in the defaults, and return the protocol.

    :class:`fes_ml.protocol.models.ProtocolModel` checks the keys and values of each section; the
    rules between sections (for example, what each strategy needs) are checked next. All problems
    are reported at once.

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
    version = data.get("schema_version", SCHEMA_VERSION) if isinstance(data, dict) else SCHEMA_VERSION
    if version != SCHEMA_VERSION:
        raise ProtocolError(
            f"schema_version: this fes-ml reads version {SCHEMA_VERSION}, not {version}. In version 2 (fes-ml 1.0), each "
            "modification is under its group, with its lambdas and options: see the 'Protocol files' page of the user guide."
        )
    problems += _validation_problems(data)
    if not isinstance(data, dict):
        raise ProtocolError(f"{path or 'the protocol'}: expected a mapping of keys to values, such as the sections of the user guide.")
    merged = _fill(SCHEMA, data)
    _expand_presets(merged, problems)
    try:
        _check_values(merged, problems)
    except (KeyError, TypeError, AttributeError, StopIteration):
        if not problems:  # a structure problem stops some value checks; it is reported already
            raise
    if problems:
        source = f"{path}: " if path else ""
        raise ProtocolError(f"{source}{len(problems)} problem(s) in the protocol:\n" + "\n".join(f"  - {problem}" for problem in problems))
    return Protocol(merged, path, _legs(data, merged, path))


def _expand_presets(data: Dict[str, Any], problems: List[str]) -> None:
    """
    Replace the preset of each group by the λ values of its modifications.

    A modification of the preset that the group also lists gets its options from there. The
    resolved protocol has the λ values in place of the preset.

    Parameters
    ----------
    data : dict of str to Any
        The protocol, with its defaults. It is changed in place.
    problems : list of str
        The list of problems. A problem found here is appended to it.
    """
    from ..alchemical.presets import preset_lambdas

    groups = data.get("alchemical_groups")
    for name, group in groups.items() if isinstance(groups, dict) else []:
        if not isinstance(group, dict) or not isinstance(group.get("preset"), dict):
            continue
        preset = dict(group.pop("preset"))
        where = f"alchemical_groups.{name}"
        try:
            lambdas = preset_lambdas(str(preset.pop("name", None)), **preset)
        except ValueError as error:
            problems.append(f"{where}.preset: {error}")
            continue
        modifications = group.get("modifications")
        modifications = modifications if isinstance(modifications, dict) else {}
        for modification, values in lambdas.items():
            entry = modifications.get(modification) or {}
            if isinstance(entry, dict) and "lambdas" in entry:
                problems.append(f"{where}.modifications.{modification}.lambdas: the preset gives them. Remove them, or the preset.")
                continue
            modifications[modification] = {"lambdas": values, **(entry if isinstance(entry, dict) else {})}
        group["modifications"] = modifications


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
    Check the rules between the values of a protocol, and note the problems.

    The models check each value on its own; this checks what one value needs of others.

    Parameters
    ----------
    data : dict of str to Any
        The protocol data, with the defaults filled in.
    problems : list of str
        The list of problems. A problem found here is appended to it.
    """
    system, dynamics, sampling = data["system"], data["dynamics"], data["sampling"]

    # System: what each strategy needs and uses
    strategy = system["strategy"]
    if strategy == "openmm":
        if not system["topology"]:
            problems.append("system.topology: required by the openmm strategy (Amber, GROMACS, CHARMM, PDB or PDBx).")
        pdb = str(system["topology"] or "").lower().endswith((".pdb", ".cif", ".pdbx"))
        if not pdb and not system["coordinates"]:
            problems.append("system.coordinates: required by the openmm strategy, except for a PDB or PDBx topology.")
        if pdb and not system["force_fields"]:
            problems.append(
                "system.force_fields: a PDB or PDBx topology needs OpenMM force fields, such as [amber14-all.xml, amber14/tip3p.xml]."
            )
        if not pdb and system["force_fields"] is not None:
            problems.append("system.force_fields: only a PDB or PDBx topology uses them. The other files hold their parameters.")
        for key in ("ligand", "solvent"):
            if system[key] is not None:
                problems.append(f"system.{key}: used only by the openff strategy.")
    elif strategy == "sire":
        for key in ("topology", "coordinates"):
            if not system[key]:
                problems.append(f"system.{key}: required by the sire strategy.")
        for key in ("ligand", "solvent", "force_fields"):
            if system[key] is not None:
                problems.append(f"system.{key}: used only by the openff strategy.")
    elif strategy == "openff":
        for key in ("topology", "coordinates"):
            if system[key] is not None:
                problems.append(f"system.{key}: used only by the openmm and sire strategies.")
        if system["ligand"] is None:
            problems.append("system.ligand: required by the openff strategy, for example {smiles: 'c1ccccc1'}.")
        if dynamics["platform"] is not None:
            problems.append(
                "dynamics.platform: the openff strategy uses the fastest OpenMM platform. Choose the GPU with CUDA_VISIBLE_DEVICES."
            )
        if dynamics["nonbonded"]["dispersion_correction"] is not None:
            problems.append("dynamics.nonbonded.dispersion_correction: the openff strategy takes it from the force field. Remove the key.")

    # Groups and their modifications
    groups = data.get("alchemical_groups")
    if isinstance(groups, dict) and not groups:
        problems.append("alchemical_groups: give at least one group, for example {ligand: {atoms: '0-11'}}.")
    groups = groups if isinstance(groups, dict) else {}
    from ..alchemical.alchemist import Alchemist

    known = sorted(Alchemist._modification_factories)
    windows: Dict[int, str] = {}
    for name, group in groups.items():
        selection = group.get("selection") if isinstance(group, dict) else None
        if isinstance(selection, str) and selection.split()[:1] == ["ligand"] and system["strategy"] != "openff":
            problems.append(f"alchemical_groups.{name}.selection: 'ligand' needs the openff strategy. Otherwise, use 'resname LIG'.")
        if isinstance(selection, str) and selection.split()[:1] == ["resname"] and system["strategy"] == "openff":
            problems.append(f"alchemical_groups.{name}.selection: 'resname' reads a topology file, which openff does not have. Use 'ligand'.")
        modifications = group.get("modifications") if isinstance(group, dict) else None
        for modification, entry in (modifications if isinstance(modifications, dict) else {}).items():
            where = f"alchemical_groups.{name}.modifications.{modification}"
            if modification not in known:
                close = difflib.get_close_matches(str(modification), known, n=1)
                hint = f" Did you mean '{close[0]}'?" if close else f" Known modifications: {', '.join(known)}."
                problems.append(f"{where}: unknown modification.{hint}")
            if not isinstance(entry, dict) or "lambdas" not in entry:
                continue
            row = entry["lambdas"]
            if (
                not isinstance(row, list)
                or not row
                or not all(v is None or (isinstance(v, (int, float)) and not isinstance(v, bool)) for v in row)
            ):
                problems.append(f"{where}.lambdas: expected a list of numbers (or null), one per window.")
                continue
            windows.setdefault(len(row), f"{name} {modification}")
    mts = dynamics.get("mts")
    if isinstance(mts, dict) and isinstance(mts.get("slow"), list):
        used = {m for group in groups.values() if isinstance(group, dict) for m in (group.get("modifications") or {})}
        for name in mts["slow"]:
            if name in known and name != "MLPotential" and name not in used:
                problems.append(f"dynamics.mts.slow: no alchemical group has the modification '{name}'. Use one of {sorted(used)}.")
            elif name not in known:
                close = difflib.get_close_matches(str(name), known, n=1)
                problems.append(f"dynamics.mts.slow: unknown modification '{name}'." + (f" Did you mean '{close[0]}'?" if close else ""))
        if dynamics["shared_context"]:
            problems.append("dynamics.mts: multiple time stepping does not work with dynamics.shared_context yet. Remove one.")
    if groups and not windows:
        problems.append("alchemical_groups: give lambdas to at least one modification, for example LJSoftCore: {lambdas: [1.0, 0.0]}.")
    if len(windows) > 1:
        detail = ", ".join(f"{where}: {n}" for n, where in windows.items())
        problems.append(f"alchemical_groups: the lambdas have different numbers of windows ({detail}).")
    lengths = set(windows)

    # Dynamics
    if dynamics["nonbonded"]["method"] == "none" and dynamics["pressure"] is not None:
        problems.append("dynamics.pressure: a system without periodic boundaries cannot use a barostat.")

    # Sampling and execution
    method = sampling["production"]["method"]
    selected = data["execution"]["windows"]
    if method == "replica-exchange" and selected != "all":
        problems.append("execution.windows: replica exchange runs all windows together. Use 'all'.")
    if method == "switching":
        if sampling["switching"]["steps"] is None:
            problems.append("sampling.switching.steps: required by the switching method: the number of steps of each switch.")
        if dynamics["shared_context"] is not True:
            problems.append("dynamics.shared_context: the switching method needs true: a switch changes the parameters of one Context.")
        if selected != "all":
            problems.append("execution.windows: the switching method runs all windows in one job. Use 'all'.")
    elif sampling["switching"]["steps"] is not None:
        problems.append("sampling.switching.steps: used only by the switching method (sampling.production.method: switching).")
    n_windows = next(iter(lengths)) if len(lengths) == 1 else None
    if method == "switching" and n_windows is not None and n_windows < 2:
        problems.append("alchemical_groups: the switching method needs at least two windows (two lambda values): the two end states.")
    if isinstance(selected, list) and n_windows is not None and any(isinstance(w, int) and (w < 0 or w >= n_windows) for w in selected):
        problems.append(f"execution.windows: the schedule has windows 0 to {n_windows - 1}.")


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
        ("windows", str(protocol.n_windows)),
        *(
            (f"group {name}", f"{_atoms_text(group)}: {', '.join(group['modifications'])}")
            for name, group in protocol.data["alchemical_groups"].items()
        ),
        ("temperature", str(data["dynamics"]["temperature"])),
        ("production", sampling),
        ("output", protocol.output_dir),
    ]
