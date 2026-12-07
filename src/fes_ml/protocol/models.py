"""
Pydantic models of the protocol file format: the keys of each section, their types and defaults.

:func:`fes_ml.protocol.check` validates a protocol file with :class:`ProtocolModel`. The validators of
the models also check the rules between keys (for example, the sire strategy needs a topology),
and report every problem of a section at once. The models also
give the JSON Schema of the format (:func:`json_schema`), which editors use to complete and check
protocol files.

The values keep the form of the file: a quantity stays text such as ``"300 K"``, and a list of
atoms stays text such as ``"0-11"``. The checks give errors in the words of the user guide.
"""

import difflib
import re
from typing import Annotated, Any, Callable, Dict, List, Optional, Sequence, Tuple

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, WithJsonSchema, model_validator
from pydantic_core import PydanticCustomError

from ..alchemical.groups import GROUP_NAME_PATTERN
from ..alchemical.presets import PRESETS
from ..utils import is_number

SCHEMA_VERSION = 2

UNIT_EXAMPLES = {"temperature": "298.15 K", "time": "1 fs", "length": "10 A", "pressure": "1 atm", "rate": "1 /ps", "mass": "3 amu"}

NONBONDED_METHODS = ("pme", "reaction-field", "none")
CONSTRAINTS = ("none", "h-bonds")
PRODUCTION_METHODS = ("independent", "replica-exchange", "switching")
# The directions of the switches that each value of ``directions`` runs
DIRECTIONS = {"both": ("forward", "reverse"), "forward": ("forward",), "reverse": ("reverse",)}
STRATEGIES = ("openff", "openmm", "sire")
PDB_FORMATS = (".pdb", ".cif", ".pdbx")


def _problem(message: str) -> PydanticCustomError:
    """
    Return a validation error whose message is ``message`` as it is.

    Parameters
    ----------
    message : str
        The message, without the place of the value.

    Returns
    -------
    pydantic_core.PydanticCustomError
        The error to raise.
    """
    return PydanticCustomError("protocol", message.replace("{", "{{").replace("}", "}}"))


class _Problems:
    """The problems that the rules find, each with its place, raised together."""

    def __init__(self, items: Optional[List[Tuple[str, str]]] = None, prefix: str = "") -> None:
        self.items: List[Tuple[str, str]] = [] if items is None else items
        self.prefix = prefix

    def at(self, prefix: str) -> "_Problems":
        """
        Return the problems of a section, which note their places inside ``prefix``.

        Parameters
        ----------
        prefix : str
            The place of the section, such as "sampling".

        Returns
        -------
        _Problems
            The problems of the section, kept in the same list.
        """
        return _Problems(self.items, ".".join(part for part in (self.prefix, prefix) if part))

    def add(self, where: str, message: str) -> None:
        """
        Note a problem.

        Parameters
        ----------
        where : str
            The place of the value in the section, such as "switching.steps", or "" for the section.
        message : str
            The message, without the place.
        """
        self.items.append((".".join(part for part in (self.prefix, where) if part), message))

    def raise_any(self) -> None:
        """Raise one validation error with every problem, if there is one."""
        if self.items:
            raise PydanticCustomError("protocol_rules", "{count} problem(s)", {"count": len(self.items), "problems": self.items})


def _known_modifications() -> List[str]:
    """Return the names of the modifications that fes-ml knows."""
    from ..alchemical.alchemist import Alchemist

    return sorted(Alchemist._modification_factories)


def _unknown_name(name: str, known: List[str], what: str) -> str:
    """Return the message of an unknown name, with the closest known one."""
    close = difflib.get_close_matches(str(name), known, n=1)
    return f"unknown {what}." + (f" Did you mean '{close[0]}'?" if close else f" Known {what}s: {', '.join(known)}.")


def _keep(check: Callable[[Any], None]) -> BeforeValidator:
    """
    Return a validator that keeps the value as given, after ``check`` accepts it.

    Parameters
    ----------
    check : callable
        A function of the value that raises :func:`_problem` if the value is not valid.

    Returns
    -------
    pydantic.BeforeValidator
        The validator.
    """

    def validate(value: Any) -> Any:
        """
        Check a value and return it unchanged.

        Parameters
        ----------
        value : Any
            The value as given.

        Returns
        -------
        Any
            The same value.
        """
        check(value)
        return value

    return BeforeValidator(validate)


def _optional(schema: Dict[str, Any]) -> Dict[str, Any]:
    """
    Return the JSON Schema of a value or null.

    Parameters
    ----------
    schema : dict of str to Any
        The JSON Schema of the value.

    Returns
    -------
    dict of str to Any
        The JSON Schema that also allows null.
    """
    return {"anyOf": [schema, {"type": "null"}]}


def _integer(minimum: int, optional: bool = False) -> Callable[[Any], None]:
    """
    Return a check of an integer of ``minimum`` or more (not a bool).

    Parameters
    ----------
    minimum : int
        The smallest allowed value.
    optional : bool, optional, default=False
        Also allow null.

    Returns
    -------
    callable
        The check.
    """

    def check(value: Any) -> None:
        """Raise if ``value`` is not an allowed integer."""
        if optional and value is None:
            return
        if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
            raise _problem(f"expected an integer of {minimum} or more.")

    return check


def _quantity(kind: str, optional: bool = False) -> Callable[[Any], None]:
    """
    Return a check of a quantity of ``kind``, written as a number and a unit such as ``"300 K"``.

    Parameters
    ----------
    kind : str
        The kind of quantity: "temperature", "time", "length", "pressure" or "rate".
    optional : bool, optional, default=False
        Also allow null.

    Returns
    -------
    callable
        The check.
    """

    def check(value: Any) -> None:
        """Raise if ``value`` is not a quantity of ``kind``."""
        from .schema import quantity

        if optional and value is None:
            return
        try:
            quantity(value, kind)
        except ValueError as error:
            raise _problem(str(error)) from error

    return check


def _quantity_schema(kind: str) -> Dict[str, Any]:
    """
    Return the JSON Schema of a quantity of ``kind``.

    Parameters
    ----------
    kind : str
        The kind of quantity.

    Returns
    -------
    dict of str to Any
        The JSON Schema: text, with an example.
    """
    return {"type": "string", "examples": [UNIT_EXAMPLES[kind]], "description": f"A {kind} with its unit."}


def _choice(options: Sequence[str], message: Optional[Callable[[Any], str]] = None) -> Callable[[Any], None]:
    """
    Return a check of one of ``options``.

    Parameters
    ----------
    options : sequence of str
        The allowed values.
    message : callable, optional
        A function of the value that gives the error message. The default lists the options.

    Returns
    -------
    callable
        The check.
    """

    def check(value: Any) -> None:
        """Raise if ``value`` is not one of ``options``."""
        if value not in options:
            raise _problem(message(value) if message else f"use one of {list(options)}.")

    return check


def _positive_number(value: Any) -> None:
    """Raise if ``value`` is not null or a number above 0."""
    if value is not None and (not is_number(value) or value <= 0):
        raise _problem("expected a number above 0, such as 0.0005.")


def _check_bool(value: Any) -> None:
    """Raise if ``value`` is not true or false."""
    if not isinstance(value, bool):
        raise _problem("expected true or false.")


def _check_optional_bool(value: Any) -> None:
    """Raise if ``value`` is not true, false or null."""
    if value is not None:
        _check_bool(value)


def _check_name(value: Any) -> None:
    """Raise if ``value`` cannot name output files."""
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", str(value)):
        raise _problem("use letters, digits, '_', '.' and '-' only: it names the output files.")


def _check_atoms(value: Any) -> None:
    """Raise if ``value`` is not a list of atom indices or text with ranges."""
    from .schema import ProtocolError, _atoms

    try:
        _atoms(value, "")
    except ProtocolError as error:
        raise _problem(str(error).removeprefix(": ")) from error


def _check_windows(value: Any) -> None:
    """Raise if ``value`` is not "all" or a list of window indices."""
    if value != "all" and (not isinstance(value, list) or not value or not all(isinstance(w, int) and not isinstance(w, bool) for w in value)):
        raise _problem("use 'all' or a non-empty list of window indices.")


# "ligand", or "resname" and one or more residue names
SELECTION_PATTERN = r"ligand|resname(\s+[A-Za-z0-9_+-]+)+"


def _check_selection(value: Any) -> None:
    """Raise if ``value`` is not null or a selection that fes-ml knows."""
    if value is not None and not (isinstance(value, str) and re.fullmatch(SELECTION_PATTERN, value.strip())):
        raise _problem("use 'ligand' (openff) or 'resname' and residue names, such as 'resname LIG' (openmm, sire).")


def _check_optional_atoms(value: Any) -> None:
    """Raise if ``value`` is not null, a list of atom indices or text with ranges."""
    if value is not None:
        _check_atoms(value)


def _check_preset(value: Any) -> None:
    """Raise if ``value`` is not null or a mapping with the name of a preset."""
    if value is None:
        return
    if not isinstance(value, dict) or value.get("name") not in PRESETS:
        raise _problem(f"expected {{name: ..., <window counts>}} with a name of {sorted(PRESETS)}, such as {{name: decoupling}}.")


PLATFORMS = ("Reference", "CPU", "CUDA", "OpenCL", "HIP", "Metal")


def _check_platform(value: Any) -> None:
    """Raise if ``value`` is not null or the name of an OpenMM platform, in any case."""
    if value is not None and str(value).lower() not in {name.lower() for name in PLATFORMS}:
        raise _problem(f"use one of {list(PLATFORMS)}.")


def _check_names(value: Any) -> None:
    """Raise if ``value`` is not a non-empty list of names."""
    if not isinstance(value, list) or not value or not all(isinstance(name, str) and name for name in value):
        raise _problem("expected a list of modification names, such as [MLCorrection].")


def _strategy_message(value: Any) -> str:
    """Return the error message of an unknown strategy."""
    return f"{value!r} is not a strategy. Use 'openff', 'openmm' or 'sire'."


def _production_message(value: Any) -> str:
    """Return the error message of an unknown production method."""
    return f"{value!r} is not a production method. Use one of {list(PRODUCTION_METHODS)}."


# Field types. Each keeps the value as given (for example "300 K"), after its check.
_INT = {"type": "integer"}
Count = Annotated[Any, _keep(_integer(0)), WithJsonSchema({**_INT, "minimum": 0})]
PositiveCount = Annotated[Any, _keep(_integer(1)), WithJsonSchema({**_INT, "minimum": 1})]
OptionalPositiveCount = Annotated[Any, _keep(_integer(1, optional=True)), WithJsonSchema(_optional({**_INT, "minimum": 1}))]
Temperature = Annotated[Any, _keep(_quantity("temperature")), WithJsonSchema(_quantity_schema("temperature"))]
Pressure = Annotated[Any, _keep(_quantity("pressure", optional=True)), WithJsonSchema(_optional(_quantity_schema("pressure")))]
Mass = Annotated[Any, _keep(_quantity("mass", optional=True)), WithJsonSchema(_optional(_quantity_schema("mass")))]
Tolerance = Annotated[Any, _keep(_positive_number), WithJsonSchema(_optional({"type": "number", "exclusiveMinimum": 0}))]
Time = Annotated[Any, _keep(_quantity("time")), WithJsonSchema(_quantity_schema("time"))]
Rate = Annotated[Any, _keep(_quantity("rate")), WithJsonSchema(_quantity_schema("rate"))]
Length = Annotated[Any, _keep(_quantity("length")), WithJsonSchema(_quantity_schema("length"))]
OptionalLength = Annotated[Any, _keep(_quantity("length", optional=True)), WithJsonSchema(_optional(_quantity_schema("length")))]
Bool = Annotated[Any, _keep(_check_bool), WithJsonSchema({"type": "boolean"})]
OptionalBool = Annotated[Any, _keep(_check_optional_bool), WithJsonSchema(_optional({"type": "boolean"}))]
Name = Annotated[Any, _keep(_check_name), WithJsonSchema({"type": "string", "pattern": "^[A-Za-z0-9_.-]+$"})]
Atoms = Annotated[
    Any,
    _keep(_check_atoms),
    WithJsonSchema({"anyOf": [{"type": "array", "items": _INT}, {"type": "string", "examples": ["0-11, 20"]}]}),
]
Names = Annotated[Any, _keep(_check_names), WithJsonSchema({"type": "array", "items": {"type": "string"}, "minItems": 1})]
Preset = Annotated[
    Any,
    _keep(_check_preset),
    WithJsonSchema(_optional({"type": "object", "properties": {"name": {"enum": sorted(PRESETS)}}, "required": ["name"]})),
]
Platform = Annotated[Any, _keep(_check_platform), WithJsonSchema(_optional({"type": "string", "examples": list(PLATFORMS)}))]
OptionalAtoms = Annotated[
    Any,
    _keep(_check_optional_atoms),
    WithJsonSchema(_optional({"anyOf": [{"type": "array", "items": _INT}, {"type": "string", "examples": ["0-11, 20"]}]})),
]
Selection = Annotated[
    Any,
    _keep(_check_selection),
    WithJsonSchema(_optional({"type": "string", "pattern": f"^({SELECTION_PATTERN})$", "examples": ["ligand", "resname LIG"]})),
]
Windows = Annotated[Any, _keep(_check_windows), WithJsonSchema({"anyOf": [{"const": "all"}, {"type": "array", "items": _INT, "minItems": 1}]})]
Strategy = Annotated[Any, _keep(_choice(STRATEGIES, _strategy_message)), WithJsonSchema({"enum": list(STRATEGIES)})]
NonbondedMethod = Annotated[Any, _keep(_choice(NONBONDED_METHODS)), WithJsonSchema({"enum": list(NONBONDED_METHODS)})]
ConstraintsName = Annotated[Any, _keep(_choice(CONSTRAINTS)), WithJsonSchema({"enum": list(CONSTRAINTS)})]
ProductionMethod = Annotated[Any, _keep(_choice(PRODUCTION_METHODS, _production_message)), WithJsonSchema({"enum": list(PRODUCTION_METHODS)})]
Direction = Annotated[Any, _keep(_choice(DIRECTIONS)), WithJsonSchema({"enum": list(DIRECTIONS)})]


class _Section(BaseModel):
    """A section of a protocol file. Unknown keys are errors."""

    model_config = ConfigDict(extra="forbid")


# --------------------------------------------------------------------------------------------
# Sections
# --------------------------------------------------------------------------------------------


class Molecule(_Section):
    """A molecule of the openff strategy: ``{smiles: ...}`` or ``{sdf: ...}``, with a count for the solvent."""

    smiles: Optional[str] = Field(None, description="The SMILES of the molecule.")
    sdf: Optional[str] = Field(None, description="An SDF file with the molecule, relative to the protocol file.")
    count: OptionalPositiveCount = Field(None, description="The number of molecules (solvent only).")

    def rules(self, problems: _Problems) -> None:
        """
        Check that exactly one of smiles and sdf is given.

        Parameters
        ----------
        problems : _Problems
            The problems of the molecule. A problem found here is added to them.
        """
        if (self.smiles is None) == (self.sdf is None):
            problems.add("", "give one of smiles or sdf, for example {smiles: 'O', count: 1000}.")


class System(_Section):
    """How to build the system."""

    strategy: Strategy = Field("openff", description="The creation strategy.")
    topology: Optional[str] = Field(None, description="openmm, sire: the topology file.")
    coordinates: Optional[str] = Field(None, description="openmm, sire: the coordinates file.")
    ligand: Optional[Molecule] = Field(None, description="openff: the ligand.")
    solvent: Optional[Molecule] = Field(None, description="openff: the solvent and its count. Null for vacuum.")
    force_fields: Any = Field(None, description="openff: the force fields. openmm: OpenMM XML files, for a PDB or PDBx topology.")
    options: Dict[str, Any] = Field(default_factory=dict, description="Options passed to the strategy as they are.")

    def rules(self, problems: _Problems) -> None:
        """
        Check that the system gives what its strategy needs, and nothing that it does not use.

        Parameters
        ----------
        problems : _Problems
            The problems of the section. A problem found here is added to them.
        """
        openff_only: Tuple[str, ...] = ()
        if self.strategy == "openmm":
            if not self.topology:
                problems.add("topology", "required by the openmm strategy (Amber, GROMACS, CHARMM, PDB or PDBx).")
            pdb = str(self.topology or "").lower().endswith(PDB_FORMATS)
            if not pdb and not self.coordinates:
                problems.add("coordinates", "required by the openmm strategy, except for a PDB or PDBx topology.")
            if pdb and not self.force_fields:
                problems.add("force_fields", "a PDB or PDBx topology needs OpenMM force fields, such as [amber14-all.xml, amber14/tip3p.xml].")
            if not pdb and self.force_fields is not None:
                problems.add("force_fields", "only a PDB or PDBx topology uses them. The other files hold their parameters.")
            openff_only = ("ligand", "solvent")
        elif self.strategy == "sire":
            for key in ("topology", "coordinates"):
                if not getattr(self, key):
                    problems.add(key, "required by the sire strategy.")
            openff_only = ("ligand", "solvent", "force_fields")
        else:
            for key in ("topology", "coordinates"):
                if getattr(self, key) is not None:
                    problems.add(key, "used only by the openmm and sire strategies.")
            if self.ligand is None:
                problems.add("ligand", "required by the openff strategy, for example {smiles: 'c1ccccc1'}.")
        for key in openff_only:
            if getattr(self, key) is not None:
                problems.add(key, "used only by the openff strategy.")
        for key in ("ligand", "solvent"):
            molecule = getattr(self, key)
            if molecule is not None:
                molecule.rules(problems.at(key))


class AlchemicalGroup(_Section):
    """The atoms of an alchemical group, and its modifications."""

    atoms: OptionalAtoms = Field(None, description="Atom indices, such as '0-11, 20'.")
    selection: Selection = Field(None, description="'ligand' (openff) or 'resname LIG' (openmm, sire), in place of atoms.")
    preset: Preset = Field(None, description="A lambda schedule preset, such as {name: decoupling, charge_windows: 4, vdw_windows: 8}.")
    modifications: Dict[str, Dict[str, Any]] = Field(
        default_factory=dict,
        description="{Name: {lambdas: [one value per window], option: value}}. Without lambdas, a modification only gets options.",
    )

    def rules(self, problems: _Problems) -> None:
        """
        Check that exactly one of atoms and selection is given, and the modifications and their λ values.

        Parameters
        ----------
        problems : _Problems
            The problems of the section. A problem found here is added to them.
        """
        if (self.atoms is None) == (self.selection is None):
            problems.add("", "give one of atoms or selection, for example {atoms: '0-11'} or {selection: ligand}.")
        known = _known_modifications()
        for name, entry in self.modifications.items():
            if name not in known:
                problems.add(f"modifications.{name}", _unknown_name(name, known, "modification"))
            row = entry.get("lambdas", [])
            if "lambdas" in entry and (not isinstance(row, list) or not row or not all(v is None or is_number(v) for v in row)):
                problems.add(f"modifications.{name}.lambdas", "expected a list of numbers (or null), one per window.")

    def windows(self) -> Dict[int, str]:
        """
        Return the number of windows of each modification with valid λ values.

        Returns
        -------
        dict of int to str
            A modification for each number of windows.
        """
        return {
            len(entry["lambdas"]): name
            for name, entry in self.modifications.items()
            if isinstance(entry.get("lambdas"), list) and entry["lambdas"] and all(v is None or is_number(v) for v in entry["lambdas"])
        }


class Nonbonded(_Section):
    """The nonbonded interactions."""

    method: NonbondedMethod = "pme"
    cutoff: Length = "10 A"
    switching_distance: OptionalLength = Field(None, description="openff: where the Lennard-Jones switch starts. Null: 1 A below the cutoff.")
    dispersion_correction: OptionalBool = None
    ewald_error_tolerance: Tolerance = Field(None, description="openmm: the error tolerance of PME. Null: OpenMM's default, 0.0005.")


class MultipleTimeStepping(_Section):
    """Multiple time stepping: the slow forces run once per time step, the other forces more often."""

    slow: Names = Field(..., description="The modifications whose forces run once per time step, such as [MLCorrection].")
    inner_steps: PositiveCount = Field(2, description="How many times the other forces run in one time step.")


class Dynamics(_Section):
    """The dynamics of each window."""

    temperature: Temperature
    pressure: Pressure = Field(None, description="Null: no barostat.")
    timestep: Time = "1 fs"
    friction: Rate = "1 /ps"
    constraints: ConstraintsName = "h-bonds"
    nonbonded: Nonbonded = Field(default_factory=Nonbonded)
    platform: Platform = Field(None, description="The OpenMM platform (openmm and sire strategies), such as CUDA. By default the fastest.")
    shared_context: Bool = Field(False, description="All windows share one OpenMM Context.")
    hydrogen_mass: Mass = Field(
        None, description="openff, openmm: move mass from heavy atoms to their hydrogens, such as '3 amu'. Null: no change."
    )
    mts: Optional[MultipleTimeStepping] = Field(None, description="Multiple time stepping. The time step is the outer step.")

    def rules(self, problems: _Problems) -> None:
        """
        Check that a barostat has periodic boundaries, and that MTS does not share a Context.

        Parameters
        ----------
        problems : _Problems
            The problems of the section. A problem found here is added to them.
        """
        if self.nonbonded.method == "none" and self.pressure is not None:
            problems.add("pressure", "a system without periodic boundaries cannot use a barostat.")
        if self.mts is not None and self.shared_context:
            problems.add("mts", "multiple time stepping does not work with dynamics.shared_context yet. Remove one.")


class Minimisation(_Section):
    """The energy minimisation of each window."""

    max_iterations: Count = 1000
    tolerance: Tolerance = Field(None, description="The largest force at the end, in kJ/mol/nm. Null: 10.")


class Equilibration(_Section):
    """The equilibration of each window."""

    steps: Count = 0


class Production(_Section):
    """The production sampling."""

    method: ProductionMethod = "independent"
    iterations: PositiveCount = Field(..., description="Samples in each window. With switching: switches in each direction.")
    steps_per_iteration: PositiveCount = Field(..., description="Steps between samples. With switching: equilibrium steps before each switch.")


class Switching(_Section):
    """Non-equilibrium switches between the end states (production method ``switching``)."""

    steps: OptionalPositiveCount = Field(None, description="The steps of each switch.")
    directions: Direction = "both"
    lambda_interval: PositiveCount = Field(1, description="The steps between changes of lambda.")


class Sampling(_Section):
    """Minimisation, equilibration and production."""

    minimisation: Minimisation = Field(default_factory=Minimisation)
    equilibration: Equilibration = Field(default_factory=Equilibration)
    production: Production
    switching: Switching = Field(default_factory=Switching)
    seed: OptionalPositiveCount = Field(None, description="Makes the run reproducible: integrator, velocities and swaps.")

    def rules(self, problems: _Problems) -> None:
        """
        Check that switching.steps is given with the switching method, and only then.

        Parameters
        ----------
        problems : _Problems
            The problems of the section. A problem found here is added to them.
        """
        if self.production.method == "switching" and self.switching.steps is None:
            problems.add("switching.steps", "required by the switching method: the number of steps of each switch.")
        if self.production.method != "switching" and self.switching.steps is not None:
            problems.add("switching.steps", "used only by the switching method (sampling.production.method: switching).")


class Execution(_Section):
    """What ``fes-ml run`` runs."""

    windows: Windows = "all"


class Checkpoint(_Section):
    """Checkpoints."""

    every: Count = Field(10, description="Iterations between checkpoints. 0 turns them off.")
    restart: Bool = Field(True, description="Continue from the checkpoint if it exists.")


class Output(_Section):
    """Output files."""

    directory: str = Field(".", description="The output directory, relative to the protocol file.")
    trajectory_every: Count = Field(0, description="Steps between trajectory frames. 0 writes none.")


class Analysis(_Section):
    """The analysis: the samples that MBAR uses. Switching runs use all their works."""

    discard: Count = Field(0, description="Samples removed from the start of each window.")
    decorrelate: Bool = Field(True, description="Keep only uncorrelated samples.")


class ProtocolModel(_Section):
    """A protocol file."""

    schema_version: int = SCHEMA_VERSION
    name: Name = "fes"
    description: str = ""
    system: System = Field(default_factory=System)
    alchemical_groups: Dict[str, AlchemicalGroup] = Field(..., description="{name: {atoms: ..., modifications: {...}}}")
    dynamics: Dynamics
    sampling: Sampling
    execution: Execution = Field(default_factory=Execution)
    checkpoint: Checkpoint = Field(default_factory=Checkpoint)
    output: Output = Field(default_factory=Output)
    analysis: Analysis = Field(default_factory=Analysis)
    legs: Dict[str, Any] = Field(default_factory=dict, description="Two legs, each with its changes to the protocol.")

    @model_validator(mode="after")
    def _rules_between_sections(self) -> "ProtocolModel":
        """
        Check the rules of each section, and the rules that join sections.

        They run together here, so that a broken rule does not hide the others.

        Returns
        -------
        ProtocolModel
            The protocol.
        """
        problems = _Problems()
        self.system.rules(problems.at("system"))
        self.dynamics.rules(problems.at("dynamics"))
        self.sampling.rules(problems.at("sampling"))
        for name, group in self.alchemical_groups.items():
            group.rules(problems.at(f"alchemical_groups.{name}"))
        strategy, dynamics, groups = self.system.strategy, self.dynamics, self.alchemical_groups

        # What each strategy uses
        if strategy == "sire" and dynamics.hydrogen_mass is not None:
            problems.add("dynamics.hydrogen_mass", "not with the sire strategy. Use the openmm strategy, which reads the same files.")
        if strategy == "openff" and dynamics.platform is not None:
            problems.add("dynamics.platform", "the openff strategy uses the fastest OpenMM platform. Choose the GPU with CUDA_VISIBLE_DEVICES.")
        if strategy == "openff" and dynamics.nonbonded.dispersion_correction is not None:
            problems.add("dynamics.nonbonded.dispersion_correction", "the openff strategy takes it from the force field. Remove the key.")
        if strategy != "openff" and dynamics.nonbonded.switching_distance is not None:
            problems.add("dynamics.nonbonded.switching_distance", "only the openff strategy sets it. Remove the key.")
        if dynamics.nonbonded.switching_distance is not None and dynamics.nonbonded.method != "none":
            from .schema import quantity

            cutoff = quantity(dynamics.nonbonded.cutoff, "length")
            switch = quantity(dynamics.nonbonded.switching_distance, "length").value_in_unit(cutoff.unit)
            if not 0 < switch < cutoff.value_in_unit(cutoff.unit):
                problems.add("dynamics.nonbonded.switching_distance", "must be above 0 and below the cutoff.")
        if strategy != "openmm" and dynamics.nonbonded.ewald_error_tolerance is not None:
            problems.add("dynamics.nonbonded.ewald_error_tolerance", "only the openmm strategy sets it. Remove the key.")

        # Groups: selections, and the same number of windows for every modification
        if not groups:
            problems.add("alchemical_groups", "give at least one group, for example {ligand: {atoms: '0-11'}}.")
        windows: Dict[int, str] = {}
        for name, group in groups.items():
            if not re.fullmatch(GROUP_NAME_PATTERN, name):
                problems.add(f"alchemical_groups.{name}", "use letters, digits, '_' and '.' only in group names.")
            kind = str(group.selection or "").split()[:1]
            if kind == ["ligand"] and strategy != "openff":
                problems.add(f"alchemical_groups.{name}.selection", "'ligand' needs the openff strategy. Otherwise, use 'resname LIG'.")
            if kind == ["resname"] and strategy == "openff":
                problems.add(
                    f"alchemical_groups.{name}.selection", "'resname' reads a topology file, which openff does not have. Use 'ligand'."
                )
            for count, modification in group.windows().items():
                windows.setdefault(count, f"{name} {modification}")
        if groups and not windows:
            problems.add("alchemical_groups", "give lambdas to at least one modification, for example LJSoftCore: {lambdas: [1.0, 0.0]}.")
        if len(windows) > 1:
            detail = ", ".join(f"{where}: {count}" for count, where in windows.items())
            problems.add("alchemical_groups", f"the lambdas have different numbers of windows ({detail}).")
        n_windows = next(iter(windows)) if len(windows) == 1 else None

        # The slow forces of MTS are modifications of the groups
        if dynamics.mts is not None:
            known = _known_modifications()
            used = sorted({modification for group in groups.values() for modification in group.modifications})
            for name in dynamics.mts.slow:
                if name not in known:
                    close = difflib.get_close_matches(str(name), known, n=1)
                    problems.add("dynamics.mts.slow", f"unknown modification '{name}'." + (f" Did you mean '{close[0]}'?" if close else ""))
                elif name != "MLPotential" and name not in used:
                    problems.add("dynamics.mts.slow", f"no alchemical group has the modification '{name}'. Use one of {used}.")

        # The production method and the windows it runs
        method, selected = self.sampling.production.method, self.execution.windows
        if method == "replica-exchange" and selected != "all":
            problems.add("execution.windows", "replica exchange runs all windows together. Use 'all'.")
        if method == "switching":
            if dynamics.shared_context is not True:
                problems.add("dynamics.shared_context", "the switching method needs true: a switch changes the parameters of one Context.")
            if selected != "all":
                problems.add("execution.windows", "the switching method runs all windows in one job. Use 'all'.")
            if n_windows is not None and n_windows < 2:
                problems.add("alchemical_groups", "the switching method needs at least two windows (two lambda values): the two end states.")
        if isinstance(selected, list) and n_windows is not None and any(w < 0 or w >= n_windows for w in selected):
            problems.add("execution.windows", f"the schedule has windows 0 to {n_windows - 1}.")
        problems.raise_any()
        return self


def json_schema() -> Dict[str, Any]:
    """
    Return the JSON Schema of protocol files.

    Returns
    -------
    dict of str to Any
        The JSON Schema, for example for the YAML support of an editor.
    """
    schema = ProtocolModel.model_json_schema()
    schema["title"] = "fes-ml protocol"
    return schema
