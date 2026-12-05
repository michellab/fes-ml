"""
Pydantic models of the protocol file format: the keys of each section, their types and defaults.

:func:`fes_ml.protocol.check` validates a protocol file with :class:`ProtocolModel`, then checks
the rules between sections (for example, the sire strategy needs a topology). The models also
give the JSON Schema of the format (:func:`json_schema`), which editors use to complete and check
protocol files.

The values keep the form of the file: a quantity stays text such as ``"300 K"``, and a list of
atoms stays text such as ``"0-11"``. The checks give errors in the words of the user guide.
"""

import re
from typing import Annotated, Any, Callable, Dict, Optional, Sequence

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, WithJsonSchema, model_validator
from pydantic_core import PydanticCustomError

SCHEMA_VERSION = 2

_UNIT_EXAMPLES = {"temperature": "298.15 K", "time": "1 fs", "length": "10 A", "pressure": "1 atm", "rate": "1 /ps"}

NONBONDED_METHODS = ("pme", "reaction-field", "none")
CONSTRAINTS = ("none", "h-bonds")
PRODUCTION_METHODS = ("independent", "replica-exchange", "switching")
DIRECTIONS = ("both", "forward", "reverse")
STRATEGIES = ("openff", "openmm", "sire")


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
    return {"type": "string", "examples": [_UNIT_EXAMPLES[kind]], "description": f"A {kind} with its unit."}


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
    if value != "all" and (not isinstance(value, list) or not all(isinstance(w, int) and not isinstance(w, bool) for w in value)):
        raise _problem("use 'all' or a list of window indices.")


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
    from ..alchemical.presets import PRESETS

    if value is None:
        return
    if not isinstance(value, dict) or value.get("name") not in PRESETS:
        raise _problem(f"expected {{name: ..., <window counts>}} with a name of {sorted(PRESETS)}, such as {{name: decoupling}}.")


def _check_names(value: Any) -> None:
    """Raise if ``value`` is not a non-empty list of names."""
    if not isinstance(value, list) or not value or not all(isinstance(name, str) and name for name in value):
        raise _problem("expected a list of modification names, such as [MLCorrection].")


def _strategy_message(value: Any) -> str:
    """Return the error message of an unknown strategy."""
    return f"{value!r} is not a strategy. Use 'openff', 'openmm' or 'sire'."


def _production_message(value: Any) -> str:
    """Return the error message of an unknown production method."""
    return f"{value!r} is not supported yet. Use one of {list(PRODUCTION_METHODS)}."


# Field types. Each keeps the value as given (for example "300 K"), after its check.
_INT = {"type": "integer"}
Count = Annotated[Any, _keep(_integer(0)), WithJsonSchema({**_INT, "minimum": 0})]
PositiveCount = Annotated[Any, _keep(_integer(1)), WithJsonSchema({**_INT, "minimum": 1})]
OptionalPositiveCount = Annotated[Any, _keep(_integer(1, optional=True)), WithJsonSchema(_optional({**_INT, "minimum": 1}))]
Temperature = Annotated[Any, _keep(_quantity("temperature")), WithJsonSchema(_quantity_schema("temperature"))]
Pressure = Annotated[Any, _keep(_quantity("pressure", optional=True)), WithJsonSchema(_optional(_quantity_schema("pressure")))]
Time = Annotated[Any, _keep(_quantity("time")), WithJsonSchema(_quantity_schema("time"))]
Rate = Annotated[Any, _keep(_quantity("rate")), WithJsonSchema(_quantity_schema("rate"))]
Length = Annotated[Any, _keep(_quantity("length")), WithJsonSchema(_quantity_schema("length"))]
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
    WithJsonSchema(_optional({"type": "object", "properties": {"name": {"enum": ["decoupling", "ml-interpolation"]}}, "required": ["name"]})),
]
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
Windows = Annotated[Any, _keep(_check_windows), WithJsonSchema({"anyOf": [{"const": "all"}, {"type": "array", "items": _INT}]})]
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

    @model_validator(mode="after")
    def _one_source(self) -> "Molecule":
        """
        Check that exactly one of smiles and sdf is given.

        Returns
        -------
        Molecule
            The molecule.
        """
        if (self.smiles is None) == (self.sdf is None):
            raise _problem("give one of smiles or sdf, for example {smiles: 'O', count: 1000}.")
        return self


class System(_Section):
    """How to build the system."""

    strategy: Strategy = Field("openff", description="The creation strategy.")
    topology: Optional[str] = Field(None, description="openmm, sire: the topology file.")
    coordinates: Optional[str] = Field(None, description="openmm, sire: the coordinates file.")
    ligand: Optional[Molecule] = Field(None, description="openff: the ligand.")
    solvent: Optional[Molecule] = Field(None, description="openff: the solvent and its count. Null for vacuum.")
    force_fields: Any = Field(None, description="openff: the force fields. openmm: OpenMM XML files, for a PDB or PDBx topology.")
    options: Dict[str, Any] = Field(default_factory=dict, description="Options passed to the strategy as they are.")


class AlchemicalGroup(_Section):
    """The atoms of an alchemical group, and its modifications."""

    atoms: OptionalAtoms = Field(None, description="Atom indices, such as '0-11, 20'.")
    selection: Selection = Field(None, description="'ligand' (openff) or 'resname LIG' (openmm, sire), in place of atoms.")
    preset: Preset = Field(None, description="A lambda schedule preset, such as {name: decoupling, charge_windows: 4, vdw_windows: 8}.")
    modifications: Dict[str, Dict[str, Any]] = Field(
        default_factory=dict,
        description="{Name: {lambdas: [one value per window], option: value}}. Without lambdas, a modification only gets options.",
    )

    @model_validator(mode="after")
    def _one_way(self) -> "AlchemicalGroup":
        """
        Check that exactly one of atoms and selection is given.

        Returns
        -------
        AlchemicalGroup
            The group.
        """
        if (self.atoms is None) == (self.selection is None):
            raise _problem("give one of atoms or selection, for example {atoms: '0-11'} or {selection: ligand}.")
        return self


class Nonbonded(_Section):
    """The nonbonded interactions."""

    method: NonbondedMethod = "pme"
    cutoff: Length = "10 A"
    dispersion_correction: OptionalBool = None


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
    platform: Optional[str] = Field(None, description="The OpenMM platform (sire strategy).")
    shared_context: Bool = Field(False, description="All windows share one OpenMM Context.")
    mts: Optional[MultipleTimeStepping] = Field(None, description="Multiple time stepping. The time step is the outer step.")


class Minimisation(_Section):
    """The energy minimisation of each window."""

    max_iterations: Count = 1000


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
    trajectory_every: Count = Field(0, description="Iterations between trajectory frames. 0 writes none.")


class Analysis(_Section):
    """The MBAR analysis."""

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
