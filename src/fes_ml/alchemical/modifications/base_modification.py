"""Module for the BaseModification abstract class and its factory."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import openmm as _mm


class Phase(IntEnum):
    """
    Coarse stage of a modification, used to order modifications that have no dependency between them.

    Dependencies always take precedence; the phase only breaks ties, so the order does not
    depend on the order of the modifications in a group.
    """

    PREPARE = 0  # read the unmodified system (e.g. copy intramolecular nonbonded terms)
    PARAMETERS = 10  # change nonbonded parameters or add nonbonded forces
    POTENTIALS = 20  # add ML or embedding potentials
    INTERPOLATION = 30  # combine forces into collective variables
    CLEANUP = 40  # remove the terms that other modifications have replaced


class ModificationName(str):
    """
    Full name of a modification instance, ``"Name:group"``, with its parts as attributes.

    It is a ``str``, so it can be used wherever a node name is expected, but it is the only
    place where names are split or joined.
    """

    DEFAULT_GROUP = "default"

    base: str
    group: str

    def __new__(cls, name: str, group: Optional[str] = None) -> "ModificationName":
        """
        Build from ``"Name"``, ``"Name:group"`` or ``("Name", "group")``.

        Parameters
        ----------
        name : str
            ``"Name"`` or ``"Name:group"`` if ``group`` is None, else the base name.
        group : str, optional, default=None
            The alchemical group. If None, it is read from ``name``, with ``"default"`` when
            ``name`` has no group.

        Returns
        -------
        ModificationName
            The full name ``"Name:group"``, with ``base`` and ``group`` set.

        Raises
        ------
        ValueError
            If the base name is empty, or a part has a colon.
        """
        if group is None:
            base, given = cls.parse(name)
            group = given or cls.DEFAULT_GROUP
        else:
            base = str(name)
        if not base or ":" in base or ":" in group:
            raise ValueError(f"Invalid modification name '{name}': use 'Name' or 'Name:group'.")
        obj = super().__new__(cls, f"{base}:{group}")
        obj.base, obj.group = base, group
        return obj

    @staticmethod
    def parse(text: str) -> Tuple[str, Optional[str]]:
        """
        Split a stored name, ``"Name"`` or ``"Name:group"``, without checks.

        This is the only place that reads the text form. Users give groups with
        :class:`fes_ml.Group`; the text form is how names are stored in files and in the names
        of OpenMM forces.

        Parameters
        ----------
        text : str
            The stored name. Anything after the first colon is the group.

        Returns
        -------
        tuple of (str, str or None)
            The base name, and the group or None if the text has none.
        """
        base, colon, group = str(text).partition(":")
        return base, group if colon else None


@dataclass(frozen=True)
class GroupModification:
    """One modification instance as the Alchemist resolved it."""

    name: ModificationName
    lambda_value: Optional[float]
    alchemical_atoms: Tuple[int, ...]
    options: Mapping[str, Any] = field(default_factory=dict, compare=False, hash=False)
    """The keyword arguments the modification is applied with (``modifications_kwargs``)."""


@dataclass(frozen=True)
class AlchemicalContext:
    """
    What a modification may need to know about the other modifications being applied.

    The Alchemist sets it as ``modification.alchemical_context`` before calling ``apply``.
    It is ``None`` when a modification is applied on its own.
    """

    modifications: Tuple[GroupModification, ...]

    def of_kind(self, base_name: str) -> Dict[str, GroupModification]:
        """
        Return the modifications of one kind (e.g. ``"LJSoftCore"``), by alchemical group.

        Parameters
        ----------
        base_name : str
            The ``Name`` of the modifications.

        Returns
        -------
        dict of str to GroupModification
            The modifications of that kind, by alchemical group.
        """
        return {m.name.group: m for m in self.modifications if m.name.base == base_name}


class BaseModification(ABC):
    """
    Base class for defining modifications to an OpenMM system.

    Specifications for modifications in fes-ml:

    - A modification alters the base OpenMM system.
    - A modification can be independent or dependent on other modifications.
    - If modification A requires B, and B must run before A, add B to A's
      ``pre_dependencies`` class-level attribute.
    - If modification A implies B, and B must run after A, add B to A's
      ``post_dependencies`` class-level attribute.
    - If B must not be applied to the same alchemical group when A is,
      even if another modification requires it, add B to A's ``excludes``.
    - Dependencies belong to the alchemical group of the modification that
      requires them, and inherit its ``alchemical_atoms`` unless they are
      given their own in ``modifications_kwargs``.
    - If several modifications require B with the same atoms, B is applied once.
    - Modifications are applied in topological order of the dependency
      graph. Ties are broken by ``phase`` (see :class:`Phase`), then by name.
    - A modification must have a default key controlled by the class-level
      attribute ``NAME``.
    - A modification can also have a custom name by passing a string
      ``modification_name`` when instantiating the modification. This
      allows multiple instances of the same modification to coexist in
      the same system, each with its own parameters.
    - Users add modifications to an alchemical group with :class:`fes_ml.Group`, with a λ
      value per window.

    Implementing new modifications:

    - Subclass ``BaseModification``, set ``NAME``, implement ``apply``, and register the class
      with :meth:`fes_ml.alchemical.Alchemist.register_modification`.
    """

    NAME: str = NotImplemented
    phase: Phase = Phase.PARAMETERS
    requires_lambda: bool = False  # True if apply() needs a lambda value
    # Keyword arguments of apply() that the creation strategy provides when it can, for example
    # "topology" or "mols". The names each strategy provides are its BaseSystem.inputs providers.
    inputs: Tuple[str, ...] = ()

    LAMBDA_PARAMETER: Optional[str] = None  # base name of the global parameter holding lambda
    # Modification (in the same group) whose lambda this one uses when it has none of its own
    LAMBDA_FROM: Optional[str] = None

    @classmethod
    def lambda_parameter_for(cls, group: str) -> Optional[str]:
        """
        Return the global parameter holding the lambda of ``group``: the base name, suffixed for named groups.

        Parameters
        ----------
        group : str
            The alchemical group. ``""`` and ``"default"`` give the base name.

        Returns
        -------
        str or None
            The name of the global parameter, or None if the class has no ``LAMBDA_PARAMETER``.
        """
        if cls.LAMBDA_PARAMETER is None:
            return None
        return cls.LAMBDA_PARAMETER if group in ("", "default") else f"{cls.LAMBDA_PARAMETER}_{group}"

    @property
    def lambda_parameter(self) -> Optional[str]:
        """
        Global parameter that holds this modification's lambda in the modified System, or None.

        With a parameter, another lambda value only needs ``Context.setParameter``; without one,
        the lambda is built into the System.
        """
        return self.lambda_parameter_for(self.alchemical_group)

    # Subclasses may assign lists; __init_subclass__ turns them into tuples
    pre_dependencies: Sequence[str] = ()
    post_dependencies: Sequence[str] = ()
    excludes: Sequence[str] = ()
    alchemical_context: Optional[AlchemicalContext] = None

    def __init__(self, modification_name: Optional[str] = None) -> None:
        """
        Initialize the BaseModification.

        Parameters
        ----------
        modification_name : str, optional
            Custom name for this modification instance. If not provided,
            uses the class NAME.
        """
        modification_name = modification_name or self.NAME
        if ":" in (ModificationName.parse(modification_name)[1] or ""):
            raise ValueError(
                f"Invalid modification_name '{modification_name}': it may contain at most one ':' to indicate the alchemical group."
            )
        self.modification_name = modification_name

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """
        Initialize the subclass.

        Force subclasses to override the NAME attribute.

        Parameters
        ----------
        **kwargs : Any
            Keyword arguments for ``object.__init_subclass__``.

        Raises
        ------
        NotImplementedError
            If the subclass does not override ``NAME``.
        """
        super().__init_subclass__(**kwargs)
        if cls.NAME is NotImplemented:
            raise NotImplementedError(f"Modification {cls.__name__} must override 'NAME' class-level attribute.")
        # Store dependency lists as tuples, so that no list is shared between classes
        for attribute in ("pre_dependencies", "post_dependencies", "excludes"):
            setattr(cls, attribute, tuple(getattr(cls, attribute) or ()))

    @abstractmethod
    def apply(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> _mm.System:
        """
        Apply the modification to the system.

        Parameters
        ----------
        *args : Any
            Positional arguments of the modification, usually the system.
        **kwargs : Any
            Keyword arguments of the modification, such as ``alchemical_atoms`` and ``lambda_value``.

        Returns
        -------
        openmm.System
            The modified system.
        """
        pass

    @classmethod
    def _edit_dependencies(cls, attribute: str, name: str, add: bool, beginning: bool = False) -> None:
        """
        Add a name to, or remove it from, a dependency attribute of this class.

        Parameters
        ----------
        attribute : str
            The name of the attribute, such as ``"pre_dependencies"``.
        name : str
            The name of the dependency.
        add : bool
            Add the name if True, remove it if False.
        beginning : bool, optional, default=False
            When adding, put the name first instead of last.

        Raises
        ------
        ValueError
            If the name to remove is not in the attribute.
        """
        current = tuple(getattr(cls, attribute))
        if add:
            setattr(cls, attribute, (name, *current) if beginning else (*current, name))
        elif name in current:
            setattr(cls, attribute, tuple(dep for dep in current if dep != name))
        else:
            raise ValueError(f"{name} is not in the {attribute} of {cls.NAME}.")

    @classmethod
    def add_pre_dependency(cls, name: str, beginning: bool = False) -> None:
        """
        Add a pre-dependency to this modification class (``beginning`` puts it first).

        Parameters
        ----------
        name : str
            The name of the dependency.
        beginning : bool, optional, default=False
            Put the dependency first instead of last.
        """
        cls._edit_dependencies("pre_dependencies", name, add=True, beginning=beginning)

    @classmethod
    def remove_pre_dependency(cls, name: str) -> None:
        """
        Remove a pre-dependency from this modification class.

        Parameters
        ----------
        name : str
            The name of the dependency.

        Raises
        ------
        ValueError
            If ``name`` is not a pre-dependency.
        """
        cls._edit_dependencies("pre_dependencies", name, add=False)

    @classmethod
    def add_post_dependency(cls, name: str, beginning: bool = False) -> None:
        """
        Add a post-dependency to this modification class (``beginning`` puts it first).

        Parameters
        ----------
        name : str
            The name of the dependency.
        beginning : bool, optional, default=False
            Put the dependency first instead of last.
        """
        cls._edit_dependencies("post_dependencies", name, add=True, beginning=beginning)

    @classmethod
    def remove_post_dependency(cls, name: str) -> None:
        """
        Remove a post-dependency from this modification class.

        Parameters
        ----------
        name : str
            The name of the dependency.

        Raises
        ------
        ValueError
            If ``name`` is not a post-dependency.
        """
        cls._edit_dependencies("post_dependencies", name, add=False)

    @staticmethod
    def find_forces_by_group(system: _mm.System, group: str) -> List[_mm.Force]:
        """
        Find all forces in the system that belong to a given alchemical group.

        Notes
        -----
        Alchemical groups are defined by suffixes in the force names, e.g. ``LJSoftCore:region1``.

        Parameters
        ----------
        system : openmm.System
            The OpenMM system to search.
        group : str
            The alchemical group to match, without the colon (e.g. ``'region1'``).

        Returns
        -------
        List[openmm.Force]
            List of forces whose names end with the specified alchemical group.
        """
        # OpenMM force names end with ":group"; copies of forces add to the start of the name
        return [force for force in system.getForces() if force.getName().endswith(f":{group}")]

    @property
    def alchemical_group(self) -> str:
        """
        Get the suffix of the current instance name.

        Returns
        -------
        str
            The suffix part after ':' if present, empty string otherwise.
        """
        return ModificationName.parse(self.modification_name)[1] or ""


class BaseModificationFactory(ABC):
    """
    Base class for classes that define modification factories.

    To create a new modification, create subclasses of ``BaseModification`` and
    ``BaseModificationFactory``.
    """

    @abstractmethod
    def create_modification(self, modification_name: Optional[str] = None, *args: Any, **kwargs: Any) -> BaseModification:
        """
        Create an instance of the modification.

        Parameters
        ----------
        modification_name : str, optional
            Custom name for this modification instance.
        *args : Any
            Positional arguments for the modification.
        **kwargs : Any
            Keyword arguments for the modification.

        Returns
        -------
        BaseModification
            Instance of the modification to be applied.
        """
        pass


def nonbonded_force(system: _mm.System, modification: str) -> _mm.NonbondedForce:
    """
    Return the one NonbondedForce of a System.

    Parameters
    ----------
    system : openmm.System
        The System.
    modification : str
        The name of the modification that needs it, for the error message.

    Returns
    -------
    openmm.NonbondedForce
        The force.

    Raises
    ------
    ValueError
        If the System does not have exactly one NonbondedForce.
    """
    forces = [force for force in system.getForces() if isinstance(force, _mm.NonbondedForce)]
    if len(forces) != 1:
        raise ValueError(f"{modification} needs one NonbondedForce in the System, not {len(forces)}.")
    return forces[0]


def copy_nonbonded_exclusions(system: _mm.System, force: _mm.CustomNonbondedForce) -> None:
    """
    Exclude from ``force`` every pair that has an exception in the system's NonbondedForce.

    OpenMM requires all nonbonded forces to share the same exclusions on some platforms (CPU),
    and excluded pairs (e.g. bonded neighbours) must not get a second nonbonded interaction.

    Parameters
    ----------
    system : openmm.System
        The system whose NonbondedForce exceptions are copied.
    force : openmm.CustomNonbondedForce
        The force that gets the exclusions. Pairs it already excludes are not added again.
    """
    existing = {tuple(sorted(force.getExclusionParticles(i))) for i in range(force.getNumExclusions())}
    for nonbonded in system.getForces():
        if not isinstance(nonbonded, _mm.NonbondedForce):
            continue
        for i in range(nonbonded.getNumExceptions()):
            pair = tuple(sorted(nonbonded.getExceptionParameters(i)[:2]))
            if pair not in existing:
                force.addExclusion(*pair)
                existing.add(pair)
