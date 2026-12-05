"""Module for the Alchemist class."""

import logging
from dataclasses import dataclass, field
from importlib.metadata import entry_points
from typing import Any, Dict, FrozenSet, List, Mapping, Optional, Set, Tuple, Type

import networkx as nx
import openmm as _mm

from .groups import AlchemicalAtoms, normalise_alchemical_groups
from .modifications.base_modification import (
    AlchemicalContext,
    BaseModification,
    BaseModificationFactory,
    GroupModification,
    ModificationName,
)

logger = logging.getLogger(__name__)


@dataclass
class _Node:
    """A modification instance while the graph is being resolved."""

    modification: BaseModification
    lambda_value: Optional[float]
    alchemical_atoms: Optional[FrozenSet[int]]  # None: use the atoms passed to apply_modifications
    requested: bool
    index: int  # order of first appearance (the first copy of a duplicate is kept)
    edges: Set[Tuple[str, str]] = field(default_factory=set)


class Alchemist:
    """
    Build and apply a graph of alchemical modifications to an OpenMM system.

    Building the graph has three steps:

    1. **Inclusion.** Starting from the requested modifications, follow ``pre_dependencies`` and
       ``post_dependencies`` within each alchemical group. Modifications named in ``excludes``
       (or the old ``skip_dependencies``) by any included modification of the same group are
       left out before any edge is made.
    2. **Merging.** Dependencies of the same kind with the same alchemical atoms are one node,
       which keeps the ordering edges of every copy. Partly overlapping atoms are an error.
    3. **Ordering.** Topological order of the dependency edges, with ties broken by each
       modification's ``phase`` and then by name, so the order does not depend on how the
       lambda schedule is written.
    """

    _modification_factories: Dict[str, BaseModificationFactory] = {}

    @staticmethod
    def register_modification(name: str, modification: Any) -> Dict[str, BaseModificationFactory]:
        """
        Register a modification under ``name`` (the ``Name`` in ``Name:group``).

        ``modification`` is a ``BaseModification`` subclass (preferred), or, as before, a
        ``BaseModificationFactory`` instance or subclass.

        Parameters
        ----------
        name : str
            The name of the modification.
        modification : Any
            A ``BaseModification`` subclass, or a ``BaseModificationFactory`` instance or subclass.

        Returns
        -------
        dict of str to BaseModificationFactory
            The registered factories, by name.
        """
        Alchemist._modification_factories[name] = _as_factory(modification)
        return Alchemist._modification_factories

    @staticmethod
    def register_modification_factory(name: str, factory: Any) -> Dict[str, BaseModificationFactory]:
        """
        Register a modification (kept for compatibility; see :meth:`register_modification`).

        Parameters
        ----------
        name : str
            The name of the modification.
        factory : Any
            A ``BaseModificationFactory`` instance or subclass, or a ``BaseModification`` subclass.

        Returns
        -------
        dict of str to BaseModificationFactory
            The registered factories, by name.
        """
        return Alchemist.register_modification(name, factory)

    def __init__(self) -> None:
        """Initialize the Alchemist object."""
        logger.debug("-" * 100)
        logger.debug("⌬ ALCHEMIST ⌬")
        logger.debug("-" * 100)

        self._graph = nx.DiGraph()

    def __del__(self) -> None:
        """Delete the Alchemist object."""
        logger.debug("-" * 100)

    def __repr__(self) -> str:
        """Return the string representation of the Alchemist object."""
        return f"{type(self).__name__}({nx.to_dict_of_lists(self._graph)})"

    @property
    def graph(self) -> nx.DiGraph:
        """The graph of alchemical modifications (nodes are ``Name:group`` strings)."""
        return self._graph

    def modifications(self) -> List[BaseModification]:
        """
        Return the modification instances of the graph, in application order.

        Returns
        -------
        list of BaseModification
            The modification instances.
        """
        return [self._graph.nodes[name]["modification"] for name in self.application_order()]

    def application_order(self) -> List[str]:
        """
        Return the order in which :meth:`apply_modifications` applies the modifications.

        Returns
        -------
        list of str
            The ``Name:group`` names in topological order, with ties broken by phase and then by name.
        """
        nodes = self._graph.nodes
        return list(nx.lexicographical_topological_sort(self._graph, key=lambda name: (int(nodes[name]["phase"]), name)))

    # ------------------------------------------------------------------ #
    # Building the graph
    # ------------------------------------------------------------------ #
    @staticmethod
    def _normalise_kwargs(modifications_kwargs: Optional[Dict[str, Dict[str, Any]]], names: List[str]) -> Dict[str, Dict[str, Any]]:
        """
        Return a copy of the keyword arguments, keyed by full ``Name:group`` names for the requested modifications.

        Parameters
        ----------
        modifications_kwargs : dict of str to dict, optional
            The keyword arguments of the modifications, keyed by ``Name`` or ``Name:group``.
        names : list of str
            The names of the requested modifications.

        Returns
        -------
        dict of str to dict
            The copy, where the entries of requested modifications use their full names.

        Raises
        ------
        ValueError
            If a modification has entries under both its short and its full name.
        """
        kwargs = dict(modifications_kwargs or {})
        for name in names:
            full = ModificationName(name)
            if name == full or name not in kwargs:
                continue
            if full in kwargs:
                raise ValueError(f"Keyword arguments given for both '{name}' and '{full}': use only one of them.")
            kwargs[full] = kwargs.pop(name)
        return kwargs

    def _create(self, name: ModificationName) -> BaseModification:
        """
        Create a modification instance from its registered factory.

        Parameters
        ----------
        name : ModificationName
            The ``Name:group`` name of the modification.

        Returns
        -------
        BaseModification
            The new modification instance.

        Raises
        ------
        ValueError
            If no factory is registered for the name.
        """
        factory = self._modification_factories.get(name.base)
        if factory is None:
            raise ValueError(
                f"Modification {name.base} not found in the factories. Please make sure there are no typos in its name "
                "and that it is implemented and registered as an entry point."
            )
        return factory.create_modification(modification_name=str(name))

    def _include(
        self,
        requested: Dict[ModificationName, Optional[float]],
        kwargs: Dict[str, Dict[str, Any]],
        excluded: Set[ModificationName],
        groups: Mapping[str, List[int]],
    ) -> Dict[str, _Node]:
        """
        Step 1: find the requested modifications and everything they require, without the excluded ones.

        Parameters
        ----------
        requested : dict of ModificationName to float or None
            The requested modifications and their lambda values.
        kwargs : dict of str to dict
            The keyword arguments of the modifications, keyed by full name.
        excluded : set of ModificationName
            The modifications to leave out.
        groups : mapping of str to list of int
            The atoms of each alchemical group.

        Returns
        -------
        dict of str to _Node
            The included modifications, by ``Name:group`` name, in order of first appearance.

        Raises
        ------
        ValueError
            If a requested modification is excluded, or a dependency is required with different atoms.
        """
        nodes: Dict[str, _Node] = {}

        def explicit_atoms(name: ModificationName) -> Optional[FrozenSet[int]]:
            """
            Return the atoms given for a modification, or those of its group.

            Parameters
            ----------
            name : ModificationName
                The ``Name:group`` name of the modification.

            Returns
            -------
            frozenset of int or None
                The ``alchemical_atoms`` of its keyword arguments, else the atoms of its group, else None.
            """
            atoms = kwargs.get(name, {}).get("alchemical_atoms")
            if atoms is None:
                atoms = groups.get(name.group)
            return None if atoms is None else frozenset(atoms)

        def visit(
            name: ModificationName, lambda_value: Optional[float], inherited_atoms: Optional[FrozenSet[int]], requested_here: bool
        ) -> bool:
            """
            Add a modification and, recursively, its dependencies to ``nodes``.

            Parameters
            ----------
            name : ModificationName
                The ``Name:group`` name of the modification.
            lambda_value : float or None
                Its lambda value (None for a dependency).
            inherited_atoms : frozenset of int or None
                The atoms of the modification that brings it in, used if it has no atoms of its own.
            requested_here : bool
                True if the modification is requested, not only a dependency.

            Returns
            -------
            bool
                True if the modification is included, False if it is excluded.

            Raises
            ------
            ValueError
                If a requested modification is excluded, or the modification is required with different atoms.
            """
            if name in excluded:
                if requested_here:
                    raise ValueError(f"Modification '{name}' was requested but is excluded by another modification of its group.")
                return False
            own_atoms = explicit_atoms(name)
            atoms = inherited_atoms if own_atoms is None else own_atoms

            if name in nodes:
                node = nodes[name]
                if requested_here:
                    node.lambda_value, node.requested = lambda_value, True
                if own_atoms is None and atoms != node.alchemical_atoms:
                    raise ValueError(
                        f"'{name}' is required by modifications with different alchemical atoms; "
                        "put them in different alchemical groups or give it its own 'alchemical_atoms'."
                    )
                return True

            modification = self._create(name)
            node = _Node(modification, lambda_value, atoms, requested_here, index=len(nodes))
            nodes[name] = node
            for dependency in modification.pre_dependencies:
                dependency = ModificationName(dependency, name.group)
                if visit(dependency, None, atoms, False):
                    node.edges.add((dependency, name))
            for dependency in modification.post_dependencies:
                dependency = ModificationName(dependency, name.group)
                if visit(dependency, None, atoms, False):
                    node.edges.add((name, dependency))
            return True

        for name, lambda_value in requested.items():
            visit(name, lambda_value, explicit_atoms(name), True)
        return nodes

    @staticmethod
    def _check_groups(
        requested: Dict[ModificationName, Optional[float]], kwargs: Mapping[Any, Any], groups: Mapping[str, List[int]], strict: bool
    ) -> None:
        """
        Check that group names are declared (when groups were given as a dict) and agree with any per-modification atoms.

        Parameters
        ----------
        requested : dict of ModificationName to float or None
            The requested modifications and their lambda values.
        kwargs : mapping
            The keyword arguments of the modifications.
        groups : mapping of str to list of int
            The atoms of each alchemical group.
        strict : bool
            Require the group of each requested modification to be in ``groups``.

        Raises
        ------
        ValueError
            If a group is not declared, or ``alchemical_atoms`` of a modification differ from the
            atoms of its group.
        """
        for name in requested:
            if strict and name.group not in groups:
                raise ValueError(f"Alchemical group '{name.group}' of '{name}' is not declared; declared groups: {sorted(groups)}.")
        for name, entry in kwargs.items():
            if not isinstance(entry, Mapping) or entry.get("alchemical_atoms") is None:
                continue
            group = ModificationName.parse(name)[1]
            if group is not None and group in groups and set(entry["alchemical_atoms"]) != set(groups[group]):
                raise ValueError(f"'alchemical_atoms' of '{name}' differ from the atoms of alchemical group '{group}'.")

    @staticmethod
    def _check_same_kind_disjoint(nodes: Dict[str, _Node]) -> None:
        """
        Check that one kind of modification does not act twice on the same atom (e.g. two LJSoftCore groups sharing atoms).

        Parameters
        ----------
        nodes : dict of str to _Node
            The included modifications, by ``Name:group`` name.

        Raises
        ------
        ValueError
            If two requested modifications of one kind share atoms.
        """
        seen: Dict[str, List[Tuple[str, FrozenSet[int]]]] = {}
        for name, node in nodes.items():
            if not node.requested or node.alchemical_atoms is None:
                continue
            base = ModificationName(name).base
            for other, atoms in seen.get(base, []):
                if not atoms.isdisjoint(node.alchemical_atoms):
                    raise ValueError(
                        f"'{other}' and '{name}' act on the same atoms ({sorted(atoms & node.alchemical_atoms)}); "
                        "the groups of one kind of modification must be disjoint."
                    )
            seen.setdefault(base, []).append((name, node.alchemical_atoms))

    @staticmethod
    def _excluded_by(nodes: Dict[str, _Node]) -> Set[ModificationName]:
        """
        Return the modifications that the included ones exclude in their group.

        Parameters
        ----------
        nodes : dict of str to _Node
            The included modifications, by ``Name:group`` name.

        Returns
        -------
        set of ModificationName
            The names in ``excludes`` and ``skip_dependencies`` of each modification, in its group.
        """
        excluded = set()
        for name, node in nodes.items():
            group = ModificationName(name).group
            for other in (*node.modification.excludes, *node.modification.skip_dependencies):
                excluded.add(ModificationName(other, group))
        return excluded

    @staticmethod
    def _merge_duplicates(nodes: Dict[str, _Node]) -> Dict[str, str]:
        """
        Step 2: map every dependency that duplicates an earlier one (same kind, same atoms) to the one kept.

        Parameters
        ----------
        nodes : dict of str to _Node
            The included modifications, by ``Name:group`` name.

        Returns
        -------
        dict of str to str
            The name of each duplicate, mapped to the name of the copy that is kept.

        Raises
        ------
        ValueError
            If two dependencies of one kind have partly overlapping atoms.
        """
        kept: Dict[Tuple[str, Optional[FrozenSet[int]]], str] = {}
        merged: Dict[str, str] = {}
        for name, node in nodes.items():  # insertion order: the first copy is kept
            if node.requested:
                continue
            base = ModificationName(name).base
            key = (base, node.alchemical_atoms)
            if key in kept:
                merged[name] = kept[key]
                continue
            atoms = node.alchemical_atoms or frozenset()
            for (other_base, other_atoms), other_name in kept.items():
                if other_base == base and not atoms.isdisjoint(other_atoms or frozenset()):
                    raise ValueError(
                        f"Partial overlap detected between modifications '{other_name}' and '{name}'. "
                        "Please ensure that alchemical atoms either fully overlap or are disjoint."
                    )
            kept[key] = name
        return merged

    def create_alchemical_graph(
        self,
        lambda_schedule: Dict[str, float],
        additional_modifications: Optional[List[str]] = None,
        modifications_kwargs: Optional[Dict[str, Dict[str, Any]]] = None,
        alchemical_groups: Optional[AlchemicalAtoms] = None,
    ) -> nx.DiGraph:
        """
        Create a graph of alchemical modifications to apply.

        Parameters
        ----------
        lambda_schedule : dict
            A dictionary of λ values to be applied to the system.
        additional_modifications : list of str
            Additional modifications to apply (with no λ value).
        modifications_kwargs : dict
            A dictionary of keyword arguments for the modifications. It is not changed.
            An ``alchemical_atoms`` entry sets the atoms of that modification and of the
            dependencies it brings in (prefer ``alchemical_groups``).
        alchemical_groups : list of int or dict of str to list of int, optional
            The atoms of each alchemical group (a list is the ``default`` group). When a
            dictionary is given, every group used in ``lambda_schedule`` must be declared.

        Returns
        -------
        nx.DiGraph
            The graph of the modifications to apply.
        """
        logger.debug("Creating graph of alchemical modifications.")
        additional_modifications = list(additional_modifications or [])
        kwargs = self._normalise_kwargs(modifications_kwargs, [*lambda_schedule, *additional_modifications])

        requested: Dict[ModificationName, Optional[float]] = {ModificationName(n): v for n, v in lambda_schedule.items()}
        for name in additional_modifications:
            requested.setdefault(ModificationName(name), None)

        groups = normalise_alchemical_groups(alchemical_groups)
        self._check_groups(requested, kwargs, groups, strict=isinstance(alchemical_groups, Mapping))

        # Step 1: inclusion, repeated until the set of excluded modifications is stable
        excluded: Set[ModificationName] = set()
        while True:
            nodes = self._include(requested, kwargs, excluded, groups)
            now_excluded = self._excluded_by(nodes)
            if now_excluded <= excluded:
                break
            excluded |= now_excluded

        self._check_same_kind_disjoint(nodes)

        # Step 2: merging
        merged = self._merge_duplicates(nodes)

        # Build the graph
        self._graph = nx.DiGraph()
        for name, node in nodes.items():
            if name in merged:
                continue
            self._graph.add_node(
                ModificationName(name),
                modification=node.modification,
                lambda_value=node.lambda_value,
                alchemical_atoms=None if node.alchemical_atoms is None else sorted(node.alchemical_atoms),
                phase=node.modification.phase,
                index=node.index,
            )
        for node in nodes.values():
            for u, v in node.edges:
                u, v = merged.get(u, u), merged.get(v, v)
                if u != v:
                    self._graph.add_edge(ModificationName(u), ModificationName(v))

        if not nx.is_directed_acyclic_graph(self._graph):
            raise ValueError(f"The modifications have circular dependencies: {nx.find_cycle(self._graph)}")

        logger.debug("Created graph of alchemical modifications:\n")
        for line in nx.generate_network_text(self._graph, vertical_chains=False, ascii_only=True):
            logger.debug(line)
        logger.debug(f"Application order: {self.application_order()}")
        return self._graph

    # ------------------------------------------------------------------ #
    # Applying the graph
    # ------------------------------------------------------------------ #
    def apply_modifications(
        self,
        system: _mm.System,
        alchemical_atoms: List[int],
        modifications_kwargs: Dict[str, Dict[str, Any]],
        *args: Any,
        **kwargs: Any,
    ) -> _mm.System:
        """
        Apply the alchemical modifications to the system.

        Parameters
        ----------
        system : openmm.System
            The system to be modified.
        alchemical_atoms : list of int
            The alchemical atoms of modifications that were not given their own.
        modifications_kwargs : dict
            A dictionary of keyword arguments for the modifications, keyed by
            ``Name:group``, or by ``Name`` for every group without its own entry:
            {
                "modification_name": {
                    "key1": value1,
                    "key2": value2,
                    ...
                },
                ...
            }
        args : list
            Additional arguments to be passed to the modifications.
        kwargs : dict
            Additional keyword arguments to be passed to the modifications.

        Returns
        -------
        openmm.System
            The modified system.
        """
        if args:
            # They would fill apply()'s alchemical_atoms and lambda_value slots ("multiple values")
            raise TypeError("apply_modifications takes no extra positional arguments: pass them as keyword arguments.")
        modifications_kwargs = modifications_kwargs or {}
        order = self.application_order()
        for name in order:
            node = self._graph.nodes[name]
            if node["lambda_value"] is None and node["modification"].requires_lambda:
                raise ValueError(
                    f"'{name}' needs a lambda value, but it has none: it was added as a dependency or through "
                    "additional_modifications. Give it a value in the lambda schedule."
                )
        context = AlchemicalContext(
            tuple(
                GroupModification(
                    ModificationName(name),
                    self._graph.nodes[name]["lambda_value"],
                    tuple(
                        alchemical_atoms if self._graph.nodes[name]["alchemical_atoms"] is None else self._graph.nodes[name]["alchemical_atoms"]
                    ),
                    dict(_options_of(ModificationName(name), modifications_kwargs)),
                )
                for name in order
            )
        )
        for name in order:
            node = self._graph.nodes[name]
            modification = node["modification"]
            lambda_value = node["lambda_value"]
            mod_kwargs = dict(modifications_kwargs.get(name, modifications_kwargs.get(modification.NAME, {})))
            mod_kwargs.pop("alchemical_atoms", None)  # resolved into the node when the graph was built
            atoms = alchemical_atoms if node["alchemical_atoms"] is None else node["alchemical_atoms"]

            modification.alchemical_context = context
            if lambda_value is None:
                logger.debug(f"Applying {name} modification")
            else:
                logger.debug(f"Applying {name} modification with λ={lambda_value}")
            system = modification.apply(
                system,
                alchemical_atoms=atoms,
                lambda_value=lambda_value,
                **mod_kwargs,
                **kwargs,
            )

        return system


class _ClassFactory(BaseModificationFactory):
    """Factory for a modification registered by its class."""

    def __init__(self, cls: Type[BaseModification]) -> None:
        """
        Initialize the factory.

        Parameters
        ----------
        cls : type of BaseModification
            The modification class that the factory creates.
        """
        self.cls = cls

    def create_modification(self, *args: Any, **kwargs: Any) -> BaseModification:
        """
        Create an instance of the registered class.

        Parameters
        ----------
        *args : Any
            Positional arguments for the class.
        **kwargs : Any
            Keyword arguments for the class.

        Returns
        -------
        BaseModification
            The new instance.
        """
        return self.cls(*args, **kwargs)


def _as_factory(modification: Any) -> BaseModificationFactory:
    """
    Return a factory for a modification class, a factory class or a factory instance.

    Parameters
    ----------
    modification : Any
        A ``BaseModification`` subclass, or a ``BaseModificationFactory`` subclass or instance.

    Returns
    -------
    BaseModificationFactory
        The factory.

    Raises
    ------
    TypeError
        If ``modification`` is none of these.
    """
    if isinstance(modification, type) and issubclass(modification, BaseModification):
        return _ClassFactory(modification)
    if isinstance(modification, type) and issubclass(modification, BaseModificationFactory):
        return modification()
    if isinstance(modification, BaseModificationFactory):
        return modification
    raise TypeError(f"Cannot register {modification!r}: expected a BaseModification subclass or a BaseModificationFactory.")


def _options_of(name: ModificationName, modifications_kwargs: Mapping[str, Any]) -> Mapping[str, Any]:
    """
    Return the options of one modification instance.

    Options keyed by the full name win. Options keyed by the base name only (the deprecated
    dict form) apply to every group.

    Parameters
    ----------
    name : ModificationName
        The modification instance.
    modifications_kwargs : mapping
        The options, keyed by ``ModificationName`` or by stored names.

    Returns
    -------
    mapping
        The options of the instance, or an empty mapping.
    """
    shared: Mapping[str, Any] = {}
    for key, options in modifications_kwargs.items():
        base, group = ModificationName.parse(key)
        if group is not None and ModificationName(base, group) == name:
            found: Mapping[str, Any] = options
            return found
        if group is None and base == name.base:
            shared = options
    return shared


# Register any alchemical modifications defined by entry points (classes or factories).
for modification in entry_points(group="alchemical.modifications"):
    Alchemist.register_modification(modification.name, modification.load())
