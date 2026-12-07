"""
Alchemical groups: named sets of atoms, and the modifications that act on them.

A :class:`Group` holds its atoms and its modifications, each with its λ values and options::

    ligand = Group("ligand", atoms="0-11")
    ligand.add("LJSoftCore", [1.0, 1.0, 0.5, 0.0], alpha=0.5)
    ligand.add("ChargeScaling", [1.0, 0.0, 0.0, 0.0])
    fes.create_alchemical_states(groups=[ligand], ...)

:func:`schedule_from_groups` turns groups into the λ schedule, the atoms and the options of each
modification, which the Alchemist builds from.
"""

import difflib
import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

from .modifications.base_modification import ModificationName

AlchemicalAtoms = Union[Sequence[int], Mapping[str, Sequence[int]]]

DEFAULT_GROUP = ModificationName.DEFAULT_GROUP

# Group names are part of OpenMM global parameter names (``lambda_sterics_<group>``), which a
# '-' would split in the energy expressions
GROUP_NAME_PATTERN = r"[A-Za-z0-9_.]+"


def normalise_alchemical_groups(alchemical_atoms: Optional[AlchemicalAtoms]) -> Dict[str, List[int]]:
    """
    Return the alchemical groups as ``{group: atoms}``.

    Parameters
    ----------
    alchemical_atoms : list of int or dict of str to list of int
        A list is the ``default`` group. A dictionary maps group names (as used in
        ``"Name:group"`` keys of the lambda schedule) to atom indices.

    Returns
    -------
    dict of str to list of int
        The atoms of each group, by group name. Empty if ``alchemical_atoms`` is None.

    Raises
    ------
    ValueError
        If a group name is invalid, a group is empty, or two groups partly overlap.
        Groups must be identical or disjoint.
    """
    if alchemical_atoms is None:
        return {}
    if isinstance(alchemical_atoms, Mapping):
        groups = {str(name): _as_atoms(atoms, name) for name, atoms in alchemical_atoms.items()}
    else:
        groups = {DEFAULT_GROUP: _as_atoms(alchemical_atoms, DEFAULT_GROUP)}

    for name in groups:
        _check_group_name(name)
    names = list(groups)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            set_a, set_b = set(groups[a]), set(groups[b])
            if set_a != set_b and not set_a.isdisjoint(set_b):
                raise ValueError(
                    f"Alchemical groups '{a}' and '{b}' partly overlap (atoms {sorted(set_a & set_b)}). Groups must be identical or disjoint."
                )
    return groups


def _check_group_name(name: Any) -> None:
    """
    Raise if ``name`` cannot name an alchemical group.

    Parameters
    ----------
    name : Any
        The group name.

    Raises
    ------
    ValueError
        If the name is not text of letters, digits, '_' and '.'.
    """
    if not isinstance(name, str) or not re.fullmatch(GROUP_NAME_PATTERN, name):
        raise ValueError(f"Invalid group name {name!r}: use letters, digits, '_' and '.'.")


def all_alchemical_atoms(groups: Mapping[str, Iterable[int]]) -> List[int]:
    """
    Return the sorted union of the atoms of all groups.

    Parameters
    ----------
    groups : mapping of str to iterable of int
        The atoms of each group, by group name.

    Returns
    -------
    list of int
        The sorted atom indices found in any group, each once.
    """
    return sorted({atom for atoms in groups.values() for atom in atoms})


def _as_atoms(atoms: Iterable[int], name: str) -> List[int]:
    """
    Check the atoms of one group and return them as a list of int.

    Parameters
    ----------
    atoms : iterable of int
        The atom indices of the group.
    name : str
        The name of the group, for error messages.

    Returns
    -------
    list of int
        The atom indices.

    Raises
    ------
    ValueError
        If the atoms are not integers, the group is empty, or an atom is listed more than once.
    """
    try:
        atoms = [int(a) for a in atoms]
    except (TypeError, ValueError):
        raise ValueError(f"The atoms of alchemical group '{name}' must be a list of integers.") from None
    if not atoms:
        raise ValueError(f"Alchemical group '{name}' has no atoms.")
    if len(set(atoms)) != len(atoms):
        raise ValueError(f"Alchemical group '{name}' lists some atoms more than once.")
    return atoms


def parse_atoms(value: Union[Iterable[int], str], name: str) -> List[int]:
    """
    Return atom indices from a list of integers, or from text with ranges such as ``"0-11, 20"``.

    Parameters
    ----------
    value : iterable of int or str
        The atom indices, or text with indices and ranges separated by commas.
    name : str
        The name of the group, for error messages.

    Returns
    -------
    list of int
        The atom indices.

    Raises
    ------
    ValueError
        If the text is not valid, a range goes down, the group is empty, or an atom is given more
        than once.
    """
    if not isinstance(value, str):
        return _as_atoms(value, name)
    atoms: List[int] = []
    for part in value.split(","):
        part = part.strip()
        match = re.fullmatch(r"(\d+)\s*-\s*(\d+)|(\d+)", part)
        if not match:
            raise ValueError(f"Alchemical group '{name}': {part!r} is not an atom index or a range such as '0-11'.")
        if match.group(3) is not None:
            atoms.append(int(match.group(3)))
        else:
            first, last = int(match.group(1)), int(match.group(2))
            if last < first:
                raise ValueError(f"Alchemical group '{name}': the range {part!r} goes down.")
            atoms.extend(range(first, last + 1))
    return _as_atoms(atoms, name)


class Group:
    """
    A named set of atoms, and the modifications that act on them.

    Parameters
    ----------
    name : str
        The name of the group. It names the global parameters and forces of its modifications.
    atoms : iterable of int or str
        The atom indices, or text with ranges such as ``"0-11, 20"``.

    Examples
    --------
    >>> ligand = Group("ligand", atoms="0-11")
    >>> ligand.add("LJSoftCore", [1.0, 1.0, 0.5, 0.0], alpha=0.5).add("ChargeScaling", [1.0, 0.0, 0.0, 0.0])
    Group('ligand', 12 atoms, LJSoftCore, ChargeScaling)
    """

    def __init__(self, name: str, atoms: Union[Iterable[int], str]) -> None:
        """Create the group (see the class docstring for the parameters)."""
        _check_group_name(name)
        self.name = name
        self.atoms = parse_atoms(atoms, name)
        self._lambdas: Dict[str, Optional[List[Optional[float]]]] = {}
        self._options: Dict[str, Dict[str, Any]] = {}

    def add(self, modification: str, lambdas: Optional[Sequence[Optional[float]]] = None, **options: Any) -> "Group":
        """
        Add a modification of the group's atoms, with its λ value in each window and its options.

        Parameters
        ----------
        modification : str
            The name of the modification, for example "LJSoftCore".
        lambdas : sequence of float or None, optional
            The λ value of the modification in each window. None in a window leaves the
            modification out of that window. Without lambdas, the modification only gets options:
            for a modification that another one adds, such as MLPotential for MLInterpolation.
        **options : Any
            The options of the modification, for example ``alpha=0.5``.

        Returns
        -------
        Group
            This group, so that calls can be chained.

        Raises
        ------
        ValueError
            If the name is not valid, the modification is in the group already, or a λ value is
            not a number or None.
        """
        if not isinstance(modification, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", modification):
            raise ValueError(f"Invalid modification name {modification!r}: give the name only, such as 'LJSoftCore'.")
        if modification in self._options:
            raise ValueError(f"Group '{self.name}' has {modification} already.")
        values = None
        if lambdas is not None:
            values = list(lambdas)
            if not values or not all(v is None or (isinstance(v, (int, float)) and not isinstance(v, bool)) for v in values):
                raise ValueError(f"Group '{self.name}', {modification}: give one λ value (a number or None) for each window.")
            values = [None if v is None else float(v) for v in values]
        self._lambdas[modification] = values
        self._options[modification] = dict(options)
        return self

    def preset(self, name: str, options: Optional[Mapping[str, Mapping[str, Any]]] = None, **windows: int) -> "Group":
        """
        Add the modifications of a lambda schedule preset, with their λ values.

        Parameters
        ----------
        name : str
            The preset: "decoupling" (ChargeScaling, then LJSoftCore) or "ml-interpolation"
            (MLInterpolation). See :mod:`fes_ml.alchemical.presets`.
        options : mapping of str to mapping, optional, default=None
            The options of the modifications of the preset, for example
            ``{"LJSoftCore": {"include_attraction": True}}``.
        **windows : int
            The window counts of the preset, for example ``charge_windows=4, vdw_windows=8``.

        Returns
        -------
        Group
            This group, so that calls can be chained.

        Raises
        ------
        ValueError
            If the preset or an argument is not known, or an option names a modification that
            the preset does not have.
        """
        from .presets import preset_lambdas

        lambdas = preset_lambdas(name, **windows)
        unknown = sorted(set(options or {}) - set(lambdas))
        if unknown:
            raise ValueError(f"Group '{self.name}': the preset {name!r} has no {', '.join(unknown)}. It has {', '.join(lambdas)}.")
        for modification, values in lambdas.items():
            self.add(modification, values, **dict((options or {}).get(modification, {})))
        return self

    @property
    def modifications(self) -> List[str]:
        """The names of the modifications of the group, in the order they were added."""
        return list(self._options)

    def lambdas(self, modification: str) -> Optional[List[Optional[float]]]:
        """
        Return the λ values of a modification of the group.

        Parameters
        ----------
        modification : str
            The name of the modification.

        Returns
        -------
        list of float or None, or None
            The λ value in each window, or None for a modification with options only.
        """
        values = self._lambdas[modification]
        return None if values is None else list(values)

    def options(self, modification: str) -> Dict[str, Any]:
        """
        Return the options of a modification of the group.

        Parameters
        ----------
        modification : str
            The name of the modification.

        Returns
        -------
        dict of str to Any
            A copy of the options.
        """
        return dict(self._options[modification])

    def __repr__(self) -> str:
        """Return the name, the number of atoms and the modifications of the group."""
        return f"Group({self.name!r}, {len(self.atoms)} atoms{''.join(', ' + m for m in self._options)})"


def schedule_from_groups(
    groups: Sequence[Group], known: Optional[Iterable[str]] = None
) -> Tuple[Dict[str, List[int]], Dict[str, List[Optional[float]]], Dict[str, Dict[str, Any]]]:
    """
    Return the atoms, the λ schedule and the options of the modifications of ``groups``.

    Parameters
    ----------
    groups : sequence of Group
        The alchemical groups.
    known : iterable of str, optional
        The names of the registered modifications. If given, an unknown name is an error.

    Returns
    -------
    alchemical_atoms : dict of str to list of int
        The atoms of each group.
    lambda_schedule : dict of ModificationName to list
        The λ values of each modification with λ values.
    modifications_kwargs : dict of ModificationName to dict
        The options of each modification with options.

    Raises
    ------
    ValueError
        If there is no group, two groups have one name, no modification has λ values, the λ
        values of two modifications have different numbers of windows, or a modification is
        not known.
    """
    groups = list(groups)
    if not groups or not all(isinstance(group, Group) for group in groups):
        raise ValueError("Give the alchemical groups as a list of fes_ml.Group objects.")
    names = [group.name for group in groups]
    if len(set(names)) != len(names):
        raise ValueError(f"Two alchemical groups have the same name: {names}.")
    known = sorted(known) if known is not None else None
    atoms: Dict[str, List[int]] = {}
    schedule: Dict[str, List[Optional[float]]] = {}
    options: Dict[str, Dict[str, Any]] = {}
    lengths: Dict[int, str] = {}
    for group in groups:
        atoms[group.name] = list(group.atoms)
        for modification in group.modifications:
            if known is not None and modification not in known:
                close = difflib.get_close_matches(modification, known, n=1)
                hint = f" Did you mean '{close[0]}'?" if close else f" Known modifications: {', '.join(known)}."
                raise ValueError(f"Group '{group.name}': unknown modification '{modification}'.{hint}")
            key = ModificationName(modification, group.name)
            values = group.lambdas(modification)
            if values is not None:
                schedule[key] = values
                lengths.setdefault(len(values), f"{group.name} {modification}")
            if group.options(modification):
                options[key] = group.options(modification)
    if not schedule:
        raise ValueError("No modification has λ values: give them with Group.add(name, lambdas).")
    if len(lengths) > 1:
        detail = ", ".join(f"{where}: {n}" for n, where in lengths.items())
        raise ValueError(f"The modifications have λ values for different numbers of windows ({detail}).")
    normalise_alchemical_groups(atoms)  # groups must be identical or disjoint
    return atoms, schedule, options
