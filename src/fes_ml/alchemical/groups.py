"""Alchemical groups: named sets of atoms that modifications act on."""

from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Union

from .modifications.base_modification import ModificationName

AlchemicalAtoms = Union[Sequence[int], Mapping[str, Sequence[int]]]

DEFAULT_GROUP = ModificationName.DEFAULT_GROUP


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
        ModificationName("Group", name)  # validates the name
    names = list(groups)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            set_a, set_b = set(groups[a]), set(groups[b])
            if set_a != set_b and not set_a.isdisjoint(set_b):
                raise ValueError(
                    f"Alchemical groups '{a}' and '{b}' partly overlap (atoms {sorted(set_a & set_b)}). Groups must be identical or disjoint."
                )
    return groups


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
