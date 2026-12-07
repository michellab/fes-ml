"""
Atom selections of alchemical groups in protocol files.

A group gives ``atoms`` (indices) or a ``selection``:

- ``ligand`` (openff strategy): every atom of the ligand. The openff strategy puts the ligand
  first, so these are atoms 0 to n - 1, hydrogens included.
- ``resname LIG [OTHER ...]`` (openmm and sire strategies): every atom of the residues with these
  names, read from the topology file (any format of the openmm strategy; Amber with sire).
"""

import os
from typing import Any, Dict, List, Optional

# The topologies that the sire strategy reads; the openmm strategy reads more
AMBER_TOPOLOGIES = (".prm7", ".parm7", ".prmtop")


class SelectionError(ValueError):
    """A selection that cannot be resolved, for example because no atom matches it."""


def select_atoms(selection: str, system: Dict[str, Any], resolve_path: Any) -> List[int]:
    """
    Return the atom indices of a selection.

    Parameters
    ----------
    selection : str
        The selection: ``"ligand"`` or ``"resname"`` and residue names.
    system : dict of str to Any
        The ``system`` section of the protocol.
    resolve_path : callable
        A function that makes a path of the protocol file absolute.

    Returns
    -------
    list of int
        The selected atoms, in increasing order.

    Raises
    ------
    SelectionError
        If the selection does not fit the strategy, the files cannot be read, or no atom matches.
    """
    words = selection.split()
    if words == ["ligand"]:
        if system["strategy"] != "openff":
            raise SelectionError("'ligand' selects the ligand of the openff strategy. Otherwise, use 'resname' and the residue name.")
        return list(range(_ligand_atoms(system["ligand"], resolve_path)))
    if words[0] == "resname" and len(words) > 1:
        if system["strategy"] == "openff":
            raise SelectionError("'resname' reads a topology file, which openff does not have. Use 'ligand'.")
        topology = resolve_path(system["topology"])
        if system["strategy"] == "openmm":
            return _residue_atoms(topology, set(words[1:]), system["options"].get("include_dir"))
        if not topology.lower().endswith(AMBER_TOPOLOGIES):  # the sire strategy
            raise SelectionError(
                f"'resname' reads Amber topologies ({', '.join(AMBER_TOPOLOGIES)}), not {os.path.basename(topology)}. Give atoms."
            )
        return _residue_atoms(topology, set(words[1:]))
    raise SelectionError(f"{selection!r} is not a selection. Use 'ligand' or 'resname' and residue names.")


def _ligand_atoms(ligand: Optional[Dict[str, Any]], resolve_path: Any) -> int:
    """
    Return the number of atoms of the openff ligand, hydrogens included.

    Parameters
    ----------
    ligand : dict of str to Any, optional
        The ``system.ligand`` section: ``smiles`` or ``sdf``.
    resolve_path : callable
        A function that makes a path of the protocol file absolute.

    Returns
    -------
    int
        The number of atoms.
    """
    if not ligand:
        raise SelectionError("'ligand' needs system.ligand.")
    from openff.toolkit import Molecule

    if ligand.get("smiles") is not None:
        return int(Molecule.from_smiles(ligand["smiles"], allow_undefined_stereo=True).n_atoms)
    return int(Molecule.from_file(resolve_path(ligand["sdf"]), allow_undefined_stereo=True).n_atoms)


def _residue_atoms(topology_file: str, names: set, include_dir: Optional[str] = None) -> List[int]:
    """
    Return the atoms of the residues with the given names in a topology file.

    Parameters
    ----------
    topology_file : str
        The path of the topology file, in a format that OpenMM reads.
    names : set of str
        The residue names.
    include_dir : str, optional, default=None
        The directory of the files that a GROMACS topology includes.

    Returns
    -------
    list of int
        The atoms of the residues.

    Raises
    ------
    SelectionError
        If the file cannot be read, or has no residue with these names.
    """
    from ..alchemical.strategies.openmm_strategy import read_topology

    try:
        topology = read_topology(topology_file, include_dir)
    except ValueError as error:
        raise SelectionError(str(error)) from error
    atoms = [atom.index for atom in topology.atoms() if atom.residue.name in names]
    if not atoms:
        raise SelectionError(f"no residue of {topology_file} is named {' or '.join(sorted(names))}.")
    return atoms
