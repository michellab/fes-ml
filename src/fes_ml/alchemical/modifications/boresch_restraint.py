"""Module for the BoreschRestraintModification class."""

import itertools
import logging
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import openmm as _mm
import openmm.app as _app
import openmm.unit as _unit

from .base_modification import BaseModification, ModificationName, Phase

logger = logging.getLogger(__name__)


class BoreschRestraintModification(BaseModification):
    """
    Class to hold the alchemical atoms (the ligand) to the receptor with a Boresch restraint.

    Three receptor atoms (P1, P2, P3) and three ligand atoms (L1, L2, L3) define six coordinates
    (Boresch et al., J. Phys. Chem. B 107, 9535 (2003)): the distance P1-L1, the angles P2-P1-L1
    and P1-L1-L2, and the dihedrals P3-P2-P1-L1, P2-P1-L1-L2 and P1-L1-L2-L3. Each has a harmonic
    restraint to its value in a reference structure, and the energy is ``lambda_restraints * U``.

    With the restraint on, the decoupled ligand stays in the binding site. The free energy of
    releasing it into the standard volume is analytical (:meth:`standard_state_correction`), so

        dG_bind = dG_solvent - dG_complex - standard_state_correction

    where ``dG_complex`` is the free energy of turning the restraint on and then decoupling the
    ligand in the complex, and ``dG_solvent`` that of decoupling it in solvent.
    """

    NAME = "BoreschRestraint"
    phase = Phase.POTENTIALS
    requires_lambda = True
    inputs = ("topology", "positions")

    pre_dependencies: List[str] = []
    post_dependencies: List[str] = []

    LAMBDA_PARAMETER = "lambda_restraints"

    # 10 kcal/mol/A^2 and 10 kcal/mol/rad^2, as in common absolute binding protocols
    K_DISTANCE = 4184.0  # kJ/mol/nm^2
    K_ANGLE = 41.84  # kJ/mol/rad^2
    STANDARD_VOLUME = 1.0 / (6.02214076e23 * 1e-24)  # nm^3 per molecule at 1 mol/L
    GAS_CONSTANT = 8.314462618e-3  # kJ/(mol K)

    # Particles p1..p6 are P3, P2, P1, L1, L2, L3
    _COORDINATES = {
        "r": "distance(p3,p4)",
        "theta_a": "angle(p2,p3,p4)",
        "theta_b": "angle(p3,p4,p5)",
        "phi_a": "dihedral(p1,p2,p3,p4)",
        "phi_b": "dihedral(p2,p3,p4,p5)",
        "phi_c": "dihedral(p3,p4,p5,p6)",
    }
    _SOLVENT_AND_IONS = {"HOH", "WAT", "SOL", "TIP3", "NA", "CL", "K", "Na+", "Cl-", "K+"}

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """
        Initialize the modification.

        Parameters
        ----------
        args : tuple
            Positional arguments of :class:`BaseModification`.
        kwargs : dict
            Keyword arguments of :class:`BaseModification`.
        """
        super().__init__(*args, **kwargs)
        self.restraint: Dict[str, Any] = {}

    def apply(
        self,
        system: _mm.System,
        alchemical_atoms: List[int],
        lambda_value: float,
        topology: Optional[_app.Topology] = None,
        positions: Optional[Any] = None,
        receptor_anchors: Optional[Sequence[int]] = None,
        ligand_anchors: Optional[Sequence[int]] = None,
        receptor_atoms: Optional[Sequence[int]] = None,
        k_distance: float = K_DISTANCE,
        k_angle: float = K_ANGLE,
        k_dihedral: float = K_ANGLE,
        forceGroup: int = 0,
        *args: Any,
        **kwargs: Any,
    ) -> _mm.System:
        """
        Apply the Boresch restraint to the system.

        Parameters
        ----------
        system : openmm.System
            The system to be modified.
        alchemical_atoms : list of int
            The indices of the alchemical atoms (the ligand).
        lambda_value : float
            1 turns the restraint on, 0 off.
        topology : openmm.app.Topology, optional
            The topology; given by the strategy. Needed to choose the anchors.
        positions : openmm.unit.Quantity or array-like, optional
            The reference structure (nm if no unit); given by the strategy.
        receptor_anchors : sequence of int, optional
            The receptor atoms P1, P2, P3. Chosen with :meth:`select_anchors` if not given.
        ligand_anchors : sequence of int, optional
            The ligand atoms L1, L2, L3. Chosen with :meth:`select_anchors` if not given.
        receptor_atoms : sequence of int, optional
            The atoms the receptor anchors may be chosen from. By default, all atoms that are not
            alchemical, water or ions.
        k_distance : float, optional
            Force constant of the distance, in kJ/mol/nm^2.
        k_angle : float, optional
            Force constant of each angle, in kJ/mol/rad^2.
        k_dihedral : float, optional
            Force constant of each dihedral, in kJ/mol/rad^2.
        forceGroup : int, optional, default=0
            The force group of the restraint.
        args : tuple
            Additional arguments to be passed to the modification.
        kwargs : dict
            Additional keyword arguments to be passed to the modification.

        Returns
        -------
        openmm.System
            The modified system.
        """
        if positions is None:
            raise ValueError("BoreschRestraint needs the positions of a reference structure.")
        xyz = np.asarray(positions.value_in_unit(_unit.nanometer) if _unit.is_quantity(positions) else positions, dtype=float)
        box = None
        if system.usesPeriodicBoundaryConditions():
            box = np.array([v.value_in_unit(_unit.nanometer) for v in system.getDefaultPeriodicBoxVectors()], dtype=float)
        if receptor_anchors is None or ligand_anchors is None:
            if topology is None:
                raise ValueError("BoreschRestraint needs the topology to choose its anchors.")
            receptor_anchors, ligand_anchors = self.select_anchors(topology, xyz, alchemical_atoms, receptor_atoms, box)
        if len(receptor_anchors) != 3 or len(ligand_anchors) != 3:
            raise ValueError("BoreschRestraint needs three receptor anchors and three ligand anchors.")
        if not set(ligand_anchors) <= set(alchemical_atoms):
            raise ValueError("The ligand anchors of BoreschRestraint must be alchemical atoms.")
        p1, p2, p3 = (int(i) for i in receptor_anchors)
        particles = [p3, p2, p1, *(int(i) for i in ligand_anchors)]

        # Reference values, measured by OpenMM with the same definitions and periodic boundaries as the restraint
        reference = self._measure(xyz[particles], box)
        constants = {"r": k_distance, "theta_a": k_angle, "theta_b": k_angle, "phi_a": k_dihedral, "phi_b": k_dihedral, "phi_c": k_dihedral}

        parameter = str(self.lambda_parameter)
        terms, definitions = [], []
        for name, coordinate in self._COORDINATES.items():
            if name.startswith("phi"):
                # The difference of two dihedrals, wrapped into [-pi, pi)
                definitions.append(f"d_{name} = x_{name} - 2*pi*floor((x_{name} + pi)/(2*pi)); x_{name} = {coordinate} - {name}0")
                terms.append(f"0.5*k_{name}*d_{name}^2")
            else:
                terms.append(f"0.5*k_{name}*({coordinate} - {name}0)^2")
        expression = f"{parameter}*({' + '.join(terms)}); " + "; ".join(definitions) + f"; pi = {math.pi!r}"
        force = _mm.CustomCompoundBondForce(6, expression)
        force.addGlobalParameter(parameter, float(lambda_value))
        for name in self._COORDINATES:
            force.addPerBondParameter(f"{name}0")
            force.addPerBondParameter(f"k_{name}")
        force.addBond(particles, [value for name in self._COORDINATES for value in (reference[name], constants[name])])
        force.setUsesPeriodicBoundaryConditions(system.usesPeriodicBoundaryConditions())
        force.setForceGroup(forceGroup)
        force.setName(self.modification_name)
        system.addForce(force)

        self.restraint = {
            "name": str(ModificationName(self.modification_name)),
            "receptor_anchors": [p1, p2, p3],
            "ligand_anchors": particles[3:],
            **reference,
        }
        self.restraint.update({f"k_{name}": float(value) for name, value in constants.items()})
        logger.debug(f"Boresch restraint: {self.restraint}")
        return system

    @classmethod
    def read_restraints(cls, system: _mm.System) -> List[Dict[str, Any]]:
        """
        Return the Boresch restraints of a System, as :attr:`restraint` after :meth:`apply`.

        Parameters
        ----------
        system : openmm.System
            The System.

        Returns
        -------
        list of dict
            One restraint for each BoreschRestraint force (one for each alchemical group).
        """
        restraints = []
        for force in system.getForces():
            if not isinstance(force, _mm.CustomCompoundBondForce) or not force.getName().startswith(cls.NAME):
                continue
            particles, values = force.getBondParameters(0)
            p3, p2, p1, *ligand = (int(i) for i in particles)
            restraint: Dict[str, Any] = {
                "name": str(ModificationName(force.getName())),
                "receptor_anchors": [p1, p2, p3],
                "ligand_anchors": ligand,
            }
            for i, name in enumerate(cls._COORDINATES):
                restraint[name] = float(values[2 * i])
            restraint.update({f"k_{name}": float(values[2 * i + 1]) for i, name in enumerate(cls._COORDINATES)})
            restraints.append(restraint)
        return restraints

    @classmethod
    def standard_state_correction(cls, restraint: Dict[str, Any], temperature: float) -> float:
        """
        Return the free energy of releasing the restrained, decoupled ligand into the standard volume.

        This is eq. 32 of Boresch et al. (2003), which treats each restraint as harmonic and stiff.
        It is usually negative: releasing the restraint gains entropy. It takes sin(theta) as
        constant over the spread of each angle, so with the default force constants it differs
        from the exact integral by about 0.15 kJ/mol (0.04 kcal/mol); stiffer restraints make
        the difference smaller.

        Parameters
        ----------
        restraint : dict
            The restraint, as in :attr:`restraint` after :meth:`apply`: the reference values
            ``r`` (nm), ``theta_a`` and ``theta_b`` (radians) and the force constants ``k_<name>``.
        temperature : float
            Temperature, in K.

        Returns
        -------
        float
            The free energy, in kJ/mol.
        """
        kt = cls.GAS_CONSTANT * temperature
        constants = math.prod(restraint[f"k_{name}"] for name in cls._COORDINATES)
        numerator = 8.0 * math.pi**2 * cls.STANDARD_VOLUME * math.sqrt(constants)
        denominator = restraint["r"] ** 2 * math.sin(restraint["theta_a"]) * math.sin(restraint["theta_b"]) * (2.0 * math.pi * kt) ** 3
        return -kt * math.log(numerator / denominator)

    @classmethod
    def select_anchors(
        cls,
        topology: _app.Topology,
        xyz: np.ndarray,
        ligand_atoms: Sequence[int],
        receptor_atoms: Optional[Sequence[int]] = None,
        box: Optional[np.ndarray] = None,
    ) -> Tuple[List[int], List[int]]:
        """
        Choose the anchor atoms of a Boresch restraint from one structure.

        Ligand anchors are heavy atoms: L1 is the one nearest the centre of the ligand, L2 is
        bonded to L1, and L3 is bonded to L2 or L1. Receptor anchors are C-alpha atoms if the
        receptor has any, else heavy atoms. They are chosen so that P1-L1 is near 0.6 nm and the
        angles P2-P1-L1, P1-L1-L2 and P3-P2-P1 are near 90 degrees (between 30 and 150), far from
        the collinear geometries where the dihedrals are not defined. An equilibrated structure,
        or anchors chosen by hand, give a better restraint than a crystal structure.

        Parameters
        ----------
        topology : openmm.app.Topology
            The topology of the complex.
        xyz : numpy.ndarray
            Positions of all atoms, in nm.
        ligand_atoms : sequence of int
            The atoms of the ligand.
        receptor_atoms : sequence of int, optional
            The atoms the receptor anchors may be chosen from. By default, all atoms that are not
            in the ligand, water or ions.
        box : numpy.ndarray, optional
            The box vectors in nm, one per row, for a periodic System. The ligand is then moved,
            as a whole, to its periodic image nearest the centre of the receptor.

        Returns
        -------
        receptor_anchors : list of int
            P1, P2, P3.
        ligand_anchors : list of int
            L1, L2, L3.
        """
        atoms = list(topology.atoms())
        ligand = set(int(i) for i in ligand_atoms)
        if receptor_atoms is None:
            receptor_atoms = [atom.index for atom in atoms if atom.index not in ligand and atom.residue.name not in cls._SOLVENT_AND_IONS]

        if box is not None and len(receptor_atoms):
            xyz = np.array(xyz, dtype=float)
            ligand_list = sorted(ligand)
            shift = xyz[ligand_list].mean(axis=0) - xyz[list(receptor_atoms)].mean(axis=0)
            xyz[ligand_list] -= np.round(shift @ np.linalg.inv(box)) @ box

        heavy_set = {atom.index for atom in atoms if atom.element is not None and atom.element.symbol != "H"}
        angle, usable = cls._angle, cls._usable_angle

        # Ligand: L1 nearest the centre, then bonded heavy atoms that are not in a line
        ligand_heavy = [i for i in sorted(ligand) if i in heavy_set]
        if len(ligand_heavy) < 3:
            raise ValueError("BoreschRestraint needs at least three heavy atoms in the ligand.")
        bonded: Dict[int, List[int]] = {i: [] for i in ligand_heavy}
        for bond in topology.bonds():
            i, j = bond[0].index, bond[1].index
            if i in bonded and j in bonded:
                bonded[i].append(j)
                bonded[j].append(i)
        centre = xyz[ligand_heavy].mean(axis=0)
        ligand_anchors: List[int] = []
        for l1 in sorted(ligand_heavy, key=lambda i: float(np.linalg.norm(xyz[i] - centre))):
            for l2 in bonded[l1]:
                for l3 in [i for i in bonded[l2] + bonded[l1] if i not in (l1, l2)]:
                    if usable(angle(xyz[l1], xyz[l2], xyz[l3])):
                        ligand_anchors = [l1, l2, l3]
                        break
                if ligand_anchors:
                    break
            if ligand_anchors:
                break
        if not ligand_anchors:
            raise ValueError("No three bonded ligand heavy atoms make a usable Boresch restraint; give ligand_anchors.")
        l1, l2 = xyz[ligand_anchors[0]], xyz[ligand_anchors[1]]

        # Receptor: P1 among the 20 candidates nearest 0.6 nm from L1, P2 and P3 near P1
        receptor = [int(i) for i in receptor_atoms if int(i) in heavy_set]
        alpha = [i for i in receptor if atoms[i].name == "CA"]
        candidates = alpha if len(alpha) >= 3 else receptor
        if len(candidates) < 3:
            raise ValueError("BoreschRestraint needs at least three heavy atoms in the receptor.")
        candidate_xyz = xyz[candidates]
        distances = np.linalg.norm(candidate_xyz - l1, axis=1)
        best, receptor_anchors = math.inf, []
        for p1 in np.argsort(np.abs(distances - 0.6))[:20]:
            near = np.argsort(np.linalg.norm(candidate_xyz - candidate_xyz[p1], axis=1))[1:16]
            for p2, p3 in itertools.permutations(near, 2):
                a, b, c = candidate_xyz[p1], candidate_xyz[p2], candidate_xyz[p3]
                angles = [angle(b, a, l1), angle(a, l1, l2), angle(c, b, a)]
                if not 0.3 <= distances[p1] <= 1.2 or not all(usable(value) for value in angles):
                    continue
                if np.linalg.norm(a - b) < 0.3 or np.linalg.norm(b - c) < 0.3:
                    continue
                score = abs(float(distances[p1]) - 0.6) / 0.1 + sum(abs(value - math.pi / 2) for value in angles)
                if score < best:
                    best, receptor_anchors = score, [candidates[p1], candidates[p2], candidates[p3]]
        if not receptor_anchors:
            raise ValueError("No receptor atoms make a usable Boresch restraint; give receptor_anchors.")
        logger.info(f"Boresch restraint anchors: receptor {receptor_anchors}, ligand {ligand_anchors}")
        return receptor_anchors, ligand_anchors

    @staticmethod
    def _angle(i: np.ndarray, j: np.ndarray, k: np.ndarray) -> float:
        """
        Return the angle i-j-k, in radians.

        Parameters
        ----------
        i, j, k : numpy.ndarray
            Positions.

        Returns
        -------
        float
            The angle at ``j``.
        """
        u, v = i - j, k - j
        return math.acos(max(-1.0, min(1.0, float(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v))))))

    @staticmethod
    def _usable_angle(value: float) -> bool:
        """
        Return whether an angle is far enough from 0 and 180 degrees for the dihedrals to be defined.

        Parameters
        ----------
        value : float
            The angle, in radians.

        Returns
        -------
        bool
            Whether it is between 30 and 150 degrees.
        """
        return math.radians(30) <= value <= math.radians(150)

    @classmethod
    def _measure(cls, xyz: np.ndarray, box: Optional[np.ndarray] = None) -> Dict[str, float]:
        """
        Measure the six coordinates of the restraint with OpenMM.

        Parameters
        ----------
        xyz : numpy.ndarray
            Positions of P3, P2, P1, L1, L2, L3, in nm.
        box : numpy.ndarray, optional
            The box vectors in nm, one per row. With a box, distances use the nearest periodic
            image, as in the restraint of a periodic System.

        Returns
        -------
        dict
            The distance in nm, and the angles and dihedrals in radians, by name.
        """
        system = _mm.System()
        for _ in range(6):
            system.addParticle(1.0)
        for group, coordinate in enumerate(cls._COORDINATES.values()):
            force = _mm.CustomCompoundBondForce(6, coordinate)
            force.addBond(list(range(6)), [])
            force.setForceGroup(group)
            force.setUsesPeriodicBoundaryConditions(box is not None)
            system.addForce(force)
        if box is not None:
            system.setDefaultPeriodicBoxVectors(*(_mm.Vec3(*row) * _unit.nanometer for row in box))
        context = _mm.Context(system, _mm.VerletIntegrator(1.0), _mm.Platform.getPlatformByName("Reference"))
        context.setPositions(xyz * _unit.nanometer)
        return {
            name: context.getState(getEnergy=True, groups={group}).getPotentialEnergy().value_in_unit(_unit.kilojoule_per_mole)
            for group, name in enumerate(cls._COORDINATES)
        }
