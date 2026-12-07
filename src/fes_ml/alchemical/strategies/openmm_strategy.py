"""
OpenMM alchemical state creation strategy: systems read from topology and coordinate files with OpenMM.

The file extension of the topology chooses the reader:

==========================  ===========================================  ==============================
Topology                    Coordinates                                  Parameters
==========================  ===========================================  ==============================
Amber ``.prm7``, ``.parm7``,  ``.rst7``, ``.inpcrd``, ``.crd``, ``.ncrst``   in the topology
``.prmtop``
GROMACS ``.top``            ``.gro``                                     in the topology (``include_dir``)
CHARMM ``.psf``             ``.crd``, ``.cor``, ``.pdb``                 ``parameter_files``
PDB ``.pdb``, PDBx ``.cif``  the same file                                ``force_fields`` (OpenMM XML)
==========================  ===========================================  ==============================
"""

import logging
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import openmm as _mm
import openmm.app as _app
import openmm.unit as _unit

from ...utils import is_number
from ..alchemical_state import AlchemicalState
from ..groups import AlchemicalAtoms
from .base_strategy import AlchemicalStateCreationStrategy, BaseSystem

logger = logging.getLogger(__name__)

AMBER_TOPOLOGIES = (".prm7", ".parm7", ".prmtop")
NONBONDED_METHODS = {"pme": _app.PME, "reaction-field": _app.CutoffPeriodic, "none": _app.NoCutoff}
CONSTRAINTS = {"none": None, "h-bonds": _app.HBonds}


def _quantity(value: Any, unit: _unit.Unit) -> _unit.Quantity:
    """
    Return ``value`` as a quantity: a number is taken in ``unit``.

    Parameters
    ----------
    value : float or openmm.unit.Quantity
        The value.
    unit : openmm.unit.Unit
        The unit of a plain number.

    Returns
    -------
    openmm.unit.Quantity
        The quantity.
    """
    return value * unit if is_number(value) else value


def read_files(
    topology_file: str,
    coordinates_file: Optional[str] = None,
    force_fields: Optional[Sequence[str]] = None,
    parameter_files: Optional[Sequence[str]] = None,
    include_dir: Optional[str] = None,
) -> Tuple[Any, _app.Topology, Any]:
    """
    Read a topology and its coordinates with the OpenMM reader of their format.

    Parameters
    ----------
    topology_file : str
        The topology: Amber, GROMACS ``.top``, CHARMM ``.psf``, PDB or PDBx.
    coordinates_file : str, optional, default=None
        The coordinates. A PDB or PDBx topology holds its own coordinates.
    force_fields : sequence of str, optional, default=None
        OpenMM force field XML files, for a PDB or PDBx topology.
    parameter_files : sequence of str, optional, default=None
        CHARMM parameter files (``.prm``, ``.rtf``, ``.str``), for a ``.psf`` topology.
    include_dir : str, optional, default=None
        The directory of the files that a GROMACS topology includes.

    Returns
    -------
    tuple
        ``(make_system, topology, positions)``: ``make_system(**options)`` builds the System
        with the ``createSystem`` options of OpenMM.

    Raises
    ------
    ValueError
        If the format is not known, or a file that the format needs is missing.
    """
    extension = os.path.splitext(topology_file)[1].lower()
    for path in (topology_file, coordinates_file, *(parameter_files or [])):
        if path is not None and not os.path.exists(path):
            raise ValueError(f"{path} does not exist.")

    if extension in (".pdb", ".cif", ".pdbx"):
        if not force_fields:
            raise ValueError(f"{os.path.basename(topology_file)} has no parameters: give force_fields (OpenMM XML files).")
        structure = _app.PDBxFile(topology_file) if extension != ".pdb" else _app.PDBFile(topology_file)
        forcefield = _app.ForceField(*force_fields)
        return (lambda **options: forcefield.createSystem(structure.topology, **options)), structure.topology, structure.positions

    if coordinates_file is None:
        raise ValueError(f"{os.path.basename(topology_file)} needs a coordinates file.")
    coordinates_extension = os.path.splitext(coordinates_file)[1].lower()

    if extension in AMBER_TOPOLOGIES:
        prmtop = _app.AmberPrmtopFile(topology_file)
        inpcrd = _app.AmberInpcrdFile(coordinates_file)
        box = inpcrd.boxVectors  # None without a box (getBoxVectors raises)
        if box is not None:
            prmtop.topology.setPeriodicBoxVectors(box)
        return prmtop.createSystem, prmtop.topology, inpcrd.getPositions()

    if extension == ".top":
        if coordinates_extension != ".gro":
            raise ValueError(f"a GROMACS topology reads its coordinates from a .gro file, not {os.path.basename(coordinates_file)}.")
        gro = _app.GromacsGroFile(coordinates_file)
        top = _app.GromacsTopFile(topology_file, periodicBoxVectors=gro.getPeriodicBoxVectors(), includeDir=include_dir)
        return top.createSystem, top.topology, gro.getPositions()

    if extension == ".psf":
        if not parameter_files:
            raise ValueError("a CHARMM .psf topology needs parameter_files (.prm, .rtf, .str).")
        psf = _app.CharmmPsfFile(topology_file)
        if coordinates_extension == ".pdb":
            pdb = _app.PDBFile(coordinates_file)
            positions, box = pdb.positions, pdb.topology.getPeriodicBoxVectors()
        else:
            positions, box = _app.CharmmCrdFile(coordinates_file).positions, None
        if box is not None:
            psf.setBox(*(box[i][i] for i in range(3)))
        parameters = _app.CharmmParameterSet(*parameter_files)
        return (lambda **options: psf.createSystem(parameters, **options)), psf.topology, positions

    raise ValueError(
        f"fes-ml cannot read {os.path.basename(topology_file)}: use an Amber (.prm7), GROMACS (.top), CHARMM (.psf), PDB or PDBx topology."
    )


def openmm_platform(name: str) -> _mm.Platform:
    """
    Return the OpenMM platform of a name, in any case ("cuda" is CUDA).

    Parameters
    ----------
    name : str
        The name of the platform.

    Returns
    -------
    openmm.Platform
        The platform.

    Raises
    ------
    ValueError
        If this OpenMM has no platform of that name.
    """
    names = [_mm.Platform.getPlatform(i).getName() for i in range(_mm.Platform.getNumPlatforms())]
    for known in names:
        if known.lower() == str(name).lower():
            return _mm.Platform.getPlatformByName(known)
    raise ValueError(f"OpenMM has no platform {name!r} here. It has {', '.join(names)}.")


def read_topology(topology_file: str, include_dir: Optional[str] = None) -> _app.Topology:
    """
    Read only the topology (atoms and residues) of a file that :func:`read_files` reads.

    Parameters
    ----------
    topology_file : str
        The topology: Amber, GROMACS ``.top``, CHARMM ``.psf``, PDB or PDBx.
    include_dir : str, optional, default=None
        The directory of the files that a GROMACS topology includes.

    Returns
    -------
    openmm.app.Topology
        The topology.

    Raises
    ------
    ValueError
        If the file does not exist or its format is not known.
    """
    if not os.path.exists(topology_file):
        raise ValueError(f"{topology_file} does not exist.")
    extension = os.path.splitext(topology_file)[1].lower()
    readers = {
        ".pdb": lambda: _app.PDBFile(topology_file).topology,
        ".cif": lambda: _app.PDBxFile(topology_file).topology,
        ".pdbx": lambda: _app.PDBxFile(topology_file).topology,
        ".top": lambda: _app.GromacsTopFile(topology_file, includeDir=include_dir).topology,
        ".psf": lambda: _app.CharmmPsfFile(topology_file).topology,
        **{amber: (lambda: _app.AmberPrmtopFile(topology_file).topology) for amber in AMBER_TOPOLOGIES},
    }
    if extension not in readers:
        raise ValueError(f"fes-ml cannot read {os.path.basename(topology_file)}: use an Amber, GROMACS, CHARMM, PDB or PDBx topology.")
    return readers[extension]()


class OpenMMCreationStrategy(AlchemicalStateCreationStrategy):
    """Strategy for creating alchemical states from topology and coordinate files, read with OpenMM."""

    _TMP_PREFIX = "tmp_fes_ml_openmm_"

    def create_alchemical_state(
        self,
        topology_file: str,
        coordinates_file: Optional[str],
        alchemical_atoms: AlchemicalAtoms,
        lambda_schedule: Dict[str, Union[float, int]],
        temperature: Union[float, _unit.Quantity] = 298.15 * _unit.kelvin,
        pressure: Union[float, _unit.Quantity, None] = None,
        friction: Union[float, _unit.Quantity] = 1.0 / _unit.picosecond,
        timestep: Union[float, _unit.Quantity] = 1.0 * _unit.femtosecond,
        nonbonded_method: str = "pme",
        cutoff: Union[float, _unit.Quantity] = 1.0 * _unit.nanometer,
        constraints: str = "h-bonds",
        dispersion_correction: bool = True,
        ewald_error_tolerance: float = 5e-4,
        hydrogen_mass: Union[float, _unit.Quantity, None] = None,
        force_fields: Optional[Sequence[str]] = None,
        parameter_files: Optional[Sequence[str]] = None,
        include_dir: Optional[str] = None,
        platform: Optional[str] = None,
        integrator: Optional[Any] = None,
        remove_constraints: bool = True,
        keep_tmp_files: bool = True,
        modifications_kwargs: Optional[Dict[str, Dict[str, Any]]] = None,
        work_dir: Optional[str] = None,
        work_dir_name: Optional[str] = None,
        *args: Any,
        **kwargs: Any,
    ) -> AlchemicalState:
        """
        Create an alchemical state for the given λ values, from files read with OpenMM.

        Parameters
        ----------
        topology_file : str
            The topology. Its extension chooses the reader (see the module documentation).
        coordinates_file : str or None
            The coordinates, with the box of a periodic system. None for a PDB or PDBx topology.
        alchemical_atoms : list of int or dict of str to list of int
            The alchemical atoms, or the atoms of each alchemical group.
        lambda_schedule : dict
            The λ value of each modification.
        temperature : float or openmm.unit.Quantity, optional, default=298.15 K
            The temperature, in K if a number.
        pressure : float or openmm.unit.Quantity, optional, default=None
            The pressure of the Monte Carlo barostat, in bar if a number. None: no barostat. A
            system without a box has no barostat.
        friction : float or openmm.unit.Quantity, optional, default=1 /ps
            The friction of the default integrator, in 1/ps if a number.
        timestep : float or openmm.unit.Quantity, optional, default=1 fs
            The time step of the default integrator, in ps if a number.
        nonbonded_method : str, optional, default="pme"
            "pme", "reaction-field" or "none".
        cutoff : float or openmm.unit.Quantity, optional, default=1 nm
            The nonbonded cutoff, in nm if a number.
        constraints : str, optional, default="h-bonds"
            "h-bonds" (and rigid water) or "none".
        dispersion_correction : bool, optional, default=True
            Use the long-range dispersion correction.
        ewald_error_tolerance : float, optional, default=5e-4
            The error tolerance of PME (OpenMM's default).
        hydrogen_mass : float or openmm.unit.Quantity, optional, default=None
            Repartition the mass of hydrogens to this value, in amu if a number.
        force_fields : sequence of str, optional, default=None
            OpenMM force field XML files, for a PDB or PDBx topology.
        parameter_files : sequence of str, optional, default=None
            CHARMM parameter files, for a ``.psf`` topology.
        include_dir : str, optional, default=None
            The include directory of a GROMACS topology.
        platform : str, optional, default=None
            The OpenMM platform. By default the fastest one.
        integrator : openmm.Integrator, optional, default=None
            The integrator. By default a LangevinMiddleIntegrator with ``temperature``,
            ``friction`` and ``timestep``.
        remove_constraints : bool, optional, default=True
            Remove the constraints of the alchemical atoms.
        keep_tmp_files : bool, optional, default=True
            Keep the work directory.
        modifications_kwargs : dict, optional, default=None
            The options of the modifications.
        work_dir : str, optional, default=None
            The directory for the files of the strategy.
        work_dir_name : str, optional, default=None
            Without ``work_dir``, the path of the directory fes-ml makes for these files, such as
            ``run_state_3_setup`` (``FES`` gives one for each state). By default a new
            ``tmp_fes_ml_<strategy>_*`` directory in the current directory.
        *args : Any
            Not used.
        **kwargs : Any
            Not used.

        Returns
        -------
        AlchemicalState
            The alchemical state.
        """
        self._report_dict(self._settings(locals()), dict_name="OpenMM creation settings")
        if nonbonded_method not in NONBONDED_METHODS:
            raise ValueError(f"nonbonded_method {nonbonded_method!r}: use one of {list(NONBONDED_METHODS)}.")
        if constraints not in CONSTRAINTS:
            raise ValueError(f"constraints {constraints!r}: use one of {list(CONSTRAINTS)}.")
        temperature = _quantity(temperature, _unit.kelvin)

        make_system, topology, positions = read_files(topology_file, coordinates_file, force_fields, parameter_files, include_dir)
        options: Dict[str, Any] = {
            "nonbondedMethod": NONBONDED_METHODS[nonbonded_method],
            "constraints": CONSTRAINTS[constraints],
            "rigidWater": constraints != "none",
        }
        if nonbonded_method != "none":
            options["nonbondedCutoff"] = _quantity(cutoff, _unit.nanometer)
        if nonbonded_method == "pme":
            options["ewaldErrorTolerance"] = ewald_error_tolerance
        if hydrogen_mass is not None:
            options["hydrogenMass"] = _quantity(hydrogen_mass, _unit.amu)
        system = make_system(**options)
        for force in system.getForces():
            if isinstance(force, _mm.NonbondedForce):
                force.setUseDispersionCorrection(bool(dispersion_correction) and nonbonded_method != "none")
        logger.debug(f"Read {topology_file}: {system.getNumParticles()} particles, options {options}")

        if pressure is not None and system.usesPeriodicBoundaryConditions():
            system.addForce(_mm.MonteCarloBarostat(_quantity(pressure, _unit.bar), temperature))

        work_dir, created_work_dir = self._make_work_dir(work_dir, self._TMP_PREFIX, work_dir_name)
        self._report_system_energy(system, positions)

        base = BaseSystem(
            system=system,
            topology=topology,
            positions=positions,
            integrator=_mm.LangevinMiddleIntegrator(
                temperature, _quantity(friction, 1 / _unit.picosecond), _quantity(timestep, _unit.picosecond)
            ),
            alchemical_atoms=alchemical_atoms,
            work_dir=work_dir,
            created_work_dir=created_work_dir,
            platform=None if platform is None else openmm_platform(platform),
            set_velocities=True,
            velocities_temperature=temperature.value_in_unit(_unit.kelvin),
        )
        return self._finish_state(base, lambda_schedule, modifications_kwargs, remove_constraints, integrator, keep_tmp_files)


__all__: List[str] = ["OpenMMCreationStrategy", "read_files", "read_topology"]
