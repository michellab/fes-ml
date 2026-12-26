"""OpenFF alchemical state creation strategy."""

import logging
import os as _os
import re as _re
from copy import deepcopy as _deepcopy
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

import numpy as _np
import openmm as _mm
import openmm.app as _app
import openmm.unit as _unit
from openff.interchange.components import _packmol  # pack_box and UNIT_CUBE are only in this private module
from openff.interchange.components.mdconfig import MDConfig as _MDConfig
from openff.interchange.exceptions import UnsupportedExportError as _UnsupportedExportError
from openff.toolkit import Molecule as _Molecule, Topology as _Topology
from openff.toolkit.typing.engines.smirnoff import ForceField as _ForceField
from openff.units import unit as _offunit

from ...utils import in_unit
from ..alchemical_state import AlchemicalState
from ..groups import AlchemicalAtoms
from .base_strategy import AlchemicalStateCreationStrategy, BaseSystem

logger = logging.getLogger(__name__)


class OpenFFCreationStrategy(AlchemicalStateCreationStrategy):
    """Strategy for creating alchemical states using OpenFF."""

    _TMP_PREFIX = "tmp_fes_ml_openff_"

    _MDCONFIG_DICT = {
        "periodic": True,
        "constraints": "h-bonds",
        "vdw_method": "cutoff",
        "vdw_cutoff": _offunit.Quantity(12.0, "angstrom"),
        "mixing_rule": "lorentz-berthelot",
        "switching_function": True,
        "switching_distance": _offunit.Quantity(11.0, "angstrom"),
        "coul_method": "pme",
        "coul_cutoff": _offunit.Quantity(12.0, "angstrom"),
    }

    _MDCONFIG_DICT_VACUUM = {
        "periodic": False,
        "constraints": "h-bonds",
        "vdw_method": "no-cutoff",
        "mixing_rule": "lorentz-berthelot",
        "switching_function": True,
        "coul_method": "no-cutoff",
    }

    _PACKMOL_KWARGS = {
        "box_shape": _packmol.UNIT_CUBE,
        "target_density": 1.0 * _offunit.gram / _offunit.milliliter,
    }

    _N_MOLECULES = {
        "ligand": 1,
        "solvent": 1000,
    }

    _DEFAULT_FORCEFIELDS = ["openff_unconstrained-2.0.0.offxml", "tip3p.offxml"]

    @staticmethod
    def is_mapped_smiles(smiles: str) -> bool:
        """
        Check if the given SMILES string is a mapped SMILES.

        Parameters
        ----------
        smiles
            The smiles to check.

        Returns
        -------
        bool
            Whether the smiles is mapped or not.
        """
        # Regular expression to find atom mapping numbers (e.g., :1, :2, etc.)
        pattern = _re.compile(r":[0-9]+")

        # Search for the pattern in the SMILES string
        return bool(pattern.search(smiles))

    @staticmethod
    def _apply_hmr(interchange: Any, system: _mm.System, hydrogen_mass: _unit.Quantity) -> _mm.System:
        """
        Apply hydrogen mass repartitioning to the system.

        Parameters
        ----------
        interchange : openff.interchange.Interchange
            The Interchange object.
        system : openmm.System
            The OpenMM System.
        hydrogen_mass : openmm.unit.Quantity
            The mass of the hydrogen atom.

        Returns
        -------
        openmm.System
            The OpenMM System.

        Notes
        -----
        This method assumes that the water molecule is rigid and that the virtual sites are not involved in the HMR.
        Code adapted from https://github.com/openforcefield/openff-interchange/blob/426e3ebc630604b2f15fab014410fac0e48aa514/openff/interchange/interop/openmm/__init__.py#L173-L226.
        OpenFF Interchange is Copyright (c) 2020 Open Force Field Initiative, under the MIT License.
        """
        logger.warning("Applying hydrogen mass repartitioning on a system with virtual sites!")
        logger.warning("Assuming the water molecule is rigid.")
        water = _Molecule.from_smiles("O")

        is_water_cache: Dict[int, bool] = {}

        def _is_water(molecule: _Molecule) -> bool:
            """
            Return True if ``molecule`` is water. The result is cached for each molecule.

            Parameters
            ----------
            molecule : openff.toolkit.Molecule
                The molecule to check.

            Returns
            -------
            bool
                True if the molecule is isomorphic with water.
            """
            # One isomorphism check per molecule, not per bond
            key = id(molecule)
            if key not in is_water_cache:
                is_water_cache[key] = molecule.is_isomorphic_with(water)
            return is_water_cache[key]

        for bond in interchange.topology.bonds:
            heavy_atom, hydrogen_atom = bond.atoms
            if heavy_atom.atomic_number == 1:
                heavy_atom, hydrogen_atom = hydrogen_atom, heavy_atom
            if (hydrogen_atom.atomic_number == 1) and (heavy_atom.atomic_number != 1) and not (_is_water(hydrogen_atom.molecule)):
                hydrogen_index = interchange.topology.atom_index(hydrogen_atom)
                heavy_index = interchange.topology.atom_index(heavy_atom)

                mass_to_transfer = hydrogen_mass - system.getParticleMass(hydrogen_index)

                system.setParticleMass(
                    hydrogen_index,
                    hydrogen_mass,
                )

                system.setParticleMass(
                    heavy_index,
                    system.getParticleMass(heavy_index) - mass_to_transfer,
                )

        return system

    @staticmethod
    def _create_integrator(
        temperature: Union[float, _unit.Quantity],
        friction: Union[float, _unit.Quantity],
        timestep: Union[float, _unit.Quantity],
    ) -> _mm.Integrator:
        """
        Create the default integrator: a LangevinMiddleIntegrator.

        Parameters
        ----------
        temperature : float or openmm.unit.Quantity
            The temperature, in K if a number.
        friction : float or openmm.unit.Quantity
            The friction coefficient, in 1/ps if a number.
        timestep : float or openmm.unit.Quantity
            The time step, in ps if a number.

        Returns
        -------
        openmm.LangevinMiddleIntegrator
            The integrator.

        Raises
        ------
        ValueError
            If a value is not a number or a Quantity.
        """
        return _mm.LangevinMiddleIntegrator(
            in_unit(temperature, _unit.kelvin, "temperature"),
            in_unit(friction, _unit.picosecond**-1, "friction"),
            in_unit(timestep, _unit.picosecond, "timestep"),
        )

    @staticmethod
    def _xdm_dispersion(interchange: Any) -> _np.ndarray:
        """
        Return the XDM parameters of the ``<XDMDispersion>`` section of a force field, and the wall of ``<XDMWall>``.

        Parameters
        ----------
        interchange : openff.interchange.Interchange
            The Interchange object, with the collection ``XDMDispersion`` of the plugin of the section.

        Returns
        -------
        numpy.ndarray
            The polarizability (bohr^3) and C6 (atomic units) of each atom, shape (2, n_atoms). With an ``<XDMWall>``
            section there is a third row, the amplitude of the ContMie wall; it is NaN for an atom without a match.
        """
        collection = interchange["XDMDispersion"]
        wall = "XDMWall" in interchange.collections
        values = _np.full((3 if wall else 2, interchange.topology.n_atoms), _np.nan)
        for key, potential in collection.key_map.items():
            p = collection.potentials[potential].parameters
            values[:2, key.atom_indices[0]] = p["alpha"].m_as("bohr ** 3"), p["c6"].m_as("hartree * bohr ** 6")
        if wall:
            for key, potential in interchange["XDMWall"].key_map.items():
                values[2, key.atom_indices[0]] = interchange["XDMWall"].potentials[potential].parameters["a"].m
        return values

    @staticmethod
    def _create_ligand_molecule(sdf_file_ligand: Optional[str], smiles_ligand: Optional[str]) -> _Molecule:
        """
        Create a ligand molecule from an SDF file or a SMILES.

        Parameters
        ----------
        sdf_file_ligand : str
            The path to the SDF file containing the ligand.
        smiles_ligand : str
            The SMILES of the ligand.

        Returns
        -------
        _Molecule
            The ligand molecule.
        """
        if sdf_file_ligand is not None:
            ligand = _Molecule.from_file(sdf_file_ligand)
        elif smiles_ligand is not None:
            if OpenFFCreationStrategy.is_mapped_smiles(smiles_ligand):
                ligand = _Molecule.from_mapped_smiles(smiles_ligand)
            else:
                ligand = _Molecule.from_smiles(smiles_ligand)
        else:
            raise ValueError("Give an SDF file or a SMILES for the ligand.")
        return ligand

    @staticmethod
    def _create_solvent_molecule(sdf_file_solvent: Optional[str], smiles_solvent: Optional[str]) -> Union[_Molecule, None]:
        """
        Create a solvent molecule from an SDF file or a SMILES.

        Parameters
        ----------
        sdf_file_solvent : str
            The path to the SDF file containing the solvent.
        smiles_solvent : str
            The SMILES of the solvent.

        Returns
        -------
        _Molecule or None
            The solvent molecule.
        """
        if sdf_file_solvent is not None:
            solvent = _Molecule.from_file(sdf_file_solvent)
        elif smiles_solvent is not None:
            if OpenFFCreationStrategy.is_mapped_smiles(smiles_solvent):
                solvent = _Molecule.from_mapped_smiles(smiles_solvent)
            else:
                solvent = _Molecule.from_smiles(smiles_solvent)
        else:
            solvent = None
            logger.debug("No solvent provided. Assuming the ligand is in vacuum.")

        return solvent

    @staticmethod
    def _solvate(
        molecules: Dict[str, Union[_Molecule, None]],
        packmol_kwargs: Optional[Dict[str, Any]] = None,
    ) -> _Topology:
        """
        Solvate the system using Packmol.

        Parameters
        ----------
        molecules : list of _Molecule
            The list of molecules to solvate.
        packmol_kwargs : dict, optional, default=None
            A dictionary of keyword arguments for the Packmol pack_box function.

        Returns
        -------
        _Topology
            The solvated (or not) topology.
        """
        if molecules["solvent"] is None:
            logger.debug("Not solvating the system.")
            ligand = molecules["ligand"]
            assert ligand is not None, "the ligand is always created"
            topology_off = ligand.to_topology()
        else:
            logger.debug("Solvating the system.")

            mols = [mol for _, mol in molecules.items() if mol is not None]

            if packmol_kwargs is None:
                packmol_kwargs_local = _deepcopy(OpenFFCreationStrategy._PACKMOL_KWARGS)
            else:
                # Update the packmol_kwargs with the default values
                defaults = _deepcopy(OpenFFCreationStrategy._PACKMOL_KWARGS)
                missing_defaults = {k: v for k, v in defaults.items() if k not in packmol_kwargs}
                packmol_kwargs_local = {
                    **packmol_kwargs,
                    **missing_defaults,
                }

            copies_by_name = {**OpenFFCreationStrategy._N_MOLECULES, **packmol_kwargs_local.pop("number_of_copies", {})}
            names = [mol_name for mol_name, mol in molecules.items() if mol is not None]
            number_of_copies = [copies_by_name[mol_name] for mol_name in names]

            if copies_by_name["solvent"] == 1:
                topology_off = _Topology.from_molecules(mols)
            else:
                topology_off = _packmol.pack_box(
                    molecules=mols,
                    number_of_copies=number_of_copies,
                    **packmol_kwargs_local,
                )

        return topology_off

    @staticmethod
    def _get_alchemical_atoms(topology: _app.Topology, alchemical_atoms: Optional[Sequence[int]]) -> List[int]:
        """
        Get the alchemical atoms.

        Parameters
        ----------
        topology : _app.Topology
            The OpenMM topology.
        alchemical_atoms : list of int
            A list of atom indices to be alchemically modified.

        Returns
        -------
        list of int
            The alchemical atoms.
        """
        if alchemical_atoms is None:
            logger.debug("No alchemical atoms provided. Assuming the whole ligand is alchemical.")
            alchemical_atoms = [atom.index for atom in list(topology.chains())[0].atoms()]
            if len(alchemical_atoms) > 100:
                logger.warning(f"The size of the alchemical region is {len(alchemical_atoms)}. This seems like too much.")

        else:
            if not isinstance(alchemical_atoms, (list, tuple)):
                raise TypeError("alchemical_atoms must be a list of int.")
            alchemical_atoms = list(alchemical_atoms)
        logger.debug(f"Alchemical atoms: {alchemical_atoms}")
        return alchemical_atoms

    @staticmethod
    def _create_barostat(
        pressure: Union[float, _unit.Quantity, None],
        temperature: Union[float, _unit.Quantity],
        frequency: int = 25,
    ) -> Union[_mm.MonteCarloBarostat, None]:
        """
        Create a Monte Carlo Barostat.

        Parameters
        ----------
        pressure : float or _unit.Quantity or None
            The pressure in bar.
        temperature : float or _unit.Quantity
            The temperature in Kelvin.
        frequency : int, optional, default=25
            The frequency at which MC pressure changes should be attempted (in time steps).

        Returns
        -------
        _mm.MonteCarloBarostat or None
            The Monte Carlo Barostat.
        """
        if pressure is None:
            return None
        return _mm.MonteCarloBarostat(in_unit(pressure, _unit.bar, "pressure"), in_unit(temperature, _unit.kelvin, "temperature"), frequency)

    def create_alchemical_state(
        self,
        alchemical_atoms: Optional[AlchemicalAtoms],
        lambda_schedule: Dict[str, Union[float, int]],
        sdf_file_ligand: Optional[str] = None,
        sdf_file_solvent: Optional[str] = None,
        smiles_ligand: Optional[str] = None,
        smiles_solvent: Optional[str] = None,
        temperature: Union[float, _unit.Quantity] = 298.15 * _unit.kelvin,
        pressure: Union[float, _unit.Quantity, None] = 1.0 * _unit.atmosphere,
        mdconfig_dict: Optional[Dict[str, Any]] = None,
        packmol_kwargs: Optional[Dict[str, Any]] = None,
        hydrogen_mass: Optional[Union[float, _unit.Quantity]] = 1.007947 * _unit.amu,
        forcefields: Optional[List[str]] = None,
        remove_constraints: bool = True,
        integrator: Optional[Any] = None,
        friction: Union[float, _unit.Quantity] = 1.0 / _unit.picosecond,
        timestep: Union[float, _unit.Quantity] = 1.0 * _unit.femtosecond,
        topology_pdb: Optional[str] = None,
        write_pdb: bool = True,
        write_system_xml: bool = True,
        partial_charges_method: str = "am1bcc",
        keep_tmp_files: bool = True,
        modifications_kwargs: Optional[Dict[str, Dict[str, Any]]] = None,
        work_dir: Optional[str] = None,
        work_dir_name: Optional[str] = None,
        *args: Any,
        **kwargs: Any,
    ) -> AlchemicalState:
        """
        Create an alchemical state for the given λ values, with a System built by OpenFF Interchange.

        Parameters
        ----------
        alchemical_atoms : list of int or dict of str to list of int
            Atom indices to be alchemically modified, or a dictionary mapping alchemical
            group names (the ``group`` in ``"Name:group"`` schedule keys) to atom indices.
        lambda_schedule : dict
            A dictionary mapping the name of the alchemical modification to the λ value.
        sdf_file_ligand : str, optional, default=None
            The path to the SDF file containing the ligand.
        sdf_file_solvent : str, optional, default=None
            The path to the SDF file containing a solvent molecule.
        smiles_ligand : str, optional, default=None
            The SMILES of the ligand (used if ``sdf_file_ligand`` is not given).
        smiles_solvent : str, optional
            The SMILES of the solvent. If None, the ligand is assumed to be in vacuum.
            For water use ``"[H:2][O:1][H:3]"``.
        temperature : float or _unit.Quantity, optional, default=298.15
            The temperature in Kelvin.
        mdconfig_dict
            A dictionary of keyword arguments for the MDConfig object.
            See: https://docs.openforcefield.org/projects/interchange/en/stable/_autosummary/openff.interchange.components.mdconfig.MDConfig.html#openff.interchange.components.mdconfig.MDConfig
        packmol_kwargs : dict, optional, default=None
            A dictionary of keyword arguments for the Packmol pack_box function.
            The list of molecules is already passed and should not be provided.
            An attempt is made to infer the number of molecules from the number of copies if not provided.
            See the OpenFF section of docs/guide/strategies.md.
        hydrogen_mass : float or _unit.Quantity, optional, default=1.007947 amu
            The mass of the hydrogen atoms, in amu if a number. Heavier hydrogens take the extra mass
            from the atoms they are bonded to. None leaves the masses unchanged.
        forcefields : list of str, optional, default=None
            The list of forcefields to use. If None, those in _DEFAULT_FORCEFIELDS are used.
        remove_constraints : bool, optional, default=True
            Whether to remove constraints involving the alchemical atoms.
        pressure : float or _unit.Quantity or None, optional, default=1 atm
            The pressure, in atm if a number. If None, no Monte Carlo barostat is added.
        integrator : Any, optional, default=None
            The OpenMM integrator to use. If None, the default is a LangevinMiddle integrator with a 1 fs
            timestep and a 298.15 K temperature (if temperature is not None). Otherwise, a Verlet integrator
            with the provided timestep is used.
        friction : float or _unit.Quantity, optional, default=1.0 / _unit.picosecond
            The friction coefficient in 1/ps. Only necessary for Langevin-type integrators.
        timestep : float or _unit.Quantity, optional, default=1.0 * _unit.femtosecond
            The timestep in ps of the integrator.
        topology_pdb : str, optional, default=None
            The path to the PDB file containing the topology.
            If not None, the topology is created from this file, which is assumed to contain all the molecules.
        write_pdb : bool, optional, default=True
            Save coordinates and topology to a PDB file.
        write_system_xml : bool, optional, default=True
            Save the OpenMM system to an XML file.
        partial_charges_method : str, optional, default="am1bcc"
            The method to use for assigning partial charges to the ligand.
            See: https://docs.openforcefield.org/projects/toolkit/en/latest/api/generated/openff.toolkit.topology.Molecule.html#openff.toolkit.topology.Molecule.assign_partial_charges
        keep_tmp_files : bool, optional, default=True
            Whether to keep the files written by the strategy. A ``work_dir`` given by the caller is never deleted.
        modifications_kwargs : dict
            A dictionary of keyword arguments for the modifications.
        work_dir : str, optional, default=None
            Directory for the files written by the strategy. By default a new ``tmp_fes_ml_openff_*``
            directory in the current directory, unique to this state.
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
        logger.debug("")
        logger.debug("=" * 100)

        if mdconfig_dict is None:
            mdconfig_dict = self._MDCONFIG_DICT if sdf_file_solvent or smiles_solvent else self._MDCONFIG_DICT_VACUUM
        mdconfig_dict = _deepcopy(mdconfig_dict)

        self._report_dict(self._settings(locals()), dict_name="OpenFF creation settings")

        # Directory for the files written here, unique to this state unless given
        work_dir, created_work_dir = self._make_work_dir(work_dir, self._TMP_PREFIX, work_dir_name)

        molecules: Dict[str, Union[_Molecule, None]] = {}

        molecules["ligand"] = self._create_ligand_molecule(sdf_file_ligand, smiles_ligand)
        molecules["solvent"] = self._create_solvent_molecule(sdf_file_solvent, smiles_solvent)

        # Generate conformers for the ligand and assign partial charges
        if molecules["ligand"] is not None:
            if sdf_file_ligand is None:
                # Only generate conformers if no SDF file is provided
                # Otherwise, the geometry is taken from the SDF file
                logger.debug("Generating conformers for the ligand.")
                molecules["ligand"].generate_conformers()
            else:
                logger.debug(f"Using provided ligand geometry from {sdf_file_ligand}")
            molecules["ligand"].assign_partial_charges(partial_charges_method)

        if topology_pdb:
            logger.debug("Creating topology from PDB file.")
            mols = [mol for _, mol in molecules.items() if mol is not None]
            topology_off = _Topology.from_pdb(topology_pdb, unique_molecules=mols)
        else:
            # Solvate the system
            topology_off = self._solvate(molecules, packmol_kwargs)

        topology = topology_off.to_openmm()

        ffs = forcefields or self._DEFAULT_FORCEFIELDS
        # Use the ligand charges assigned above; without this the force field assigns its own
        charged = [molecules["ligand"]] if molecules["ligand"] is not None and molecules["ligand"].partial_charges is not None else None
        interchange = _ForceField(*ffs, load_plugins=True).create_interchange(topology_off, charge_from_molecules=charged)

        # Apply the MDConfig settings to the Interchange object
        mdconfig = _MDConfig()
        for key, value in mdconfig_dict.items():
            setattr(mdconfig, key, value)
        mdconfig.apply(interchange)

        self._report_dict(
            {attr: getattr(mdconfig, attr) for attr in vars(mdconfig)},
            dict_name="MDConfig settings",
        )

        hmr = None if hydrogen_mass is None else in_unit(hydrogen_mass, _unit.amu, "hydrogen mass")  # None: masses unchanged

        # Create the simulation from the Interchange object
        export_kwargs = {"combine_nonbonded_forces": True, "add_constrained_forces": True}
        try:
            system = interchange.to_openmm_system(**export_kwargs, **({} if hmr is None else {"hydrogen_mass": hmr}))
        except _UnsupportedExportError as e:
            logger.warning("The OpenFF Interchange object cannot apply HMR on models with virtual sites.")
            logger.warning(f"OpenFF error: {e}")

            system = interchange.to_openmm_system(**export_kwargs)
            # Apply HMR (pass the converted mass, as a Quantity)
            if hmr is not None:
                system = self._apply_hmr(interchange, system, hmr * _unit.amu)

        # Create barostat (only if system is periodic: a packmol box with a non-periodic MDConfig is not)
        barostat = self._create_barostat(pressure, temperature) if system.usesPeriodicBoundaryConditions() else None
        if barostat is not None:
            system.addForce(barostat)

        # Infer the alchemical atoms if not provided; a dict gives several alchemical groups
        alchemical_groups: AlchemicalAtoms
        if isinstance(alchemical_atoms, Mapping):
            alchemical_groups = alchemical_atoms
        else:
            alchemical_groups = self._get_alchemical_atoms(topology, alchemical_atoms)

        # Report the energy decomposition before applying the alchemical modifications
        positions = interchange.get_positions(include_virtual_sites=True).to_openmm()
        self._report_system_energy(system, positions)

        inputs: Dict[str, Any] = {"original_offxml": lambda group, atoms: ffs, "topology_off": lambda group, atoms: topology_off}
        if "XDMDispersion" in interchange.collections:
            # A force field with an <XDMDispersion> section: alpha and C6 of every atom, for EMLEPotential(vdw="contmie")
            dispersion = self._xdm_dispersion(interchange)
            inputs["mm_dispersion"] = lambda group, atoms: dispersion

        def write_files(state: AlchemicalState) -> None:
            """
            Write the PDB file and the System XML file of the state to the work directory, if asked.

            Parameters
            ----------
            state : AlchemicalState
                The new alchemical state.
            """
            if write_pdb:
                topology_off.to_file(
                    _os.path.join(work_dir, "topology.pdb"), interchange.get_positions(include_virtual_sites=False).to_openmm()
                )
            if write_system_xml:
                with open(_os.path.join(work_dir, "system.xml"), "w") as f:
                    f.write(_mm.XmlSerializer.serialize(state.system))

        base = BaseSystem(
            system=system,
            topology=topology,
            positions=positions,
            integrator=self._create_integrator(temperature, friction, timestep) if integrator is None else integrator,
            alchemical_atoms=alchemical_groups,
            work_dir=work_dir,
            created_work_dir=created_work_dir,
            inputs=inputs,
            simulation_topology=interchange.to_openmm_topology(),
            after_state=write_files,
        )
        return self._finish_state(base, lambda_schedule, modifications_kwargs, remove_constraints, integrator, keep_tmp_files)
