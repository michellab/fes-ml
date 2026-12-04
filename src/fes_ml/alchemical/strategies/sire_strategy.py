"""Sire alchemical state creation strategy."""

import logging
from copy import deepcopy as _deepcopy
from typing import Any, Dict, List, Optional, Union

import numpy as _np
import openmm as _mm
import openmm.app as _app
import sire as _sr

from ..alchemical_state import AlchemicalState
from ..groups import AlchemicalAtoms, all_alchemical_atoms, normalise_alchemical_groups
from .base_strategy import AlchemicalStateCreationStrategy, BaseSystem

logger = logging.getLogger(__name__)


class SireCreationStrategy(AlchemicalStateCreationStrategy):
    """Strategy for creating alchemical states using Sire."""

    _TMP_PREFIX = "tmp_fes_ml_sire_"

    _DYNAMIC_KWARGS = {
        "timestep": "1fs",
        "constraint": "none",
        "cutoff_type": "pme",
        "cutoff": "9A",
        "integrator": "langevin_middle",
        "temperature": "298.15K",
        "perturbable_constraint": None,
    }

    @staticmethod
    def _use_nonbonded_dispersion_correction(context: _mm.Context, system: _mm.System) -> None:
        """
        Replace Sire's background dispersion correction with the NonbondedForce one.

        Recent Sire releases put the long-range dispersion correction in a ``CustomVolumeForce``
        (``lrc_background / v``) whose value lives in a *context* parameter. A new ``Simulation``
        built from the system would see ``lrc_background = 0`` and lose the correction, and the
        value would not depend on lambda anyway. Instead, remove that force and switch on the
        ``NonbondedForce`` dispersion correction, as older Sire releases did. The modifications
        then make the correction lambda-dependent (LJSoftCore follows the NonbondedForce setting).
        """
        for index in reversed(range(system.getNumForces())):
            force = system.getForce(index)
            if not isinstance(force, _mm.CustomVolumeForce):
                continue
            names = [force.getGlobalParameterName(i) for i in range(force.getNumGlobalParameters())]
            if "lrc_background" not in names:
                continue

            system.removeForce(index)
            if context.getParameter("lrc_background") != 0.0:
                nonbonded = [f for f in system.getForces() if isinstance(f, _mm.NonbondedForce)]
                if len(nonbonded) != 1:
                    raise ValueError(f"Expected one NonbondedForce to carry the dispersion correction, found {len(nonbonded)}")
                nonbonded[0].setUseDispersionCorrection(True)
                logger.info("Moved Sire's background dispersion correction to the NonbondedForce")

    @staticmethod
    def _kelvin(temperature: Any) -> Optional[float]:
        """Temperature in K from Sire's dynamics option (e.g. ``"298.15K"``), or None if it cannot be read."""
        try:
            return float(_sr.u(str(temperature)).to("K"))
        except Exception:
            try:
                return float(str(temperature)[:-1])
            except ValueError:
                return None

    def create_alchemical_state(
        self,
        top_file: str,
        crd_file: str,
        alchemical_atoms: AlchemicalAtoms,
        lambda_schedule: Dict[str, Union[float, int]],
        minimise_iterations: int = 1,
        dynamics_kwargs: Optional[Dict[str, Any]] = None,
        remove_constraints: bool = True,
        integrator: Optional[Any] = None,
        keep_tmp_files: bool = True,
        modifications_kwargs: Optional[Dict[str, Dict[str, Any]]] = None,
        work_dir: Optional[str] = None,
        *args,
        **kwargs,
    ) -> AlchemicalState:
        """
        Create an alchemical state for the given λ values using OpenMM Systems created with Sire.

        Parameters
        ----------
        top_file : str
            Path to the topology file.
        crd_file : str
            Path to the coordinate file.
        alchemical_atoms : list of int or dict of str to list of int
            Atom indices to be alchemically modified, or a dictionary mapping alchemical
            group names (the ``group`` in ``"Name:group"`` schedule keys) to atom indices.
        lambda_schedule : dict
            A dictionary mapping the name of the alchemical modification to the λ value.
        minimise_iterations : int, optional, default=1
            The number of minimisation iterations to perform before creating the alchemical state.
            1 step is enough to bring the geometry to the distances imposed by the restraints.
            If None, no minimisation is performed.
        dynamics_kwargs : dict
            Additional keyword arguments to be passed to sire.mol.Dynamics.
            See https://sire.openbiosim.org/api/mol.html#sire.mol.Dynamics.
        remove_constraints : bool, optional, default=True
            Whether to remove constraints involving the alchemical atoms.
        integrator : Any, optional, default=None
            The OpenMM integrator to use. If None, the integrator is the one used in the dynamics_kwargs, if provided.
            Otherwise, the default is a LangevinMiddle integrator with a 1 fs timestep and a 298.15 K temperature.
        keep_tmp_files : bool, optional, default=True
            Whether to keep the files written by the strategy. A ``work_dir`` given by the caller is never deleted.
        modifications_kwargs : dict
            A dictionary of keyword arguments for the modifications.
        work_dir : str, optional, default=None
            Directory for the files written by the strategy. By default a new ``tmp_fes_ml_sire_*``
            directory in the current directory, unique to this state.

        Returns
        -------
        AlchemicalState
            The alchemical state.
        """
        logger.debug("=" * 100)

        # Generate local copies of the dynamics and EMLE kwargs
        dynamics_kwargs = _deepcopy(self._DYNAMIC_KWARGS) if dynamics_kwargs is None else _deepcopy(dynamics_kwargs)

        passed_args = locals()
        passed_args["dynamics_kwargs"] = dynamics_kwargs

        # Report the creation settings
        self._report_dict(passed_args, dict_name="Sire creation settings")

        work_dir, created_work_dir = self._make_work_dir(work_dir, self._TMP_PREFIX)

        # Load the molecular system.
        mols = _sr.load(top_file, crd_file, show_warnings=True)

        # Alchemical groups (a list of atoms is the default group) and the union of their atoms
        alchemical_groups = normalise_alchemical_groups(alchemical_atoms)
        all_atoms = all_alchemical_atoms(alchemical_groups)

        # Select the alchemical subsystem
        alchemical_subsystem = mols.atoms(all_atoms)

        # Write the alchemical subsystem and full system parm7 to temp files
        alchemical_prm7 = _sr.save(
            alchemical_subsystem,
            directory=work_dir,
            filename="alchemical_subsystem.prm7",
            format=["prm7"],
        )

        parm7 = _sr.save(
            mols,
            directory=work_dir,
            filename="full_system.prm7",
            format=["prm7"],
        )

        # Load the topology of the full system
        topology = _app.AmberPrmtopFile(parm7[0]).topology

        # Create a MM dynamics object
        d = mols.dynamics(**dynamics_kwargs)

        if minimise_iterations:
            d.minimise(minimise_iterations)

        # Get the OpenMM context, system, integrator, and platform
        omm_context = d._d._omm_mols
        omm_system = omm_context._system
        omm_integrator = omm_context.getIntegrator()
        omm_platform = omm_context.getPlatform()

        # Report the energy decomposition before applying the alchemical modifications
        self._report_energy_decomposition(omm_context, omm_system)

        # Recent Sire keeps the dispersion correction in a context parameter, which the new Simulation would lose
        self._use_nonbonded_dispersion_correction(omm_context, omm_system)

        def group_parm7(group: str, atoms: List[int]) -> str:
            if sorted(atoms) == all_atoms:
                return str(alchemical_prm7[0])
            return str(_sr.save(mols.atoms(atoms), directory=work_dir, filename=f"alchemical_subsystem_{group}.prm7", format=["prm7"])[0])

        base = BaseSystem(
            system=omm_system,
            topology=topology,
            positions=omm_context.getState(getPositions=True).getPositions(),
            integrator=omm_integrator,
            alchemical_atoms=alchemical_atoms,
            work_dir=work_dir,
            created_work_dir=created_work_dir,
            inputs={
                "mols": lambda group, atoms: mols,
                "parm7": group_parm7,
                "mm_charges": lambda group, atoms: _np.asarray([atom.charge().value() for atom in mols.atoms(atoms)]),
                "topology": lambda group, atoms: topology,
            },
            platform=omm_platform,
            set_velocities=True,
            velocities_temperature=self._kelvin(dynamics_kwargs.get("temperature")),
        )
        return self._finish_state(base, lambda_schedule, modifications_kwargs, remove_constraints, integrator, keep_tmp_files)
