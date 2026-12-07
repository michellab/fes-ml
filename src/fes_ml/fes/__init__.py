"""
The :class:`FES` class: it creates the alchemical states of each window and samples them.

Its parts are in this package: ``base`` (shared attributes), ``states`` (building the states),
``checkpointing`` (checkpoints, provenance and window files) and ``sampling`` (minimisation,
equilibration, production, replica exchange and switching).
"""

import logging
import os
from typing import Optional

from .base import DEFAULT_STRATEGY, Reporters  # noqa: F401  (part of this module's API)
from .sampling import SamplingMixin

logger = logging.getLogger(__name__)


class FES(SamplingMixin):
    """
    A class to perform free energy calculations.

    Attributes
    ----------
    alchemical_states : list of AlchemicalState
        List of alchemical states.
    output_prefix : str
        Prefix for the output files.
    checkpoint_frequency : int
        Frequency to save the state of the object.
    checkpoint_file : str
        Path to the checkpoint file.
    _iter : int
        Current iteration.
    _alc_id : int
        Current alchemical state id.
    _positions : numpy.ndarray
        Current positions.
    _pbc : tuple of openmm.Vec3
        Current periodic box vectors.
    _U_kl : list of list float
        Potential energies sampled at a single state k and evaluated at all states l.
    _U_kln : list of list of list float
        Potential energies sampled at all states k and evaluated at all states l.
    _configurations : list of tuple of numpy.ndarray
        Replica exchange: the positions (nm), velocities (nm/ps) and box (nm) of each window.
    _replicas : list of int
        Replica exchange: the replica in each window.
    _exchange_attempts : list of int
        Replica exchange: the swaps tried between windows k and k + 1, for each k.
    _exchange_accepted : list of int
        Replica exchange: the swaps accepted between windows k and k + 1, for each k.
    _exchange_rng : numpy.random.Generator
        Replica exchange: the random numbers of the swaps.
    _openmm_state : str
        The Simulation state of the running window at the last checkpoint, as OpenMM XML.
    _create_alchemical_states_kwargs : dict
        Keyword arguments to recreate the alchemical states upon deserialization.
    _lambda_schedule : dict
        Dictionary with the λ values for the alchemical states.
    _alchemical_atoms : list of int
        List of atom indices to be alchemically modified.
    """

    def __init__(
        self,
        output_prefix: str = "fes",
        checkpoint_frequency: int = 10,
        checkpoint_file: Optional[str] = None,
        restart: bool = True,
        recreate_alchemical_states: bool = False,
        write_window_files: bool = True,
    ) -> None:
        """
        Initialize the FES object.

        Parameters
        ----------
        output_prefix : str, optional, default="fes"
            Prefix for the output files.
        checkpoint_frequency : int, optional, default=10
            Save the state of the FES object every ``checkpoint_frequency`` iterations (0: never).
        checkpoint_file : str, optional, default=f"{output_prefix}_checkpoint.h5"
            Path to the checkpoint file.
        restart : bool, optional, default=True
            Whether to restart from the last checkpoint.
        recreate_alchemical_states : bool, optional, default=False
            Whether to recreate the alchemical states upon deserialization.
        write_window_files : bool, optional, default=True
            Write the reduced potentials, the temperature and the provenance of each window to
            ``<output_prefix>_window_<k>.h5`` (see :mod:`fes_ml.io.output`), for
            :mod:`fes_ml.analysis`.
        """
        self.alchemical_states = []
        self.output_prefix = output_prefix
        self.write_window_files = write_window_files
        self.checkpoint_frequency = checkpoint_frequency
        self.checkpoint_file = checkpoint_file or f"{output_prefix}_checkpoint.h5"

        # Checkpoint variables
        self._iter = 0
        self._alc_id = 0
        self._positions = None
        self._pbc = None
        self._U_kl = None
        self._U_kln = None
        self._configurations = None
        self._replicas = None
        self._exchange_attempts = None
        self._exchange_accepted = None
        self._exchange_rng = None
        self._openmm_state = None

        # Variables to recreate the alchemical states
        self._lambda_schedule = None
        self._alchemical_atoms = None
        self._modifications_kwargs = None
        self._strategy_name = DEFAULT_STRATEGY
        self._create_alchemical_states_kwargs = None
        # One record for each start or restart of a window (see fes_ml.io.provenance)
        self._provenance = []

        # Automatically load the state if restart is True
        if os.path.exists(self.checkpoint_file) and restart:
            self._load_state(recreate_alchemical_states=recreate_alchemical_states)
        elif restart:
            logger.info(f"No checkpoint {self.checkpoint_file}: starting from scratch.")
