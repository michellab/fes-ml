"""Checkpoints, provenance and the output files of the windows."""

import logging
import os
from contextlib import contextmanager
from typing import Any, Dict, Iterator, List, Optional

import numpy as np
import openmm.unit as _unit

from ..alchemical import AlchemicalState
from ..io import output, provenance
from ..io.checkpoint import Checkpoint, box_to_nm, box_vectors, positions_to_nm
from .base import Reporters, _NoWindowFile
from .states import StatesMixin

logger = logging.getLogger("fes_ml.fes")


class CheckpointMixin(StatesMixin):
    """Checkpoints, provenance and the output files of the windows."""

    def __getstate__(self) -> Dict[str, Any]:
        """Get the state of the object."""
        return {key: value for key, value in self.__dict__.items() if key not in self.__non_serializables__}

    def __setstate__(self, state: Dict[str, Any]) -> None:
        """Set the state of the object (used when an ``FES`` object itself is unpickled)."""
        self.alchemical_states = []  # not pickled: see __getstate__
        self.__dict__.update(state)

    def _checkpoint(self) -> Checkpoint:
        """
        Return the state of the run as plain data.

        Returns
        -------
        Checkpoint
            The progress, samples, last configuration and creation arguments of the run.
        """
        return Checkpoint(
            iteration=self._iter,
            window=self._alc_id,
            u_kl=self._U_kl,
            u_kln=self._U_kln,
            positions_nm=positions_to_nm(self._positions),
            box_nm=box_to_nm(self._pbc),
            lambda_schedule=self._lambda_schedule,
            alchemical_atoms=self._alchemical_atoms,
            modifications_kwargs=self._modifications_kwargs,
            strategy_name=self._strategy_name,
            create_kwargs=self._create_alchemical_states_kwargs,
            output_prefix=self.output_prefix,
            checkpoint_frequency=self.checkpoint_frequency,
            provenance=self._provenance,
            replica_positions_nm=None if self._configurations is None else np.array([c[0] for c in self._configurations]),
            replica_velocities=None if self._configurations is None else np.array([c[1] for c in self._configurations]),
            replica_box_nm=None if self._configurations is None else np.array([c[2] for c in self._configurations]),
            replicas=self._replicas,
            exchange_attempts=self._exchange_attempts,
            exchange_accepted=self._exchange_accepted,
            exchange_rng=None if self._exchange_rng is None else dict(self._exchange_rng.bit_generator.state),
            openmm_state=self._openmm_state,
        )

    def _apply_checkpoint(self, checkpoint: Checkpoint) -> None:
        """
        Restore the state of the run from a checkpoint.

        The output prefix and the checkpoint frequency are not restored: the values given to this
        run apply, so a moved output directory or a new frequency takes effect.

        Parameters
        ----------
        checkpoint : Checkpoint
            The checkpoint to restore.
        """
        self._iter = checkpoint.iteration or 0
        self._alc_id = checkpoint.window or 0
        self._U_kl = checkpoint.u_kl
        self._U_kln = checkpoint.u_kln
        self._positions = checkpoint.positions_nm
        self._pbc = None if checkpoint.box_nm is None else box_vectors(checkpoint.box_nm)
        self._lambda_schedule = checkpoint.lambda_schedule
        self._alchemical_atoms = checkpoint.alchemical_atoms
        self._modifications_kwargs = checkpoint.modifications_kwargs
        self._strategy_name = checkpoint.strategy_name
        self._create_alchemical_states_kwargs = checkpoint.create_kwargs
        self._provenance = list(checkpoint.provenance or [])
        self._configurations = None
        if checkpoint.replica_positions_nm is not None:
            assert checkpoint.replica_velocities is not None and checkpoint.replica_box_nm is not None
            self._configurations = list(zip(checkpoint.replica_positions_nm, checkpoint.replica_velocities, checkpoint.replica_box_nm))
        self._replicas = checkpoint.replicas
        self._exchange_attempts = checkpoint.exchange_attempts
        self._exchange_accepted = checkpoint.exchange_accepted
        self._openmm_state = checkpoint.openmm_state
        self._exchange_rng = None
        if checkpoint.exchange_rng is not None:
            self._exchange_rng = np.random.default_rng()
            self._exchange_rng.bit_generator.state = checkpoint.exchange_rng

    def _load_state(self, recreate_alchemical_states: bool) -> None:
        """
        Reload the state of the run from the checkpoint file.

        Parameters
        ----------
        recreate_alchemical_states : bool
            Create the alchemical states again from the arguments in the checkpoint.
        """
        logger.info(f"Simulation will restart from {self.checkpoint_file}")
        self._apply_checkpoint(Checkpoint.load(self.checkpoint_file))
        if recreate_alchemical_states:
            self._recreate_alchemical_states()

    @property
    def provenance_file(self) -> str:
        """The JSON file with the provenance records of the run."""
        return f"{self.output_prefix}_provenance.json"

    @property
    def provenance(self) -> List[Dict[str, Any]]:
        """The provenance records of the run: one for each start or restart of a window."""
        return self._provenance

    def _record_provenance(self, alchemical_state: AlchemicalState, window: Optional[int], **run: Any) -> None:
        """
        Add a provenance record for a window that starts, and warn if the setup changed.

        The records are written to :attr:`provenance_file`.

        Parameters
        ----------
        alchemical_state : AlchemicalState
            The state of the window.
        window : int or None
            The index of the window.
        **run : Any
            The settings of the run, such as the number of iterations, stored in the record.
        """
        settings = {
            "window": window,
            "run": run,
            "lambda_schedule": self._lambda_schedule,
            "alchemical_atoms": self._alchemical_atoms,
            "modifications_kwargs": self._modifications_kwargs,
            "strategy_name": self._strategy_name,
            "create_kwargs": self._create_alchemical_states_kwargs,
        }
        record = provenance.collect([alchemical_state], settings)
        if self.provenance:
            # The first record of this window, if there is one, so that its System is compared too
            first = next((r for r in self.provenance if r.get("settings", {}).get("window") == window), self.provenance[0])
            changed = provenance.differences(first, record)
            hamiltonian = sorted(set(changed) & {"system", *provenance.HAMILTONIAN_SETTINGS})
            if hamiltonian:
                raise ValueError(
                    f"The {', '.join(hamiltonian)} of this run differ from the first record in {self.provenance_file}: "
                    "the samples would mix two Hamiltonians. Use a new output directory, or start again without restart."
                )
            if changed:
                logger.warning(f"The setup of this run differs from its first record in {self.provenance_file}: {changed}")
        self._provenance = [*self.provenance, record]
        provenance.write(self._provenance, self.provenance_file)

    def _window_writer(self, window: Optional[int], kT: _unit.Quantity, samples: Optional[List[List[float]]] = None) -> Any:
        """
        Return the writer of the output file of ``window``, or one that writes nothing.

        On a restart, the file continues after the samples in the checkpoint.

        Parameters
        ----------
        window : int or None
            The index of the window. None writes nothing.
        kT : openmm.unit.Quantity
            The molar thermal energy of the window, for the temperature in the file.
        samples : list of list of float, optional
            The samples of the window in the checkpoint, in every state. The default is ``_U_kl``.

        Returns
        -------
        Any
            A WindowWriter, or a ``_NoWindowFile`` if no window file is written.
        """
        if not self.write_window_files or window is None:
            return _NoWindowFile()
        path = output.window_file(self.output_prefix, window)
        temperature = (kT / (_unit.AVOGADRO_CONSTANT_NA * _unit.BOLTZMANN_CONSTANT_kB)).value_in_unit(_unit.kelvin)
        samples = (self._U_kl or []) if samples is None else samples
        done = len(samples[0]) if samples else 0  # samples in the checkpoint
        labels = [str(state) for state in self.alchemical_states]
        resume = done > 0 and os.path.exists(path)
        writer = output.WindowWriter(path, window, temperature, labels, self._lambda_schedule, keep_samples=done if resume else None)
        if done and not resume:
            # A checkpoint from a run without a window file: write its samples first
            for sample in zip(*samples):
                writer.add_sample(sample)
        for record in self.provenance if not resume else self.provenance[-1:]:
            if record.get("settings", {}).get("window") == window:
                writer.add_provenance(record)
        return writer

    def _save_state(self) -> None:
        """Save the state of the run to the checkpoint file."""
        self._checkpoint().save(self.checkpoint_file)
        logger.info(f"Saved state to {self.checkpoint_file}")

    @contextmanager
    def _reporters_attached(self, alchemical_state: AlchemicalState, reporters: Reporters) -> Iterator[None]:
        """
        Attach the reporters of a window to its Simulation, and remove them afterwards.

        Parameters
        ----------
        alchemical_state : AlchemicalState
            The state of the window.
        reporters : list or callable or None
            The reporters, or a function of the window index that gives them.

        Yields
        ------
        None
            While the reporters are attached.

        Raises
        ------
        ValueError
            If ``reporters`` is a function and the state is not in ``alchemical_states``.
        """
        if callable(reporters):
            window = next((i for i, alc in enumerate(self.alchemical_states or []) if alc is alchemical_state), None)
            if window is None:
                raise ValueError("A reporters function needs a state from fes.alchemical_states.")
            attached = list(reporters(window))
        else:
            attached = list(reporters or [])
        simulation_reporters = alchemical_state.simulation.reporters
        simulation_reporters.extend(attached)
        try:
            yield
        finally:
            # Other windows, and windows that share this Simulation, must not get these reporters
            for reporter in attached:
                if reporter in simulation_reporters:
                    simulation_reporters.remove(reporter)
