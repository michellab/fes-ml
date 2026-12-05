"""Run the windows: minimisation, equilibration, production, replica exchange and switching."""

import functools
import json
import logging
import os
from contextlib import ExitStack
from copy import deepcopy as _deepcopy
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
import openmm as _mm
import openmm.unit as _unit

from ..alchemical import AlchemicalState
from ..io import output
from ..io.checkpoint import box_vectors
from ..sampling import replica_exchange
from ..sampling.shared_context import reduced_potentials, thermal_energy
from ..sampling.switching import run_switches, switching_path
from ..utils import is_number
from .base import Reporters, _NoWindowFile
from .checkpointing import CheckpointMixin

logger = logging.getLogger("fes_ml.fes")


class SamplingMixin(CheckpointMixin):
    """Run the windows: minimisation, equilibration, production, replica exchange and switching."""

    def set_velocities(
        self,
        temperature: Union[float, _unit.Quantity],
        window: Optional[int] = None,
        alchemical_state: Optional[AlchemicalState] = None,
    ) -> List[AlchemicalState]:
        """
        Set the velocities of the alchemical states.

        Parameters
        ----------
        temperature : openmm.unit.Quantity or float
            Temperature of the system in Kelvin.
        window : int, optional, default=None
            Window index.
        alchemical_state : AlchemicalState
            Alchemical state to set the velocities.

        Returns
        -------
        list of AlchemicalState
            The alchemical states.
        """
        if isinstance(temperature, _unit.Quantity):
            temperature = temperature.value_in_unit(_unit.kelvin)
        elif not is_number(temperature):
            raise ValueError("Temperature must be a float or a Quantity.")

        if window is None and alchemical_state is None:
            for alc in self.alchemical_states:
                alc.activate()
                alc.context.setVelocitiesToTemperature(temperature)
        else:
            if alchemical_state is None:
                assert window is not None
                alchemical_state = self.alchemical_states[window]

            alchemical_state.activate()
            alchemical_state.context.setVelocitiesToTemperature(temperature)

        return self.alchemical_states

    def _minimize_state(
        self,
        tolerance: _unit.Quantity = 10 * _unit.kilojoules_per_mole / _unit.nanometer,
        max_iterations: int = 0,
        alchemical_state: AlchemicalState = None,
        window: int = None,
        reporter: Any = None,
    ) -> AlchemicalState:
        """
        Run a single minimization.

        Parameters
        ----------
        tolerance : openmm.unit.Quantity
            The energy tolerance to which the system should be minimized.
        max_iterations : int, optional, default=0
            The maximum number of iterations to run the minimization.
        alchemical_state : AlchemicalState
            Alchemical state to minimize.
        window : int, optional, default=None
            Window index, used if ``alchemical_state`` is None.
        reporter: OpenMM Minimization Report, optional, default=None
            A reporter object to report the minimization progress.
            See http://docs.openmm.org/latest/api-python/generated/openmm.openmm.MinimizationReporter.html

        Returns
        -------
        alchemical_state : AlchemicalState
            Alchemical state.
        """
        # Initial checks
        if alchemical_state is None:
            if window is None:  # pragma: no cover  (minimize runs every window when given neither)
                raise ValueError("Either alchemical_state or window must be provided.")
            else:
                alchemical_state = self.alchemical_states[window]

        if not isinstance(alchemical_state, AlchemicalState):
            raise TypeError("alchemical_state must be an AlchemicalState object.")
        alchemical_state.check_integrity()

        logger.info(f"Minimizing {alchemical_state} with tolerance {tolerance} and max_iterations {max_iterations}")
        alchemical_state.activate()
        _mm.LocalEnergyMinimizer.minimize(alchemical_state.context, tolerance, max_iterations, reporter)

        return alchemical_state

    def minimize(
        self,
        tolerance: _unit.Quantity = 10 * _unit.kilojoules_per_mole / _unit.nanometer,
        max_iterations: int = 0,
        reporter: Any = None,
        window: int = None,
        alchemical_state: AlchemicalState = None,
    ) -> List[AlchemicalState]:
        """
        Minimize the energy of the alchemical states.

        Parameters
        ----------
        tolerance : openmm.unit.Quantity
            The energy tolerance to which the system should be minimized.
        max_iterations : int, optional, default=0
            The maximum number of iterations to run the minimization.
        reporter : OpenMM Minimization Report, optional, default=None
            A reporter object to report the minimization progress.
            See http://docs.openmm.org/latest/api-python/generated/openmm.openmm.MinimizationReporter.html
        window : int, optional, default=None
            Window index.
        alchemical_state : AlchemicalState
            Alchemical state to minimize.

        Returns
        -------
        alchemical_states : list of AlchemicalState
            List of alchemical states.
        """
        if window is None and alchemical_state is None:
            # Attempt batch minimization
            if not self.alchemical_states:
                raise RuntimeError("The alchemical states have not been created. Run `create_alchemical_states` first.")
            for alc in self.alchemical_states:
                self._minimize_state(tolerance, max_iterations, alc, reporter=reporter)
        else:
            self._minimize_state(tolerance, max_iterations, alchemical_state, window, reporter)

        return self.alchemical_states

    def _equilibrate_state(
        self,
        nsteps: int,
        alchemical_state: AlchemicalState = None,
        window: int = None,
        reporters: Reporters = None,
    ) -> AlchemicalState:
        """
        Equilibrate a single alchemical state.

        Parameters
        ----------
        nsteps : int
            Number of steps to run the equilibration.
        alchemical_state : AlchemicalState
            Alchemical state to equilibrate.
        window : int
            Window index. alchemical_state takes precedence over window.
        reporters : list of OpenMM reporters, or function, optional, default=None
            Reporters for the simulation. A list goes to every window. A function gets the
            window index and gives the reporters of that window, for example
            ``lambda window: [DCDReporter(f"traj_{window}.dcd", 1000)]``. The reporters are
            removed from the Simulation when the window finishes.

        Returns
        -------
        alchemical_state : AlchemicalState
            Alchemical state.
        """
        if alchemical_state is None:
            if window is None:  # pragma: no cover  (equilibrate runs every window when given neither)
                raise ValueError("Either alchemical_state or window must be provided.")
            else:
                alchemical_state = self.alchemical_states[window]

        if not isinstance(alchemical_state, AlchemicalState):
            raise TypeError("alchemical_state must be an AlchemicalState object.")
        alchemical_state.check_integrity()

        logger.info(f"Equilibrating {alchemical_state}")
        alchemical_state.activate()
        with self._reporters_attached(alchemical_state, reporters):
            alchemical_state.simulation.step(nsteps)

        return alchemical_state

    def equilibrate(
        self,
        nsteps: int,
        alchemical_state: AlchemicalState = None,
        window: int = None,
        reporters: Reporters = None,
    ) -> List[AlchemicalState]:
        """
        Equilibrate batch of alchemical states..

        Parameters
        ----------
        nsteps : int
            Number of steps to run each equilibration.
        window : int, optional, default=None
            Window index.
        alchemical_state : AlchemicalState
            Alchemical state to equilibrate.
        reporters : list of OpenMM reporters, or function, optional, default=None
            Reporters for the simulation. A list goes to every window. A function gets the
            window index and gives the reporters of that window, for example
            ``lambda window: [DCDReporter(f"traj_{window}.dcd", 1000)]``. The reporters are
            removed from the Simulation when the window finishes.

        Returns
        -------
        alchemical_states : list of AlchemicalState
            List of alchemical states.
        """
        if window is None and alchemical_state is None:
            # Attempt batch equilibration
            if not self.alchemical_states:
                raise RuntimeError("The alchemical states have not been created. Run `create_alchemical_states` first.")
            for alc in self.alchemical_states:
                self._equilibrate_state(nsteps, alc, reporters=reporters)
        else:
            self._equilibrate_state(nsteps, alchemical_state, window, reporters=reporters)

        return self.alchemical_states

    def run_single_state(
        self,
        niterations: int,
        nsteps: int,
        alchemical_state: AlchemicalState = None,
        window: int = None,
        reporters: Reporters = None,
    ) -> List[List[float]]:
        """
        Run a simulation for a given alchemical state or window index.

        Parameters
        ----------
        niterations : int
            Number of iterations to run the simulations.
        nsteps : int
            Number of steps per iteration.
        alchemical_state : AlchemicalState
            Alchemical state to run the simulation.
        window : int
            Window index. alchemical_state takes precedence over window.
        reporters : list of OpenMM reporters, or function, optional, default=None
            Reporters for the simulation. A list goes to every window. A function gets the
            window index and gives the reporters of that window, for example
            ``lambda window: [DCDReporter(f"traj_{window}.dcd", 1000)]``. The reporters are
            removed from the Simulation when the window finishes.

        Returns
        -------
        U_kl : list of list float
            Potential energies of the sampled configurations evaluated for the various alchemical states.
        """
        if alchemical_state is None:
            if window is None:
                raise ValueError("Either alchemical_state or window must be provided.")
            else:
                alchemical_state = self.alchemical_states[window]

        # Check the integrity of the alchemical state
        if not isinstance(alchemical_state, AlchemicalState):
            raise TypeError("alchemical_state must be an AlchemicalState object.")
        alchemical_state.check_integrity()
        alchemical_state.activate()

        if not self._U_kl:
            self._iter = 0
            self._U_kl = [[] for _ in range(len(self.alchemical_states))]
        else:
            # We are resuming from a checkpoint, so we need to set the initial state
            alchemical_state.simulation.loadState(f"{self.output_prefix}_openmm.chk")

        logger.info(f"Running production for {alchemical_state} with {niterations} iterations and {nsteps} steps per iteration")
        window = next((i for i, alc in enumerate(self.alchemical_states or []) if alc is alchemical_state), None)
        self._record_provenance(alchemical_state, window, niterations=niterations, nsteps=nsteps, first_iteration=self._iter)

        kT = thermal_energy(alchemical_state)
        writer = self._window_writer(window, kT)

        with self._reporters_attached(alchemical_state, reporters), writer:
            for iteration in range(self._iter, niterations):
                logger.info(f"{alchemical_state} iteration {iteration + 1} / {niterations}")

                alchemical_state.simulation.step(nsteps)
                self._positions = alchemical_state.context.getState(getPositions=True).getPositions()
                self._pbc = alchemical_state.context.getState().getPeriodicBoxVectors()

                # Reduced potential of this configuration in every state
                sample = reduced_potentials(self.alchemical_states, self._positions, self._pbc, kT)
                for alc_id, energy in enumerate(sample):
                    self._U_kl[alc_id].append(energy)
                writer.add_sample(sample)

                # Save the checkpoint
                if self.checkpoint_frequency > 0 and (iteration + 1) % self.checkpoint_frequency == 0:
                    self._iter = iteration + 1
                    self._save_state()
                    alchemical_state.simulation.saveState(f"{self.output_prefix}_openmm.chk")

        tmp_U_kl = _deepcopy(self._U_kl)
        self._U_kl = None

        return tmp_U_kl

    def run_production_batch(self, niterations: int, nsteps: int, reporters: Reporters = None) -> List[List[List[float]]]:
        """
        Run simulations for all alchemical states.

        Parameters
        ----------
        niterations : int
            Number of iterations to run the simulations.
        nsteps : int
            Number of steps per iteration.
        reporters : list of OpenMM reporters, or function, optional, default=None
            Reporters for the simulation. A list goes to every window. A function gets the
            window index and gives the reporters of that window, for example
            ``lambda window: [DCDReporter(f"traj_{window}.dcd", 1000)]``. The reporters are
            removed from the Simulation when the window finishes.

        Returns
        -------
        u_kln : np.ndarray
            Array with the potential energies of the simulations.
        """
        if not self.alchemical_states:
            raise RuntimeError("The alchemical states have not been created. Run `create_alchemical_states` first.")
        if self._configurations is not None:
            raise RuntimeError("The checkpoint is from run_replica_exchange: continue it with run_replica_exchange.")
        # Resume from the last checkpoint
        if not self._U_kln:
            self._alc_id = 0
            self._U_kln = []

        logger.info(f"Starting production run with {self.alchemical_states[self._alc_id]} with id {self._alc_id}")
        for alc_id in range(self._alc_id, len(self.alchemical_states)):
            alc = self.alchemical_states[alc_id]
            self._U_kln.append(self.run_single_state(niterations, nsteps, alc, reporters=reporters))
            self._alc_id = alc_id + 1
            self._iter = 0
            self._save_state()

        return self._U_kln

    @property
    def replica_exchange_file(self) -> str:
        """The JSON file with the swap statistics of :meth:`run_replica_exchange`."""
        return output.replica_exchange_file(self.output_prefix)

    @property
    def acceptance_rates(self) -> List[Optional[float]]:
        """The fraction of the swaps between windows k and k + 1 that were accepted, for each k (None before the first try)."""
        return replica_exchange.acceptance_rates(self._exchange_attempts or [], self._exchange_accepted or [])

    def _write_exchange_statistics(self) -> None:
        """Write the swap statistics of the replica exchange to :attr:`replica_exchange_file`."""
        attempts = self._exchange_attempts or []
        statistics = {
            "iterations": self._iter,
            "pairs": [[k, k + 1] for k in range(len(attempts))],
            "attempts": attempts,
            "accepted": self._exchange_accepted,
            "acceptance_rates": self.acceptance_rates,
            "replicas": self._replicas,
        }
        with open(self.replica_exchange_file, "w") as handle:
            json.dump(statistics, handle, indent=1)

    def run_replica_exchange(
        self, niterations: int, nsteps: int, reporters: Reporters = None, seed: Optional[int] = None
    ) -> List[List[List[float]]]:
        """
        Run all windows together, with swaps of configurations between neighbour windows.

        At each iteration, every window runs ``nsteps`` steps and its configuration is evaluated in
        every state, as in :meth:`run_production_batch`. Then swaps between neighbour windows are
        tried, with Metropolis acceptance on these reduced potentials. A swap exchanges the
        positions, velocities and box of two windows. The samples of a window are always taken at
        the λ of that window, so its output file is analysed as without swaps. The swap statistics
        are in :attr:`acceptance_rates` and in :attr:`replica_exchange_file`.

        Windows that share a Context (``shared_context=True``) and windows with their own Context
        both work. All windows must have the same temperature.

        Parameters
        ----------
        niterations : int
            Number of iterations to run.
        nsteps : int
            Number of steps of each window per iteration.
        reporters : list of OpenMM reporters, or function, optional, default=None
            Reporters for the simulation. A list goes to every window. A function gets the
            window index and gives the reporters of that window. A window's reporters see the
            configurations sampled at that window, from whichever replica.
        seed : int, optional, default=None
            The seed of the random numbers of the swaps. A restart continues the random numbers of
            the checkpoint.

        Returns
        -------
        u_kln : list of list of list float
            ``u_kln[k][l][n]`` is the reduced potential of sample n of window k in state l.

        Raises
        ------
        RuntimeError
            If the states have not been created, or the checkpoint is from :meth:`run_production_batch`.
        ValueError
            If the windows have different temperatures.
        """
        if not self.alchemical_states:
            raise RuntimeError("The alchemical states have not been created. Run `create_alchemical_states` first.")
        states = self.alchemical_states
        kT = thermal_energy(states[0])
        if any(abs(thermal_energy(alc) / kT - 1.0) > 1e-12 for alc in states):
            raise ValueError("Replica exchange needs the same temperature in every window.")

        if not self._U_kln:
            self._iter = 0
            self._U_kln = [[[] for _ in states] for _ in states]
            self._configurations = [replica_exchange.configuration(alc) for alc in states]
            self._replicas = list(range(len(states)))
            self._exchange_attempts = [0] * (len(states) - 1)
            self._exchange_accepted = [0] * (len(states) - 1)
            self._exchange_rng = np.random.default_rng(seed)
        elif self._configurations is None:
            raise RuntimeError("The checkpoint is from run_production_batch: continue it with run_production_batch.")
        configurations = self._configurations

        logger.info(f"Starting replica exchange of {len(states)} windows at iteration {self._iter} of {niterations}")
        attached = [list(reporters(window)) if callable(reporters) else list(reporters or []) for window in range(len(states))]
        with ExitStack() as stack:
            writers = []
            for window, alc in enumerate(states):
                self._record_provenance(alc, window, niterations=niterations, nsteps=nsteps, first_iteration=self._iter, replica_exchange=True)
                writers.append(stack.enter_context(self._window_writer(window, kT, self._U_kln[window])))

            for iteration in range(self._iter, niterations):
                logger.info(f"Replica exchange iteration {iteration + 1} / {niterations}")
                u_kl = []
                for window, alc in enumerate(states):
                    replica_exchange.set_configuration(alc, configurations[window])
                    with self._reporters_attached(alc, attached[window]):
                        alc.simulation.step(nsteps)
                    configurations[window] = replica_exchange.configuration(alc)

                    # Reduced potential of this configuration in every state
                    positions, _, box = configurations[window]
                    sample = reduced_potentials(states, positions, box_vectors(box), kT)
                    for alc_id, energy in enumerate(sample):
                        self._U_kln[window][alc_id].append(energy)
                    writers[window].add_sample(sample)
                    u_kl.append(sample)
                assert self._replicas is not None and self._exchange_rng is not None
                assert self._exchange_attempts is not None and self._exchange_accepted is not None
                replica_exchange.try_swaps(
                    u_kl, iteration, configurations, self._replicas, self._exchange_attempts, self._exchange_accepted, self._exchange_rng
                )

                # Save the checkpoint
                if self.checkpoint_frequency > 0 and (iteration + 1) % self.checkpoint_frequency == 0:
                    self._iter = iteration + 1
                    self._save_state()
                    self._write_exchange_statistics()

        # Each window keeps its configuration, as after run_production_batch
        for alc, configuration in zip(states, configurations):
            replica_exchange.set_configuration(alc, configuration)
        self._iter = max(self._iter, niterations)
        self._save_state()
        self._write_exchange_statistics()
        logger.info(f"Acceptance rates of the swaps between neighbour windows: {self.acceptance_rates}")

        return self._U_kln

    def run_switching(
        self,
        nswitches: int,
        nsteps: int,
        steps_between: int,
        directions: Sequence[str] = ("forward", "reverse"),
        lambda_interval: int = 1,
        resume: bool = False,
    ) -> Dict[str, List[float]]:
        """
        Run non-equilibrium switches between the first and the last window.

        Forward switches start from the equilibrium sampling of the first window and end in the
        last; reverse switches go the other way. Each switch moves the λ global parameters along
        the windows of the schedule over ``nsteps`` steps (see :mod:`fes_ml.sampling.switching`). The
        windows must share one Context (``shared_context=True``), and the two end states should be
        equilibrated first. The works go to ``<output_prefix>_switching.h5`` (see
        :mod:`fes_ml.io.output`); :func:`fes_ml.analysis.neq` gives the free energies.

        Parameters
        ----------
        nswitches : int
            Number of switches in each direction.
        nsteps : int
            Number of steps of each switch.
        steps_between : int
            Number of steps of equilibrium dynamics of the start state before each switch.
        directions : sequence of str, optional, default=("forward", "reverse")
            The directions to run: "forward" (first window to last) and "reverse" (last to first).
        lambda_interval : int, optional, default=1
            The number of steps between changes of the λ parameters during a switch.
        resume : bool, optional, default=False
            If the switching file of a run of the same switches exists, add to it only the
            switches it does not have yet, so that each direction has ``nswitches``. The new
            switches start from the equilibrium sampling of this run.

        Returns
        -------
        dict of str to list of float
            The work of each switch, in kT, for each direction.

        Raises
        ------
        RuntimeError
            If the alchemical states have not been created.
        ValueError
            If a direction or a number of steps is not valid, or the windows do not share one Context.
        """
        if not self.alchemical_states:
            raise RuntimeError("The alchemical states have not been created. Run `create_alchemical_states` first.")
        unknown = sorted(set(directions) - {"forward", "reverse"})
        if unknown or not directions:
            raise ValueError(f"directions must be 'forward', 'reverse' or both, not {list(directions)}.")
        if nswitches < 1 or nsteps < 1 or steps_between < 0 or lambda_interval < 1:
            raise ValueError("nswitches, nsteps and lambda_interval must be 1 or more, and steps_between 0 or more.")
        path = switching_path(self.alchemical_states)
        first, last = self.alchemical_states[0], self.alchemical_states[-1]

        logger.info(f"Running {nswitches} switches of {nsteps} steps in directions {list(directions)}")
        self._record_provenance(
            first,
            None,
            nswitches=nswitches,
            nsteps=nsteps,
            steps_between=steps_between,
            directions=list(directions),
            lambda_interval=lambda_interval,
        )
        kT = thermal_energy(first)
        writer: Any = _NoWindowFile()
        works: Dict[str, List[float]] = {direction: [] for direction in directions}
        if getattr(self, "write_window_files", True):
            temperature = (kT / (_unit.AVOGADRO_CONSTANT_NA * _unit.BOLTZMANN_CONSTANT_kB)).value_in_unit(_unit.kelvin)
            labels = [str(state) for state in self.alchemical_states]
            path_file = output.switching_file(self.output_prefix)
            append = resume and os.path.exists(path_file)
            if append:
                done = output.read_switching(path_file)
                works = {direction: getattr(done, f"{direction}_work").tolist() for direction in directions}
                logger.info(f"Resuming {path_file}: " + ", ".join(f"{len(w)} {d} switches done" for d, w in works.items()))
            writer = output.SwitchingWriter(
                path_file, temperature, labels, nsteps, self._lambda_schedule, lambda_interval=lambda_interval, append=append
            )
            writer.add_provenance(self.provenance[-1])

        with writer:
            for direction in directions:
                missing = nswitches - len(works[direction])
                if missing <= 0:
                    continue
                start, schedule = (first, path) if direction == "forward" else (last, path[::-1])
                works[direction] += run_switches(
                    start,
                    schedule,
                    missing,
                    nsteps,
                    steps_between,
                    kT,
                    record=functools.partial(writer.add_work, direction),
                    lambda_interval=lambda_interval,
                )
        return works
