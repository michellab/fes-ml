"""
Running and analysing a protocol: :func:`run` and :func:`analyse_protocol`.

Each window runs in ``<output.directory>/window_<k>/``, so windows can run as separate jobs.
Replica exchange and switching run all windows in one job, in the output directory itself. A
protocol with legs runs each leg in ``<output.directory>/<leg>/``.
"""

import json
import logging
import os
from typing import Any, Dict, List, Optional, Sequence

import openmm as _mm
import openmm.unit as _unit

from .models import DIRECTIONS
from .schema import Protocol, ProtocolError

logger = logging.getLogger(__name__)


def run(protocol: Protocol, windows: Optional[Sequence[int]] = None, analyse: bool = True) -> Optional[Any]:
    """
    Run the windows of a protocol.

    Each window runs in ``<output.directory>/window_<k>/``, with its own checkpoint, window output
    file and trajectory, so that windows can also run as separate jobs. The states are created
    once. ``resolved.yaml`` in the output directory records the protocol with every default. With
    the production method ``replica-exchange``, all windows run together in one job instead (see
    ``FES.run_replica_exchange``), and their files are in the output directory.

    With ``sampling.production.method: switching``, the run is one job instead: it equilibrates the
    end states and runs non-equilibrium switches between them (see :func:`_run_switching`).

    Parameters
    ----------
    protocol : Protocol
        The protocol to run.
    windows : list of int, optional
        The windows to run. The default is ``execution.windows``.
    analyse : bool, optional, default=True
        When the window files of all windows exist after the run, compute the free energies with
        MBAR and write ``result.json`` to the output directory.

    Returns
    -------
    MBARResult, LegsResult, NEQResult or None
        The analysis, if it ran. For a protocol with legs, a LegsResult, the first leg minus the
        second, also written to ``result.json`` in the output directory. For a switching run, a
        NEQResult.
    """
    from .. import __version__
    from ..fes import FES

    if protocol.legs:
        results = [run(leg, windows, analyse) for leg in protocol.legs.values()]
        if all(result is not None for result in results):
            return _combine_legs(protocol, results)
        return None

    windows = protocol.windows() if windows is None else list(windows)
    bad = [w for w in windows if not 0 <= w < protocol.n_windows]
    if bad:
        raise ProtocolError(f"Windows {bad} are not in the schedule (0 to {protocol.n_windows - 1}).")
    if protocol.replica_exchange and sorted(windows) != list(range(protocol.n_windows)):
        raise ProtocolError("Replica exchange runs all windows together: do not select windows.")
    switching = protocol.data["sampling"]["production"]["method"] == "switching"
    if switching and sorted(windows) != list(range(protocol.n_windows)):
        raise ProtocolError("The switching method runs all windows in one job: do not select windows.")
    os.makedirs(protocol.output_dir, exist_ok=True)
    resolved = os.path.join(protocol.output_dir, "resolved.yaml")
    with open(resolved, "w") as handle:
        handle.write(f"# Written by fes-ml {__version__} from {protocol.path or 'a protocol'}, with every default.\n")
        handle.write(protocol.to_yaml())

    if protocol.replica_exchange:
        _run_replica_exchange(protocol)
        return analyse_protocol(protocol) if analyse else None
    if switching:
        return _run_switching(protocol, analyse)

    sampling, checkpoint = protocol.data["sampling"], protocol.data["checkpoint"]
    fes = FES(output_prefix=protocol.window_prefix(windows[0]), checkpoint_frequency=checkpoint["every"], restart=False)
    _create_states(fes, protocol)

    for window in windows:
        os.makedirs(protocol.window_dir(window), exist_ok=True)
        if checkpoint["restart"] and _window_complete(protocol, window):
            logger.info(f"Window {window} is complete: not run again")
            continue
        restarted = _select_window(fes, protocol.window_prefix(window), restart=checkpoint["restart"])
        if not restarted:
            _prepare(fes, sampling, window)
        production = sampling["production"]
        fes.run_single_state(
            production["iterations"],
            production["steps_per_iteration"],
            window=window,
            reporters=_trajectory_reporters(protocol, append=restarted),
        )

    # Other jobs may still be running windows: analyse only when every window has all its samples
    if analyse and all(_window_complete(protocol, w) for w in range(protocol.n_windows)):
        return analyse_protocol(protocol)
    return None


def _run_replica_exchange(protocol: Protocol) -> None:
    """
    Run all windows of a protocol together, with replica exchange.

    The checkpoint, the window output files, the provenance and the swap statistics are written in
    the output directory, with the protocol name as prefix. Trajectories go to the window
    directories. A rerun continues from the checkpoint.

    Parameters
    ----------
    protocol : Protocol
        The protocol to run. Its production method is ``replica-exchange``.
    """
    from ..fes import FES

    sampling, checkpoint = protocol.data["sampling"], protocol.data["checkpoint"]
    restart = checkpoint["restart"] and os.path.exists(f"{protocol.prefix}_checkpoint.h5")
    fes = FES(output_prefix=protocol.prefix, checkpoint_frequency=checkpoint["every"], restart=restart)
    restarted = bool(fes._U_kln)
    _create_states(fes, protocol)
    if restarted:
        logger.info(f"Restarting replica exchange from iteration {fes._iter}")
    else:
        _prepare(fes, sampling)
    if protocol.data["output"]["trajectory_every"]:
        for window in range(protocol.n_windows):
            os.makedirs(protocol.window_dir(window), exist_ok=True)
    production = sampling["production"]
    fes.run_replica_exchange(
        production["iterations"],
        production["steps_per_iteration"],
        reporters=_trajectory_reporters(protocol, append=restarted),
        seed=sampling["seed"],
    )


def _create_states(fes: Any, protocol: Protocol) -> None:
    """
    Create the alchemical states of a protocol, with the force groups of its integrator.

    Parameters
    ----------
    fes : FES
        The FES object that runs the protocol.
    protocol : Protocol
        The protocol.
    """
    fes.create_alchemical_states(**protocol.create_kwargs())
    protocol.set_force_groups(fes.alchemical_states)


def _prepare(fes: Any, sampling: Dict[str, Any], window: Optional[int] = None) -> None:
    """
    Minimise, then equilibrate if the protocol asks for it.

    Parameters
    ----------
    fes : FES
        The FES object that runs the protocol.
    sampling : dict
        The ``sampling`` section of the protocol.
    window : int, optional
        The window to prepare. None prepares every window.
    """
    minimisation = sampling["minimisation"]
    tolerance = (
        {} if minimisation["tolerance"] is None else {"tolerance": minimisation["tolerance"] * _unit.kilojoule_per_mole / _unit.nanometer}
    )
    fes.minimize(max_iterations=minimisation["max_iterations"], window=window, **tolerance)
    if sampling["equilibration"]["steps"]:
        fes.equilibrate(sampling["equilibration"]["steps"], window=window)


def _window_complete(protocol: Protocol, window: int) -> bool:
    """
    Return True if the output file of ``window`` has all the samples of the production.

    Parameters
    ----------
    protocol : Protocol
        The protocol.
    window : int
        The index of the window.

    Returns
    -------
    bool
        True if the window file exists and has at least ``sampling.production.iterations`` samples.
        False if another job holds the file open for writing.
    """
    from ..io.output import read_window, window_file

    path = window_file(protocol.window_prefix(window), window)
    if not os.path.exists(path):
        return False
    try:
        samples = read_window(path).u_kn.shape[1]
    except OSError as error:  # another job is writing it, and HDF5 locks the file
        logger.debug(f"Cannot read {path} yet: {error}")
        return False
    return bool(samples >= protocol.data["sampling"]["production"]["iterations"])


def _run_switching(protocol: Protocol, analyse: bool) -> Optional[Any]:
    """
    Run the non-equilibrium switches of a protocol, in one job.

    The end states that start switches are minimised and equilibrated, then
    :meth:`fes_ml.FES.run_switching` runs ``sampling.production.iterations`` switches of
    ``sampling.switching.steps`` steps in each direction, with
    ``sampling.production.steps_per_iteration`` steps of equilibrium dynamics before each. The
    works go to ``<output.directory>/<name>_switching.h5``. With ``checkpoint.restart``, a rerun
    skips a complete run, and adds the missing switches to an incomplete one, after a new
    minimisation and equilibration of the end states.

    Parameters
    ----------
    protocol : Protocol
        The protocol to run.
    analyse : bool
        Compute the free energies and write ``result.json`` to the output directory.

    Returns
    -------
    NEQResult or None
        The analysis, if it ran.
    """
    from ..fes import FES
    from ..io.output import read_switching, switching_file

    sampling = protocol.data["sampling"]
    production, switching = sampling["production"], sampling["switching"]
    directions = DIRECTIONS[switching["directions"]]
    path = switching_file(protocol.prefix)
    done = os.path.exists(path) and protocol.data["checkpoint"]["restart"]
    if done:
        data = read_switching(path)
        done = all(getattr(data, f"{d}_work").size >= production["iterations"] for d in directions)
    if done:
        logger.info(f"{path} is complete: not run again")
    else:
        fes = FES(output_prefix=protocol.prefix, checkpoint_frequency=0, restart=False)
        _create_states(fes, protocol)
        for direction in directions:
            window = 0 if direction == "forward" else protocol.n_windows - 1
            _prepare(fes, sampling, window)
        fes.run_switching(
            production["iterations"],
            switching["steps"],
            production["steps_per_iteration"],
            directions,
            lambda_interval=switching["lambda_interval"],
            resume=protocol.data["checkpoint"]["restart"],
        )
    return analyse_protocol(protocol) if analyse else None


def _select_window(fes: Any, prefix: str, restart: bool) -> bool:
    """
    Point ``fes`` at the files of one window, and load its checkpoint.

    Parameters
    ----------
    fes : FES
        The FES object that runs the windows.
    prefix : str
        The output prefix of the window.
    restart : bool
        Load the checkpoint of the window if it exists.

    Returns
    -------
    bool
        True if the window restarts from a checkpoint with samples.
    """
    fes.output_prefix = prefix
    fes.checkpoint_file = f"{prefix}_checkpoint.h5"
    fes._U_kl, fes._iter, fes._provenance = None, 0, []
    if restart and os.path.exists(fes.checkpoint_file):
        fes._load_state(recreate_alchemical_states=False)
        if fes._U_kl:
            logger.info(f"Restarting {prefix} from iteration {fes._iter}")
            return True
    return False


def _trajectory_reporters(protocol: Protocol, append: bool) -> Any:
    """
    Return a function that makes the trajectory reporters of a window.

    Parameters
    ----------
    protocol : Protocol
        The protocol.
    append : bool
        Append to an existing trajectory file (for a restart).

    Returns
    -------
    Any
        A function that takes a window index and returns a list with one DCDReporter, or None if
        ``output.trajectory_every`` is 0.
    """
    every = protocol.data["output"]["trajectory_every"]
    if not every:
        return None

    def reporters(window: int) -> List[Any]:
        """
        Return the trajectory reporters of one window.

        Parameters
        ----------
        window : int
            The index of the window.

        Returns
        -------
        list of Any
            One DCDReporter that writes ``trajectory.dcd`` in the window directory.
        """
        path = os.path.join(protocol.window_dir(window), "trajectory.dcd")
        return [_mm.app.DCDReporter(path, every, append=append and os.path.exists(path))]

    return reporters


def analyse_protocol(protocol: Protocol) -> Any:
    """
    Compute the free energies of a protocol run with MBAR, and write ``result.json``.

    A switching run gives the free energies from its works instead (:func:`fes_ml.analysis.neq`).

    Parameters
    ----------
    protocol : Protocol
        The protocol whose windows have run.

    Returns
    -------
    MBARResult, LegsResult or NEQResult
        The result of the analysis. For a protocol with legs, a LegsResult: the first leg minus
        the second. For a switching run, a NEQResult.
    """
    from .. import analysis
    from ..io.output import read_switching, switching_file

    if protocol.legs:
        return _combine_legs(protocol, [analyse_protocol(leg) for leg in protocol.legs.values()])
    settings = protocol.data["analysis"]
    if protocol.data["sampling"]["production"]["method"] == "switching":
        data = read_switching(switching_file(protocol.prefix))
        result: Any = analysis.neq(data.forward_work, data.reverse_work, data.temperature_K, data.provenance, data.lambda_schedule)
    else:
        result = analysis.analyse_windows(protocol.window_files(), discard=settings["discard"], decorrelate=settings["decorrelate"])
    _write_result(protocol, result)
    logger.info(f"f(last state) - f(first state) = {result.free_energy():.3f} +- {result.uncertainty():.3f} kJ/mol")
    return result


def _write_result(protocol: Protocol, result: Any) -> None:
    """
    Write the summary of a result to ``result.json`` in the output directory of the protocol.

    Parameters
    ----------
    protocol : Protocol
        The protocol.
    result : MBARResult, LegsResult or NEQResult
        The result.
    """
    os.makedirs(protocol.output_dir, exist_ok=True)
    with open(os.path.join(protocol.output_dir, "result.json"), "w") as handle:
        json.dump(result.summary(), handle, indent=1)


def _combine_legs(protocol: Protocol, results: List[Any]) -> Any:
    """
    Combine the analyses of the legs of a protocol, and write ``result.json``.

    Parameters
    ----------
    protocol : Protocol
        The protocol with legs.
    results : list of MBARResult or NEQResult
        The analysis of each leg, in the order of the legs.

    Returns
    -------
    LegsResult
        The free energy of the first leg minus that of the second.
    """
    from .. import analysis

    combined = analysis.combine_legs(list(protocol.legs), results)
    _write_result(protocol, combined)
    names = " minus ".join(combined.names)
    logger.info(f"{names} = {combined.free_energy_kj_mol:.3f} +- {combined.uncertainty_kj_mol:.3f} kJ/mol")
    return combined
