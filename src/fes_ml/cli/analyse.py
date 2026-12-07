"""
The ``fes-ml-analyse`` command: free energies of window output files, with MBAR.

``fes-ml analyse`` runs it too. With ``--leg NAME FILES`` twice, it analyses two legs and
gives the free energy of the first minus that of the second (:func:`fes_ml.analysis.combine_legs`).
Given a switching output file (``<prefix>_switching.h5``), it gives the free energies from the
works of the switches instead (Jarzynski and BAR).
"""

import argparse
import json
from typing import TYPE_CHECKING, Any, Optional, Sequence, Union

if TYPE_CHECKING:
    from ..analysis import LegsResult, MBARResult, NEQResult


def main(argv: Optional[Sequence[str]] = None) -> int:
    """
    Run the ``fes-ml-analyse`` command.

    Parameters
    ----------
    argv : sequence of str, optional
        The command-line arguments. If None, the arguments of the process are used.

    Returns
    -------
    int
        The exit status, 0.
    """
    from .. import analysis

    description = "Free energy of a fes-ml run: MBAR on window files, or the works of a switching file."
    parser = argparse.ArgumentParser(prog="fes-ml-analyse", description=description)
    parser.add_argument("files", nargs="*", help="window output files (.h5), .npy files of fes-ml 0.3 in window order, or one switching file")
    parser.add_argument("--leg", nargs="+", action="append", metavar=("NAME", "FILES"), help="a leg and its files; give two legs")
    parser.add_argument("--temperature", type=float, help="temperature in K (needed for .npy files)")
    parser.add_argument("--discard", type=int, default=0, help="samples to remove from the start of each window")
    parser.add_argument("--stride", type=int, default=1, help="keep every n-th sample")
    parser.add_argument(
        "--decorrelate",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="detect equilibration and keep uncorrelated samples, as a protocol's analysis does (default: on)",
    )
    parser.add_argument("--allow-mixed", action="store_true", help="use windows that ran with a different setup")
    parser.add_argument("--json", help="write the result to this JSON file")
    args = parser.parse_args(argv)
    if bool(args.files) == bool(args.leg):
        parser.error("give either window files or two --leg options")
    if args.leg and (len(args.leg) != 2 or any(len(leg) < 2 for leg in args.leg)):
        parser.error("give two --leg options, each with a name and window files")

    summary: Any
    if args.leg:
        results = []
        for name, *files in args.leg:
            print(f"== {name}")
            results.append(_analyse_run(files, args))
        legs = analysis.combine_legs([leg[0] for leg in args.leg], results)
        print(f"== {legs.names[0]} minus {legs.names[1]}")
        print_result(legs)
        summary = legs.summary()
    else:
        summary = _analyse_run(args.files, args).summary()
    if args.json:
        with open(args.json, "w") as handle:
            json.dump(summary, handle, indent=1)
    return 0


def _analyse_run(files: Sequence[str], args: argparse.Namespace) -> Any:
    """
    Analyse one run, and print the result: its switching file, or its window files with MBAR.

    Parameters
    ----------
    files : sequence of str
        The window files, or one switching file.
    args : argparse.Namespace
        The parsed arguments of the command.

    Returns
    -------
    MBARResult or NEQResult
        The result.
    """
    if len(files) == 1 and files[0].endswith("_switching.h5"):
        return _analyse_switching(files[0])
    return _analyse(files, args)


def _analyse(files: Sequence[str], args: argparse.Namespace) -> "MBARResult":
    """
    Analyse the window files of one run, and print the result.

    Parameters
    ----------
    files : sequence of str
        The window files.
    args : argparse.Namespace
        The parsed arguments of the command.

    Returns
    -------
    MBARResult
        The MBAR result.
    """
    from .. import analysis
    from ..io.output import read_exchange_statistics

    windows = analysis.load_windows(files, temperature_K=args.temperature, strict=not args.allow_mixed)
    result = analysis.mbar(windows, args.discard, args.stride, args.decorrelate)
    statistics = read_exchange_statistics(files)
    if statistics is not None:
        result.acceptance_rates = statistics["acceptance_rates"]
    overlap = min(result.overlap[i, i + 1] for i in range(windows.n_states - 1)) if windows.n_states > 1 else 1.0
    print(f"{windows.n_states} states at {result.temperature_K:g} K, samples per window: {result.n_samples}")
    print_result(result)
    print(f"Smallest overlap between neighbouring states: {overlap:.3f}")
    if overlap < 0.03:
        print("The overlap is low: add states between the neighbours with low overlap.")
    if result.acceptance_rates is not None:
        rates = ["-" if rate is None else f"{rate:.2f}" for rate in result.acceptance_rates]
        print(f"Accepted swaps between neighbouring windows: {' '.join(rates)}")
        if any(rate is not None and rate < 0.1 for rate in result.acceptance_rates):
            print("Few swaps are accepted between some neighbours: add states between them.")
    return result


def _analyse_switching(path: str) -> "NEQResult":
    """
    Analyse the works of a switching output file, and print the result.

    Parameters
    ----------
    path : str
        The switching output file.

    Returns
    -------
    NEQResult
        The estimates from the works.
    """
    from .. import analysis
    from ..io.output import read_switching

    data = read_switching(path)
    result = analysis.neq(data.forward_work, data.reverse_work, data.temperature_K, data.provenance)
    print(f"{data.forward_work.size} forward and {data.reverse_work.size} reverse switches of {data.nsteps} steps at {data.temperature_K:g} K")
    for name in result.estimates:
        print(f"  {name:18s} {result.free_energy(name):.3f} +- {result.uncertainty(name):.3f} kJ/mol")
    print_result(result)
    return result


def print_result(result: Union["MBARResult", "LegsResult", "NEQResult"]) -> None:
    """
    Print the free energy of the last state relative to the first, in kJ/mol and kcal/mol.

    For a two-leg result, print the free energy of the first leg minus that of the second. For
    the result of switches, print the estimate of its default estimator.

    Parameters
    ----------
    result : MBARResult or LegsResult or NEQResult
        The result.
    """
    from ..analysis import KJ_PER_KCAL, LegsResult, MBARResult, NEQResult

    if isinstance(result, LegsResult):
        value, error = result.free_energy_kj_mol, result.uncertainty_kj_mol
        print(f"{result.names[0]} minus {result.names[1]} = {value:.3f} +- {error:.3f} kJ/mol")
        print(f"{' ' * len(result.names[0] + result.names[1])}        = {value / KJ_PER_KCAL:.3f} +- {error / KJ_PER_KCAL:.3f} kcal/mol")
        return
    print(f"f(last state) - f(first state) = {result.free_energy():.3f} +- {result.uncertainty():.3f} kJ/mol")
    print(f"                               = {result.free_energy(unit='kcal/mol'):.3f} +- {result.uncertainty(unit='kcal/mol'):.3f} kcal/mol")
    if isinstance(result, (MBARResult, NEQResult)) and result.standard_state_correction:
        correction = result.standard_state_correction * result.kT_kj_mol
        print(f"Standard-state correction of the Boresch restraint: {correction:.3f} kJ/mol")
        print(f"Free energy of the leg, with the correction: {result.leg_free_energy():.3f} +- {result.uncertainty():.3f} kJ/mol")


if __name__ == "__main__":
    raise SystemExit(main())
