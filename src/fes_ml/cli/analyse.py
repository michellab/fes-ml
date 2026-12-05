"""
The ``fes-ml-analyse`` command: free energies of window output files, with MBAR.

``fes-ml analyse`` runs it too.
"""

import argparse
import json
from typing import TYPE_CHECKING, Optional, Sequence

if TYPE_CHECKING:
    from ..analysis import MBARResult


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

    parser = argparse.ArgumentParser(prog="fes-ml-analyse", description="Free energy of a fes-ml run with MBAR.")
    parser.add_argument("files", nargs="+", help="window output files (.h5), or .npy files of fes-ml 0.3 in window order")
    parser.add_argument("--temperature", type=float, help="temperature in K (needed for .npy files)")
    parser.add_argument("--discard", type=int, default=0, help="samples to remove from the start of each window")
    parser.add_argument("--stride", type=int, default=1, help="keep every n-th sample")
    parser.add_argument("--decorrelate", action="store_true", help="detect equilibration and keep uncorrelated samples")
    parser.add_argument("--allow-mixed", action="store_true", help="use windows that ran with a different setup")
    parser.add_argument("--json", help="write the result to this JSON file")
    args = parser.parse_args(argv)

    windows = analysis.load_windows(args.files, temperature_K=args.temperature, strict=not args.allow_mixed)
    result = analysis.mbar(windows, args.discard, args.stride, args.decorrelate)
    overlap = min(result.overlap[i, i + 1] for i in range(windows.n_states - 1)) if windows.n_states > 1 else 1.0
    print(f"{windows.n_states} states at {result.temperature_K:g} K, samples per window: {result.n_samples}")
    print_result(result)
    print(f"Smallest overlap between neighbouring states: {overlap:.3f}")
    if overlap < 0.03:
        print("The overlap is low: add states between the neighbours with low overlap.")
    if args.json:
        with open(args.json, "w") as handle:
            json.dump(result.summary(), handle, indent=1)
    return 0


def print_result(result: "MBARResult") -> None:
    """
    Print the free energy of the last state relative to the first, in kJ/mol and kcal/mol.

    Parameters
    ----------
    result : MBARResult
        The MBAR result.
    """
    print(f"f(last state) - f(first state) = {result.free_energy():.3f} +- {result.uncertainty():.3f} kJ/mol")
    print(f"                               = {result.free_energy(unit='kcal/mol'):.3f} +- {result.uncertainty(unit='kcal/mol'):.3f} kcal/mol")


if __name__ == "__main__":
    raise SystemExit(main())
