"""
Decouple benzene from water with the Python API, then compute the free energy with MBAR.

Run all windows in this process, then MBAR:

    python decoupling.py

Or run one window in each job, then MBAR when all windows are complete:

    python decoupling.py --window 3
    python decoupling.py --analyse

The result is the free energy of the decoupled state minus that of the coupled state. The
solvation free energy is minus this value. The protocol file
../protocols/hydration_benzene.yaml does the same with less code. It also adds the vacuum leg,
and continues windows from their checkpoints.
"""

import argparse
import glob
import os

import openmm.unit as unit

from fes_ml import FES, Group, analysis, config_logger

OUTPUT = "decoupling"  # the directory of the output files
EQUILIBRATION_STEPS = 100_000  # 100 ps at 1 fs
ITERATIONS = 1000  # samples in each window
STEPS_PER_ITERATION = 1000  # 1 ps between samples

# Benzene is the first molecule: atoms 0 to 11. Window 0 is the coupled solute. The charges go
# first, then the Lennard-Jones terms.
LIGAND = Group("ligand", atoms="0-11")
LIGAND.add("ChargeScaling", [1.0, 0.66, 0.33, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
LIGAND.add("LJSoftCore", [1.0, 1.0, 1.0, 1.0, 0.85, 0.7, 0.55, 0.4, 0.25, 0.1, 0.0], include_attraction=True, include_repulsion=True)


def create_states(fes: FES) -> None:
    """Create one alchemical state for each window, with the OpenFF strategy."""
    fes.create_alchemical_states(
        groups=[LIGAND],
        strategy_name="openff",
        smiles_ligand="c1ccccc1",
        smiles_solvent="O",
        packmol_kwargs={"number_of_copies": {"solvent": 1000}},
        forcefields=["openff_unconstrained-2.0.0.offxml", "tip3p.offxml"],
        temperature=298.15 * unit.kelvin,
        pressure=1.0 * unit.atmosphere,
        timestep=1.0 * unit.femtosecond,
        shared_context=True,  # one System and Context for all windows: much faster
    )


def run_all_windows() -> None:
    """Run all windows, one after the other. Each writes decoupling/benzene_window_<k>.h5."""
    fes = FES(output_prefix=os.path.join(OUTPUT, "benzene"), restart=False)
    create_states(fes)
    fes.minimize(max_iterations=1000)
    fes.equilibrate(EQUILIBRATION_STEPS)
    fes.run_production_batch(ITERATIONS, STEPS_PER_ITERATION)


def run_one_window(window: int) -> None:
    """Run one window in its own directory. It writes decoupling/window_<k>/benzene_window_<k>.h5."""
    # Each sample is evaluated in every state, so the job creates all states.
    fes = FES(output_prefix=os.path.join(OUTPUT, f"window_{window}", "benzene"), restart=False)
    create_states(fes)
    fes.minimize(max_iterations=1000, window=window)
    fes.equilibrate(EQUILIBRATION_STEPS, window=window)
    fes.run_single_state(ITERATIONS, STEPS_PER_ITERATION, window=window)


def analyse() -> None:
    """Compute the free energy with MBAR from the window output files."""
    files = sorted(glob.glob(os.path.join(OUTPUT, "**", "benzene_window_*.h5"), recursive=True))
    windows = analysis.load_windows(files)
    result = analysis.mbar(windows, decorrelate=True)
    print(f"Decoupling free energy: {result.free_energy(unit='kcal/mol'):.2f} +- {result.uncertainty(unit='kcal/mol'):.2f} kcal/mol")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--window", type=int, help="run this window only")
    parser.add_argument("--analyse", action="store_true", help="only compute the free energy")
    args = parser.parse_args()

    config_logger()  # print the progress messages of fes-ml
    os.makedirs(OUTPUT, exist_ok=True)
    if args.analyse:
        analyse()
    elif args.window is not None:
        os.makedirs(os.path.join(OUTPUT, f"window_{args.window}"), exist_ok=True)
        run_one_window(args.window)
    else:
        run_all_windows()
        analyse()
