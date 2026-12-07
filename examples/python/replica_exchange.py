"""
Decouple benzene from water with Hamiltonian replica exchange, then compute the free energy with MBAR.

    python replica_exchange.py

All windows run together. After each iteration, fes-ml tries to swap the configurations of
neighbour windows. The samples of window k are always taken at the lambda values of window k, so
the analysis is the same as without swaps. The protocol file
../protocols/decoupling_replica_exchange.yaml does the same.
"""

import glob
import os

import openmm.unit as unit

from fes_ml import FES, Group, analysis, config_logger

OUTPUT = "replica_exchange"
ITERATIONS = 1000  # samples in each window, and swap attempts
STEPS_PER_ITERATION = 1000  # 1 ps at 1 fs
SEED = 1  # the random numbers of the swaps

# Benzene is atoms 0 to 11. The charges go first, then the Lennard-Jones terms.
LIGAND = Group("ligand", atoms="0-11")
LIGAND.add("ChargeScaling", [1.0, 0.66, 0.33, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
LIGAND.add("LJSoftCore", [1.0, 1.0, 1.0, 1.0, 0.85, 0.7, 0.55, 0.4, 0.25, 0.1, 0.0], include_attraction=True, include_repulsion=True)

config_logger()
os.makedirs(OUTPUT, exist_ok=True)

fes = FES(output_prefix=os.path.join(OUTPUT, "benzene"), restart=False)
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
    shared_context=True,  # all windows in one Context
)
fes.minimize(max_iterations=1000)
fes.equilibrate(100_000)  # 100 ps
fes.run_replica_exchange(ITERATIONS, STEPS_PER_ITERATION, seed=SEED)

# One rate for each pair of neighbour windows. A rate near 0 means that two windows overlap too
# little: add a window between them. The rates are also in replica_exchange/benzene_replica_exchange.json.
print("Acceptance rates of neighbour windows:", fes.acceptance_rates)

windows = analysis.load_windows(glob.glob(os.path.join(OUTPUT, "benzene_window_*.h5")))
result = analysis.mbar(windows, decorrelate=True)
print(f"Decoupling free energy: {result.free_energy(unit='kcal/mol'):.2f} +- {result.uncertainty(unit='kcal/mol'):.2f} kcal/mol")
