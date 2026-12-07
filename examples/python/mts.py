"""
MM to ML/MM correction of benzene in water, with a multiple time step integrator.

    python mts.py

MLCorrection adds lambda * (E_ML - E_MM) of benzene to the MM energy. The correction changes
slowly in time, so the integrator evaluates it once per outer step of 2 fs. It evaluates the
other forces twice per outer step, every 1 fs. ANI-2x is the most expensive force, so this
halves its cost.

Needs the ml extra, and a GPU. The protocol file protocols/mm_to_ml_mts.yaml does the same run.
"""

import glob
import os

import openmm.unit as unit

from fes_ml import FES, MTS, Group, analysis, config_logger

OUTPUT = "mts"
ITERATIONS = 1000  # samples in each window
STEPS_PER_ITERATION = 500  # 1 ps at 2 fs

# Benzene is atoms 0 to 11. MLCorrection uses the model that MLPotential selects.
LIGAND = Group("ligand", atoms="0-11")
LIGAND.add("MLCorrection", [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
LIGAND.add("MLPotential", name="ani2x")

config_logger()
os.makedirs(OUTPUT, exist_ok=True)

# Force group 0 runs once per outer step of 2 fs, force group 1 twice.
mts = MTS()
integrator = mts.create_integrator(dt=2.0 * unit.femtosecond, groups=[(0, 1), (1, 2)], temperature=298.15 * unit.kelvin)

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
    integrator=integrator,  # each state gets a copy
)

# The force of MLCorrection goes in group 0. The other forces go in the fastest group.
mts.set_force_groups(alchemical_states=fes.alchemical_states, force_group_dict={"MLCorrection": 0})

fes.minimize(max_iterations=1000)
fes.equilibrate(50_000)
fes.run_production_batch(ITERATIONS, STEPS_PER_ITERATION)

windows = analysis.load_windows(glob.glob(os.path.join(OUTPUT, "benzene_window_*.h5")))
result = analysis.mbar(windows, decorrelate=True)
print(f"MM to ML/MM: {result.free_energy(unit='kcal/mol'):.2f} +- {result.uncertainty(unit='kcal/mol'):.2f} kcal/mol")
