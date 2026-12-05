"""
MM to ML/MM correction of benzene in water, with ANI-2x and EMLE embedding.

    python ml_mm_emle.py

Window 0 is MM. The last window is ML/MM: ANI-2x for benzene, and EMLE electrostatic embedding
for its interactions with the water. The result is the free energy of the ML/MM state minus that
of the MM state. Add it to an MM free energy to correct it to ML/MM.

Needs the ml and emle extras, and a GPU. The protocol file ../protocols/mm_to_emle_windows.yaml
does the same.
"""

import glob
import os

import openmm.unit as unit

from fes_ml import FES, analysis, config_logger, share_cuda_context

OUTPUT = "ml_mm_emle"
ITERATIONS = 1000  # samples in each window
STEPS_PER_ITERATION = 1000  # 1 ps at 1 fs

# MLInterpolation moves the intramolecular energy of benzene from MM to ANI-2x.
# EMLEPotential moves the electrostatics with the water from MM to EMLE.
LAMBDA_SCHEDULE = {
    "MLInterpolation": [0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
    "EMLEPotential": [0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
}
MODIFICATIONS_KWARGS = {
    "MLPotential": {"name": "ani2x"},
    "EMLEPotential": {"method": "electrostatic", "electrostatics": "pme"},
}

config_logger()
share_cuda_context()  # OpenMM and PyTorch share one CUDA context: faster torch forces (Linux x86-64)
os.makedirs(OUTPUT, exist_ok=True)

fes = FES(output_prefix=os.path.join(OUTPUT, "benzene"), restart=False)
fes.create_alchemical_states(
    lambda_schedule=LAMBDA_SCHEDULE,
    alchemical_atoms=list(range(12)),
    modifications_kwargs=MODIFICATIONS_KWARGS,
    strategy_name="openff",
    smiles_ligand="c1ccccc1",
    smiles_solvent="O",
    packmol_kwargs={"number_of_copies": {"solvent": 1000}},
    forcefields=["openff_unconstrained-2.0.0.offxml", "tip3p.offxml"],
    temperature=298.15 * unit.kelvin,
    pressure=1.0 * unit.atmosphere,
    timestep=1.0 * unit.femtosecond,  # the ML atoms have no constraints
    shared_context=True,  # one Context, and one copy of the models, for all windows
)
fes.minimize(max_iterations=1000)
fes.equilibrate(50_000)
fes.run_production_batch(ITERATIONS, STEPS_PER_ITERATION)

windows = analysis.load_windows(glob.glob(os.path.join(OUTPUT, "benzene_window_*.h5")))
result = analysis.mbar(windows, decorrelate=True)
print(f"MM to ML/MM: {result.free_energy(unit='kcal/mol'):.2f} +- {result.uncertainty(unit='kcal/mol'):.2f} kcal/mol")
