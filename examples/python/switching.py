"""
MM to ML/MM correction of benzene in water, with non-equilibrium switching.

    python switching.py

The script samples the MM state and the ML/MM state (ANI-2x for benzene). From these samples it
starts fast switches from MM to ML/MM (forward) and back (reverse). The free energy comes from
the work of the switches, with BAR and with Jarzynski's equality.

Needs the ml extra, and a GPU. The protocol file ../protocols/mm_to_emle_switching.yaml does the
same with EMLE embedding.
"""

import os

import openmm.unit as unit

from fes_ml import FES, Group, analysis, config_logger
from fes_ml.io.output import read_switching

OUTPUT = "switching"
EQUILIBRATION_STEPS = 100_000  # 100 ps of each end state
SWITCHES = 100  # switches in each direction
SWITCH_STEPS = 5000  # each switch takes 5 ps
STEPS_BETWEEN = 2000  # 2 ps of equilibrium dynamics before each switch

# Benzene is atoms 0 to 11. Two windows: the end states. A switch changes lambda linearly from
# one to the other. MLPotential has no lambda values: its name option selects the model.
LIGAND = Group("ligand", atoms="0-11")
LIGAND.add("MLInterpolation", [0.0, 1.0])
LIGAND.add("MLPotential", name="ani2x")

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
    shared_context=True,  # required: a switch changes the parameters of one Context
)

# Equilibrate both end states. Forward switches start from window 0, reverse switches from window 1.
for window in (0, 1):
    fes.minimize(max_iterations=1000, window=window)
    fes.equilibrate(EQUILIBRATION_STEPS, window=window)

# The works go to switching/benzene_switching.h5 as the run goes.
fes.run_switching(SWITCHES, SWITCH_STEPS, STEPS_BETWEEN)

data = read_switching(os.path.join(OUTPUT, "benzene_switching.h5"))
result = analysis.neq(data.forward_work, data.reverse_work, data.temperature_K)
for estimator in ("bar", "jarzynski_forward", "jarzynski_reverse"):
    free_energy = result.free_energy(estimator, unit="kcal/mol")
    uncertainty = result.uncertainty(estimator, unit="kcal/mol")
    print(f"{estimator}: {free_energy:.2f} +- {uncertainty:.2f} kcal/mol")
# When the forward and reverse Jarzynski estimates disagree, they are not converged:
# make the switches longer.
