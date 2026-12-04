"""
ML (electrostatic embedding, EMLE) to MM free energy calculation.

This script performs an absolute free energy calculation by interpolating between a
machine learning potential (electrostatic embedding, EMLE) and a molecular mechanics (MM)
force field in solution.

The alchemical schedule consists of a single stage:
1. ML Interpolation: Gradually transitions from MM to ML representation of the solute in solution
   (MLInterpolation: 1.0 -> 0.0, where 1.0 is ML and 0.0 is MM)
2. EMLE Potential: Gradually transitions from mechanical embedding to electrostatic embedding (EMLE)
    representation of the solute in solution
   (EMLEPotential: 1.0 -> 0.0, where 1.0 is electrostatic embedding and 0.0 is mechanical embedding)

Usage:
    python ml_mm_emle.py <script> <window> [options]

Arguments:
    script: Script identifier (e.g., "ml_mm_emle")
    window: FEP window number
    -solu/--solute: SMILES string of the solute (default: c1ccccc1)
    -solvent/--solvent: SMILES string of the solvent (default: [H:2][O:1][H:3])
    -d/--density: System density in g/mL (default: 0.997)
    -n/--niterations: MD iterations per window (default: 5000)
    -r/--restart: Resume from checkpoint (default: False)
"""

# Define command line arguments for the script
import argparse

# Create an ArgumentParser object
parser = argparse.ArgumentParser(description="Example command-line interface")

# Define the arguments the program accepts
parser.add_argument("script", help="Path to the input file")
parser.add_argument("window", help="Path to the output file")
parser.add_argument(
    "-solu",
    "--solute",
    type=str,
    default="c1ccccc1",
    help="SMILES string of the solute",
)
parser.add_argument(
    "-solvent",
    "--solvent",
    type=str,
    default="[H:2][O:1][H:3]",
    help="SMILES string of the solvent",
)
parser.add_argument("-d", "--density", type=float, default=0.997, help="Density of the system")
parser.add_argument("-n", "--niterations", type=int, default=5000, help="Number of iterations")
parser.add_argument("-r", "--restart", type=bool, default=False, help="Restart the simulation")

args = parser.parse_args()

if __name__ == "__main__":
    import numpy as np
    import openmm.app as app
    import openmm.unit as unit
    import torch
    from openff.interchange.components._packmol import UNIT_CUBE
    from openff.units import unit as offunit

    from fes_ml import FES, MTS, config_logger

    config_logger()  # print fes-ml's progress messages

    torch.inverse(torch.ones((1, 1), device="cuda:0"))

    # Command-line arguments
    solute = str(args.solute)
    solvent = str(args.solvent)
    density = float(args.density)
    niterations = int(args.niterations)
    restart = bool(args.restart)
    script = str(args.script)
    window = int(args.window)

    # Fancy print command-line arguments
    print("Command-line arguments:")
    print(f"Solute: {solute}")
    print(f"Solvent: {solvent}")
    print(f"Density: {density}")
    print(f"Number of iterations: {niterations}")
    print(f"Restart: {restart}")
    print(f"Script: {script}")
    print(f"Window: {window}")

    # --------------------------------------------------------------- #
    # Define the parameters
    # --------------------------------------------------------------- #
    # Set up the alchemical modifications
    n_ml = 6
    ml_windows = np.linspace(1.0, 0.0, n_ml)
    lambda_schedule = {"EMLEPotential": ml_windows, "MLInterpolation": ml_windows}

    # Modifications kwargs
    # This dictionary is used to pass additional kwargs to the modifications
    # The keys are the name of the modification and the values are dictionaries with kwargs
    modifications_kwargs = {
        "MLPotential": {"name": "mace-off23-small"},
        "EMLEPotential": {
            "torch_model": False,
            "device": "cuda",
            "model": None,  # use the default model
            "qm_charge": 0,
        },
    }

    # Define variables that are used in several places to avoid errors
    temperature = 298.15 * unit.kelvin
    dt = 1.0 * unit.femtosecond

    # Set up the mdconfig dictionary for the simulations
    # This is the default mdconfig dictionary, meaning that if this dictionary
    # is not passed to the FES object, these are the values that will be used.
    mdconfig_dict = {
        "periodic": True,
        "constraints": "h-bonds",
        "vdw_method": "cutoff",
        "vdw_cutoff": offunit.Quantity(12.0, "angstrom"),
        "mixing_rule": "lorentz-berthelot",
        "switching_function": True,
        "switching_distance": offunit.Quantity(11.0, "angstrom"),
        "coul_method": "pme",
        "coul_cutoff": offunit.Quantity(12.0, "angstrom"),
    }

    # Packmol kwargs
    packmol_kwargs = {
        "number_of_copies": {"ligand": 1, "solvent": 1000},
        "box_shape": UNIT_CUBE,
        "target_density": density * offunit.gram / offunit.milliliter,
    }

    # MTS logics
    use_mts = False
    intermediate_steps = 4
    inner_steps = 2
    if use_mts:
        # Create the MTS class if intermediate steps are defined
        mts = MTS()
        # Multiple time step Langevin integrator
        timestep_groups = [(0, 2), (1, intermediate_steps)]
        if inner_steps:
            timestep_groups.append((2, inner_steps))
        integrator = mts.create_integrator(dt=dt, groups=timestep_groups, temperature=temperature)
    else:
        # The strategy will know how to create the integrator
        integrator = None

    # Define the kwargs for the creation of the alchemical states
    # Alternatively, these kwargs can be passed directly to the create_alchemical_states method
    # This uses OpenMM units
    create_alchemical_states_kwargs = {
        "smiles_ligand": solute,
        "smiles_solvent": solvent,
        "integrator": integrator,
        "forcefields": ["openff_unconstrained-2.0.0.offxml", "tip3p.offxml"],
        "temperature": temperature,
        "timestep": dt,  # ignored if integrator is passed
        "pressure": 1.0 * unit.atmospheres,
        "hydrogen_mass": 1.007947 * unit.amu,  # use this for HMR
        "mdconfig_dict": mdconfig_dict,
        "modifications_kwargs": modifications_kwargs,
        "packmol_kwargs": packmol_kwargs,
    }

    # Simulation parameters
    n_equil_steps = 10000  # 10 ps equilibration
    n_iterations = niterations
    n_steps_per_iter = 1000  # 1 ps per iteration
    simulation_reporters = []
    simulation_reporters.append(
        app.StateDataReporter(
            f"stdout_{window}.txt",
            100,
            step=True,
            potentialEnergy=True,
            kineticEnergy=True,
            totalEnergy=True,
            temperature=True,
            speed=True,
            volume=True,
            density=True,
            append=restart,
        )
    )
    simulation_reporters.append(
        app.DCDReporter(
            f"trajectory_{window}.dcd",
            1000,
            append=restart,
        )
    )

    # --------------------------------------------------------------- #
    # Prepare and run the simulations
    # --------------------------------------------------------------- #
    # Create the FES object and add the alchemical states
    fes = FES()
    fes.create_alchemical_states(
        strategy_name="openff",
        lambda_schedule=lambda_schedule,
        **create_alchemical_states_kwargs,
    )

    # Set the force groups for the alchemical states
    if use_mts:
        mts.set_force_groups(
            alchemical_states=fes.alchemical_states,
            # MLCorrection goes in group 0, the slowest group. All other forces go in the fastest group.
            force_group_dict={"MLCorrection": 0},
        )

    if not restart:
        # Minimize the state of interest
        # fes.minimize(window=window)

        # Set initial velocities
        fes.set_velocities(temperature=temperature, window=window)

        # Equilibrate the state of interest
        fes.equilibrate(n_equil_steps, window=window)

    # Run single state
    U_kn = fes.run_single_state(
        niterations=n_iterations,
        nsteps=n_steps_per_iter,
        window=int(window),
        reporters=simulation_reporters,
    )

    np.save(f"{script}_{window}.npy", np.asarray(U_kn))
