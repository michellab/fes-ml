"""
ML(gas)->MM(gas) free energy calculation for benzene in vacuum using an ML approach.

This script demonstrates how to perform a free energy calculation for benzene in vacuum using a ML approach.
The solute is alchemically modified using a lambda schedule that interpolates between ML and MM potentials.
At MLInterpolation=1, the solute is fully simulated with the ML potential (mechanical embedding scheme).
At MLInterpolation=0, the solute is fully simulated with the FF.

Authors: Joao Morado
"""

if __name__ == "__main__":
    import numpy as np

    from fes_ml import config_logger
    from fes_ml.fes import FES
    from fes_ml.utils import plot_lambda_schedule

    config_logger()  # print fes-ml's progress messages

    # Set up the alchemical modifications
    n_MLInterpolation = 11
    interpolate_windows = np.linspace(1.0, 0.0, n_MLInterpolation)

    lambda_schedule = {"MLInterpolation": interpolate_windows}

    plot_lambda_schedule(lambda_schedule)

    # Define the dynamics and EMLE parameters
    dynamics_kwargs = {
        "timestep": "1fs",
        "cutoff_type": "NO_CUTOFF",
        "cutoff": "12A",
        "constraint": "h_bonds",
        "integrator": "langevin_middle",
        "temperature": "298.15K",
        "platform": "cuda",
    }

    emle_kwargs = None

    # Create the FES object to run the simulations
    fes = FES()

    # Create the alchemical states
    fes.create_alchemical_states(
        top_file="../data/benzene/benzene_sage_gas.prm7",
        crd_file="../data/benzene/benzene_sage_gas.rst7",
        alchemical_atoms=list(range(12)),
        lambda_schedule=lambda_schedule,
        dynamics_kwargs=dynamics_kwargs,
        emle_kwargs=emle_kwargs,
        ml_potential="ani2x",
    )

    # Minimize
    fes.minimize(1000)
    # Equilibrate during 1 ns
    fes.equilibrate(1000000)
    # Sample 1000 times every ps (i.e. 1 ns of simulation per state)
    U_kln = fes.run_production_batch(1000, 1000)
    # Save data
    np.save("U_kln_ml_mm_gas.npy", np.asarray(U_kln))
