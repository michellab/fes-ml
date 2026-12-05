# Running simulations

`FES` creates the alchemical states, runs them, and checkpoints the run.

```python
from fes_ml import FES

fes = FES(output_prefix="run", checkpoint_frequency=10)
fes.create_alchemical_states(lambda_schedule=schedule, alchemical_atoms=ligand, strategy_name="sire",
                             top_file="system.prm7", crd_file="system.rst7")
fes.minimize(max_iterations=1000)
fes.equilibrate(100_000)
U_kln = fes.run_production_batch(niterations=1000, nsteps=1000)
```

- `minimize(tolerance=..., max_iterations=0, window=None)` minimises every state, or one window.
- `equilibrate(nsteps, window=None)` runs `nsteps` of dynamics on every state, or one window.
- `run_production_batch(niterations, nsteps)` samples every state in turn. After each block of
  `nsteps` it evaluates the configuration in **every** state, so `U_kln[k][l][n]` is the reduced
  potential (energy / kT) of sample *n* from state *k* evaluated in state *l*.
- Each window also writes its samples to `<output_prefix>_window_<k>.h5`. See
  [Output files and analysis](analysis.md) to get the free energy with MBAR.

## One window per job

To spread the windows over several jobs or GPUs, run one window in each:

```python
fes.run_single_state(niterations=1000, nsteps=1000, window=6)  # writes <output_prefix>_window_6.h5
```

Every job still creates all the states, because each sample is evaluated in all of them.

## One Context for all windows

With `shared_context=True`, fes-ml builds one System and one OpenMM Context, and each window is a
set of λ global-parameter values:

```python
fes.create_alchemical_states(lambda_schedule=schedule, alchemical_atoms=ligand, strategy_name="sire",
                             top_file="system.prm7", crd_file="system.rst7", shared_context=True)
```

The states are created once instead of once per window, and use the GPU memory of one Context;
with ML potentials, one copy of the model. Each window still keeps its own coordinates and
velocities: they are saved and restored when the Context switches window. Every λ that changes
between windows must be a global parameter (see [λ schedules](schedules.md#as-openmm-global-parameters)),
and `None` is not allowed in the schedule, since leaving a modification out changes the System.

## Replica exchange

`run_replica_exchange` runs all windows together and swaps configurations between neighbour
windows (Hamiltonian replica exchange), so that each window can reach configurations found at other
λ values. Sampling then converges faster when a window has slow degrees of freedom.

```python
U_kln = fes.run_replica_exchange(niterations=1000, nsteps=1000, seed=1)
print(fes.acceptance_rates)  # one rate for each pair of neighbour windows
```

At each iteration, every window runs `nsteps` steps, and its configuration is evaluated in every
state, as for MBAR. Then fes-ml tries swaps between neighbour windows: the pairs (0, 1), (2, 3), ...
at even iterations and (1, 2), (3, 4), ... at odd ones. A swap of windows *i* and *j* is accepted
with the Metropolis probability min(1, exp(-Δ)), with Δ = u_i(x_j) + u_j(x_i) - u_i(x_i) - u_j(x_j)
in the reduced potentials that were just computed, so swaps cost no extra energy evaluations. An
accepted swap exchanges the positions, velocities and box of the two windows.

- The samples of window *k* are always taken at the λ of window *k*, whichever replica is there.
  The window files are the same as without swaps, and the [analysis](analysis.md) is the same.
- `<output_prefix>_replica_exchange.json` has, for each pair of neighbour windows, the swaps tried,
  the swaps accepted and the acceptance rate, and the replica now in each window. Rates near 0
  mean that two windows overlap too little: add a window between them.
- The checkpoint holds the configuration of every window, the swap statistics and the state of
  the random numbers of the swaps. A restart continues the run from the last checkpoint; with a
  deterministic integrator it gives the same samples as a run without a stop. `seed` sets the
  random numbers of the swaps (not those of the integrator).
- Windows with one shared Context (`shared_context=True`) and windows with their own Contexts both
  work. All windows must have the same temperature. A reporter of window *k* sees the
  configurations sampled at window *k*.
- All windows run in one process, so replica exchange does not spread windows over jobs.

In a [protocol file](protocol.md), set `sampling.production.method: replica-exchange`.

## Non-equilibrium switching

Non-equilibrium (NEQ) switches give the free energy between the two end states of the schedule,
for example MM and ML/MM, without equilibrium sampling of the states between them. A switch starts
from a configuration of the equilibrium sampling of one end state, and moves λ to the other end
state over `nsteps` steps of dynamics. Its work W is the sum of the energy changes that the λ
changes make, W = Σ [U(λ_{i+1}, x_i) - U(λ_i, x_i)], in kT. Switches from the first state to the
last are *forward*, and switches back are *reverse*.

The windows must share one Context, because a λ change is a change of the global parameters:

```python
fes = FES(output_prefix="neq")
fes.create_alchemical_states(lambda_schedule={"MLInterpolation": [0.0, 1.0]}, alchemical_atoms=ligand,
                             strategy_name="sire", top_file="system.prm7", crd_file="system.rst7",
                             shared_context=True)
fes.minimize(window=0)
fes.equilibrate(100_000, window=0)
fes.minimize(window=1)
fes.equilibrate(100_000, window=1)
works = fes.run_switching(nswitches=100, nsteps=5_000, steps_between=2_000)
works["forward"], works["reverse"]   # the work of each switch, in kT
```

- `run_switching(nswitches, nsteps, steps_between, directions=("forward", "reverse"))` runs
  `nswitches` switches in each direction. Before each switch, the start state runs
  `steps_between` steps of equilibrium dynamics; after it, the start state goes on from where it
  was before the switch. Choose `steps_between` long enough that the start configurations are not
  correlated.
- Each step first changes λ by one increment, then moves the atoms by one step, so a switch of
  `nsteps` steps has `nsteps` λ increments. With `nsteps=1`, the switch is one free energy
  perturbation.
- The path goes through the windows of the schedule: window *i* is at the fraction *i* / (windows - 1)
  of the switch, and each global parameter changes linearly between neighbouring windows. With
  two windows, all λ change together and linearly. With more windows, they can change one after
  the other, for example the electrostatics first and the sterics next.
- The works go to `<output_prefix>_switching.h5` as the run goes (see
  [Output files and analysis](analysis.md#free-energies-from-switches)).
- There are no checkpoints: a run that stops keeps the works it wrote, but does not continue.

Each step of a switch evaluates the energy twice, before and after the λ increment, as well as
the forces of the step. With ML potentials, a switch step so costs about three steps of
equilibrium dynamics.

## Checkpoints and restarts

Every `checkpoint_frequency` iterations, `FES` writes `<output_prefix>.pickle` and the OpenMM state
of the running window. With `restart=True` (the default), a new `FES` with the same `output_prefix`
reads the checkpoint and continues where the run stopped:

```python
fes = FES(output_prefix="run", restart=True, recreate_alchemical_states=True)
U_kln = fes.run_production_batch(1000, 1000)
```

With `recreate_alchemical_states=True` the states are created again from the arguments stored in
the checkpoint; otherwise call `create_alchemical_states` yourself before continuing.

The checkpoint holds plain data: progress counters, the reduced potentials so far, positions and box
(NumPy, nm) and the arguments that created the states. It does not depend on the attributes of
`FES`, and checkpoints written by older fes-ml versions are still read.

## Provenance

Each time a window starts or restarts, `FES` adds a record to `<output_prefix>_provenance.json`
and to the checkpoint. A record has:

- the versions of fes-ml, OpenMM, NumPy, Sire, OpenFF and the ML packages, and the git commit of
  fes-ml when it is installed from a checkout;
- the host, the date, `CUDA_VISIBLE_DEVICES` and the Slurm job ID;
- the platform of the window and its properties, for example the precision and the device;
- the integrator: type, step size, temperature, friction and random seed. A seed of 0 means
  that OpenMM chose a random seed, which it does not report;
- the forces of the System, with the settings that change energies, for example the cutoff, the
  PME tolerance and the dispersion correction;
- the lambda schedule, the alchemical atoms and the options of the modifications and the strategy.

Use these records to find the results that a bug in one version changes. When a run restarts with
other package versions, another fes-ml commit, or another platform or integrator, `FES` logs a
warning. `fes.provenance` gives the records of a run.

## Working files

Each state is built in its own directory `tmp_fes_ml_<strategy>_*` in the current directory. It is
kept by default; pass `keep_tmp_files=False` to remove it once the state is built. Pass
`work_dir=...` to use your own directory; that one is never deleted. `AlchemicalState.work_dir` says where a state's files are.

## Multiple time stepping

`fes_ml.MTS` sets up multiple-time-step integration, so that the expensive ML forces are evaluated
less often than the MM forces; see the [API reference](../api/fes.md#fes_ml.mts.MTS).
