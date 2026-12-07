# Running simulations

This page shows the Python API. A [protocol file](protocol.md) gives the same runs with less
code. The [examples](https://github.com/michellab/fes-ml/tree/main/examples/python) have a
script for each method on this page.

`FES` creates the alchemical states, runs them, and writes checkpoints.

```python
from fes_ml import FES, Group

ligand = Group("ligand", atoms="0-29")
ligand.add("ChargeScaling", [1.0, 0.5, 0.0, 0.0, 0.0])
ligand.add("LJSoftCore", [1.0, 1.0, 1.0, 0.5, 0.0])

fes = FES(output_prefix="run", checkpoint_frequency=10)
fes.create_alchemical_states(groups=[ligand], strategy_name="openmm",
                             topology_file="system.prm7", coordinates_file="system.rst7")
fes.minimize(max_iterations=1000)
fes.equilibrate(100_000)
U_kln = fes.run_production_batch(niterations=1000, nsteps=1000)
```

- `minimize(tolerance=..., max_iterations=0, window=None)` minimises every state, or one window.
- `equilibrate(nsteps, window=None)` runs `nsteps` steps of dynamics in every state, or in one
  window.
- `run_production_batch(niterations, nsteps)` samples the states one after the other. After each
  block of `nsteps` steps, it evaluates the configuration in all states. So `U_kln[k][l][n]` is
  the reduced potential (energy / kT) of sample n from state k, evaluated in state l.
- Each window also writes its samples to `<output_prefix>_window_<k>.h5`. To get the free energy
  from these files, see [Output files and analysis](analysis.md).

The arguments of `create_alchemical_states` are the alchemical [groups](groups.md), each with
its [modifications](schedules.md), and the options of the [creation strategy](strategies.md).

## One window per job

To spread the windows over several jobs or GPUs, run one window in each job:

```python
fes = FES(output_prefix="run6")
fes.create_alchemical_states(...)
fes.minimize(max_iterations=1000, window=6)
fes.equilibrate(100_000, window=6)
fes.run_single_state(niterations=1000, nsteps=1000, window=6)  # writes run6_window_6.h5
```

Each job creates all the states, because it evaluates each sample in all of them. Give each job
its own output prefix, so that the jobs do not write to the same checkpoint. The analysis then
reads `run*_window_*.h5`.

## One Context for all windows

With `shared_context=True`, fes-ml builds one System and one OpenMM Context. Each window is a set
of values of the lambda global parameters.

```python
fes.create_alchemical_states(groups=[ligand], strategy_name="openmm", topology_file="system.prm7",
                             coordinates_file="system.rst7", shared_context=True)
```

fes-ml creates the System once, not once for each window. All windows use the GPU memory of one
Context. With ML potentials, there is one copy of the model. Each window keeps its own
coordinates and velocities: fes-ml saves and restores them when the Context changes window.

Each lambda that changes between windows must be a global parameter (see
[lambda as OpenMM global parameters](schedules.md#lambda-as-openmm-global-parameters)). `None` is
not allowed in the lambda values, because a modification that is not applied changes the System.

## Replica exchange

`run_replica_exchange` runs all windows together, and swaps configurations between neighbour
windows (Hamiltonian replica exchange). A window can then get configurations from other lambda
values. This makes sampling converge faster when a window has slow degrees of freedom.

```python
U_kln = fes.run_replica_exchange(niterations=1000, nsteps=1000, seed=1)
print(fes.acceptance_rates)  # one rate for each pair of neighbour windows
```

At each iteration, every window runs `nsteps` steps, and fes-ml evaluates its configuration in
all states, as for MBAR. Then fes-ml tries swaps between neighbour windows: the pairs (0, 1),
(2, 3), ... at even iterations, and the pairs (1, 2), (3, 4), ... at odd iterations. The swap of
windows i and j is accepted with the Metropolis probability min(1, exp(-D)), with
D = u_i(x_j) + u_j(x_i) - u_i(x_i) - u_j(x_j). The reduced potentials u come from the MBAR
evaluation, so the swaps need no more energy evaluations. An accepted swap exchanges the
positions, the velocities and the box of the two windows.

- fes-ml always takes the samples of window k at the lambda values of window k, whichever
  replica is there. So the window files and the [analysis](analysis.md) are the same as without
  swaps.
- `<output_prefix>_replica_exchange.json` has the swaps tried, the swaps accepted and the
  acceptance rate for each pair of neighbour windows, and the replica in each window. A rate
  near 0 means that two windows overlap too little. Add a window between them.
- The checkpoint holds the configuration of each window, the swap statistics and the state of
  the random numbers of the swaps. A restart continues the run from the last checkpoint. With a
  deterministic integrator, it gives the same samples as a run that did not stop. `seed` sets the
  random numbers of the swaps, not those of the integrator.
- Replica exchange works with a shared Context (`shared_context=True`) and with one Context for
  each window. All windows must have the same temperature. A reporter of window k gets the
  configurations sampled at window k.
- All windows run in one process. Replica exchange cannot spread windows over jobs.

In a [protocol file](protocol.md#replica-exchange), set
`sampling.production.method: replica-exchange`.

## Non-equilibrium switching

Non-equilibrium (NEQ) switches give the free energy between the two end states of the schedule,
for example MM and ML/MM. They need no equilibrium sampling of the states between the end
states. A switch starts from a configuration of the equilibrium sampling of one end state. It
moves lambda to the other end state over `nsteps` steps of dynamics. The work W of the switch is
the sum of the energy changes that the lambda changes make, W = sum_i [U(lambda_(i+1), x_i) -
U(lambda_i, x_i)], in kT. A switch from the first state to the last state is forward. A switch
back is reverse.

A lambda change is a change of the global parameters, so the windows must share one Context:

```python
ligand = Group("ligand", atoms="0-29").add("MLInterpolation", [0.0, 1.0])

fes = FES(output_prefix="neq")
fes.create_alchemical_states(groups=[ligand], strategy_name="openmm", topology_file="system.prm7",
                             coordinates_file="system.rst7", shared_context=True)
for window in (0, 1):
    fes.minimize(window=window)
    fes.equilibrate(100_000, window=window)
works = fes.run_switching(nswitches=100, nsteps=5_000, steps_between=2_000)
works["forward"], works["reverse"]   # the work of each switch, in kT
```

- `run_switching(nswitches, nsteps, steps_between, directions=("forward", "reverse"))` runs
  `nswitches` switches in each direction. Before each switch, the start state runs
  `steps_between` steps of equilibrium dynamics. After the switch, the start state continues from
  its configuration before the switch. Make `steps_between` long enough that the start
  configurations are not correlated.
- Each step first changes lambda by one increment, then moves the atoms by one step. So a switch
  of `nsteps` steps has `nsteps` lambda increments. With `nsteps=1`, the switch is one free
  energy perturbation. With `lambda_interval=m`, lambda changes every m steps instead, in
  larger increments. The work is exact for this protocol too.
- The path goes through the windows of the schedule. Window i is at the fraction i / (windows - 1)
  of the switch, and each global parameter changes linearly between neighbour windows. With two
  windows, all lambda values change together and linearly. With more windows, they can change
  one after the other, for example the electrostatics first and the sterics next.
- The works go to `<output_prefix>_switching.h5` during the run (see
  [Output files and analysis](analysis.md#free-energies-from-switches)).
- With `resume=True`, a run adds to an existing works file only the switches that it does not
  have yet. The new switches start from new equilibrium sampling. The file must hold switches
  with the same schedule, temperature, `nsteps` and `lambda_interval`, else fes-ml stops with an
  error.

Each lambda increment needs the energy before and after it. fes-ml evaluates only the force
groups that use a lambda that changes, because the other groups give the same energy before and
after. An ML potential uses its lambda, so its group is always evaluated. A `lambda_interval`
above 1 evaluates the energy less often.

In a [protocol file](protocol.md#non-equilibrium-switching), set
`sampling.production.method: switching`.

## Multiple time stepping

A multiple time step integrator evaluates the expensive forces, for example an ML correction,
less often than the MM forces. In a [protocol file](protocol.md#multiple-time-stepping), give
`dynamics.mts`. `timestep` is the outer time step:

```yaml
dynamics:
  temperature: 298.15 K
  timestep: 2 fs
  mts:
    slow: [MLCorrection]            # once per time step of 2 fs
    inner_steps: 2                  # all other forces: twice per time step
```

In Python, `fes_ml.MTS` makes the integrator. Create the integrator, give it to
`create_alchemical_states`, then put the forces in their groups:

```python
from fes_ml import MTS

mts = MTS()
# Force group 0 runs once per outer step of 2 fs, force group 1 twice
integrator = mts.create_integrator(dt=2.0 * unit.femtosecond, groups=[(0, 1), (1, 2)],
                                   temperature=298.15 * unit.kelvin)
ligand = Group("ligand", atoms="0-29").add("MLCorrection", [0.0, 0.5, 1.0])
fes.create_alchemical_states(groups=[ligand], ..., integrator=integrator)
mts.set_force_groups(alchemical_states=fes.alchemical_states, force_group_dict={"MLCorrection": 0})
```

`force_group_dict` gives a force group to the forces of a modification, by the name of the
modification. The forces of other modifications and of the force field go in the fastest group.
To give one alchemical group its own force group, use the name of its force instead, for example
`MLCorrection:ligand`. The name of a force wins over the name of a modification.

`MLPotential`, `MLInterpolation` or `MLCorrection` in `force_group_dict` also gives its group to
the force of the ML model of the same alchemical group (`TorchForce:<group>`).

In a protocol file, `dynamics.mts` does not work with `dynamics.shared_context` yet. See the
[API reference](../api/fes.md#fes_ml.sampling.mts.MTS).

## Speed with an ML region

An ML model is often most of the time of a step. In order of effect:

1. **Run the model with `torch.compile`.** This is the default when openmm-torch has
   `PythonTorchForce` (see [Installation](../installation.md#openmm-torch-from-github)).
2. **Share the CUDA context of OpenMM and PyTorch.** Set `FES_ML_SHARED_CUDA_CONTEXT=1` in the
   environment, or call `fes_ml.share_cuda_context()` in Python before you create the OpenMM
   Contexts. A small kernel of fes-ml then replays the model at each step with no Python call,
   and runs the model at the same time as the MM forces. It is off by default. See
   [EMLE](emle.md#shared-cuda-context) for how it works.
3. **Use 2 fs steps with heavier hydrogens** (`hydrogen_mass` 3 amu), as below.
4. **Tune the kernels** of `torch.compile`, as below, for some models.

The CUDA context is not the same as `shared_context`, which runs all windows in one OpenMM
Context (see [above](#one-context-for-all-windows)). You can use either, or both.

### Time step with an ML region

fes-ml removes the constraints between alchemical atoms (`remove_constraints=True`), so the bonds
to hydrogen of an ML region move freely, and 2 fs steps with normal masses blow up. Use 2 fs
steps with `hydrogen_mass` 3 amu. Against 1 fs steps with normal masses, this gave the same
energies, temperatures, bond lengths and backbone angles for ANI-2x and AceFF 2.0, at twice the
speed. Multiple time stepping is slower than heavier hydrogens, and gains little with a shared
CUDA context, because the MM forces already run at the same time as the model. A slow step of
4 fs is too long for the bonds to hydrogen of the ML region.

### Tuned kernels for the ML model

`TORCHINDUCTOR_MAX_AUTOTUNE=1` in the environment makes `torch.compile` time several kernels for
each matrix product of the model, and keep the fastest. The first compilation of a model then
takes longer, up to several minutes. PyTorch keeps the result in its cache
(`TORCHINDUCTOR_CACHE_DIR`, by default in `/tmp` of each node). The next windows and runs of the
same ML region on that node do not pay again. Put the cache in a shared directory to tune once
for all nodes. It helps models that spend their time in small matrix products, such as AceFF,
in long runs. It does not help ANI-2x.

## Checkpoints and restarts

Every `checkpoint_frequency` iterations, `FES` writes `<output_prefix>_checkpoint.h5`, with the
OpenMM state of the running window in the same file. With `restart=True` (the default), a new `FES` with the same
`output_prefix` reads the checkpoint and continues the run from where it stopped:

```python
fes = FES(output_prefix="run", restart=True, recreate_alchemical_states=True)
U_kln = fes.run_production_batch(1000, 1000)
```

With `recreate_alchemical_states=True`, fes-ml creates the states again from the arguments in the
checkpoint. Otherwise, call `create_alchemical_states` before you continue the run.

The checkpoint is an HDF5 file with plain data: progress counters, the reduced potentials so far,
positions and box (nm), and the arguments that created the states. Reading it never runs code.
Quantities keep their units, and OpenMM objects such as the integrator are stored as OpenMM XML.
An argument of another type is not stored: the run can still restart, but
`recreate_alchemical_states=True` stops with an error that names the argument.

## Provenance

Each time a window starts or restarts, `FES` adds a record to `<output_prefix>_provenance.json`
and to the checkpoint. A record has:

- The versions of fes-ml, OpenMM, NumPy, Sire, OpenFF and the ML packages. The git commit of
  fes-ml, when you install it from a checkout.
- The host, the date, `CUDA_VISIBLE_DEVICES` and the Slurm job ID.
- The platform of the window and its properties, for example the precision and the device.
- The integrator: type, step size, temperature, friction and random seed. A seed of 0 means that
  OpenMM chose a random seed, which it does not report.
- The forces of the System, with the settings that change energies, for example the cutoff, the
  PME tolerance and the dispersion correction.
- The lambda schedule, the alchemical atoms, and the options of the modifications and the
  strategy.

Use these records to find the results that a bug in one version changes. When a run restarts with
other package versions, another fes-ml commit, or another platform or integrator, `FES` logs a
warning. `fes.provenance` gives the records of a run.

## Working files

fes-ml builds each state in its own directory, `<output_prefix>_state_<k>_setup/`, next to the
other output files (`<output_prefix>_setup/` with a shared Context). It holds the files of the
strategy, such as the topology and the System. A strategy used without `FES` makes a
`tmp_fes_ml_<strategy>_*` directory in the current directory. fes-ml keeps the directory by default. To remove it after fes-ml builds the state, pass
`keep_tmp_files=False`. To use your own directory, pass `work_dir=...`. fes-ml does not delete
that directory. `AlchemicalState.work_dir` gives the directory of a state.
