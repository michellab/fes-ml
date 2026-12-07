# Changelog

All notable changes to fes-ml are listed here.

## 1.0.0 (not released yet)

### Fixed

- With a reaction-field cutoff, the copy of the nonbonded terms inside an alchemical group used
  plain Coulomb, so the coupled state was not the original System. The copy now follows the
  NonbondedForce for every method: reaction field and cutoff for normal pairs, plain terms for
  exceptions, and the switching function.
- `ChargeScaling` and `LJSoftCore` now also turn off the exceptions (such as 1-4 pairs) between
  the group and the rest of its molecule. A group that is part of a molecule kept them before.
  An exception between two groups is refused.
- The Boresch reference values and anchors use the nearest periodic image, as the restraint does.
  A ligand across the box edge started far from the minimum of its restraint.
- The standard-state correction uses the restraint's λ in the last state.
- Non-equilibrium work includes the PME reciprocal-space energy when it is in its own force group
  (as with multiple time steps).
- `run_production_batch` keeps the configuration of each window: the evaluation of a sample in
  every state no longer moves the other windows to it.
- Windows at different temperatures are refused.
- The OpenMM state of the running window is in the checkpoint file. A job killed between two
  files could leave them out of step.
- Running a finished `run_production_batch` again returns its samples, not an `IndexError`.
- A window file that another job is writing counts as not complete, instead of failing the job.
- A restart that changes the modifications, their options, the λ schedule, the alchemical atoms
  or the System of a window stops with an error. The analysis also compares these between
  windows and between the restarts of a window.
- `output.trajectory_every` with the switching method is refused: switching writes no trajectory.
- With PyTorch 2.14, ANI-2x through emle-engine ran with no CUDA graph and no `torch.compile`,
  about 15 times slower: emle-engine checks if a CUDA graph is being captured, so PyTorch compiled
  the model again during the capture, which it refuses. fes-ml now captures without compiling
  again.
- fes-ml's CUDA kernel for `PythonTorchForce` did not build with PyTorch 2.14, which needs C++20.
- AceFF with TorchMD-Net 3.1 ran without `torch.compile`, with a warning: compiling the model
  before its first call fails. The first call of a torch force now runs without `torch.compile`.

- With `torch_force="torchscript"`, a model that a CUDA graph cannot capture (MACE-OFF through
  emle-engine) stopped the run with a CUDA error or a segmentation fault. fes-ml now tries one
  capture first, and runs such a model without a CUDA graph, with a warning.
- The `openff` strategy added a barostat to a non-periodic system when the topology had a box
  (solvent packed by packmol with a non-periodic `mdconfig_dict`), so OpenMM refused the system.
- ANI-2x and ANI-1ccx forces were a tenth of the true forces with openmm-ml 1.6 to 1.8
  (openmm/openmm-ml#177), so simulations sampled the wrong distribution. Energies were right.
  `MLPotential` now runs TorchANI itself, as a torch force. Free energies from ANI simulations
  change.
- Protocol files: `dynamics.mts` without `inner_steps` stopped the run with a `KeyError`. It now
  takes the default, 2.
- A window file with fewer samples than its checkpoint gave an h5py `RuntimeError` in place of the
  message that says so.
- An `FES` object read back with `pickle` had no `alchemical_states`, so the checks for missing
  states gave an `AttributeError`. It now has an empty list.
- A window job analysed the run as soon as every window had a file, so with windows in separate
  jobs it could write `result.json` from windows that were still running. It now waits until
  every window has all its samples.
- Switching results left out the standard-state correction of Boresch restraints, so a switching
  complex leg gave a wrong binding free energy.
- A restart took the output prefix and checkpoint frequency from the checkpoint, so a moved
  output directory or a new `checkpoint.every` was ignored.
- Checkpoints are written to a temporary file first: a job killed while writing one keeps the last
  checkpoint.
- A group name with `-` broke the energy expressions of its forces. Group names now take letters,
  digits, `_` and `.` only.
- `EMLEPotential` embedded the charges that another group scales with `ChargeScaling` as zero. It
  now stops with an error.
- Options given to a modification that another one requires were ignored.
- A virtual site built from alchemical atoms kept its charge and Lennard-Jones terms at every
  lambda. Such systems now stop with an error.
- `LJSoftCore` with LJPME raised a `KeyError`; it now says that LJPME is not supported.
- `MLPotential` with an openmm-ml model whose force is neither a TorchForce nor a PythonForce
  (DeepMD) gave a force that `MLInterpolation`, `MLCorrection` and MTS did not find.
- A protocol with a mass without a unit (`hydrogen_mass: "3"`) raised a `KeyError`.

### Removed

- The `reaction_field` option of `IntraMolecularNonBondedForces`: the copy reads the method of
  the NonbondedForce.
- Reading the checkpoints and the `.npy` result files of fes-ml 0.x, and `fes-ml-analyse
  --temperature`, which only `.npy` files needed.
- `schema_version` in protocol files.
- `skip_dependencies` (use `excludes`), `Alchemist.register_modification_factory` (use
  `register_modification`), and the positional arguments of `create_alchemical_states`.

### Added

- A warning when the alchemical atoms lose the constraints of their bonds to hydrogen
  (`remove_constraints=True`, the default) and the time step is longer than 1 fs without heavier
  hydrogens.
- `fes_ml.analysis.analyse_windows`: MBAR on the window files of a run, with the swap acceptance
  rates of replica exchange.
- Protocol files: `dynamics.hydrogen_mass` (openmm and openff),
  `dynamics.nonbonded.ewald_error_tolerance` (openmm), `dynamics.nonbonded.switching_distance`
  (openff) and `sampling.minimisation.tolerance`.
- The `openmm` creation strategy builds the system from files with the readers of OpenMM: Amber
  (`.prm7` and `.rst7`), GROMACS (`.top` and `.gro`, with `include_dir`), CHARMM (`.psf` and
  `.crd` or `.pdb`, with `parameter_files`), and PDB or PDBx with OpenMM force fields
  (`force_fields`). It does not need Sire. In protocol files: `system.strategy: openmm`. It has
  the dispersion correction on by default (`dynamics.nonbonded.dispersion_correction`).
- Multiple time stepping in protocol files: `dynamics.mts: {slow: [MLCorrection], inner_steps: 2}`.
  The forces of the `slow` modifications run once per `timestep`, and the other forces
  `inner_steps` times.
- Atom selections in protocol files: a group gives `selection` in place of `atoms`.
  `selection: ligand` (openff strategy) selects the ligand, and `selection: resname LIG`
  (openmm and sire strategies) the residues with these names.
- Lambda schedule presets: `decoupling` (`ChargeScaling`, then `LJSoftCore`) and
  `ml-interpolation` (`MLInterpolation`). In Python, `Group.preset("decoupling",
  charge_windows=4, vdw_windows=8)`. In protocol files, `preset: {name: decoupling, ...}` under a
  group. `fes-ml validate --resolved` shows the lambda values.
- Protocol files give each modification under its group, with its lambdas and options
  (`alchemical_groups.<group>.modifications.<Name>: {lambdas: [...], ...}`).
- `fes_ml.Group`: an alchemical group holds its atoms and its modifications, each with its
  lambda values and options. `FES.create_alchemical_states(groups=[...])` takes the groups, and
  checks the names of the modifications and the number of windows before it builds anything.
- Pydantic models define the protocol file format (`fes_ml.protocol.ProtocolModel`), and
  `fes-ml schema` prints its JSON Schema for editors. The `protocol` extra now needs pydantic.
- A warning when an ML region of more than 50 atoms uses the dense features, which are much
  slower than the fused operators there.
- `sampling.seed` in protocol files. With a seed, window k uses the seed plus k.
- The acceptance rates of replica exchange are in `result.json` and in the `fes-ml-analyse`
  output.
- Switching evaluates only the force groups that use a lambda that changes, and
  `lambda_interval` changes lambda every m steps.
- A switching run continues from its works file (`resume=True`, or a protocol rerun).
- Protocol files with `legs` can use the switching method.
- Hamiltonian replica exchange: `FES.run_replica_exchange` runs all windows together and swaps
  configurations between neighbour windows, with Metropolis acceptance on the reduced potentials
  computed for MBAR. Window files and analysis are unchanged; the acceptance rates are in
  `<output_prefix>_replica_exchange.json`, and runs restart from their checkpoints. In protocol
  files: `sampling.production.method: replica-exchange` (`docs/guide/running.md`).
- `BoreschRestraint`: Boresch restraints for absolute binding free energies, with anchors
  chosen from the structure or given, and the analytical standard-state correction
  (`docs/guide/binding.md`).
- AceFF (`aceff-1.1`, `aceff-2.0`) runs as a torch force in a CUDA graph, with its Coulomb
  energy computed without a cutoff (`useCoulombCutoff=True` keeps openmm-ml's cutoff). With
  alanine dipeptide in 1000 waters on an RTX 4090, a step takes 1.9 ms in place of 10.9 ms.
  It is also compiled with `torch.compile` from PyTorch 2.13, which halves the time of the model;
  the Inductor of PyTorch 2.10 to 2.12 adds 0.2 eV to its energy.
- `MLCorrection` runs the ML model as `MLInterpolation` does, without a CustomCVForce: the
  torch force scales itself by lambda, and copies of the MM bonded forces scaled by -lambda take
  off the MM terms. ANI-2x on alanine dipeptide in water: 0.77 ms per step in place of 0.98 ms.
- Multiple time stepping: `MLCorrection` (in `dynamics.mts.slow`, or in the `force_group_dict`
  of `MTS.set_force_groups`) also moves the ML force of its group, as `MLPotential` and
  `MLInterpolation` do.
- A warning when an ML force cannot run in a CUDA graph. It then still runs compiled, where it
  ran without `torch.compile` before.
- ANI-2x runs each element's networks only for the atoms of that element, with the first layer
  of the 8 ensemble members as one matrix product: about 1.5 times faster on a GPU, same result.
- The analysis adds the standard-state correction of a Boresch restraint, which the window files
  now record.
- Two legs in one run: `legs` in protocol files, `fes-ml-analyse --leg NAME FILES` and
  `analysis.combine_legs`. The result is the first leg minus the second.
- `LJSoftCore` refuses a System with a CustomNonbondedForce on the alchemical atoms (non-LJ
  vdW, NBFIX), which it would not decouple.
- Non-equilibrium switching: `FES.run_switching` runs fast λ switches between the end states of a
  shared Context (for example MM to ML/MM), forward and reverse, from equilibrium sampling of the
  end states, and writes the works to `<output_prefix>_switching.h5`. `fes_ml.analysis.neq` gives
  the free energy with Jarzynski (each direction) and BAR (both), with uncertainties.
  `fes-ml-analyse` reads the file, and protocol files run it with
  `sampling.production.method: switching` (`docs/guide/running.md`).

### Changed

- A protocol without `output.directory` writes to `results_<name>/`, next to the protocol file, in
  place of the folder of the protocol file.
- Checkpoints are HDF5 files (`<output_prefix>_checkpoint.h5`) in place of pickles, so reading
  one never runs code. An argument of `create_alchemical_states` that cannot be stored (not a
  number, text, array, quantity or OpenMM object) only stops `recreate_alchemical_states=True`.
- The files of each strategy go to `<output_prefix>_state_<k>_setup/`, next to the outputs, in
  place of `tmp_fes_ml_<strategy>_<random>/` in the current directory.
- `config_logger` and the `fes-ml` command show all of fes-ml's messages by default
  (`FES_ML_LOG_LEVEL` defaults to `DEBUG`), and the messages of other packages from `INFO`. The
  settings table of each strategy lists only the arguments, and the `openmm` strategy has one too.
- `fes-ml-analyse` decorrelates the samples by default, as protocol files do;
  `--no-decorrelate` turns it off. It also takes a switching file as a leg.
- The default integrator of the `openff` strategy is `LangevinMiddleIntegrator`, as documented and
  as in the `openmm` strategy and protocol files (it was `LangevinIntegrator`).
- The packages `fes_ml._fes` and `fes_ml._torch` are now `fes_ml.fes` and `fes_ml.torch_forces`.

- `environment.yaml` has no Sire and no NNPOps: only the sire strategy needs Sire (`micromamba
  install -c openbiosim sire`), and fes-ml does not use NNPOps. Without Sire, conda installs a
  newer PyTorch. `dev-tools/build_openmm_torch.sh` builds openmm-torch from GitHub, for
  `PythonTorchForce`.
- Without openmm-torch's `PythonTorchForce` (openmm-torch 1.5), AceFF runs with openmm-ml, with a
  warning. TorchScript cannot compile it.
- MACE-OFF runs in single precision by default (`precision="double"` for double, as openmm-ml).
  It is about 3 times faster on GPUs with slow double precision, such as an RTX 4090.
- The license is MIT. It was GPL-3.0.
- PyYAML and pydantic are required: protocol files work without an extra.
- The TorchScript fallback (openmm-torch 1.5.1) hides PyTorch's deprecation warnings, says once
  in the log why it is used, and stops with a clear message if TorchScript cannot compile the force.
- `MTS.set_force_groups(force_group_dict=...)` takes the names of modifications, such as
  `{"MLCorrection": 0}`, for their forces in every group. The name of one force, such as
  `"MLCorrection:ligand"`, still works and wins over the name of a modification.
- The examples and the user guide use the `openmm` strategy for Amber files, in place of `sire`.
- New examples: protocol files in `examples/protocols/` for each task, and short Python scripts
  in `examples/python/`. The README and the user guide start from protocol files.
- Modules are grouped in packages: `fes_ml.sampling` (shared Context, replica exchange,
  switching, MTS), `fes_ml.analysis` (`mbar`, `legs`, `neq`), `fes_ml.io` (checkpoint, output,
  provenance, log) and `fes_ml.protocol` (`schema`, `runner`). `from fes_ml import FES, MTS,
  analysis, provenance, protocol` and the names of `fes_ml.analysis` and `fes_ml.protocol` work
  as before; imports of `fes_ml.output`, `fes_ml.checkpoint`, `fes_ml.switching`, `fes_ml.mts` and
  `fes_ml.log` change to the new paths. Old checkpoints still load. The unit tests are in
  folders that follow the packages.
- With an `MLPotential` of ANI-2x or MACE-OFF23 and an `EMLEPotential` in the same group, one
  emle-engine model (ANI2xEMLE or MACEEMLE) computes the in vacuo ML energy and the embedding in
  one force. `combine_ml=False` keeps the two forces apart.
- Torch forces run as openmm-torch's `PythonTorchForce` with `torch.compile` (`torch_force=
  "compile"`) if openmm-torch has it (from GitHub), and as `TorchForce` (TorchScript, which
  PyTorch deprecates) if not. `torch_force` picks one: `"torchscript"` or `"compile"`.
- `fes_ml.share_cuda_context()` (or `FES_ML_SHARED_CUDA_CONTEXT=1`) makes OpenMM use PyTorch's CUDA
  context (opt-in, Linux x86-64). `"compile"` forces then replay their CUDA graph from a CUDA
  kernel of fes-ml, with no Python call at each step. The kernel runs the ML model on a CUDA
  stream of its own, at the same time as the MM forces (`FES_ML_OVERLAP=0` turns this off).
- On CUDA, emle-engine's fused operators run the EMLE and ANI-2x models when they build
  (`fused_ops`).
- `MLInterpolation` scales the MM terms between ML atoms with custom forces, and the ML force
  fes-ml runs scales itself by lambda, with no `CustomCVForce`, which ran its forces in a second
  Context at each step. Only openmm-ml's forces and terms with no scaled copy (CMAP) stay in one.
- MACE-OFF23 runs with emle-engine when it is installed, in double precision as with openmm-ml.
- Torch forces are in force group 1 by default. Windows that share a Context then run them once
  per lambda parameter, not once per window, to compute the MBAR energies.

- `EMLEPotential` no longer uses Sire. It is one openmm-torch `TorchForce` (TorchScript), replayed
  from a CUDA graph on CUDA devices, so no Python runs at each step. The ML charges are scaled by
  1 - lambda in the NonbondedForce, and the force adds lambda * E_EMLE. lambda = 0 is now the MM
  System with PME. See the new guide page, "EMLE embedding".
- With periodic boundary conditions, EMLE sums the ML-MM electrostatics over all periodic images
  with PME by default (`electrostatics="pme"`).
- `EMLEPotential` keeps lambda in the global parameter `lambda_emle` (or `lambda_interpolate`
  when it takes lambda from `MLInterpolation`). Windows with EMLE can share one Context.
- EMLE energies change, because the scheme is new.

### Upgrading

- The `emle` extra no longer needs Sire. PME needs an emle-engine with `electrostatics="pme"`.
- The `EMLEPotential` options `backend`, `torch_model`, `neighbour_list_frequency`,
  `lambda_interpolate`, `interpolate_steps` and `dispersion_mode` are removed. New options:
  `electrostatics`, `pme_cutoff`, `pme_tolerance`, `switch_width`, `cuda_graph`, `dense_aev`,
  `combine_ml` and `torch_force`.
- `EMLEPotential` and `ChargeScaling` on the same atoms raise an error.
- The OpenFF strategy no longer takes `emle_plus`.

### Removed

- The strategy inputs `mols`, `parm7`, `mm_charges`, `openmm_charges`, `top_file` and `crd_file`,
  which only EMLE used, and the lambda "levers" of `AlchemicalState` and `SharedContext`.
- Code nothing used: the factory class of each modification (entry points name the classes;
  `BaseModificationFactory` can still be registered), `Alchemist.add_modification`,
  `plot_graph`, `reset_alchemical_graph` and `remove_modification_from_graph`,
  `BaseModification.find_force_by_name`, `ChargeTransferModification.get_is_donor_acceptor`, and
  the `fes_ml._compat` package.
- The `ChargeTransfer` modification.

## 0.4.0 (2026-12-04)

This release adds protocol files, one output file per window, MBAR analysis and provenance
records. Energies do not change.

### Upgrading

- Install h5py, which is now a core dependency (`conda env update -f environment.yaml`, or
  `pip install h5py`).

### Added

- Protocol files: a complete run in one YAML file. `fes-ml validate` checks a file and reports
  every problem with its place. `fes-ml run` runs all windows or some of them, each in its own
  directory, and writes `resolved.yaml` with every default. `fes-ml analyse` runs MBAR on the
  windows. The Python API does not change. See `examples/protocol/benzene_hydration.yaml`.
- Window output files. Each window writes `<output_prefix>_window_<k>.h5`, with its reduced
  potentials, temperature, state labels, lambda schedule and provenance. fes-ml adds a sample at
  each iteration, and a restart continues the file from the checkpoint.
  `FES(write_window_files=False)` turns them off.
- `fes_ml.analysis` and the `fes-ml-analyse` command. They read the window files, check that the
  windows belong to one run, and compute the free energies with MBAR. They also read the `.npy`
  files of earlier versions.
- Provenance records. Each time a window starts or restarts, `FES` adds a record to
  `<output_prefix>_provenance.json` and to the checkpoint. A record has the package versions, the
  host, the platform and its precision, the integrator and its seed, the force settings of the
  System, and the arguments of the run. `fes_ml.provenance.collect` makes a record.
- A warning when a run restarts with other package versions, another fes-ml commit, or another
  platform or integrator.
- `reporters` in `equilibrate`, `run_single_state` and `run_production_batch` can be a function.
  It gets the window index and gives the reporters of that window, so each window can write its
  own files.

### Known issues

- EMLEPotential does not work with the next Sire release, as in 0.3.0.
- EMLE windows are slow, because the EMLE calculator runs in Python at each step.

### Fixed

- A state with an integrator that has no temperature failed late with an unclear error, for
  example `TypeError` from `setVelocitiesToTemperature`. This happened with the Sire strategy when
  `dynamics_kwargs` had no `temperature`, because Sire then uses a VerletIntegrator. Now the
  strategy gives a `ValueError` before it applies the modifications.
- A batch run attached the same reporters to every window, and the Simulations kept them after
  the window finished. Now each window removes its reporters when it finishes.

### Removed

- `agg_output.py`, `analysis.py` and `extract.py` in the examples. Use `fes-ml-analyse`.
- The job that published releases to PyPI. fes-ml is not on PyPI yet. Install it from source.
- `utils/prepare_ligand.py`, an old BioSimSpace script that fes-ml does not use.
- The `data` folder. The two benzene files that the tests use are now in `tests/test_data`.

## 0.3.0 (2026-12-04)

This release fixes 36 bugs, adds a test suite, and changes how you run and configure fes-ml.
Some energies change, but only where they were wrong. Read "Upgrading" before you use it for
existing projects.

### Upgrading

- Pass `strategy_name="sire"` if you build the system from Amber files. The default strategy is
  now OpenFF. Without `strategy_name`, `top_file` and `crd_file` give a `ValueError` that says
  this.
- Call `fes_ml.config_logger()` in your scripts to see the progress messages. Importing fes-ml
  does not configure logging any more.
- Recompute results from Sire 2026 or later that use the dispersion correction. Those runs lost
  the correction, about -207 kJ/mol for benzene in water at a 10 A cutoff.
- Install the extras that you use, for example `pip install -e ".[sire,ml]"`. Sire, OpenFF, EMLE
  and the ML packages are optional.
- Use `modifications_kwargs={"EMLEPotential": {...}}` instead of `emle_kwargs`.
- Pass alchemical groups as a dict: `alchemical_atoms={"ligand": [...], "cofactor": [...]}`.
- Set `{"ChargeScaling": {"use_global_parameter": False}}` to scale the charges in the System, as
  in 0.2. The new default uses a global parameter.

### Known issues

- EMLEPotential does not work with the next Sire release. That release removes the
  `lambda_interpolate` option of the EMLE calculator, and it keeps the MM charges of the ML atoms.
  Use the Sire 2026.1 packages, or the older packages on the `dev` channel of openbiosim, until
  fes-ml has its own EMLE force.

### Added

- A test suite. Each expected energy comes from an independent reference: a closed form, plain
  OpenMM, Sire or openmm-ml.
- `shared_context=True` in `FES.create_alchemical_states`. All windows use one System and one
  Context. A window is a set of global parameter values, and each window keeps its own
  coordinates. For 11 MM windows, setup is 10 times faster and the windows use 6.5 times less GPU
  memory.
- Lambda as OpenMM global parameters: `lambda_sterics` (LJSoftCore), `lambda_electrostatics`
  (ChargeScaling) and `lambda_charge_transfer` (ChargeTransfer). MLInterpolation and MLCorrection
  keep `lambda_interpolate`. A named group adds the suffix `_<group>`. To move a Context to another
  lambda, use `context.setParameter(...)`. `modification.lambda_parameter` gives the name.
- A modification can keep its lambda outside OpenMM and give a function that sets it. EMLE uses
  this, so EMLE windows work with `shared_context=True`.
- Named alchemical groups. The pairs between two groups use the product of their two lambdas.
  Undeclared groups, groups that partly overlap, and atoms that two modifications of one kind
  change give a `ValueError`.
- Each ML group has its own ML forces and its own `lambda_interpolate_<group>` parameter.
- `Alchemist.register_modification(name, cls)`. Entry points can point to the class.
- `Alchemist.application_order()`, which shows the order in which modifications are applied.
- A modification declares the inputs that it needs, for example `inputs = ("topology",)`. The
  strategies give each modification its inputs by name.
- `work_dir=`. Each state writes its files to its own directory, `tmp_fes_ml_sire_*` or
  `tmp_fes_ml_openff_*`, or to `work_dir`. fes-ml never deletes a `work_dir` that you give.
- A documentation site with a user guide and an API reference, and `CONTRIBUTING.md`.
- New examples in `examples/`: MM, ML/MM with mechanical embedding, ML/MM with EMLE, and ML/MM in
  vacuum. Each example has a Slurm script for each window and the scripts for the analysis.

### Changed

- The default creation strategy is `"openff"`, not `"sire"`. Checkpoints from earlier versions
  still restart with the Sire strategy.
- ChargeScaling uses NonbondedForce parameter offsets by default. On the Reference platform the
  energies are the same. On CUDA they move by about 4e-4 kJ/mol in double precision, which is less
  than the difference between CUDA and Reference.
- Checkpoints store counters, reduced potentials, positions, the box and the arguments that
  created the states. They do not store the pickled `FES` object. fes-ml still reads checkpoints
  from earlier versions.
- `import fes_ml` needs only OpenMM, NumPy and networkx. A missing optional package gives an error
  that names the extra to install, when you use the feature.
- `pyproject.toml` declares the core dependencies and the extras `sire`, `openff`, `ml`, `emle`,
  `viz`, `analysis`, `tests`, `dev` and `docs`.
- `environment.yaml` needs OpenMM 8.5 or later and adds pymbar. It pins setuptools below 82,
  because packmol-memgen needs `pkg_resources`. It pins emle-engine to one commit.
- The installation guide explains `CONDA_OVERRIDE_CUDA` for login nodes without a GPU.
- `config_logger()` does not hide the messages of other packages unless
  `FES_ML_FILTER_LOGGERS=1`.
- The modification order does not depend on the order of the keys in the lambda schedule. Each
  modification has a phase. Modifications without a dependency between them are ordered by
  phase, then by name.
- A dependency uses the alchemical atoms of the modification that needs it, unless it has its own
  entry in `modifications_kwargs`.
- `excludes` replaces `skip_dependencies`, which still works.
- `pre_dependencies`, `post_dependencies` and `excludes` are tuples.
- EMLEPotential without a lambda takes the lambda of the MLInterpolation in its group.
- fes-ml checks the lambda schedule before it builds a state. Empty schedules, rows of different
  lengths, values that are not finite numbers, and windows with only `None` give a `ValueError`.
  Values outside 0 to 1 give a warning.
- Invalid arguments give `TypeError`, `ValueError` or `RuntimeError`, not `AssertionError`.
- The Sire strategy computes the energy decomposition only when `FES_ML_LOG_DEVEL=1`.

### Removed

- `Alchemist.add_modification_to_graph`. Use `create_alchemical_graph`.
- The old examples in `examples/sire_strategy`, `examples/openff_strategy` and
  `examples/additional_scripts`.

### Fixed

- Recent Sire releases dropped the dispersion correction from every state.
- The removal of bonded terms failed or was incomplete for `CustomAngleForce`,
  `CustomTorsionForce`, `RBTorsionForce`, `CMAPTorsionForce` and `CustomCompoundBondForce`. This
  changed `IntraMolecularBondedRemoval` and every ML modification. An unsupported bonded force now
  gives `NotImplementedError`.
- Softcore systems failed on the OpenMM CPU platform. A ligand-environment pair that the
  NonbondedForce excludes still got softcore LJ.
- The LJ between two decoupled groups used the lambda of the group that was applied first.
- The OpenFF strategy ignored `partial_charges_method` and always used AM1-BCC charges.
- `emle_kwargs` was ignored. It now works and gives a `DeprecationWarning`.
- EMLEPotential added as a dependency of MLInterpolation got no inputs.
- MLCorrection crashed when the Alchemist built its graph.
- With several groups, shared dependencies could run in the wrong order.
- Per-group `alchemical_atoms` in `modifications_kwargs` crashed, which broke the multi-group
  example in the README.
- Parallel windows overwrote or deleted the files of other windows.
- Checkpoints were written every `checkpoint_frequency - 1` iterations, and
  `checkpoint_frequency=1` crashed. A value of 0 turns checkpoints off.
- Restarts with `recreate_alchemical_states=True` used the Sire strategy and lost the arguments of
  the modifications.
- `FES.set_velocities(window=0)` changed every state.
- `MTS.set_force_groups` crashed without a `force_group_dict`, and it failed on duplicate force
  names.
- `energy_decomposition` failed on duplicate force names or more than 32 forces, and it changed
  the force groups.
- ChargeTransfer failed in vacuum.
- The OpenFF strategy failed with `hydrogen_mass=None` and with a float hydrogen mass and virtual
  sites. It always made a temporary Context, which can take a GPU.
- `create_alchemical_graph` changed the `modifications_kwargs` of the caller.
- Integer temperatures, frictions, timesteps, pressures and hydrogen masses were rejected.
- A modification made without a name raised `AttributeError`, and `repr(Alchemist())` raised
  `TypeError`.
- A modification that needs a lambda but has none gave an unclear `TypeError`. It now gives a
  `ValueError`.
- `MLPotential` copied all its arguments, including topologies and Sire objects.
- The README examples for `minimize` and `run_single_state` were wrong.
