## Running instructions

1. For example inside the `mm` directory, run the simulations by executing the following commands (just adapt `submit_fes_window.slurm` to your system/HPC cluster):

```bash
chmod 750 ./run_fes.sh
./run_fes.sh
```

This command submits one job per window.

2. Once all simulations have finished, compute the free energy with MBAR:

```bash
fes-ml-analyse OUTPUT_*/fes_window_*.h5 --decorrelate
```

Each window writes its reduced potentials to `OUTPUT_<k>/fes_window_<k>.h5` while it runs, so you
can also run this command on the windows that are not finished yet. The command checks that the
windows come from one run, and prints the free energy of the last state minus that of the first,
in kJ/mol and kcal/mol. Add `--json result.json` to keep the full result, with the overlap matrix.
It needs pymbar (`pip install pymbar`, or the `analysis` extra).

## Protocol files

`protocol/benzene_hydration.yaml` runs the same kind of calculation from one YAML file:

```bash
cd protocol
fes-ml validate benzene_hydration.yaml
fes-ml run benzene_hydration.yaml
```

See [Protocol files](https://michellab.github.io/fes-ml/guide/protocol/) in the user guide.
