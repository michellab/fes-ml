# Output files and analysis

## Window output files

Each window writes `<output_prefix>_window_<k>.h5` while it runs. The file holds:

| Name | Content |
|---|---|
| `reduced_potentials` | Array of shape (states, samples). Column *n* is the reduced potential (energy / kT) of sample *n* of the window, evaluated in every state. fes-ml adds a column at each iteration. |
| `provenance` | The [provenance records](running.md#provenance) of the window, as JSON text. |
| attribute `temperature_K` | The temperature of the window. |
| attribute `state_labels` | One label for each state, as JSON text. |
| attribute `lambda_schedule` | The lambda schedule of the run, as JSON text. |
| attribute `window`, `format` | The index of the window, and the version of the file format. |

A restart continues the file from the checkpoint. The samples after the checkpoint are removed,
because the run makes them again. Pass `FES(write_window_files=False)` to write no files.

Read a file with `fes_ml.output.read_window`, or with any HDF5 tool:

```python
from fes_ml.output import read_window

data = read_window("run_window_3.h5")
data.u_kn.shape, data.temperature_K
```

## Free energies with MBAR

The `fes-ml-analyse` command reads the window files, checks that they belong to one run, and
computes the free energies with [pymbar](https://github.com/choderalab/pymbar) (the `analysis`
extra):

```bash
fes-ml-analyse run_window_*.h5 --decorrelate --json result.json
```

It prints the free energy of the last state minus that of the first, in kJ/mol and kcal/mol, with
its statistical uncertainty, and the smallest overlap between neighbouring states. For a
decoupling schedule (coupled first, decoupled last), the solvation free energy is minus this value.

The checks stop the analysis when:

- a window has no file, or more than one;
- the windows have different states, lambda schedules or temperatures;
- the provenance shows other package versions, another fes-ml commit, or another platform or
  integrator. Add `--allow-mixed` to use these windows together. The command then prints a warning.

Options choose the samples of each window: `--discard n` removes the first *n* samples, and
`--stride n` keeps every *n*-th sample. `--decorrelate` then finds the equilibrated part of each
window and keeps uncorrelated samples, with `pymbar.timeseries`.

The same from Python:

```python
from fes_ml import analysis

windows = analysis.load_windows(glob.glob("run_window_*.h5"))
result = analysis.mbar(windows, decorrelate=True)
result.free_energy(unit="kcal/mol"), result.uncertainty(unit="kcal/mol")
result.delta_f      # f_j - f_i in kT, for all pairs of states
result.overlap      # overlap matrix
```

If the run has a [Boresch restraint](binding.md), its window files record it, and the analysis
gives the standard-state correction (`result.standard_state_correction`, in kT) and the free
energy of the leg with it (`result.leg_free_energy()`).

### Two legs

With two legs, the command gives the free energy of the first leg minus that of the second, each
with its standard-state correction. The uncertainties add in quadrature:

```bash
fes-ml-analyse --leg vacuum vacuum/window_*/*.h5 --leg water water/window_*/*.h5
```

From Python: `analysis.combine_legs(["vacuum", "water"], [vacuum_result, water_result])`. A
protocol file with [legs](protocol.md#two-legs) does this when its windows are complete.

### Results of fes-ml 0.3 and earlier

`fes-ml-analyse` also reads the `.npy` files of earlier versions. These files have no temperature,
so give it:

```bash
fes-ml-analyse U_kln.npy --temperature 298.15            # shape (windows, states, samples)
fes-ml-analyse window_0.npy window_1.npy ... --temperature 298.15   # shape (states, samples), in window order
```

## Free energies from switches

[Non-equilibrium switches](running.md#non-equilibrium-switching) write
`<output_prefix>_switching.h5`:

| Name | Content |
|---|---|
| `forward_work` | The work (in kT) of each switch from the first state to the last. |
| `reverse_work` | The work (in kT) of each switch from the last state to the first. |
| `provenance` | The [provenance records](running.md#provenance) of the run, as JSON text. |
| attribute `temperature_K`, `nsteps` | The temperature, and the number of steps of each switch. |
| attribute `state_labels`, `lambda_schedule` | The states and the lambda schedule, as JSON text. |
| attribute `format` | The version of the file format. |

`fes-ml-analyse` takes this file too:

```bash
fes-ml-analyse neq_switching.h5 --json result.json
```

It gives three estimates of the free energy of the last state minus that of the first:

- `jarzynski_forward`: Jarzynski's equality on the forward works, dF = -ln <exp(-W_F)>;
- `jarzynski_reverse`: the same on the reverse works, dF = ln <exp(-W_R)>;
- `bar`: BAR on both (pymbar), the maximum-likelihood estimate from Crooks' fluctuation theorem
  P_F(W) / P_R(-W) = exp(W - dF). Use this one when there are switches in both directions.

The exponential averages are computed with a shift by the smallest work, so that large works do
not overflow. The uncertainty of a Jarzynski estimate is the first-order estimate
std(exp(-W)) / (sqrt(N) <exp(-W)>); it is too small when a few switches dominate the average, that
is, when the works spread over more than a few kT. Then make the switches longer. When the
forward and the reverse Jarzynski estimates disagree, they are not converged.

From Python:

```python
from fes_ml import analysis
from fes_ml.output import read_switching

data = read_switching("neq_switching.h5")
result = analysis.neq(data.forward_work, data.reverse_work, data.temperature_K)
result.free_energy(), result.uncertainty()             # BAR, in kJ/mol
result.free_energy("jarzynski_forward", unit="kT")
result.estimates                                       # every estimate, in kT
analysis.jarzynski(works), analysis.bar(forward, reverse)
```
