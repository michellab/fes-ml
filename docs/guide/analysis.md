# Output files and analysis

A [protocol file](protocol.md) runs the analysis at the end of the run, and
`fes-ml analyse protocol.yaml` runs it again on the windows that ran. This page describes the
files and the analysis, for runs from protocol files and from the [Python API](running.md).

## Window output files

Each window writes `<output_prefix>_window_<k>.h5` during the run. The file holds:

| Name | Content |
|---|---|
| `reduced_potentials` | Array of shape (states, samples). Column n is the reduced potential (energy / kT) of sample n of the window, evaluated in all states. fes-ml adds a column at each iteration. |
| `provenance` | The [provenance records](running.md#provenance) of the window, as JSON text. |
| attribute `temperature_K` | The temperature of the window. |
| attribute `state_labels` | One label for each state, as JSON text. |
| attribute `lambda_schedule` | The lambda schedule of the run, as JSON text. |
| attribute `window`, `format` | The index of the window, and the version of the file format. |

A restart continues the file from the checkpoint. fes-ml removes the samples after the
checkpoint, because the run makes them again. To write no files, pass
`FES(write_window_files=False)`.

To read a file, use `fes_ml.io.output.read_window`, or any HDF5 tool:

```python
from fes_ml.io.output import read_window

data = read_window("run_window_3.h5")
data.u_kn.shape, data.temperature_K
```

## Free energies with MBAR

The `fes-ml-analyse` command reads the window files, checks that they come from one run, and
computes the free energies with [pymbar](https://github.com/choderalab/pymbar) (the `analysis`
extra). `fes-ml analyse` with window files in place of a protocol file does the same.

```bash
fes-ml-analyse run_window_*.h5 --json result.json
```

The command prints the free energy of the last state minus that of the first state, in kJ/mol
and kcal/mol, with its statistical uncertainty. It also prints the smallest overlap between
neighbour states. For a replica exchange run, it also prints the fraction of accepted swaps
between neighbour windows, from `<prefix>_replica_exchange.json` next to the window files. For
a decoupling schedule (coupled first, decoupled last), the solvation free
energy is minus this value. You can run the command on windows that are not complete.

The analysis stops with an error when:

- A window has no file, or more than one file.
- The windows have different states, lambda schedules or temperatures.
- The provenance shows other package versions, another fes-ml commit, or another platform or
  integrator. To use these windows together, add `--allow-mixed`. The command then prints a
  warning.

These options select the samples of each window. `--discard n` removes the first n samples.
`--stride n` keeps every n-th sample. Then the equilibrated part of each window is found and
uncorrelated samples are kept, with `pymbar.timeseries`; `--no-decorrelate` turns this off. In a
protocol file, these are `analysis.discard` and `analysis.decorrelate`.

The same from Python:

```python
import glob

from fes_ml import analysis

windows = analysis.load_windows(glob.glob("run_window_*.h5"))
result = analysis.mbar(windows, decorrelate=True)
result.free_energy(unit="kcal/mol"), result.uncertainty(unit="kcal/mol")
result.delta_f      # f_j - f_i in kT, for all pairs of states
result.overlap      # overlap matrix
```

If the run has a [Boresch restraint](binding.md), its window files record the restraint. The
analysis then gives the standard-state correction (`result.standard_state_correction`, in kT) and
the free energy of the leg with the correction (`result.leg_free_energy()`).

### Two legs

With two legs, the command gives the free energy of the first leg minus that of the second leg,
each with its standard-state correction. The uncertainties add in quadrature.

```bash
fes-ml-analyse --leg vacuum vacuum/window_*/*.h5 --leg water water/window_*/*.h5
```

From Python, use `analysis.combine_legs(["vacuum", "water"], [vacuum_result, water_result])`. A
protocol file with [legs](protocol.md#two-legs) does this when the windows of both legs are
complete.

### Results of fes-ml 0.3 and earlier

`fes-ml-analyse` also reads the `.npy` files of earlier versions. These files have no
temperature, so give it:

```bash
fes-ml-analyse U_kln.npy --temperature 298.15            # shape (windows, states, samples)
fes-ml-analyse window_0.npy window_1.npy ... --temperature 298.15   # shape (states, samples), in window order
```

## Free energies from switches

[Non-equilibrium switches](running.md#non-equilibrium-switching) write
`<output_prefix>_switching.h5`:

| Name | Content |
|---|---|
| `forward_work` | The work (in kT) of each switch from the first state to the last state. |
| `reverse_work` | The work (in kT) of each switch from the last state to the first state. |
| `provenance` | The [provenance records](running.md#provenance) of the run, as JSON text. |
| attribute `temperature_K`, `nsteps` | The temperature, and the number of steps of each switch. |
| attribute `state_labels`, `lambda_schedule` | The states and the lambda schedule, as JSON text. |
| attribute `format` | The version of the file format. |

`fes-ml-analyse` reads this file too:

```bash
fes-ml-analyse neq_switching.h5 --json result.json
```

It gives three estimates of the free energy of the last state minus that of the first state:

- `jarzynski_forward`: Jarzynski's equality on the forward works, dF = -ln <exp(-W_F)>.
- `jarzynski_reverse`: the same on the reverse works, dF = ln <exp(-W_R)>.
- `bar`: BAR on the works in both directions (pymbar). This is the maximum-likelihood estimate
  from Crooks' fluctuation theorem, P_F(W) / P_R(-W) = exp(W - dF). Use this estimate when there
  are switches in both directions.

fes-ml shifts the exponential averages by the smallest work, so that large works do not
overflow. The uncertainty of a Jarzynski estimate is the first-order estimate
std(exp(-W)) / (sqrt(N) <exp(-W)>). This estimate is too small when a few switches dominate the
average, that is, when the works spread over more than a few kT. Then make the switches longer.
When the forward and the reverse Jarzynski estimates disagree, they are not converged.

From Python:

```python
from fes_ml import analysis
from fes_ml.io.output import read_switching

data = read_switching("neq_switching.h5")
result = analysis.neq(data.forward_work, data.reverse_work, data.temperature_K)
result.free_energy(), result.uncertainty()             # BAR, in kJ/mol
result.free_energy("jarzynski_forward", unit="kT")
result.estimates                                       # all estimates, in kT
analysis.jarzynski(works), analysis.bar(forward, reverse)
```
