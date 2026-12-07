# Logging

When you import fes-ml, it does not configure logging. So it does not change the log output of
your application. To print the progress messages of fes-ml in a script, call `config_logger()`
one time:

```python
from fes_ml import config_logger

config_logger()
```

The `fes-ml` command calls it for you.

| Environment variable | Effect |
|---|---|
| `FES_ML_LOG_LEVEL` | log level of fes-ml's messages, default `DEBUG` (all of them); `INFO` for less. Other packages show `INFO` and above |
| `FES_ML_FILTER_LOGGERS=1` | show only the messages of fes-ml, not those of other packages |
| `FES_ML_LOG_DEVEL=1` | log the energy decomposition of each state before and after the modifications |

The energy decomposition is off by default, because it is expensive, mostly with ML potentials:
each force group needs its own evaluation.
