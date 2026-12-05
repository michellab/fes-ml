"""
Protocol files: a complete run in one YAML file.

A protocol file gives the system, the alchemical groups, the modifications, the lambda schedule,
the dynamics, the sampling and the output of a run. :func:`load` reads and checks it, and gives a
:class:`Protocol` with every default filled in (:mod:`~fes_ml.protocol.schema`). The pydantic
models of :mod:`~fes_ml.protocol.models` define the format, and :func:`json_schema` gives its JSON
Schema for editors. :func:`run` runs
it (:mod:`~fes_ml.protocol.runner`), and ``fes-ml run`` does the same from the shell. See the
"Protocol files" page of the user guide for the format.
"""

from .models import ProtocolModel, json_schema
from .runner import analyse_protocol, run
from .schema import SCHEMA, SCHEMA_VERSION, Protocol, ProtocolError, check, describe, load, quantity

__all__ = [
    "SCHEMA",
    "SCHEMA_VERSION",
    "Protocol",
    "ProtocolError",
    "ProtocolModel",
    "analyse_protocol",
    "check",
    "describe",
    "json_schema",
    "load",
    "quantity",
    "run",
]
