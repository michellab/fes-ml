"""
The ``fes-ml`` command.

- ``fes-ml validate protocol.yaml``: check a protocol file. With ``--resolved``, print it with every
  default.
- ``fes-ml run protocol.yaml [--window k ...]``: run a protocol, or some of its windows.
- ``fes-ml analyse protocol.yaml``: compute the free energies of a protocol run. ``fes-ml analyse``
  also takes window files, as ``fes-ml-analyse`` does.
"""

import argparse
import json
import sys
from typing import List, Optional, Sequence

from .. import protocol as _protocol
from ..io.log import config_logger
from .analyse import main as analyse_files, print_result


def main(argv: Optional[Sequence[str]] = None) -> int:
    """
    Run the ``fes-ml`` command.

    Parameters
    ----------
    argv : sequence of str, optional
        The command-line arguments. If None, the arguments of the process are used.

    Returns
    -------
    int
        The exit status: 0 on success, 2 for a protocol error.
    """
    parser = argparse.ArgumentParser(prog="fes-ml", description="Alchemical free-energy simulations with ML/MM potentials.")
    commands = parser.add_subparsers(dest="command", required=True)

    validate = commands.add_parser("validate", help="check a protocol file")
    validate.add_argument("protocol")
    validate.add_argument("--resolved", action="store_true", help="print the protocol with every default")

    run = commands.add_parser("run", help="run a protocol")
    run.add_argument("protocol")
    run.add_argument("--window", type=int, action="append", help="run this window only (give it more than once for more windows)")
    run.add_argument("--no-analysis", action="store_true", help="do not compute the free energies when all windows are complete")

    commands.add_parser("schema", help="print the JSON Schema of protocol files, for editors")

    analyse = commands.add_parser("analyse", help="free energies of a protocol run, or of window files")
    analyse.add_argument("inputs", nargs="+", help="a protocol file, or window files (as for fes-ml-analyse)")

    args, extra = parser.parse_known_args(argv)
    if args.command != "analyse" and extra:
        parser.error(f"unrecognised arguments: {' '.join(extra)}")

    try:
        if args.command == "validate":
            protocol = _protocol.load(args.protocol)
            if args.resolved:
                print(protocol.to_yaml(), end="")
            else:
                print(f"{args.protocol} is valid.")
                for key, value in _protocol.describe(protocol):
                    print(f"  {key:12s} {value}")
            return 0

        if args.command == "schema":
            print(json.dumps(_protocol.json_schema(), indent=1))
            return 0

        if args.command == "run":
            config_logger()
            protocol = _protocol.load(args.protocol)
            result = _protocol.run(protocol, windows=args.window, analyse=not args.no_analysis)
            if result is not None:
                print_result(result)
            return 0

        return _analyse(list(args.inputs) + extra)
    except _protocol.ProtocolError as error:
        print(f"fes-ml: {error}", file=sys.stderr)
        return 2
    except ValueError as error:
        if args.command != "analyse":
            raise
        print(f"fes-ml: {error}", file=sys.stderr)
        return 2


def _analyse(inputs: List[str]) -> int:
    """
    Analyse a protocol file, or window files.

    Parameters
    ----------
    inputs : list of str
        One protocol file (``.yaml`` or ``.yml``), or the arguments for ``fes-ml-analyse``.

    Returns
    -------
    int
        The exit status: 0 on success.
    """
    protocols = [path for path in inputs if path.endswith((".yaml", ".yml"))]
    if protocols and len(inputs) > 1:
        raise _protocol.ProtocolError("give a protocol file alone: set the analysis options in its analysis section.")
    if protocols:
        protocol = _protocol.load(inputs[0])
        print_result(_protocol.analyse_protocol(protocol))
        return 0
    return analyse_files(inputs)


if __name__ == "__main__":
    raise SystemExit(main())
