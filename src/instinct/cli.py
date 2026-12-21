"""Command-line entry point for the installed console script.

Subcommands:
- ``serve``: run the loopback-only NDJSON stdio decision server for Prometheus.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from . import serve
from ._name import DISTRIBUTION, VERSION


def _prog_name() -> str:
    return DISTRIBUTION


def main(argv: Sequence[str] | None = None) -> int:
    prog = _prog_name()
    args_list = list(sys.argv[1:] if argv is None else argv)

    if not args_list or args_list[0] in {"-h", "--help"}:
        parser = argparse.ArgumentParser(
            prog=prog,
            description="Local System-1 decision pillar for OAra Prometheus.",
        )
        parser.add_argument(
            "-V",
            "--version",
            action="version",
            version=f"{prog} {VERSION}",
        )
        sub = parser.add_subparsers(dest="command", metavar="COMMAND")
        sub.add_parser(
            "serve",
            help="Run the loopback-only NDJSON stdio decision server.",
        )
        parser.print_help()
        return 0

    if args_list[0] in {"-V", "--version"}:
        print(f"{prog} {VERSION}")
        return 0

    cmd, rest = args_list[0], args_list[1:]
    if cmd == "serve":
        return serve.main(rest, prog=f"{prog} serve")

    sys.stderr.write(f"{prog}: unknown command {cmd!r} (expected: serve)\n")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
