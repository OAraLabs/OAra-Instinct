"""Command-line entry point for the installed console script.

Subcommands:
- ``serve``: run the loopback-only (or in-process ``--local``) NDJSON stdio server.
- ``fetch``: download and SHA-256 verify a pinned local checkpoint.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from . import serve
from ._name import DISTRIBUTION, VERSION
from .embed.pins import fetch as fetch_pin
from .local import LOCAL_PINS, default_models_dir, resolve_pin


def _prog_name() -> str:
    return DISTRIBUTION


def _fetch_main(argv: Sequence[str], *, prog: str) -> int:
    parser = argparse.ArgumentParser(
        prog=prog,
        description="Download and SHA-256 verify a pinned local checkpoint.",
    )
    parser.add_argument(
        "model",
        help=f"Pinned checkpoint alias or repo id ({', '.join(sorted(LOCAL_PINS))}).",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=None,
        help=f"Target cache directory (default: {default_models_dir()}).",
    )
    args = parser.parse_args(list(argv))
    pin = resolve_pin(args.model)
    root = default_models_dir() if args.models_dir is None else args.models_dir.expanduser()
    target = fetch_pin(pin, root)
    print(target)
    return 0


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
            help="Run the loopback-only (or --local in-process) NDJSON stdio server.",
        )
        sub.add_parser(
            "fetch",
            help="Download and SHA-256 verify a pinned local checkpoint.",
        )
        parser.print_help()
        return 0

    if args_list[0] in {"-V", "--version"}:
        print(f"{prog} {VERSION}")
        return 0

    cmd, rest = args_list[0], args_list[1:]
    if cmd == "serve":
        return serve.main(rest, prog=f"{prog} serve")
    if cmd == "fetch":
        return _fetch_main(rest, prog=f"{prog} fetch")

    sys.stderr.write(f"{prog}: unknown command {cmd!r} (expected: serve, fetch)\n")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
