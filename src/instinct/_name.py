"""The package's name, derived and never spelled out.

The product name is pending a trademark check. So nothing under ``src/``
writes it down: every user-visible name (backend names recorded on each
decision, logger names, report titles) derives from the import package's
own ``__name__``. ``pyproject.toml`` holds the name; a rename is
``python scripts/rename_package.py <new-name>``. ``tests/test_name.py``
fails if the literal ever appears under ``src/``.
"""

from __future__ import annotations

from importlib import metadata
from typing import Final

PACKAGE: Final[str] = __name__.partition(".")[0]


def _version() -> str:
    try:
        return metadata.version(PACKAGE)
    except metadata.PackageNotFoundError:
        # Running from a bare checkout (or as a standalone script). A version
        # that says so beats a made-up one on every decision it stamps.
        return "0+unknown"


VERSION: Final[str] = _version()
