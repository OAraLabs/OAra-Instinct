"""The package's name, derived and never spelled out.

Nothing under ``src/`` writes the package or distribution name literally:
every user-visible name (backend names recorded on each decision, logger
names, report titles, CLI prog) derives from ``__name__`` and
``importlib.metadata``. ``pyproject.toml`` holds the distribution and package
names; a rename is ``python scripts/rename_package.py <new-name>``.
``tests/test_name.py`` fails if either literal ever appears under ``src/``.
"""

from __future__ import annotations

from importlib import metadata
from typing import Final

PACKAGE: Final[str] = __name__.partition(".")[0]


def _distribution() -> str:
    try:
        dists = metadata.packages_distributions().get(PACKAGE)
    except Exception:
        dists = None
    if dists:
        return dists[0]
    # Hatchling PEP 660 editable wheels omit top_level.txt and record only a
    # .pth file, so packages_distributions() misses them; fall back to matching
    # console_scripts/entry_points whose target module belongs to PACKAGE.
    try:
        for dist in metadata.distributions():
            for ep in dist.entry_points:
                if ep.module.partition(".")[0] == PACKAGE:
                    name = dist.metadata.get("Name")
                    if name:
                        return name
    except Exception:
        pass
    return PACKAGE


DISTRIBUTION: Final[str] = _distribution()


def _version() -> str:
    for dist in (DISTRIBUTION, PACKAGE):
        try:
            return metadata.version(dist)
        except metadata.PackageNotFoundError:
            continue
    # Running from a bare checkout (or as a standalone script). A version
    # that says so beats a made-up one on every decision it stamps.
    return "0+unknown"


VERSION: Final[str] = _version()
