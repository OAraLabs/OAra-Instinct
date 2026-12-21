"""Jev, TypeSafe's hosted decision model, as the WP-3.4b reference backend.

Called through OpenRouter, pinned to ``typesafe/jev-1.13`` with TypeSafe as
the only provider. Hosted strictly as an opt-in evaluation reference over
filtered corpus rows. "Nothing leaves home" stays Prometheus's default, and
this package's local backends keep it.

- :mod:`.client`: the HTTP call, the response cache under ``data/``, the
  spend cap and the served-snapshot record.
- :mod:`.criteria`: the question wording, one line per tool, versioned.
- :mod:`.backend`: the :class:`~..backend.Backend` over both.
"""
