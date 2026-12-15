"""LiBan: ANUGA with Metal and OpenCL GPU back ends.

LiBan keeps ANUGA's Python API. ``import liban as anuga`` works for existing
ANUGA scripts, and ``import anuga`` keeps working too, because LiBan ships the
ANUGA package it is forked from (4.2.0).

Copyright 2026 PierreD. Apache License 2.0. See NOTICE.
"""

from anuga import *  # noqa: F401,F403  (ANUGA's public API, unchanged)
from anuga import __version__ as anuga_version  # noqa: F401

from .backends import available_backends, backend_info  # noqa: F401

__version__ = "0.1.0"

__all__ = ["anuga_version", "available_backends", "backend_info", "__version__"]
