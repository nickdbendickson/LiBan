"""Registry of LiBan compute back ends.

ANUGA 4.2 ships two CPU modes, ``legacy`` and ``unified``, plus an OpenMP
target-offload ``gpu`` mode for NVIDIA builds. LiBan adds ``opencl`` and
``metal``. A back end is available when its module imports and, for Metal,
when a Metal GPU is present (macOS with pyobjc-framework-Metal).
"""

import importlib
import platform

# name -> (module that must import for the back end to exist, description)
_BACKENDS = {
    "legacy": (None, "ANUGA CPU (OpenMP), default"),
    "unified": (None, "ANUGA unified C kernel layer on the CPU"),
    "opencl": ("liban._opencl", "LiBan OpenCL (Intel Arc, AMD Radeon, CPU drivers)"),
    "metal": ("liban._metal", "LiBan Apple Metal (Apple Silicon GPUs)"),
}


def _importable(mod):
    if mod is None:
        return True
    try:
        importlib.import_module(mod)
        return True
    except ImportError:
        return False


def available_backends():
    """Names of the back ends that can run in this install."""
    out = []
    for name, (mod, _) in _BACKENDS.items():
        if name == "metal" and platform.system() != "Darwin":
            continue
        if not _importable(mod):
            continue
        if name == "metal":
            from liban._metal import metal_available
            if not metal_available():
                continue
        out.append(name)
    return out


def backend_info():
    """One dict per known back end: name, description, available."""
    have = set(available_backends())
    return [{"name": n, "description": d, "available": n in have}
            for n, (_, d) in _BACKENDS.items()]
