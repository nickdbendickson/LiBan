"""The device back ends present on this machine, for LiBan's tests.

OpenCL (PoCL in CI) in double and single precision where a device exists,
and Metal (the GPU on a Mac, else the CPU emulation of its kernels when a
C++ compiler is on PATH). A test module that needs a device calls
``skip_without_backend()`` at import.
"""
import shutil

import pytest

BACKENDS = []
try:
    from liban import _opencl
    if any(f for _, _, f in _opencl.list_devices()):
        BACKENDS += [("opencl", "double"), ("opencl", "single")]
    elif _opencl.list_devices():
        BACKENDS += [("opencl", "single")]
except Exception:
    _opencl = None
try:
    from liban import _metal
    if _metal.metal_available():
        BACKENDS.append(("metal", None))
    elif shutil.which("c++") or shutil.which("g++") or shutil.which("clang++"):
        BACKENDS.append(("metal", _metal.EMULATION))
except Exception:
    _metal = None


def skip_without_backend():
    if not BACKENDS:
        pytest.skip("no OpenCL device and no Metal (or C++ compiler for its emulation)",
                    allow_module_level=True)


def backend_id(b):
    return f"{b[0]}-{b[1] or 'gpu'}"


def attach(d, mode, arg):
    """Select ``mode`` on the domain and build its back end now."""
    d.set_compute_mode(mode)
    if mode == "opencl":
        d._liban_backend = _opencl.attach(d, precision=arg)
    else:
        d._liban_backend = _metal.attach(d, device=arg)
    return d._liban_backend


def tol(mode, arg):
    """Agreement with ANUGA legacy: round-off in fp64, millimetres in fp32."""
    return 1e-6 if (mode == "opencl" and arg == "double") else 5e-3
