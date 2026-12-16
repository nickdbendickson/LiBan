"""LiBan OpenCL back end: the whole ANUGA DE time step on an OpenCL device.

Selected with ``domain.set_compute_mode('opencl')``. The kernels are generated
from ANUGA's unified C kernel layer (see ``tools/gen_liban_opencl.py``), so a
step runs the same expressions in the same order as ANUGA's 'unified' mode:

    prepare (protect + centroid pass) -> edge reconstruction -> boundaries
    -> fluxes -> min time step -> Manning friction + update [-> RK2 average]

Only the time step comes back to the host each step. Centroid values come back
at yield steps and around host-side fractional-step operators.

Scope: euler (DE0) and rk2 (DE1) time stepping; Reflective, Transmissive,
Dirichlet and Time boundaries; flat or no Manning friction; riverwalls.
Anything else raises NotImplementedError naming it.

Precision
---------
The kernels are dual precision (one source, ``REAL`` working type). The back
end runs in one of two modes, chosen per device:

* ``double`` -- needs ``cl_khr_fp64``; bit-for-bit the ANUGA C algorithm.
* ``single`` -- for GPUs with no fp64 (Apple Metal via its OpenCL-like path,
  many consumer cards). To hold accuracy in fp32, stage and bed are stored
  relative to a local datum ``Z0`` (the mean bed) and the mesh coordinates
  relative to a local origin ``O`` (the lower-left corner). Both shifts cancel
  exactly in real arithmetic -- every kernel expression is a difference of
  stage/bed or of coordinates -- and lift fp32 accuracy by ~25x (see the
  feasibility note). ``Z0``/``O`` are 0 in double mode, so the path is shared.

``precision='auto'`` (default) picks double when the device has fp64, else
single. Force it with ``precision=`` or ``LIBAN_OPENCL_PRECISION``.

Copyright 2026 PierreD. Apache License 2.0 (see NOTICE).
"""

import os

import numpy as np
import pyopencl as cl

from liban._device import LOCAL_SIZE, REDUCE_GROUPS, SUPPORTED_BOUNDARIES, DeviceBackend, _i32  # noqa: F401

KERNEL_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "anuga_de.cl")


def list_devices():
    """(platform, device, has_fp64) for every OpenCL device."""
    out = []
    for p in cl.get_platforms():
        for d in p.get_devices():
            out.append((p.name, d.name, bool(d.double_fp_config)))
    return out


def _list_all():
    return [d for p in cl.get_platforms() for d in p.get_devices()]


def _pick_device(device=None):
    """Device by index or name substring; default prefers a GPU."""
    want = device if device is not None else os.environ.get("LIBAN_OPENCL_DEVICE")
    devs = _list_all()
    if not devs:
        raise RuntimeError("LiBan OpenCL: no OpenCL devices found")
    if want is not None and str(want) != "":
        if str(want).isdigit():
            return devs[int(want)]
        for d in devs:
            if str(want).lower() in d.name.lower():
                return d
        raise RuntimeError(f"LiBan OpenCL: no device matching {want!r}; have {[d.name for d in devs]}")
    gpus = [d for d in devs if d.type & cl.device_type.GPU]
    # Prefer a GPU, and among GPUs one with fp64 (lets 'auto' stay in double).
    for pool in (gpus, devs):
        fp64 = [d for d in pool if d.double_fp_config]
        if fp64:
            return fp64[0]
    return (gpus or devs)[0]


class OpenCLBackend(DeviceBackend):
    """The DE step on an OpenCL device (pyopencl)."""

    LABEL = "LiBan OpenCL"
    idx_dtype = np.int64

    def _init_device(self, device, precision):
        self.device = _pick_device(device)
        has_fp64 = bool(self.device.double_fp_config)
        req = precision if precision is not None else os.environ.get("LIBAN_OPENCL_PRECISION", "auto")
        req = str(req).lower()
        if req in ("auto", ""):
            req = "double" if has_fp64 else "single"
        if req == "double" and not has_fp64:
            raise RuntimeError(f"LiBan OpenCL: device {self.device.name!r} has no double precision "
                               f"(cl_khr_fp64); use precision='single'")
        if req not in ("double", "single"):
            raise ValueError(f"LiBan OpenCL: precision must be 'double', 'single' or 'auto', not {req!r}")
        self.precision = req
        self.single = (req == "single")
        self.device_label = f"{self.device.name} ({self.device.platform.name})"

        self.ctx = cl.Context([self.device])
        self.queue = cl.CommandQueue(self.ctx)
        with open(KERNEL_FILE) as f:
            src = f.read()
        opts = ["-cl-fp32-correctly-rounded-divide-sqrt"]
        if self.single:
            opts.append("-DLIBAN_SINGLE")
        # No fast-math: the gate is agreement with ANUGA's C to round-off.
        self.prg = cl.Program(self.ctx, src).build(options=opts)
        self.k = {kk.function_name: kk for kk in self.prg.all_kernels()}

    # ------------------------------------------------------------ device API
    def _buf(self, host, rw=True):
        mf = cl.mem_flags
        flags = (mf.READ_WRITE if rw else mf.READ_ONLY) | mf.COPY_HOST_PTR
        if host.size == 0:
            host = np.zeros(1, dtype=host.dtype)
        return cl.Buffer(self.ctx, flags, hostbuf=host)

    def _zeros(self, n, dtype=None):
        return self._buf(np.zeros(max(int(n), 1), dtype=dtype or self.real))

    def _write(self, buf, host):
        cl.enqueue_copy(self.queue, buf, host)

    def _read(self, buf, out):
        cl.enqueue_copy(self.queue, out, buf)

    def _finish(self):
        self.queue.finish()

    def _run(self, name, n, *args):
        gs = ((int(n) + LOCAL_SIZE - 1) // LOCAL_SIZE) * LOCAL_SIZE
        self.k[name](self.queue, (gs,), (LOCAL_SIZE,), *args)

    def _min_dt(self):
        self.k["liban_min_reduce"](self.queue, (REDUCE_GROUPS * LOCAL_SIZE,), (LOCAL_SIZE,),
                                   np.int64(self.n), self.cell_dt, self.partial,
                                   cl.LocalMemory(self.realsize * LOCAL_SIZE))
        cl.enqueue_copy(self.queue, self.partial_host, self.partial)   # blocking
        return float(self.partial_host.min())


def attach(domain, device=None, precision=None, verbose=False):
    """Build the OpenCL back end for a domain whose boundaries are set."""
    return OpenCLBackend(domain, device=device, precision=precision, verbose=verbose)
