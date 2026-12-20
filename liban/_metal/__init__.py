"""LiBan Metal back end: the whole ANUGA DE time step on an Apple GPU.

Selected with ``domain.set_compute_mode('metal')``. The kernels in
``kernels/anuga_de.metal`` are generated from the same sliced ANUGA loop bodies
as the OpenCL back end (``tools/gen_liban_opencl.py``), and the host side is
shared with it (``liban._device.DeviceBackend``): the same step sequence, the
same arguments in the same order. What differs is the GPU API, driven here
through pyobjc's Metal bindings (``pip install pyobjc-framework-Metal``).

Metal has no double precision, so this back end always runs in single
precision with the local datum of the OpenCL single path (stage and bed
relative to the mean bed, coordinates relative to the lower-left corner).

Apple GPUs share memory with the CPU, so every buffer is created with shared
storage and the host reads and writes it in place; there are no copies, only a
wait for the GPU before the host touches a buffer.

Testing without a Mac: ``LIBAN_METAL_DEVICE=cpu-emulation`` (or
``device='cpu-emulation'``) compiles the same .metal file as plain C++ with the
system compiler and runs each kernel as a loop on the CPU. It exercises the
generated kernel code and this driver's argument packing; it says nothing
about Metal's compiler or speed. The compiled library is kept in a private
per-user directory (``LIBAN_METAL_EMU_CACHE`` to choose it).

Copyright 2026 PierreD. Apache License 2.0 (see NOTICE).
"""

import ctypes
import getpass
import hashlib
import os
import platform
import stat
import struct
import subprocess
import tempfile

import numpy as np

from liban._device import LOCAL_SIZE, REDUCE_GROUPS, DeviceBackend

KERNEL_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "anuga_de.metal")
EMULATION = "cpu-emulation"

try:  # pyobjc-framework-Metal; only on macOS
    import Metal
except Exception:  # pragma: no cover - not macOS, or pyobjc missing
    Metal = None


def metal_available():
    """True if a Metal GPU can be used from this Python."""
    if Metal is None or platform.system() != "Darwin":
        return False
    try:
        return Metal.MTLCreateSystemDefaultDevice() is not None
    except Exception:
        return False


def list_devices():
    """Names of the Metal GPUs (empty where Metal is unavailable)."""
    if not metal_available():
        return []
    devs = Metal.MTLCopyAllDevices() or [Metal.MTLCreateSystemDefaultDevice()]
    return [str(d.name()) for d in devs]


class _Buf:
    """A device buffer: ``arr`` is the host view of its memory."""

    __slots__ = ("arr", "mtl")

    def __init__(self, arr, mtl=None):
        self.arr = arr
        self.mtl = mtl


def _read_source():
    with open(KERNEL_FILE) as f:
        return f.read()


class _MetalRuntime:
    """Compiles the kernels and encodes dispatches on one Metal device."""

    emulated = False

    def __init__(self, device=None):
        if not metal_available():
            raise RuntimeError("LiBan Metal: no Metal GPU here (needs macOS and pyobjc-framework-Metal)")
        want = device if device is not None else os.environ.get("LIBAN_METAL_DEVICE")
        dev = Metal.MTLCreateSystemDefaultDevice()
        if want:
            devs = list(Metal.MTLCopyAllDevices() or [dev])
            if str(want).isdigit():
                dev = devs[int(want)]
            else:
                match = [d for d in devs if str(want).lower() in str(d.name()).lower()]
                if not match:
                    raise RuntimeError(f"LiBan Metal: no device matching {want!r}; "
                                       f"have {[str(d.name()) for d in devs]}")
                dev = match[0]
        self.dev = dev
        self.name = str(dev.name())
        opts = Metal.MTLCompileOptions.alloc().init()
        # No fast math: the gate is agreement with ANUGA's C to round-off.
        if hasattr(opts, "setMathMode_"):
            opts.setMathMode_(0)                  # MTLMathModeSafe (macOS 15+)
        else:
            opts.setFastMathEnabled_(False)
        lib, err = dev.newLibraryWithSource_options_error_(_read_source(), opts, None)
        if lib is None:
            raise RuntimeError(f"LiBan Metal: kernel compile failed:\n{err}")
        self.pso, self.tg = {}, {}
        for name in lib.functionNames():
            name = str(name)
            fn = lib.newFunctionWithName_(name)
            pso, err = dev.newComputePipelineStateWithFunction_error_(fn, None)
            if pso is None:
                raise RuntimeError(f"LiBan Metal: pipeline {name} failed:\n{err}")
            self.pso[name] = pso
            self.tg[name] = int(min(256, pso.maxTotalThreadsPerThreadgroup()))
        self.queue = dev.newCommandQueue()
        self.cb = self.enc = None
        self._bound = {}
        self._pso_bound = None

    def buffer(self, host):
        nbytes = int(host.nbytes)
        mtl = self.dev.newBufferWithBytes_length_options_(host.tobytes(), nbytes,
                                                          Metal.MTLResourceStorageModeShared)
        if mtl is None:
            raise MemoryError(f"LiBan Metal: could not allocate {nbytes} bytes on {self.name}")
        arr = np.frombuffer(mtl.contents().as_buffer(nbytes), dtype=host.dtype, count=host.size)
        if not arr.flags.writeable:
            arr.setflags(write=True)
        return _Buf(arr, mtl)

    def _encoder(self):
        if self.enc is None:
            self.cb = self.queue.commandBuffer()
            self.enc = self.cb.computeCommandEncoder()   # serial: dispatches run in order
            self._bound = {}
            self._pso_bound = None
        return self.enc

    def _bind(self, name, params, bufs):
        enc = self._encoder()
        if self._pso_bound != name:
            enc.setComputePipelineState_(self.pso[name])
            self._pso_bound = name
        enc.setBytes_length_atIndex_(params, len(params), 0)
        bound = self._bound
        for i, b in enumerate(bufs, start=1):
            if bound.get(i) is not b:      # bindings persist across dispatches in one encoder
                enc.setBuffer_offset_atIndex_(b.mtl, 0, i)
                bound[i] = b
        return enc

    def dispatch(self, name, n, params, bufs):
        if n <= 0:
            return
        enc = self._bind(name, params, bufs)
        enc.dispatchThreads_threadsPerThreadgroup_(Metal.MTLSizeMake(n, 1, 1),
                                                   Metal.MTLSizeMake(self.tg[name], 1, 1))

    def dispatch_groups(self, name, groups, local, params, bufs):
        enc = self._bind(name, params, bufs)
        enc.dispatchThreadgroups_threadsPerThreadgroup_(Metal.MTLSizeMake(groups, 1, 1),
                                                        Metal.MTLSizeMake(local, 1, 1))

    def flush(self):
        """Run what is encoded and wait; the host may then touch any buffer."""
        if self.enc is None:
            return
        self.enc.endEncoding()
        self.cb.commit()
        self.cb.waitUntilCompleted()
        cb, self.cb, self.enc = self.cb, None, None
        if cb.status() == Metal.MTLCommandBufferStatusError:
            raise RuntimeError(f"LiBan Metal: GPU command buffer failed: {cb.error()}")


EMU_CACHE_ENV = "LIBAN_METAL_EMU_CACHE"


def _require_private(path, directory):
    """Refuse a cache path another local user could have planted or changed.

    The compiled kernels are loaded with ``ctypes``, so the directory and the
    shared object must be a regular directory/file (no symlink) and, where the
    OS has file owners, ours and not writable by group or others.
    """
    what = "directory" if directory else "file"
    st = os.lstat(path)
    if stat.S_ISLNK(st.st_mode):
        raise RuntimeError(f"LiBan Metal emulation: cache {what} {path!r} is a symlink; "
                           f"set {EMU_CACHE_ENV} to a private directory")
    if directory and not stat.S_ISDIR(st.st_mode):
        raise RuntimeError(f"LiBan Metal emulation: cache path {path!r} is not a directory")
    if not directory and not stat.S_ISREG(st.st_mode):
        raise RuntimeError(f"LiBan Metal emulation: cached kernel {path!r} is not a regular file")
    if hasattr(os, "getuid"):
        if st.st_uid != os.getuid():
            raise RuntimeError(f"LiBan Metal emulation: cache {what} {path!r} is owned by uid "
                               f"{st.st_uid}, not {os.getuid()}; set {EMU_CACHE_ENV} to a private directory")
        if st.st_mode & 0o022:
            raise RuntimeError(f"LiBan Metal emulation: cache {what} {path!r} is writable by group or "
                               f"others (mode {stat.S_IMODE(st.st_mode):o}); set {EMU_CACHE_ENV} to a "
                               f"private directory")


def emu_cache_dir():
    """The per-user directory the emulation keeps its compiled kernels in.

    ``LIBAN_METAL_EMU_CACHE`` names it; otherwise it is
    ``<tempdir>/liban_metal_emu-<uid or user name>``, created mode 0700. It
    is checked with :func:`_require_private` before use: a shared, predictable
    path in the temp directory would let another user of the machine put a
    library there under the name the next run loads.
    """
    path = os.environ.get(EMU_CACHE_ENV)
    if not path:
        owner = str(os.getuid()) if hasattr(os, "getuid") else getpass.getuser()
        path = os.path.join(tempfile.gettempdir(), f"liban_metal_emu-{owner}")
    os.makedirs(path, mode=0o700, exist_ok=True)
    _require_private(path, directory=True)
    return path


class _EmuRuntime:
    """The .metal source compiled as C++ and run on the CPU (tests only)."""

    emulated = True
    name = "CPU emulation of the Metal kernels"

    def __init__(self):
        src = _read_source()
        cxx = os.environ.get("CXX", "c++")
        flags = ["-O2", "-std=c++17", "-shared", "-fPIC", "-ffp-contract=off", "-fno-fast-math",
                 "-DLIBAN_METAL_CPU_EMU", "-w"]
        key = hashlib.sha256((src + cxx + " ".join(flags)).encode()).hexdigest()[:16]
        cache = emu_cache_dir()
        so = os.path.join(cache, f"anuga_de_{key}.so")
        if not os.path.lexists(so):
            tmp = so + f".{os.getpid()}.tmp"
            subprocess.run([cxx, *flags, "-x", "c++", KERNEL_FILE, "-o", tmp], check=True)
            # The compiler creates its output 0777 & ~umask, so under a
            # group-writable umask (0002, the default for ordinary users on
            # Ubuntu and Fedora desktops) the library would come out 0775
            # and fail the check below on every run. Make it ours alone
            # before it takes the name the next run loads.
            os.chmod(tmp, 0o700)
            os.replace(tmp, so)
        _require_private(so, directory=False)
        self.lib = ctypes.CDLL(so)
        self._fn = {}

    def buffer(self, host):
        return _Buf(np.array(host, copy=True))

    def dispatch(self, name, n, params, bufs):
        if n <= 0:
            return
        fn = self._fn.get(name)
        if fn is None:
            fn = self._fn[name] = getattr(self.lib, "emu_" + name)
            fn.restype = None
            fn.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint]
        ptrs = (ctypes.c_void_p * max(len(bufs), 1))(*[b.arr.ctypes.data for b in bufs])
        fn(params, ptrs, n)

    def flush(self):
        pass


class MetalBackend(DeviceBackend):
    """The DE step on an Apple GPU through Metal (single precision)."""

    LABEL = "LiBan Metal"
    idx_dtype = np.int32          # kernels index with 32-bit ints on Metal

    def _init_device(self, device, precision):
        req = str(precision if precision is not None else "auto").lower()
        if req not in ("auto", "single", ""):
            raise RuntimeError("LiBan Metal: Metal has no double precision; precision must be 'single'")
        self.precision = "single"
        self.single = True
        want = device if device is not None else os.environ.get("LIBAN_METAL_DEVICE")
        if want is not None and str(want).lower() == EMULATION:
            self.rt = _EmuRuntime()
        else:
            self.rt = _MetalRuntime(want)
        self.device_label = f"{self.rt.name} (Metal)" if not self.rt.emulated else self.rt.name

    # ------------------------------------------------------------ device API
    def _buf(self, host, rw=True):
        host = np.ascontiguousarray(host).ravel()
        if host.size == 0:
            host = np.zeros(1, dtype=host.dtype)
        return self.rt.buffer(host)

    def _zeros(self, n, dtype=None):
        return self._buf(np.zeros(max(int(n), 1), dtype=dtype or self.real))

    def _write(self, buf, host):
        self.rt.flush()
        host = np.asarray(host).ravel()
        buf.arr[:host.size] = host

    def _read(self, buf, out):
        self.rt.flush()
        out[...] = buf.arr[:out.size].reshape(out.shape)

    def _finish(self):
        self.rt.flush()

    @staticmethod
    def _pack(args):
        """Scalars -> the kernel's params struct (4-byte fields in argument order)."""
        fmt, vals, bufs = "<", [], []
        for a in args:
            if isinstance(a, _Buf):
                bufs.append(a)
            elif isinstance(a, (bool, int, np.integer)):
                v = int(a)
                if not -2**31 <= v < 2**31:
                    raise OverflowError(f"LiBan Metal: integer argument {v} does not fit in 32 bits")
                fmt += "i"
                vals.append(v)
            elif isinstance(a, (float, np.floating)):
                fmt += "f"
                vals.append(float(a))
            else:
                raise TypeError(f"LiBan Metal: unsupported kernel argument {type(a).__name__}")
        return struct.pack(fmt, *vals), bufs

    def _run(self, name, n, *args):
        params, bufs = self._pack(args)
        self.rt.dispatch(name, int(n), params, bufs)

    def _reduce(self, kernel, src, dst):
        if self.rt.emulated:
            # No threadgroups on the CPU: finish it here (group 0 holds it all).
            self.rt.flush()
            x = src.arr[:self.n]
            if kernel == "liban_min_reduce":
                dst.arr[:] = np.inf
                dst.arr[0] = x.min()
            else:
                dst.arr[:] = 0.0
                dst.arr[0] = x.sum(dtype=np.float32)
            return
        params, _ = self._pack((np.int32(self.n),))
        self.rt.dispatch_groups(kernel, REDUCE_GROUPS, LOCAL_SIZE, params, [src, dst])

def attach(domain, device=None, precision=None, verbose=False):
    """Build the Metal back end for a domain whose boundaries are set."""
    return MetalBackend(domain, device=device, precision=precision, verbose=verbose)
