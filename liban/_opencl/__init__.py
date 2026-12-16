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

KERNEL_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "anuga_de.cl")

SUPPORTED_BOUNDARIES = ("Reflective_boundary", "Transmissive_boundary",
                        "Dirichlet_boundary", "Time_boundary")
LOCAL_SIZE = 64          # work-group size for the min reduction
REDUCE_GROUPS = 256      # partial minima the host finishes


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


def _i64(a):
    return np.ascontiguousarray(a, dtype=np.int64).ravel()


def _i32(a):
    return np.ascontiguousarray(a, dtype=np.int32).ravel()


class OpenCLBackend:
    """Device copy of one ANUGA domain plus the step loop that runs on it."""

    def __init__(self, domain, device=None, precision=None, verbose=False):
        self.domain = domain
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
        self.real = np.float32 if self.single else np.float64
        self.realsize = 4 if self.single else 8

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

        self._check_supported()
        self._set_datum()
        self._alloc()
        self._init_boundaries()
        self.upload_state()
        self.host_dirty = False
        if verbose:
            print(f"LiBan OpenCL: {self.device.name} ({self.device.platform.name}), "
                  f"{self.precision}, {self.n} triangles, {self.nb} boundary edges"
                  + (f", datum Z0={self.Z0:.3f} O=({self.Ox:.1f},{self.Oy:.1f})" if self.single else ""))

    # ------------------------------------------------------------------ setup
    def _check_supported(self):
        d = self.domain
        bad = sorted({B.__class__.__name__ for B in d.boundary_map.values()
                      if B is not None and B.__class__.__name__ not in SUPPORTED_BOUNDARIES})
        if bad:
            raise NotImplementedError(f"LiBan OpenCL: boundary types not on the device yet: {bad}. "
                                      f"Supported: {list(SUPPORTED_BOUNDARIES)}")
        method = d.get_timestepping_method()
        if method not in ("euler", "rk2"):
            raise NotImplementedError(f"LiBan OpenCL: timestepping {method!r} not supported yet (euler, rk2)")
        if getattr(d, "number_of_tracers", 0):
            raise NotImplementedError("LiBan OpenCL: passive tracers are not on the device yet")
        if getattr(d, "use_sloped_mannings", False):
            raise NotImplementedError("LiBan OpenCL: sloped Manning is not on the device yet")
        others = [getattr(f, "__name__", None) or f.__class__.__name__ for f in d.forcing_terms
                  if getattr(f, "__name__", None) != "manning_friction_semi_implicit"]
        if others:
            raise NotImplementedError(f"LiBan OpenCL: forcing terms not on the device yet: {others}")
        if getattr(d, "vegetation_mode", 0):
            raise NotImplementedError("LiBan OpenCL: vegetation drag is not on the device yet")

    def _set_datum(self):
        """Local datum for the single-precision path; zero (no-op) in double."""
        d = self.domain
        if self.single:
            bed = np.asarray(d.quantities["elevation"].centroid_values, dtype=np.float64)
            self.Z0 = float(bed.mean()) if bed.size else 0.0
            cc = np.asarray(d.centroid_coordinates, dtype=np.float64).reshape(-1, 2)
            self.Ox = float(cc[:, 0].min()) if cc.size else 0.0
            self.Oy = float(cc[:, 1].min()) if cc.size else 0.0
        else:
            self.Z0 = self.Ox = self.Oy = 0.0

    def _real(self, a):
        """Host array -> contiguous working-precision 1-D (no datum shift)."""
        return np.ascontiguousarray(a, dtype=self.real).ravel()

    def _real_coords(self, a):
        """(.,2) coordinates -> working precision with the local origin removed."""
        c = np.asarray(a, dtype=np.float64).reshape(-1, 2).copy()
        c[:, 0] -= self.Ox
        c[:, 1] -= self.Oy
        return np.ascontiguousarray(c.ravel(), dtype=self.real)

    def _buf(self, host, rw=True):
        mf = cl.mem_flags
        flags = (mf.READ_WRITE if rw else mf.READ_ONLY) | mf.COPY_HOST_PTR
        if host.size == 0:
            host = np.zeros(1, dtype=host.dtype)
        return cl.Buffer(self.ctx, flags, hostbuf=host)

    def _zeros(self, n, dtype=None):
        return self._buf(np.zeros(max(int(n), 1), dtype=dtype or self.real))

    def _alloc(self):
        d = self.domain
        q = d.quantities
        self.n = n = int(d.number_of_elements)
        self.nb = nb = len(q["stage"].boundary_values)
        B = self._buf
        # geometry / connectivity (read only)
        self.areas = B(self._real(d.areas), False)
        self.radii = B(self._real(d.radii), False)
        self.normals = B(self._real(d.normals), False)
        self.edgelengths = B(self._real(d.edgelengths), False)
        self.centroid_coords = B(self._real_coords(d.centroid_coordinates), False)
        self.edge_coords = B(self._real_coords(d.edge_coordinates), False)
        self.neighbours = B(_i64(d.neighbours), False)
        self.neighbour_edges = B(_i64(d.neighbour_edges), False)
        self.surrogate_neighbours = B(_i64(d.surrogate_neighbours), False)
        self.number_of_boundaries = B(_i64(d.number_of_boundaries), False)
        self.boundary_limit_mask = B(_i64(d.boundary_limit_mask), False)
        tff = getattr(d, "tri_full_flag", None)
        self.have_tff = np.int32(tff is not None)
        self.tri_full_flag = B(_i64(tff if tff is not None else np.ones(n)), False)
        # centroid state
        self.stage_cv, self.xmom_cv, self.ymom_cv = self._zeros(n), self._zeros(n), self._zeros(n)
        self.bed_cv, self.height_cv, self.friction_cv = self._zeros(n), self._zeros(n), self._zeros(n)
        self.x_work, self.y_work = self._zeros(n), self._zeros(n)
        self.stage_bk, self.xmom_bk, self.ymom_bk = self._zeros(n), self._zeros(n), self._zeros(n)
        self.stage_eu, self.xmom_eu, self.ymom_eu = self._zeros(n), self._zeros(n), self._zeros(n)
        self.stage_siu, self.xmom_siu, self.ymom_siu = self._zeros(n), self._zeros(n), self._zeros(n)
        self.mass_error, self.cell_dt, self.cell_bflux = self._zeros(n), self._zeros(n), self._zeros(n)
        self.max_speed = self._zeros(n)
        # edge and boundary values
        self.stage_ev, self.xmom_ev, self.ymom_ev = self._zeros(3 * n), self._zeros(3 * n), self._zeros(3 * n)
        self.bed_ev, self.height_ev = self._zeros(3 * n), self._zeros(3 * n)
        self.stage_bv, self.xmom_bv, self.ymom_bv = self._zeros(nb), self._zeros(nb), self._zeros(nb)
        self.bed_bv, self.height_bv = self._zeros(nb), self._zeros(nb)
        # riverwalls (elevation rides the same datum as stage/bed)
        self.n_rw = np.int64(getattr(d, "number_of_riverwall_edges", 0) or 0)
        rw = getattr(d, "riverwallData", None)
        if self.n_rw > 0:
            self.ncol_rw = np.int64(rw.ncol_hydraulic_properties)
            self.edge_flux_type = B(_i64(d.edge_flux_type), False)
            self.edge_rw_counter = B(_i64(d.edge_river_wall_counter), False)
            self.rw_elev = B(self._real(np.asarray(rw.riverwall_elevation, dtype=np.float64) - self.Z0), False)
            self.rw_row = B(_i64(rw.hydraulic_properties_rowIndex), False)
            self.rw_hp = B(self._real(rw.hydraulic_properties), False)
        else:
            self.ncol_rw = np.int64(0)
            z = self._zeros(1, np.int64)
            self.edge_flux_type = self.edge_rw_counter = self.rw_row = z
            self.rw_elev = self.rw_hp = self._zeros(1)
        self.partial = self._zeros(REDUCE_GROUPS)
        self.partial_host = np.empty(REDUCE_GROUPS, dtype=self.real)
        self.global_size = ((n + LOCAL_SIZE - 1) // LOCAL_SIZE) * LOCAL_SIZE

    def _init_boundaries(self):
        """Per-type edge lists, in boundary_map order as ANUGA's gpu_ext builds them."""
        d = self.domain
        groups = {name: [] for name in SUPPORTED_BOUNDARIES}
        for tag, Bo in d.boundary_map.items():
            if Bo is None:
                continue
            ids = d.tag_boundary_cells.get(tag, None)
            if ids is None or len(ids) == 0:
                continue
            name = Bo.__class__.__name__
            groups[name].extend(list(ids))
        self.bdry = {}
        for name, ids in groups.items():
            if not ids:
                continue
            ids = np.array(ids, dtype=np.int32)
            self.bdry[name] = (np.int32(len(ids)), self._buf(_i32(ids), False),
                               self._buf(_i32(d.boundary_cells[ids]), False),
                               self._buf(_i32(d.boundary_edges[ids]), False))
        self.use_centroid = np.int32(1 if getattr(d, "centroid_transmissive_bc", False) else 0)
        # Dirichlet and Time share one kernel; their per-edge values live on the device.
        self.value_sets = []
        for name in ("Dirichlet_boundary", "Time_boundary"):
            if name not in self.bdry:
                continue
            objs = []
            for tag, Bo in d.boundary_map.items():
                if Bo is not None and Bo.__class__.__name__ == name:
                    ids = d.tag_boundary_cells.get(tag, None)
                    if ids is not None and len(ids) > 0:
                        objs.append((Bo, len(ids)))
            m = int(self.bdry[name][0])
            vals = [self._zeros(m), self._zeros(m), self._zeros(m)]
            host = [np.zeros(m, dtype=self.real), np.zeros(m, dtype=self.real), np.zeros(m, dtype=self.real)]
            self.value_sets.append((name, objs, vals, host))
        self._push_boundary_values(force=True)

    def _push_boundary_values(self, force=False):
        # Component 0 is stage, so it rides the datum; 1/2 are momenta (datum-free).
        for name, objs, bufs, host in self.value_sets:
            if name == "Dirichlet_boundary" and not force:
                continue
            i = 0
            for Bo, ne in objs:
                if name == "Dirichlet_boundary":
                    v = Bo.dirichlet_values
                else:
                    v = Bo.get_boundary_values()
                host[0][i:i + ne] = self.real(float(v[0]) - self.Z0)
                host[1][i:i + ne] = self.real(float(v[1]))
                host[2][i:i + ne] = self.real(float(v[2]))
                i += ne
            for j in range(3):
                cl.enqueue_copy(self.queue, bufs[j], host[j])

    # ---------------------------------------------------------- host <-> device
    def upload_state(self):
        """Host centroid values -> device (start, and after a yield or host operator)."""
        q = self.domain.quantities
        # stage and elevation ride the local datum; the rest are datum-free.
        shift = {"stage": self.Z0, "elevation": self.Z0}
        for buf, name in ((self.stage_cv, "stage"), (self.xmom_cv, "xmomentum"),
                          (self.ymom_cv, "ymomentum"), (self.bed_cv, "elevation"),
                          (self.friction_cv, "friction"), (self.height_cv, "height")):
            vals = np.asarray(q[name].centroid_values, dtype=np.float64)
            z = shift.get(name, 0.0)
            cl.enqueue_copy(self.queue, buf, self._real(vals - z if z else vals))
        self.host_dirty = False

    def sync_from_device(self):
        """Device centroid values -> host quantities (yields, host operators)."""
        q = self.domain.quantities
        for buf, name in ((self.stage_cv, "stage"), (self.xmom_cv, "xmomentum"),
                          (self.ymom_cv, "ymomentum"), (self.height_cv, "height")):
            out = np.empty(self.n, dtype=self.real)
            cl.enqueue_copy(self.queue, out, buf)
            vals = out.astype(np.float64)
            if name == "stage" and self.Z0:
                vals += self.Z0
            q[name].centroid_values[:] = vals
        if getattr(self.domain, "max_speed", None) is not None:
            out = np.empty(self.n, dtype=self.real)
            cl.enqueue_copy(self.queue, out, self.max_speed)
            self.domain.max_speed[:] = out.astype(np.float64)
        self.queue.finish()
        # The host may now be read or changed (operators, user code at a yield);
        # re-upload before the next device step.
        self.host_dirty = True

    # ------------------------------------------------------------------ kernels
    def _run(self, name, n, *args):
        gs = ((int(n) + LOCAL_SIZE - 1) // LOCAL_SIZE) * LOCAL_SIZE
        self.k[name](self.queue, (gs,), (LOCAL_SIZE,), *args)

    def _prepare(self, do_backup):
        d = self.domain
        R = self.real
        self._run("liban_prepare_step", self.n, np.int64(self.n), np.int32(do_backup), np.int32(0),
                  R(d.minimum_allowed_height), np.int64(d.extrapolate_velocity_second_order),
                  self.stage_cv, self.xmom_cv, self.ymom_cv, self.bed_cv, self.height_cv,
                  self.areas, self.x_work, self.y_work,
                  self.stage_bk, self.xmom_bk, self.ymom_bk,
                  self.stage_eu, self.xmom_eu, self.ymom_eu, self.mass_error)

    def _extrapolate(self):
        d = self.domain
        R = self.real
        self._run("liban_extrapolate_edges", self.n, np.int64(self.n), R(0.0),
                  R(d.minimum_allowed_height), np.int64(d.extrapolate_velocity_second_order),
                  R(d.g),
                  R(d.beta_w), R(d.beta_w_dry), R(d.beta_uh),
                  R(d.beta_uh_dry), R(d.beta_vh), R(d.beta_vh_dry),
                  np.int32(0),
                  self.stage_cv, self.xmom_cv, self.ymom_cv, self.bed_cv, self.height_cv,
                  self.stage_ev, self.xmom_ev, self.ymom_ev, self.bed_ev, self.height_ev, self.friction_cv,
                  self.centroid_coords, self.edge_coords,
                  self.surrogate_neighbours, self.number_of_boundaries,
                  self.x_work, self.y_work, self.neighbours, self.boundary_limit_mask,
                  self.stage_bv, self.xmom_bv, self.ymom_bv)

    def _boundaries(self):
        if "Reflective_boundary" in self.bdry:
            m, bi, vi, ei = self.bdry["Reflective_boundary"]
            self._run("liban_bdry_reflective", m, m, bi, vi, ei,
                      self.stage_ev, self.bed_ev, self.height_ev, self.xmom_ev, self.ymom_ev, self.normals,
                      self.stage_bv, self.bed_bv, self.height_bv, self.xmom_bv, self.ymom_bv)
        for name, _, vals, _ in self.value_sets:
            m, bi, vi, ei = self.bdry[name]
            self._run("liban_bdry_values", m, m, bi, vi, ei, vals[0], vals[1], vals[2],
                      self.bed_ev, self.height_ev,
                      self.stage_bv, self.xmom_bv, self.ymom_bv, self.bed_bv, self.height_bv)
        if "Transmissive_boundary" in self.bdry:
            m, bi, vi, ei = self.bdry["Transmissive_boundary"]
            self._run("liban_bdry_transmissive", m, m, self.use_centroid, bi, vi, ei,
                      self.stage_cv, self.xmom_cv, self.ymom_cv, self.bed_cv, self.height_cv,
                      self.stage_ev, self.xmom_ev, self.ymom_ev, self.bed_ev, self.height_ev,
                      self.stage_bv, self.xmom_bv, self.ymom_bv, self.bed_bv, self.height_bv)

    def _fluxes(self, substep):
        d = self.domain
        R = self.real
        self._run("liban_compute_fluxes", self.n, np.int64(self.n), R(d.g), R(d.epsilon),
                  np.int64(d.low_froude), np.int32(0), np.int32(substep),
                  self.stage_cv, self.bed_cv, self.height_cv,
                  self.stage_ev, self.xmom_ev, self.ymom_ev, self.height_ev, self.bed_ev,
                  self.stage_bv, self.xmom_bv, self.ymom_bv,
                  self.stage_eu, self.xmom_eu, self.ymom_eu,
                  self.neighbours, self.neighbour_edges,
                  self.normals, self.edgelengths, self.radii, self.areas,
                  self.max_speed, self.tri_full_flag, self.have_tff,
                  self.n_rw, self.ncol_rw, self.edge_flux_type, self.edge_rw_counter, self.rw_elev,
                  self.rw_row, self.rw_hp, self.cell_dt, self.cell_bflux)

    def _min_dt(self):
        self.k["liban_min_reduce"](self.queue, (REDUCE_GROUPS * LOCAL_SIZE,), (LOCAL_SIZE,),
                                   np.int64(self.n), self.cell_dt, self.partial,
                                   cl.LocalMemory(self.realsize * LOCAL_SIZE))
        cl.enqueue_copy(self.queue, self.partial_host, self.partial)   # blocking
        return float(self.partial_host.min())

    def _update(self, timestep, do_saxpy):
        d = self.domain
        R = self.real
        self._run("liban_forcing_and_update", self.n, np.int64(self.n), R(timestep),
                  np.int32(1), np.int32(do_saxpy), R(0.5), R(0.5),
                  R(d.g), R(d.minimum_allowed_height),
                  self.stage_cv, self.xmom_cv, self.ymom_cv, self.bed_cv, self.height_cv, self.friction_cv,
                  self.stage_eu, self.xmom_eu, self.ymom_eu,
                  self.stage_siu, self.xmom_siu, self.ymom_siu,
                  self.stage_bk, self.xmom_bk, self.ymom_bk)

    def _choose_timestep(self, local_dt, yieldstep, finaltime):
        d = self.domain
        max_timestep = d._get_max_timestep_to_output_times(yieldstep, finaltime)
        fixed = getattr(d, "fixed_flux_timestep", None)
        if fixed is not None and fixed > 0.0:
            timestep = recorded = fixed
        else:
            timestep = d.CFL * local_dt
            recorded = min(timestep, d.evolve_max_timestep)
        if timestep > max_timestep:
            timestep = max_timestep
        d.recorded_max_timestep = max(recorded, d.recorded_max_timestep)
        d.recorded_min_timestep = min(recorded, d.recorded_min_timestep)
        d.flux_timestep = local_dt
        return timestep

    # ------------------------------------------------------------- the steps
    def _begin_step(self):
        if self.host_dirty:
            self.upload_state()
        self._push_boundary_values()

    def evolve_one_euler_step(self, yieldstep, finaltime):
        self._begin_step()
        self._prepare(0)
        self._extrapolate()
        self._boundaries()
        self._fluxes(0)
        timestep = self._choose_timestep(self._min_dt(), yieldstep, finaltime)
        self._update(timestep, 0)
        self.domain.timestep = timestep

    def evolve_one_rk2_step(self, yieldstep, finaltime):
        d = self.domain
        self._begin_step()
        self._prepare(1)
        self._extrapolate()
        self._boundaries()
        self._fluxes(0)
        timestep = self._choose_timestep(self._min_dt(), yieldstep, finaltime)
        self._update(timestep, 0)
        # Second substep: time-varying boundaries see t + dt, as in ANUGA.
        t0 = d.get_relative_time()
        d.set_relative_time(t0 + timestep)
        self._push_boundary_values()
        d.set_relative_time(t0)
        self._prepare(0)
        self._extrapolate()
        self._boundaries()
        self._fluxes(1)
        self._update(timestep, 1)
        d.timestep = timestep


def attach(domain, device=None, precision=None, verbose=False):
    """Build the OpenCL back end for a domain whose boundaries are set."""
    return OpenCLBackend(domain, device=device, precision=precision, verbose=verbose)
