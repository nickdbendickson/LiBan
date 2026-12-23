"""Device-independent half of LiBan's GPU back ends (OpenCL and Metal).

Both back ends run the same generated kernels with the same arguments in the
same order (see ``tools/gen_liban_opencl.py``). This class holds everything
that does not depend on the GPU API: the supported-feature check, the local
datum for single precision, the device copy of the mesh and state, boundary
bookkeeping, and the euler/rk2 step sequence. A subclass supplies the device:

    _init_device(device, precision)   pick device, precision, compile kernels
    _buf(host, rw) / _zeros(n, dtype) device buffers
    _write(buf, host) / _read(buf, out) / _finish()
    _run(kernel_name, n, *args)       launch over n items, args in kernel order
    _reduce(kernel, src, dst)         launch liban_min_reduce / liban_sum_reduce
                                      over n into REDUCE_GROUPS partials
    _idx(a), idx_dtype                connectivity index type the kernels use

Fractional-step operators (rain, inlets, culverts) are applied by
``apply_fractional_steps`` through ``liban._operators.OperatorRunner``.

Copyright 2026 PierreD. Apache License 2.0 (see NOTICE).
"""

import numpy as np

SUPPORTED_BOUNDARIES = ("Reflective_boundary", "Transmissive_boundary",
                        "Dirichlet_boundary", "Time_boundary")
# A boundary class of any name can ask for a device kernel by declaring
# ``liban_kind``. "outflow": transmissive, but an edge whose momentum points
# into the domain has its normal component mirrored (no water enters); the
# number of such edges at the last step is written back to the object's
# ``inward_edges`` at every sync (the DWR Runner's Outflow_boundary).
DEVICE_BOUNDARY_KINDS = ("outflow",)


def boundary_group(B):
    """Kernel group of a boundary object, or None if it has no device kernel."""
    kind = getattr(B, "liban_kind", None)
    if kind in DEVICE_BOUNDARY_KINDS:
        return kind
    name = B.__class__.__name__
    return name if name in SUPPORTED_BOUNDARIES else None
LOCAL_SIZE = 64          # work-group size (and the min reduction's group size)
REDUCE_GROUPS = 256      # partial minima the host finishes


def _i32(a):
    return np.ascontiguousarray(a, dtype=np.int32).ravel()


def isolated_degenerate_cells(max_speed):
    """Cells ANUGA's isolated-degenerate-timestep protection damps.

    The test of ``Domain.apply_protection_against_isolated_degenerate_timesteps``:
    nothing while the top speed is under 10 m/s; otherwise a 10-bin histogram
    of the cell speeds whose bins 4-8 are empty while the top bin is not marks
    the cells in the top bin (isolated racing triangles) to have their
    momentum zeroed.

    Parameters
    ----------
    max_speed : ndarray
        Per-cell maximum wave speed of the step (``domain.max_speed``).

    Returns
    -------
    ndarray
        int32 cell indices; empty when nothing is to be done.
    """
    speed = np.asarray(max_speed, dtype=np.float64).ravel()
    none = np.zeros(0, dtype=np.int32)
    if speed.size == 0 or float(np.max(speed)) < 10.0:
        return none
    from anuga.utilities.numerical_tools import create_bins, histogram
    bins = create_bins(speed, 10)
    hist = histogram(speed, bins)
    if len(hist) > 1 and hist[-1] > 0 and hist[4] == hist[5] == hist[6] == hist[7] == hist[8] == 0:
        return np.flatnonzero(speed > bins[-1]).astype(np.int32)
    return none


class DeviceBackend:
    """Device copy of one ANUGA domain plus the step loop that runs on it."""

    LABEL = "LiBan"
    idx_dtype = np.int64

    def __init__(self, domain, device=None, precision=None, verbose=False):
        self.domain = domain
        self._init_device(device, precision)
        self.real = np.float32 if self.single else np.float64
        self.realsize = 4 if self.single else 8
        self._check_supported()
        self._set_datum()
        self._alloc()
        self._init_boundaries()
        if self.use_depth:
            self._operator_runner()._plan()     # may call carry_depth(): before the upload
        self.upload_state()
        self.host_dirty = False
        # The domain's boundary values are newer than the device's: true at the
        # start, and again whenever Domain.update_boundary() has run (evolve()
        # calls it at its start and at yields). See _upload_boundary_values.
        self.host_boundary_new = True
        if verbose:
            print(f"{self.LABEL}: {self.device_label}, "
                  f"{self.precision}, {self.n} triangles, {self.nb} boundary edges"
                  + (f", datum Z0={self.Z0:.3f} O=({self.Ox:.1f},{self.Oy:.1f})" if self.single else ""))

    def _operator_runner(self):
        if getattr(self, "_ops", None) is None:
            from liban._operators import OperatorRunner
            self._ops = OperatorRunner(self)
        return self._ops

    def apply_fractional_steps(self):
        """Run the domain's fractional-step operators (see liban/_operators.py)."""
        self._operator_runner().apply()

    def _idx(self, a):
        return np.ascontiguousarray(a, dtype=self.idx_dtype).ravel()

    # ------------------------------------------------------------------ setup
    def _check_boundaries_supported(self):
        d = self.domain
        bad = sorted({B.__class__.__name__ for B in d.boundary_map.values()
                      if B is not None and boundary_group(B) is None})
        if bad:
            raise NotImplementedError(f"{self.LABEL}: boundary types not on the device yet: {bad}. "
                                      f"Supported: {list(SUPPORTED_BOUNDARIES)}, or a class with "
                                      f"liban_kind in {list(DEVICE_BOUNDARY_KINDS)}")

    def _check_supported(self):
        d = self.domain
        self._check_boundaries_supported()
        method = d.get_timestepping_method()
        if method not in ("euler", "rk2"):
            raise NotImplementedError(f"{self.LABEL}: timestepping {method!r} not supported yet (euler, rk2)")
        if getattr(d, "number_of_tracers", 0):
            raise NotImplementedError(f"{self.LABEL}: passive tracers are not on the device yet")
        if getattr(d, "use_sloped_mannings", False):
            raise NotImplementedError(f"{self.LABEL}: sloped Manning is not on the device yet")
        others = [getattr(f, "__name__", None) or f.__class__.__name__ for f in d.forcing_terms
                  if getattr(f, "__name__", None) != "manning_friction_semi_implicit"]
        if others:
            raise NotImplementedError(f"{self.LABEL}: forcing terms not on the device yet: {others}")
        if getattr(d, "vegetation_mode", 0):
            raise NotImplementedError(f"{self.LABEL}: vegetation drag is not on the device yet")
        # Ghost cells are another part of the mesh's cells: after every substep they
        # must be copied from there, and the parts must agree on the time step. The
        # device step does neither, and the answer would be wrong without a word.
        # (Separate serial domains on the ranks of an MPI job have none and are fine.)
        tff = getattr(d, "tri_full_flag", None)
        if (getattr(d, "numproc", 1) > 1 or getattr(d, "ghost_recv_dict", None)
                or (tff is not None and not np.all(np.asarray(tff) == 1))):
            raise NotImplementedError(f"{self.LABEL}: a domain split over MPI processes, or with ghost "
                                      "cells (a periodic mesh), is not on the device yet. "
                                      "Use set_compute_mode('legacy')")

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
        I = self._idx
        self.neighbours = B(I(d.neighbours), False)
        self.neighbour_edges = B(I(d.neighbour_edges), False)
        self.surrogate_neighbours = B(I(d.surrogate_neighbours), False)
        self.number_of_boundaries = B(I(d.number_of_boundaries), False)
        tff = getattr(d, "tri_full_flag", None)
        self.have_tff = np.int32(tff is not None)
        self.tri_full_flag = B(I(tff if tff is not None else np.ones(n)), False)
        # centroid state
        self.stage_cv, self.xmom_cv, self.ymom_cv = self._zeros(n), self._zeros(n), self._zeros(n)
        self.bed_cv, self.height_cv, self.friction_cv = self._zeros(n), self._zeros(n), self._zeros(n)
        self.x_work, self.y_work = self._zeros(n), self._zeros(n)
        self.stage_bk, self.xmom_bk, self.ymom_bk = self._zeros(n), self._zeros(n), self._zeros(n)
        self.stage_eu, self.xmom_eu, self.ymom_eu = self._zeros(n), self._zeros(n), self._zeros(n)
        self.stage_siu, self.xmom_siu, self.ymom_siu = self._zeros(n), self._zeros(n), self._zeros(n)
        self.mass_error, self.cell_dt, self.cell_bflux = self._zeros(n), self._zeros(n), self._zeros(n)
        self.max_speed = self._zeros(n)
        # Single precision carries depth itself (see liban_forcing_and_update).
        self.use_depth = np.int32(1 if self.single else 0)
        self.depth_cv, self.depth_bk = self._zeros(n), self._zeros(n)
        # ... and, once carry_depth() asks for it, what rounding drops from it.
        self.carry = np.int32(0)
        self.depth_rem = self._zeros(n if self.single else 1)
        self.rem_bk = self._zeros(n if self.single else 1)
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
            self.edge_flux_type = B(I(d.edge_flux_type), False)
            self.edge_rw_counter = B(I(d.edge_river_wall_counter), False)
            self.rw_elev = B(self._real(np.asarray(rw.riverwall_elevation, dtype=np.float64) - self.Z0), False)
            self.rw_row = B(I(rw.hydraulic_properties_rowIndex), False)
            self.rw_hp = B(self._real(rw.hydraulic_properties), False)
        else:
            self.ncol_rw = np.int64(0)
            z = self._zeros(1, self.idx_dtype)
            self.edge_flux_type = self.edge_rw_counter = self.rw_row = z
            self.rw_elev = self.rw_hp = self._zeros(1)
        self.partial = self._zeros(REDUCE_GROUPS)
        self.partial_host = np.empty(REDUCE_GROUPS, dtype=self.real)
        # Boundary flux per substep, for ANUGA's boundary_flux_integral_operator.
        self.bpart = [self._zeros(REDUCE_GROUPS), self._zeros(REDUCE_GROUPS)]
        self.bpart_host = np.empty(REDUCE_GROUPS, dtype=self.real)
        bfo = getattr(d, "boundary_flux_integral", None)
        self._bflux_op = bfo if bfo is not None and bfo in d.fractional_step_operators else None
        self._bflux_pending = None
        self.global_size = ((n + LOCAL_SIZE - 1) // LOCAL_SIZE) * LOCAL_SIZE

    def _boundary_snapshot(self):
        """What the device boundary set-up was built from: the boundary object
        of every tag (by identity) and the transmissive flavour."""
        d = self.domain
        return (tuple((tag, Bo) for tag, Bo in d.boundary_map.items()),
                bool(getattr(d, "centroid_transmissive_bc", False)))

    def _boundaries_changed(self):
        tags, cen = self._boundary_snapshot()
        old_tags, old_cen = self._bmap
        if cen != old_cen or len(tags) != len(old_tags):
            return True
        return any(t != ot or Bo is not oBo for (t, Bo), (ot, oBo) in zip(tags, old_tags))

    def _init_boundaries(self):
        """Per-type edge lists, in boundary_map order as ANUGA's gpu_ext builds them.

        Called again from ``_begin_step`` when ``domain.set_boundary()`` has
        changed the map since (a new boundary kind on a tag, or a new Time or
        Dirichlet object): ANUGA legacy applies the new boundary at the next
        step, so the device must too.
        """
        d = self.domain
        self._bmap = self._boundary_snapshot()
        # Which edges the limiter treats as prescribed (set_boundary rebuilds it
        # from the boundary classes' limiter_prescribes).
        self.boundary_limit_mask = self._buf(self._idx(d.boundary_limit_mask), False)
        groups = {name: [] for name in SUPPORTED_BOUNDARIES + DEVICE_BOUNDARY_KINDS}
        self.outflow_objs = []          # (boundary object, number of its edges), in order
        for tag, Bo in d.boundary_map.items():
            if Bo is None:
                continue
            ids = d.tag_boundary_cells.get(tag, None)
            if ids is None or len(ids) == 0:
                continue
            name = boundary_group(Bo)
            groups[name].extend(list(ids))
            if name == "outflow":
                self.outflow_objs.append((Bo, len(ids)))
        self.bdry = {}
        for name, ids in groups.items():
            if not ids:
                continue
            ids = np.array(ids, dtype=np.int32)
            self.bdry[name] = (np.int32(len(ids)), self._buf(_i32(ids), False),
                               self._buf(_i32(d.boundary_cells[ids]), False),
                               self._buf(_i32(d.boundary_edges[ids]), False))
        self.use_centroid = np.int32(1 if getattr(d, "centroid_transmissive_bc", False) else 0)
        if "outflow" in self.bdry:
            m = int(self.bdry["outflow"][0])
            self.inward = self._zeros(m, np.int32)
            self.inward_host = np.zeros(m, dtype=np.int32)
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
        self._dirichlet_pushed = None
        self._push_boundary_values()

    def _push_boundary_values(self):
        """Dirichlet and Time values -> device, before each substep's boundaries.

        ANUGA legacy reads a Dirichlet object's values every step, so a script
        may raise a tailwater by changing the object it already set, with or
        without another set_boundary(). They seldom do change, so they are
        written only when they differ from the last ones pushed.
        """
        # Component 0 is stage, so it rides the datum; 1/2 are momenta (datum-free).
        for name, objs, bufs, host in self.value_sets:
            if name == "Dirichlet_boundary":
                values = [tuple(float(x) for x in Bo.dirichlet_values[:3]) for Bo, _ in objs]
                if values == self._dirichlet_pushed:
                    continue
                self._dirichlet_pushed = values
            else:
                # Copied at the call: two functions may fill and return one array.
                values = [tuple(float(x) for x in Bo.get_boundary_values()[:3]) for Bo, _ in objs]
            i = 0
            for (_, ne), v in zip(objs, values):
                host[0][i:i + ne] = self.real(float(v[0]) - self.Z0)
                host[1][i:i + ne] = self.real(float(v[1]))
                host[2][i:i + ne] = self.real(float(v[2]))
                i += ne
            for j in range(3):
                self._write(bufs[j], host[j])

    def _upload_boundary_values(self):
        """The domain's boundary values -> device, when the domain's are the newer.

        The limiter reads the values on prescribed edges before the step's own
        boundary kernels write them, and nothing else writes the edges of a tag
        mapped to None. So the device must start from what ANUGA evaluated at
        the start of evolve() or at the yield, or from what a host operator left.
        Between those the device's are the newer ones, and the domain gets them
        back in sync_from_device().
        """
        if self.nb:
            for buf, values, shift in self._boundary_values():
                self._write(buf, self._real(np.asarray(values, dtype=np.float64) - shift))
        self.host_boundary_new = False

    def _boundary_values(self):
        """(device buffer, the domain's array, datum) of each conserved quantity."""
        q = self.domain.quantities
        return ((self.stage_bv, q["stage"].boundary_values, self.Z0),
                (self.xmom_bv, q["xmomentum"].boundary_values, 0.0),
                (self.ymom_bv, q["ymomentum"].boundary_values, 0.0))

    def _read_boundary_values(self):
        """The last substep's boundary values -> the domain, as legacy leaves them.

        At a yield ANUGA extrapolates to the edges with them before it updates
        them, and it never updates a tag mapped to None: that one keeps the
        values it had when it was switched.
        """
        if self.host_boundary_new or not self.nb:
            return          # the domain's are the newer ones
        out = np.empty(self.nb, dtype=self.real)
        for buf, values, shift in self._boundary_values():
            self._read(buf, out)
            values[:] = out.astype(np.float64) + shift

    # ---------------------------------------------------------- host <-> device
    def upload_state(self):
        """Host centroid values -> device (start, and after a yield or host operator)."""
        q = self.domain.quantities
        bed = np.asarray(q["elevation"].centroid_values, dtype=np.float64)
        # The device bed, as the device holds it (rounded to working precision,
        # relative to the datum). Stage moves between host and device as a
        # depth over each side's own bed, so a dry cell stays exactly dry on
        # both sides even where fp32 rounds the bed (see _stage_to_host).
        bed_dev = self._real(bed - self.Z0)
        self._bed_dev64 = bed_dev.astype(np.float64)
        self._write(self.bed_cv, bed_dev)
        stage = np.asarray(q["stage"].centroid_values, dtype=np.float64)
        if self.use_depth:
            depth = np.maximum(stage - bed, 0.0)
            depth_dev = self._real(depth)
            self._write(self.depth_cv, depth_dev)
            if self.carry:
                self._write(self.depth_rem, self._real(depth - depth_dev))
        self._write(self.stage_cv, self._stage_to_dev(stage))
        for buf, name in ((self.xmom_cv, "xmomentum"), (self.ymom_cv, "ymomentum"),
                          (self.friction_cv, "friction"), (self.height_cv, "height")):
            self._write(buf, self._real(np.asarray(q[name].centroid_values, dtype=np.float64)))
        self.host_dirty = False

    def carry_depth(self):
        """Single precision: from here on keep what rounding drops from the depth.

        One step of light rain on deep water, or of a small inflow spreading over
        it, is smaller than the rounding of the depth. Cells round the same way
        step after step, so the water was lost or counted twice over a run. Asked
        for when an operator may add or move water; other runs keep their arithmetic.
        """
        self.carry = np.int32(self.use_depth)

    def _stage_to_dev(self, stage, idx=None):
        """Host stage -> device stage: the host depth put on the device bed."""
        bed = self.domain.quantities["elevation"].centroid_values
        bed_dev = self._bed_dev64
        if idx is not None:
            bed, bed_dev = bed[idx], bed_dev[idx]
        return self._real((np.asarray(stage, dtype=np.float64) - bed) + bed_dev)

    def _stage_to_host(self, stage_dev, idx=None):
        """Device stage -> host stage: the device depth put on the host bed."""
        bed = self.domain.quantities["elevation"].centroid_values
        bed_dev = self._bed_dev64
        if idx is not None:
            bed, bed_dev = bed[idx], bed_dev[idx]
        return bed + (np.asarray(stage_dev, dtype=np.float64) - bed_dev)

    def _read_centroids(self):
        """Device stage, momenta and height -> the host centroid arrays."""
        q = self.domain.quantities
        out = np.empty(self.n, dtype=self.real)
        for buf, name in ((self.xmom_cv, "xmomentum"), (self.ymom_cv, "ymomentum")):
            self._read(buf, out)
            q[name].centroid_values[:] = out.astype(np.float64)
        if self.use_depth:
            self._read(self.depth_cv, out)
            depth = out.astype(np.float64)
            if self.carry:
                self._read(self.depth_rem, out)
                depth = np.maximum(depth + out.astype(np.float64), 0.0)
            q["stage"].centroid_values[:] = q["elevation"].centroid_values + depth
            q["height"].centroid_values[:] = depth
        else:
            self._read(self.stage_cv, out)
            q["stage"].centroid_values[:] = self._stage_to_host(out)
            self._read(self.height_cv, out)
            q["height"].centroid_values[:] = out.astype(np.float64)

    def pull_centroids(self):
        """Refresh the host centroid values for a reader between steps.

        ANUGA's evolve loop reads the host centroids after every step when
        quantities are monitored (``update_extrema``); a yield is the only
        other time they come back. Unlike :meth:`sync_from_device` this does
        not make the host the newer copy, so nothing is re-uploaded before the
        next step: the reader may look, not change.
        """
        if self.host_dirty:
            return          # the host is already the current copy
        self._read_centroids()
        self._finish()

    def sync_from_device(self):
        """Device centroid values -> host quantities (yields, host operators)."""
        if self.host_dirty:
            # The host copy is already the newer one (synced, maybe changed by
            # an operator, and the device has not stepped since): keep it.
            return
        self._settle_bflux()
        self._read_centroids()
        self._read_boundary_values()
        if getattr(self.domain, "max_speed", None) is not None:
            out = np.empty(self.n, dtype=self.real)
            self._read(self.max_speed, out)
            self.domain.max_speed[:] = out.astype(np.float64)
        if self.outflow_objs:
            self._read(self.inward, self.inward_host)
            i = 0
            for Bo, ne in self.outflow_objs:
                Bo.inward_edges = int(np.count_nonzero(self.inward_host[i:i + ne]))
                i += ne
        if getattr(self, "_ops", None) is not None:
            self._ops.sync_envelopes()
        self._finish()
        # The host may now be read or changed (operators, user code at a yield);
        # re-upload before the next device step.
        self.host_dirty = True

    # ------------------------------------------------------------------ kernels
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
        if "outflow" in self.bdry:
            m, bi, vi, ei = self.bdry["outflow"]
            self._run("liban_bdry_outflow", m, m, self.use_centroid, bi, vi, ei,
                      self.stage_cv, self.xmom_cv, self.ymom_cv, self.bed_cv, self.height_cv,
                      self.stage_ev, self.xmom_ev, self.ymom_ev, self.bed_ev, self.height_ev,
                      self.normals,
                      self.stage_bv, self.xmom_bv, self.ymom_bv, self.bed_bv, self.height_bv,
                      self.inward)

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
        """Minimum cell time step; also brings back this step's boundary flux."""
        self._reduce("liban_min_reduce", self.cell_dt, self.partial)
        if self._bflux_op is not None:
            self._reduce("liban_sum_reduce", self.cell_bflux, self.bpart[0])
        self._read(self.partial, self.partial_host)
        if self._bflux_op is not None:
            self._read(self.bpart[0], self.bpart_host)
            bfs = self.domain.boundary_flux_sum
            bfs[0] = float(np.sum(self.bpart_host, dtype=np.float64))
            bfs[1:] = 0.0
        self._settle_bflux()
        return float(self.partial_host.min())

    def _second_substep_bflux(self, timestep):
        """RK2: the second substep's boundary flux is summed on the device now
        and read at the next wait for the GPU (no extra wait); its share of the
        integral is added then, so the integral is exact at every sync."""
        if self._bflux_op is not None:
            self._reduce("liban_sum_reduce", self.cell_bflux, self.bpart[1])
            self._bflux_pending = 0.5 * timestep

    def _settle_bflux(self):
        if self._bflux_pending is None:
            return
        w, self._bflux_pending = self._bflux_pending, None
        self._read(self.bpart[1], self.bpart_host)
        self._bflux_op.boundary_flux_integral = (
            self._bflux_op.boundary_flux_integral + w * float(np.sum(self.bpart_host, dtype=np.float64)))

    def _update(self, timestep, do_saxpy, backup_depth=0):
        d = self.domain
        R = self.real
        self._run("liban_forcing_and_update", self.n, np.int64(self.n), R(timestep),
                  np.int32(1), np.int32(do_saxpy), R(0.5), R(0.5),
                  R(d.g), R(d.minimum_allowed_height),
                  self.use_depth, np.int32(backup_depth), self.carry,
                  self.stage_cv, self.xmom_cv, self.ymom_cv, self.bed_cv, self.height_cv, self.friction_cv,
                  self.stage_eu, self.xmom_eu, self.ymom_eu,
                  self.stage_siu, self.xmom_siu, self.ymom_siu,
                  self.stage_bk, self.xmom_bk, self.ymom_bk,
                  self.depth_cv, self.depth_bk, self.depth_rem, self.rem_bk)

    def _protect_isolated_degenerate(self):
        """ANUGA's apply_protection_against_isolated_degenerate_timesteps, on
        the device state: the step's max speeds come back, the cells its
        histogram test marks have their momentum zeroed before the update.
        Off by default (``domain.protect_against_isolated_degenerate_timesteps``);
        on, it costs one n-float read per step.

        Legacy computes the Manning term (compute_forcing_terms) before it
        zeroes the momentum, while here the fused update kernel computes it
        after, from the zeroed momentum. The results are the same: legacy's
        ``Quantity.update`` divides the semi-implicit update by the current
        centroid value, which is zero, so its friction term drops out of the
        protected cell too and both leave ``dt * explicit_update`` (see
        test_timestep_safeguards.test_protection_firing_matches_legacy)."""
        d = self.domain
        if not getattr(d, "protect_against_isolated_degenerate_timesteps", False):
            return
        speed = np.empty(self.n, dtype=self.real)
        self._read(self.max_speed, speed)
        cells = isolated_degenerate_cells(speed)
        if cells.size == 0:
            return
        m = np.int32(cells.size)
        idx = self._buf(cells, False)
        zeros = self._zeros(cells.size)
        for buf in (self.xmom_cv, self.ymom_cv, self.max_speed):
            self._run("liban_scatter", m, m, idx, zeros, buf)
        if getattr(d, "max_speed", None) is not None:
            d.max_speed[cells] = 0.0

    def _too_small_timestep(self, timestep):
        """ANUGA's stop on a degenerate time step (shallow_water_domain.update_timestep)."""
        import anuga.utilities.log as log
        d = self.domain
        msg = "WARNING: Too small timestep %.16f reached " % timestep
        msg += "even after %d steps of 1 order scheme" % d.max_smallsteps
        log.info(msg)
        # The statistics read the host arrays: bring the step's state back first.
        try:
            self.sync_from_device()
            log.info(d.timestepping_statistics(track_speeds=True))
        except Exception as e:  # the stop itself must still be reported
            log.debug("timestepping statistics not available: %s" % e)
        raise Exception(msg)

    def _choose_timestep(self, local_dt, yieldstep, finaltime):
        d = self.domain
        max_timestep = d._get_max_timestep_to_output_times(yieldstep, finaltime)
        fixed = getattr(d, "fixed_flux_timestep", None)
        if fixed is not None and fixed > 0.0:
            timestep = recorded = fixed
        else:
            timestep = d.CFL * local_dt
            recorded = min(timestep, d.evolve_max_timestep)
        d.recorded_max_timestep = max(recorded, d.recorded_max_timestep)
        d.recorded_min_timestep = min(recorded, d.recorded_min_timestep)
        d.flux_timestep = local_dt
        if recorded < d.evolve_min_timestep:
            # A degenerate mesh or state (a zero cell time step) would
            # otherwise leave evolve() stepping forever without advancing.
            self._too_small_timestep(recorded)
        if timestep > max_timestep:
            timestep = max_timestep
        return timestep

    # ------------------------------------------------------------- the steps
    def _begin_step(self):
        if self.host_dirty:
            if self.use_depth:
                self._operator_runner()._plan()     # the same, for operators added since
            self.upload_state()
        if self.host_boundary_new:
            self._upload_boundary_values()
        if self._boundaries_changed():
            # domain.set_boundary() since the last step: rebuild the edge
            # lists and value sets from the new map (and refuse a kind the
            # device has no kernel for, as at construction).
            self._check_boundaries_supported()
            self._init_boundaries()
        self._push_boundary_values()

    def evolve_one_euler_step(self, yieldstep, finaltime):
        self._begin_step()
        self._prepare(0)
        self._extrapolate()
        self._boundaries()
        self._fluxes(0)
        self._protect_isolated_degenerate()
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
        self._protect_isolated_degenerate()
        timestep = self._choose_timestep(self._min_dt(), yieldstep, finaltime)
        self._update(timestep, 0, backup_depth=1)
        # Second substep: time-varying boundaries see t + dt, as in ANUGA.
        t0 = d.get_relative_time()
        d.set_relative_time(t0 + timestep)
        self._push_boundary_values()
        d.set_relative_time(t0)
        self._prepare(0)
        self._extrapolate()
        self._boundaries()
        self._fluxes(1)
        self._second_substep_bflux(timestep)
        self._update(timestep, 1)
        d.timestep = timestep

