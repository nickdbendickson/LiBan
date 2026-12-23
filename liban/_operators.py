"""Fractional-step operators for LiBan's GPU back ends (phase 5).

ANUGA applies its operators (rain, inlets, culverts, ...) after each step on
the host. Copying the whole mesh off the GPU and back for that, every step,
costs more than the step itself on a big mesh. This module avoids it:

* ``Rate_operator`` with a scalar, time-varying, quantity or centroid-array
  rate runs as a GPU kernel (``liban_rate_operator``), with ANUGA's per-cell
  arithmetic, and keeps ANUGA's bookkeeping (``local_influx``,
  ``cumulative_influx``, ``domain.fractional_step_volume_integral``).
* Operators that touch a known, small set of cells -- ``Inlet_operator``, the
  structure operators (Boyd box/pipe culverts, weirs, internal boundaries) and
  spatial ``Rate_operator`` -- run ANUGA's own Python/C code unchanged on the
  host, after only those cells (their "footprint") are copied off the GPU, and
  the same cells are copied back afterwards.
* An operator that declares ``liban_kind = "envelope"`` (running maxima of
  depth, speed and water surface plus the arrival time, e.g. the DWR
  Runner's Envelope) runs as a GPU kernel (``liban_envelope``) on its own
  device copy of ``hmax``, ``vmax``, ``wmax`` and ``arr``, which are copied
  back into the operator's arrays at every sync (yield steps). It reads
  ``arrival_depth``, ``vmin_depth`` and optionally ``wet_depth`` (0.001 m).
* Any other operator, or a footprint covering much of the mesh, falls back to
  the full copy (all centroids and boundary values off and back). So does a
  ``Rate_operator`` subclass with its own ``__call__``, such as ``anuga.rain``'s
  raster and ARR operators.

Operators run in registration order whatever the path, so results do not
depend on how a script orders them.

Copyright 2026 PierreD. Apache License 2.0 (see NOTICE).
"""

import numpy as np

DEVICE_RATE = "device-rate"
DEVICE_ENVELOPE = "device-envelope"
ENVELOPE_ARRAYS = ("hmax", "vmax", "wmax", "arr")
FOOTPRINT = "footprint"
HOST = "host"
# A footprint bigger than this share of the mesh is cheaper as a full copy.
FOOTPRINT_MAX_SHARE = 0.25


def _rate_cls():
    from anuga.operators.rate_operators import Rate_operator
    return Rate_operator


def _inlet_cls():
    from anuga.structures.inlet_operator import Inlet_operator
    return Inlet_operator


def _structure_cls():
    from anuga.structures.structure_operator import Structure_operator
    return Structure_operator


def _tracers_on(op):
    tr = getattr(op, "tracers", None)
    try:
        return bool(tr is not None and (tr.needed() if hasattr(tr, "needed") else tr.active()))
    except Exception:
        return True


def _same_indices(indices, kept):
    """An operator's index set against the copy kept of it (None: every cell)."""
    if indices is None or kept is None:
        return indices is None and kept is None
    return np.array_equal(np.asarray(indices).ravel(), np.asarray(kept).ravel())


def classify(op, n):
    """(kind, footprint indices or None) for one operator."""
    if getattr(op, "liban_kind", None) == "envelope":
        return DEVICE_ENVELOPE, None
    if getattr(op, "modifies_bed", False):
        return HOST, None
    if type(op).__name__ == "boundary_flux_integral_operator":
        # Reads only domain.timestep and domain.boundary_flux_sum, which the
        # back end fills in (see DeviceBackend._min_dt): no cells needed.
        return FOOTPRINT, np.zeros(0, dtype=int)
    if isinstance(op, _rate_cls()):
        if _tracers_on(op):
            return HOST, None
        if type(op).__call__ is not _rate_cls().__call__:
            # A subclass that does something of its own each step (anuga.rain's
            # raster and ARR operators pick the time slice of the rain there):
            # only calling it gives its rate and its cells.
            return HOST, None
        if (not op.rate_spatial and not op.rate_xarray
                and op.rate_type in ("scalar", "t", "quantity", "centroid_array")):
            return DEVICE_RATE, None
        if op.rate_xarray:
            return HOST, None
        idx = op.indices
        return FOOTPRINT, (np.arange(n) if idx is None else np.asarray(idx))
    if isinstance(op, _inlet_cls()):
        if _tracers_on(op) or getattr(op, "inlet", None) is None:
            return HOST, None
        return FOOTPRINT, np.asarray(op.inlet.triangle_indices)
    if isinstance(op, _structure_cls()):
        if getattr(op, "_structure_tracers", None) is not None and op._structure_tracers.active():
            return HOST, None
        if hasattr(op, "myid") or not getattr(op, "inlets", None):
            return HOST, None    # parallel structure: MPI between ranks, keep the full path
        parts = []
        for inl in op.inlets:
            parts.append(np.asarray(inl.triangle_indices))
            e = getattr(inl, "enquiry_index", None)
            if e is not None and e >= 0:
                parts.append(np.asarray([e]))
        return FOOTPRINT, np.concatenate(parts) if parts else np.zeros(0, dtype=int)
    return HOST, None


class OperatorRunner:
    """Applies a domain's fractional-step operators for one device back end."""

    def __init__(self, backend):
        self.b = backend
        self._key = None
        self._regions = []       # (rate operator, copy of its indices) on the footprint path
        self._rate = {}
        self._env = {}           # id(op) -> (op, device buffers), device envelopes

    # ------------------------------------------------------------- planning
    @staticmethod
    def _op_key(op):
        # A Rate_operator's path depends on its rate type, which set_rate()
        # may change mid-run (scalar -> spatial function, say).
        return (id(op), getattr(op, "rate_type", None), bool(getattr(op, "rate_spatial", False)),
                bool(getattr(op, "rate_xarray", False)))

    def _regions_moved(self):
        """True if a rate operator run on its footprint has other cells than
        planned (``op.indices`` replaced or edited, as legacy would follow):
        its water would go to host cells that are not copied to the device."""
        return any(not _same_indices(op.indices, idx) for op, idx in self._regions)

    def _plan(self):
        d = self.b.domain
        ops = list(d.fractional_step_operators)
        key = tuple(self._op_key(o) for o in ops)
        if key == self._key and not self._regions_moved():
            return
        # The operator set changed: device envelopes hand their maxima back to
        # the host first (an operator may now run there instead).
        self.sync_envelopes()
        self._env = {}
        self._key = key
        n = self.b.n
        plan, fps = [], []
        self._regions = []
        for op in ops:
            kind, fp = classify(op, n)
            plan.append((op, kind))
            if kind == FOOTPRINT:
                fps.append(fp)
                if isinstance(op, _rate_cls()):
                    self._regions.append((op, None if op.indices is None else np.array(op.indices)))
        # Device rate state only for operators still run on the device (an
        # operator that left the set must not leave its state behind for the
        # next object to be given its id).
        kept = {}
        for op, kind in plan:
            st = self._rate.get(id(op))
            if kind == DEVICE_RATE and st is not None and st["op"] is op:
                kept[id(op)] = st
        self._rate = kept
        self.full = any(k == HOST for _, k in plan)
        self.fp = np.unique(np.concatenate(fps)).astype(np.int32) if fps else np.zeros(0, np.int32)
        if self.fp.size > FOOTPRINT_MAX_SHARE * n:
            self.full = True
        self.plan = plan
        if self.full or self._regions or any(k == DEVICE_RATE for _, k in plan):
            self.b.carry_depth()        # rain, or an operator that may add as little
        self.fp_bufs = None
        if not self.full and self.fp.size:
            b = self.b
            m = self.fp.size
            self.fp_idx = b._buf(self.fp, False)
            self.fp_bufs = [b._zeros(m) for _ in range(3)]
            self.fp_stage, self.fp_rem = b._zeros(m), b._zeros(m)
            self.fp_host = [np.empty(m, dtype=b.real) for _ in range(3)]

    def describe(self):
        """Which path each operator takes (for logs and tests)."""
        self._plan()
        if self.full:
            return [(type(op).__name__, HOST if k not in (DEVICE_RATE, DEVICE_ENVELOPE) else "host (full copy)")
                    for op, k in self.plan]
        return [(type(op).__name__, k) for op, k in self.plan]

    # ---------------------------------------------------------------- apply
    def apply(self):
        self._plan()
        b = self.b
        if self.full:
            # Something needs the whole mesh: the phase-2 path, ANUGA on the host.
            b.sync_from_device()
            for op, _ in self.plan:
                op()
            # They may have written boundary values too, and the sync above made
            # the domain's the current ones: the next step takes them over.
            b.host_boundary_new = True
            return
        on_host = False
        for op, kind in self.plan:
            if kind in (DEVICE_RATE, DEVICE_ENVELOPE):
                if on_host:
                    self._scatter()
                    on_host = False
                if kind == DEVICE_RATE:
                    self._device_rate(op)
                else:
                    self._device_envelope(op)
            else:
                if not on_host:
                    self._gather()
                    on_host = True
                op()
        if on_host:
            self._scatter()

    # ------------------------------------------------------ footprint path
    def _quantities(self):
        """(device buffer, host quantity, is_stage); stage comes from depth when
        the back end carries it (single precision)."""
        b, q = self.b, self.b.domain.quantities
        stage_buf = b.depth_cv if b.use_depth else b.stage_cv
        return ((stage_buf, q["stage"], True),
                (b.xmom_cv, q["xmomentum"], False),
                (b.ymom_cv, q["ymomentum"], False))

    def _gather(self):
        b, m = self.b, int(self.fp.size)
        if m == 0:
            return
        for (src, _, _), out in zip(self._quantities(), self.fp_bufs):
            b._run("liban_gather", m, np.int32(m), self.fp_idx, src, out)
        bed = b.domain.quantities["elevation"].centroid_values[self.fp]
        for (_, qty, is_stage), out, host in zip(self._quantities(), self.fp_bufs, self.fp_host):
            b._read(out, host)
            if not is_stage:
                vals = host.astype(np.float64)
            elif b.use_depth:
                depth = host.astype(np.float64)
                if b.carry:
                    b._run("liban_gather", m, np.int32(m), self.fp_idx, b.depth_rem, self.fp_rem)
                    b._read(self.fp_rem, host)
                    depth = np.maximum(depth + host.astype(np.float64), 0.0)
                vals = bed + depth
            else:
                vals = b._stage_to_host(host, self.fp)
            qty.centroid_values[self.fp] = vals
        # The host elevation is never changed on the device, so it is current.

    def _scatter(self):
        b, m = self.b, int(self.fp.size)
        if m == 0:
            return
        q = b.domain.quantities
        stage = np.asarray(q["stage"].centroid_values[self.fp], dtype=np.float64)
        if b.use_depth:
            depth = np.maximum(stage - q["elevation"].centroid_values[self.fp], 0.0)
            depth_dev = b._real(depth)
            b._write(self.fp_bufs[0], depth_dev)
            b._run("liban_scatter", m, np.int32(m), self.fp_idx, self.fp_bufs[0], b.depth_cv)
            if b.carry:
                b._write(self.fp_rem, b._real(depth - depth_dev))
                b._run("liban_scatter", m, np.int32(m), self.fp_idx, self.fp_rem, b.depth_rem)
            b._write(self.fp_stage, b._real(b._bed_dev64[self.fp] + depth))
            b._run("liban_scatter", m, np.int32(m), self.fp_idx, self.fp_stage, b.stage_cv)
        else:
            b._write(self.fp_bufs[0], b._stage_to_dev(stage, self.fp))
            b._run("liban_scatter", m, np.int32(m), self.fp_idx, self.fp_bufs[0], b.stage_cv)
        for (dst, qty, _), buf in list(zip(self._quantities(), self.fp_bufs))[1:]:
            b._write(buf, b._real(qty.centroid_values[self.fp]))
            b._run("liban_scatter", m, np.int32(m), self.fp_idx, buf, dst)

    # ---------------------------------------------------------- device rate
    @staticmethod
    def _rate_array(op):
        """The host rate array of a quantity/centroid-array rate, as float64."""
        src = op.rate.centroid_values if op.rate_type == "quantity" else op.rate
        return np.asarray(src, dtype=np.float64).ravel()

    @staticmethod
    def _rate_state_current(st, op):
        """False once the operator no longer matches the state built for it."""
        if st["op"] is not op or st["rate_type"] != op.rate_type:
            return False
        # By content: the script may edit the index array in place.
        return _same_indices(op.indices, None if st["all_cells"] else st["idx_host"])

    def _rate_state(self, op):
        """Device state of one Rate_operator: indices, areas and, for a
        quantity or centroid-array rate, the device copy of the rate.

        ANUGA's legacy path reads the operator live every call, so the state
        follows the host: ``set_rate()`` (a new rate type or array), a new
        index set or a different operator behind the same ``id`` rebuild it,
        and an in-place change to the rate array (``set_values`` on the rate
        Quantity between yields, the usual gridded-rain pattern) is pushed to
        the device before the kernel runs.
        """
        st = self._rate.get(id(op))
        if st is not None and not self._rate_state_current(st, op):
            st = None
        if st is None:
            st = self._new_rate_state(op)
            self._rate[id(op)] = st
        if st["array"]:
            self._refresh_rate_array(st, op)
        return st

    def _new_rate_state(self, op):
        b, d = self.b, self.b.domain
        idx_src = op.indices
        idx = np.arange(b.n) if idx_src is None else np.asarray(idx_src).ravel()
        idx = idx.astype(np.int32)
        areas = np.asarray(d.areas, dtype=np.float64)[idx]
        fid = getattr(op, "full_indices", None)
        mass_areas = areas.copy()
        if fid is not None and len(fid) != len(idx):
            # Ghost cells add nothing to the influx (full_indices are positions in idx).
            mask = np.zeros(len(idx), dtype=bool)
            mask[np.asarray(fid)] = True
            mass_areas[~mask] = 0.0
        st = {"op": op, "rate_type": op.rate_type, "all_cells": idx_src is None, "idx_host": idx,
              "mass_areas": mass_areas,
              "m": np.int32(idx.size), "idx": b._buf(idx, False),
              "areas": b._buf(b._real(mass_areas), False), "area_sum": float(mass_areas.sum()),
              "influx": b._zeros(idx.size), "influx_host": np.empty(idx.size, dtype=b.real),
              "array": op.rate_type in ("quantity", "centroid_array"),
              "rate": None, "rate_obj": None, "rate_host": None}
        if st["array"]:
            full = self._rate_array(op)
            st["rate"] = b._buf(b._real(full))
            self._set_rate_array(st, op, full)
        else:
            st["rate"] = b._zeros(1)
        return st

    def _set_rate_array(self, st, op, full):
        sel = full[st["idx_host"]]
        st["rate_obj"] = op.rate
        st["rate_host"] = full.copy()
        st["rmin"], st["rmax"] = float(sel.min()), float(sel.max())
        st["rate_area_sum"] = float(np.sum(sel * st["mass_areas"]))

    def _refresh_rate_array(self, st, op):
        """Push the host rate array to the device if it changed since the last call."""
        full = self._rate_array(op)
        if op.rate is st["rate_obj"] and np.array_equal(full, st["rate_host"]):
            return
        b = self.b
        if full.size != st["rate_host"].size:
            st["rate"] = b._buf(b._real(full))
        else:
            b._write(st["rate"], b._real(full))
        self._set_rate_array(st, op, full)

    def _device_rate(self, op):
        b, d = self.b, self.b.domain
        if op.indices is not None and len(op.indices) == 0:
            return
        st = self._rate_state(op)
        t = d.get_time()
        timestep = d.get_timestep()
        factor = float(op.get_factor(t))
        ft = factor * timestep
        have_array = op.rate_type in ("quantity", "centroid_array")
        if have_array:
            rate_scalar = 0.0
            negative = st["rmin"] < 0.0
        else:
            rate = op.get_non_spatial_rate(t)
            try:
                rate_scalar = float(rate)
            except (TypeError, ValueError):
                rate_scalar = float(np.asarray(rate).ravel()[0])
            negative = rate_scalar < 0.0
        R = b.real
        b._run("liban_rate_operator", st["m"], st["m"], R(ft), R(rate_scalar),
               np.int32(have_array), np.int32(negative), b.use_depth,
               st["idx"], st["rate"], st["areas"],
               b.stage_cv, b.xmom_cv, b.ymom_cv, b.bed_cv, st["influx"], b.depth_cv, b.depth_rem)
        # Volume added, in double on the host: exact for a positive rate; a
        # negative one is clamped per cell, so sum what the kernel added.
        if negative:
            b._read(st["influx"], st["influx_host"])
            influx = float(np.sum(st["influx_host"], dtype=np.float64))
        elif have_array:
            influx = ft * st["rate_area_sum"]
        else:
            influx = ft * rate_scalar * st["area_sum"]
        op.local_influx = influx
        if have_array:
            op.local_max = st["rmax"] * factor
            op.local_min = st["rmin"] * factor
        else:
            op.local_max = rate_scalar * factor if rate_scalar >= 0 else 0.0
            op.local_min = rate_scalar * factor if rate_scalar < 0 else 0.0
        op.cumulative_influx += influx
        d.fractional_step_volume_integral += influx

    # ------------------------------------------------------ device envelope
    def _envelope_state(self, op):
        st = self._env.get(id(op))
        if st is not None:
            return st[1]
        b = self.b
        bufs = {}
        for name in ENVELOPE_ARRAYS:
            host = np.asarray(getattr(op, name), dtype=np.float64)
            if name == "wmax":
                host = host - b.Z0         # a water surface rides the datum (-inf stays)
            bufs[name] = b._buf(b._real(host))
        self._env[id(op)] = (op, bufs)
        return bufs

    def _device_envelope(self, op):
        b, d = self.b, self.b.domain
        bufs = self._envelope_state(op)
        R = b.real
        b._run("liban_envelope", b.n, np.int32(b.n), R(d.get_time() / 3600.0),
               R(op.vmin_depth), R(op.arrival_depth), R(getattr(op, "wet_depth", 0.001)),
               b.use_depth, b.stage_cv, b.bed_cv, b.xmom_cv, b.ymom_cv, b.depth_cv,
               bufs["hmax"], bufs["vmax"], bufs["wmax"], bufs["arr"])

    def sync_envelopes(self):
        """Device maxima -> the operators' own arrays (in place)."""
        b = self.b
        for op, bufs in self._env.values():
            out = np.empty(b.n, dtype=b.real)
            for name in ENVELOPE_ARRAYS:
                b._read(bufs[name], out)
                vals = out.astype(np.float64)
                if name == "wmax":
                    vals += b.Z0
                getattr(op, name)[:] = vals
