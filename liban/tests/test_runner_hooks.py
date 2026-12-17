"""LiBan: the device paths the DWR Runner's ANUGA worker needs.

The Runner closes its mesh with an outflow-only edge (transmissive, but no
water may enter) and keeps per-step maxima (depth, speed, water surface,
arrival time) in an operator. Both are Python on the host in ANUGA; here they
declare ``liban_kind`` and run as device kernels. They must give what ANUGA
legacy gives running the same Python, and a domain must pickle mid-run
(checkpoints) and carry on to the same answer.
"""
import pickle
import shutil

import numpy as np
import pytest

import anuga
from anuga.abstract_2d_finite_volumes.generic_boundary_conditions import Boundary
from liban import _operators

BACKENDS = []
try:
    from liban import _opencl
    if any(f for _, _, f in _opencl.list_devices()):
        BACKENDS += [("opencl", "double"), ("opencl", "single")]
    elif _opencl.list_devices():
        BACKENDS += [("opencl", "single")]
except Exception:
    pass
try:
    from liban import _metal
    if _metal.metal_available():
        BACKENDS.append(("metal", None))
    elif shutil.which("c++") or shutil.which("g++") or shutil.which("clang++"):
        BACKENDS.append(("metal", _metal.EMULATION))
except Exception:
    pass

if not BACKENDS:
    pytest.skip("no OpenCL device and no Metal (or C++ compiler for its emulation)",
                allow_module_level=True)


class Outflow(Boundary):
    """The Runner's Outflow_boundary (anuga_worker.py), reduced to its arithmetic."""

    liban_kind = "outflow"

    def __init__(self, domain):
        Boundary.__init__(self)
        self.domain = domain
        self.inward_edges = 0

    def evaluate(self, vol_id, edge_id):       # not used by DE (evaluate_segment is)
        raise NotImplementedError

    def evaluate_segment(self, domain, segment_edges):
        if segment_edges is None or len(segment_edges) == 0:
            return
        ids = np.asarray(segment_edges)
        vol, edge = domain.boundary_cells[ids], domain.boundary_edges[ids]
        q = domain.quantities
        cen = bool(domain.centroid_transmissive_bc)
        for name in ("stage", "xmomentum", "ymomentum", "elevation", "height"):
            Q = q[name]
            Q.boundary_values[ids] = Q.centroid_values[vol] if cen else Q.edge_values[vol, edge]
        n1 = domain.normals[vol, 2 * edge]
        n2 = domain.normals[vol, 2 * edge + 1]
        xm = q["xmomentum"].boundary_values[ids].copy()
        ym = q["ymomentum"].boundary_values[ids].copy()
        un = xm * n1 + ym * n2
        inward = un < 0.0
        q["xmomentum"].boundary_values[ids] = np.where(inward, xm - 2 * un * n1, xm)
        q["ymomentum"].boundary_values[ids] = np.where(inward, ym - 2 * un * n2, ym)
        self.inward_edges = int(np.count_nonzero(inward))


class Envelope(anuga.Operator):
    """The Runner's Envelope (anuga_worker.envelope_update) on the host."""

    liban_kind = "envelope"

    def __init__(self, dom, arrival_depth=0.05, vmin_depth=0.03):
        anuga.Operator.__init__(self, dom, description="envelope", label="envelope")
        n = len(dom)
        self.arrival_depth, self.vmin_depth = arrival_depth, vmin_depth
        self.hmax, self.vmax = np.zeros(n), np.zeros(n)
        self.wmax, self.arr = np.full(n, -np.inf), np.full(n, np.nan)

    def __call__(self):
        stage, elev = self.stage_c, self.elev_c
        xm = self.domain.quantities["xmomentum"].centroid_values
        ym = self.domain.quantities["ymomentum"].centroid_values
        h = stage - elev
        np.maximum(self.hmax, h, out=self.hmax)
        np.maximum(self.wmax, stage, out=self.wmax, where=h > 0.001)
        idx = np.flatnonzero(h >= self.vmin_depth)
        if idx.size:
            self.vmax[idx] = np.maximum(self.vmax[idx], np.hypot(xm[idx], ym[idx]) / h[idx])
        new = np.isnan(self.arr) & (h >= self.arrival_depth)
        self.arr[new] = self.domain.get_time() / 3600.0

    def parallel_safe(self):
        return True

    def statistics(self):
        return "Envelope"

    def timestepping_statistics(self):
        return ""


class Pulse:
    """3 m3/s for 30 s (picklable, as the Runner's hydrograph is)."""

    def __call__(self, t):
        return 3.0 if t < 30 else 0.0


def _domain(datum):
    d = anuga.rectangular_cross_domain(40, 20, len1=200.0, len2=100.0)
    d.set_flow_algorithm("DE0")
    d.set_quantity("elevation", lambda x, y: datum + 0.002 * x + 0.1 * np.sin(y / 12.0))
    d.set_quantity("friction", 0.03)
    d.set_quantity("stage", lambda x, y: np.where((x - 60) ** 2 + (y - 50) ** 2 < 400, datum + 2.0,
                                                  datum + 0.002 * x + 0.1 * np.sin(y / 12.0)))
    d.set_boundary({k: Outflow(d) for k in ("left", "right", "top", "bottom")})
    d.set_store(False)
    anuga.Inlet_operator(d, [[150.0, 40.0], [150.0, 60.0]], Q=Pulse(), default=Pulse())
    return d, Envelope(d)


def _attach(d, mode, arg):
    d.set_compute_mode(mode)
    if mode == "opencl":
        d._liban_backend = _opencl.attach(d, precision=arg)
    else:
        d._liban_backend = _metal.attach(d, device=arg)
    return d._liban_backend


def _tol(mode, arg):
    return 1e-6 if (mode == "opencl" and arg == "double") else 5e-3


def _inward(d):
    return sum(B.inward_edges for B in {id(B): B for B in d.boundary_map.values()}.values())


def _run(d, t0, t1, inward=None):
    for _ in d.evolve(yieldstep=10.0, finaltime=t1):
        if inward is not None and d.get_time() > t0:
            inward.append(_inward(d))


@pytest.mark.parametrize("backend", BACKENDS, ids=lambda b: f"{b[0]}-{b[1] or 'gpu'}")
def test_outflow_and_envelope_match_legacy(backend):
    mode, arg = backend
    datum = 0.0 if arg == "double" else 300.0
    leg, env_l = _domain(datum)
    in_l = []
    _run(leg, 0.0, 60.0, in_l)
    dev, env_d = _domain(datum)
    b = _attach(dev, mode, arg)
    in_d = []
    _run(dev, 0.0, 60.0, in_d)

    plan = dict(_operators.OperatorRunner(b).describe())
    assert plan["Envelope"] == _operators.DEVICE_ENVELOPE
    assert "outflow" in b.bdry
    tol = _tol(mode, arg)
    q_l, q_d = leg.quantities, dev.quantities
    for name in ("stage", "xmomentum", "ymomentum"):
        err = float(np.max(np.abs(q_l[name].centroid_values - q_d[name].centroid_values)))
        assert err < tol, f"{name} {err:.3e}"
    for name in ("hmax", "vmax", "wmax"):
        a, c = getattr(env_l, name), getattr(env_d, name)
        assert np.array_equal(np.isfinite(a), np.isfinite(c)), name
        f = np.isfinite(a)
        err = float(np.max(np.abs(a[f] - c[f])))
        assert err < (10 * tol if name == "vmax" else tol), f"{name} {err:.3e}"
    # Arrival: same cells reached; times within a step or two.
    assert np.array_equal(np.isnan(env_l.arr), np.isnan(env_d.arr))
    f = ~np.isnan(env_l.arr)
    assert f.any()
    assert float(np.max(np.abs(env_l.arr[f] - env_d.arr[f]))) * 3600.0 < 3.0
    # Water did try to come in somewhere, and was stopped the same way.
    assert max(in_l) > 0
    assert in_d == in_l if tol < 1e-5 else abs(max(in_d) - max(in_l)) <= max(2, max(in_l) // 10)


@pytest.mark.parametrize("backend", BACKENDS[:1] + BACKENDS[-1:], ids=lambda b: f"{b[0]}-{b[1] or 'gpu'}")
def test_pickle_mid_run_resumes(backend):
    """A checkpoint taken at a yield on the device resumes to the same end state."""
    mode, arg = backend
    datum = 0.0 if arg == "double" else 300.0
    ref, env_r = _domain(datum)
    _attach(ref, mode, arg)
    _run(ref, 0.0, 60.0)

    d, _ = _domain(datum)
    _attach(d, mode, arg)
    _run(d, 0.0, 30.0)
    blob = pickle.dumps(d)                     # the device back end must not be in it
    d2 = pickle.loads(blob)
    assert d2._liban_backend is None and d2._liban_backend_name == mode
    if mode == "metal":
        d2._liban_backend = _metal.attach(d2, device=arg)
    elif arg is not None:
        d2._liban_backend = _opencl.attach(d2, precision=arg)
    env2 = [op for op in d2.fractional_step_operators if isinstance(op, Envelope)][0]
    _run(d2, 30.0, 60.0)
    tol = _tol(mode, arg)
    err = float(np.max(np.abs(ref.quantities["stage"].centroid_values
                              - d2.quantities["stage"].centroid_values)))
    assert err < tol, err
    assert float(np.max(np.abs(env_r.hmax - env2.hmax))) < tol
