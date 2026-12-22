"""LiBan phase 5: fractional-step operators on the GPU back ends vs ANUGA legacy.

Rain and extraction (Rate_operator) run as a device kernel; an inlet and a
Boyd culvert run ANUGA's own code on just their cells. Each case must give
ANUGA legacy's answer (to round-off in fp64, to millimetres in fp32) and the
same fractional-step volume. Runs on whatever is here: OpenCL (PoCL in CI) in
double and single precision, and Metal (the GPU on a Mac, else the CPU
emulation of its kernels).
"""
import shutil

import numpy as np
import pytest

import anuga
from anuga.abstract_2d_finite_volumes.mesh_factory import rectangular_periodic
from anuga.operators.base_operator import Operator
from anuga.shallow_water.shallow_water_domain import Domain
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


def _attach(d, mode, arg):
    d.set_compute_mode(mode)
    if mode == "opencl":
        d._liban_backend = _opencl.attach(d, precision=arg)
    else:
        d._liban_backend = _metal.attach(d, device=arg)
    return d._liban_backend


def _tol(mode, arg):
    return 1e-6 if (mode == "opencl" and arg == "double") else 5e-3


def _domain(datum=0.0):
    d = anuga.rectangular_cross_domain(40, 20, len1=200.0, len2=100.0)
    d.set_quantity("elevation", lambda x, y: datum + 2.0 - x / 100.0 + 0.2 * np.sin(y / 15.0))
    d.set_quantity("friction", 0.03)
    d.set_quantity("stage", lambda x, y: np.where(x < 50.0, datum + 3.0, datum + 2.0 - x / 100.0))
    d.set_boundary({"left": anuga.Reflective_boundary(d),
                    "right": anuga.Transmissive_boundary(d),
                    "top": anuga.Reflective_boundary(d),
                    "bottom": anuga.Reflective_boundary(d)})
    d.set_store(False)
    return d


def _rain(d):
    anuga.Rate_operator(d, rate=lambda t: 5.0e-4 * (1.0 + np.sin(t / 10.0)))


def _rain_and_pump(d):
    anuga.Rate_operator(d, rate=2.0e-4)                       # everywhere
    anuga.Rate_operator(d, rate=-2.0e-2, polygon=[[120, 20], [160, 20], [160, 60], [120, 60]])


def _rain_grid(d):
    r = 1.0e-3 * (d.centroid_coordinates[:, 0] / 200.0)       # centroid_array rate
    anuga.Rate_operator(d, rate=r)


def _inlet(d):
    anuga.Inlet_operator(d, [[100.0, 30.0], [100.0, 70.0]], Q=lambda t: 4.0 + 0.1 * t)


def _culvert(d):
    anuga.Boyd_box_operator(d, end_points=[[40.0, 50.0], [150.0, 50.0]], losses=1.5,
                            width=3.0, height=1.0, apron=2.0, enquiry_gap=6.0, manning=0.013,
                            use_momentum_jet=True, use_velocity_head=True)


def _everything(d):
    _rain(d)
    _culvert(d)
    _inlet(d)
    anuga.Rate_operator(d, rate=-1.0e-2, polygon=[[170, 10], [190, 10], [190, 40], [170, 40]])


CASES = {"rain": _rain, "rain_and_pump": _rain_and_pump, "rain_grid": _rain_grid,
         "inlet": _inlet, "culvert": _culvert, "everything": _everything}


def _evolve(d, finaltime=40.0):
    for _ in d.evolve(yieldstep=10.0, finaltime=finaltime):
        pass
    q = d.quantities
    return (q["stage"].centroid_values.copy(), q["xmomentum"].centroid_values.copy(),
            q["ymomentum"].centroid_values.copy(), float(d.fractional_step_volume_integral))


@pytest.mark.parametrize("backend", BACKENDS, ids=lambda b: f"{b[0]}-{b[1] or 'gpu'}")
@pytest.mark.parametrize("case", list(CASES))
def test_operators_match_legacy(case, backend):
    mode, arg = backend
    datum = 0.0 if arg == "double" else 300.0
    leg = _domain(datum)
    CASES[case](leg)
    ref = _evolve(leg)

    dev = _domain(datum)
    CASES[case](dev)
    _attach(dev, mode, arg)
    got = _evolve(dev)

    tol = _tol(mode, arg)
    for name, a, b in zip(("stage", "xmom", "ymom"), ref[:3], got[:3]):
        err = float(np.max(np.abs(a - b)))
        assert err < tol, f"{case} {mode}/{arg} {name}: max diff {err:.3e}"
    # Same water added or removed by the operators (relative, fp32 sums).
    vol_tol = 1e-9 if tol < 1e-5 else 2e-3
    assert abs(ref[3] - got[3]) <= vol_tol * max(abs(ref[3]), 1.0), (ref[3], got[3])


def test_plan_paths():
    mode, arg = BACKENDS[0]
    d = _domain()
    _everything(d)
    b = _attach(d, mode, arg)
    plan = _operators.OperatorRunner(b).describe()
    # ANUGA registers its boundary-flux operator on every domain, first.
    assert plan[0] == ("boundary_flux_integral_operator", _operators.FOOTPRINT)
    assert [k for _, k in plan[1:]] == [_operators.DEVICE_RATE, _operators.FOOTPRINT,
                                        _operators.FOOTPRINT, _operators.DEVICE_RATE]


class _Nudge(Operator):
    """An operator LiBan knows nothing about: must take the full-copy path."""

    def __call__(self):
        self.domain.quantities["stage"].centroid_values[:] += 1.0e-4 * self.domain.get_timestep()

    def parallel_safe(self):
        return True

    def statistics(self):
        return "nudge"

    def timestepping_statistics(self):
        return "nudge"


def test_unknown_operator_uses_full_copy():
    mode, arg = BACKENDS[0]
    leg = _domain()
    _Nudge(leg)
    _rain(leg)
    ref = _evolve(leg, 20.0)
    dev = _domain()
    _Nudge(dev)
    _rain(dev)
    b = _attach(dev, mode, arg)
    assert all(k.startswith("host") for _, k in _operators.OperatorRunner(b).describe())
    got = _evolve(dev, 20.0)
    datum_tol = _tol(mode, arg)
    assert float(np.max(np.abs(ref[0] - got[0]))) < datum_tol


@pytest.mark.parametrize("method", ["euler", "rk2"])
def test_boundary_flux_integral_matches_legacy(method):
    """ANUGA's built-in boundary-flux operator, fed by the device's flux sums."""
    mode, arg = BACKENDS[0]
    vals = []
    for dev in (False, True):
        d = _domain()
        d.set_timestepping_method(method)
        if dev:
            _attach(d, mode, arg)
        _evolve(d, 30.0)
        vals.append(d.get_boundary_flux_integral())
    assert vals[0] < 0.0                     # water leaves through the right edge
    rel = 1e-9 if _tol(mode, arg) < 1e-5 else 2e-3
    assert abs(vals[0] - vals[1]) <= rel * abs(vals[0]), vals


def test_single_precision_thin_sheets_conserve_volume():
    """fp32 on a high, rough bed: spreading thin sheets must not make water.

    In fp32 a stage ~30 m off the datum resolves depth only to a few
    micrometres, near the dry threshold; rebuilding depth from stage then
    gained ~1% of the volume per hour on real terrain. The back end carries
    depth itself in single precision, so the volume holds to round-off.
    """
    singles = [b for b in BACKENDS if b[1] != "double"]
    if not singles:
        pytest.skip("no single-precision back end here")
    mode, arg = singles[0]
    d = anuga.rectangular_cross_domain(40, 20, len1=2000.0, len2=1000.0)
    d.set_quantity("elevation", lambda x, y: 300.0 + 30.0 * np.sin(x / 400.0) * np.cos(y / 300.0)
                   - 0.01 * x + 0.3 * np.sin(x / 37.0 + y / 23.0))
    d.set_quantity("friction", 0.06)
    z = d.quantities["elevation"].centroid_values
    cc = d.centroid_coordinates
    box = (cc[:, 0] < 400.0) & (np.abs(cc[:, 1] - 500.0) < 200.0)
    d.set_quantity("stage", np.where(box, z + 2.0, z), location="centroids")
    d.set_boundary({t: anuga.Reflective_boundary(d) for t in d.get_boundary_tags()})
    d.set_store(False)
    _attach(d, mode, arg)
    q = d.quantities

    def vol():
        return float(np.sum(np.maximum(q["stage"].centroid_values - q["elevation"].centroid_values, 0.0)
                            * d.areas))

    v0 = vol()
    for _ in d.evolve(yieldstep=600.0, finaltime=3600.0):
        pass
    assert abs(vol() - v0) <= 1e-5 * v0, (v0, vol())


# ------------------------------------------------ a domain split into parts
# A mesh split over MPI processes (or a periodic one) keeps copies of another
# part's cells. They have to be refreshed after every substep, and the parts have
# to agree on the time step. The device step does neither yet, so it is refused.
def _periodic():
    points, elements, boundary, send, recv = rectangular_periodic(12, 4, 60.0, 20.0)
    d = Domain(points, elements, boundary, full_send_dict=send, ghost_recv_dict=recv)
    d.set_store(False)
    d.set_quantity("elevation", 0.0)
    d.set_quantity("stage", lambda x, y: 1.0 + 0.3 * np.sin(2.0 * np.pi * x / 60.0))
    R = anuga.Reflective_boundary(d)
    d.set_boundary({t: (None if t == "ghost" else R) for t in d.get_boundary_tags()})
    return d


@pytest.mark.parametrize("backend", BACKENDS, ids=lambda b: f"{b[0]}-{b[1] or 'gpu'}")
def test_ghost_cells_are_refused(backend):
    d = _periodic()
    assert np.any(d.tri_full_flag == 0)
    with pytest.raises(NotImplementedError, match="ghost cells"):
        _attach(d, *backend)


@pytest.mark.parametrize("backend", BACKENDS[:1], ids=lambda b: f"{b[0]}-{b[1] or 'gpu'}")
def test_a_part_without_ghost_cells_is_refused_too(backend):
    """Every rank must stop, or the others would wait for it for ever."""
    d = _domain()
    d.numproc = 2
    with pytest.raises(NotImplementedError, match="MPI"):
        _attach(d, *backend)


def test_ghost_cells_still_run_on_legacy():
    d = _periodic()
    for _ in d.evolve(yieldstep=1.0, finaltime=1.0):
        pass
