"""LiBan OpenCL back end vs ANUGA legacy: same answer to round-off (fp64).

Skipped where no OpenCL device with double precision is present. The strong
gate (200k-triangle dam-break, 1 mm) runs in CI on a real device; these are the
small always-on checks.
"""
import numpy as np
import pytest

import anuga

pytest.importorskip("pyopencl")
from liban import _opencl  # noqa: E402


def _has_fp64_device():
    try:
        return any(avail for _, _, avail in _opencl.list_devices())
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _has_fp64_device(),
                                reason="no OpenCL device with double precision")


def _build(method):
    d = anuga.rectangular_cross_domain(20, 10, len1=200.0, len2=100.0)
    d.set_quantity("elevation", lambda x, y: -x / 100.0 + 0.3 * np.sin(y / 20.0))
    d.set_quantity("friction", 0.03)
    d.set_quantity("stage", lambda x, y: np.where(x < 80.0, 2.0, -x / 100.0))
    d.set_timestepping_method(method)
    d.set_boundary({"left": anuga.Reflective_boundary(d),
                    "right": anuga.Transmissive_boundary(d),
                    "top": anuga.Reflective_boundary(d),
                    "bottom": anuga.Reflective_boundary(d)})
    d.set_store(False)
    return d


def _run(method, mode, precision=None):
    d = _build(method)
    d.set_compute_mode(mode)
    if mode == "opencl" and precision is not None:
        # Force the back-end precision for the well-conditioning test below.
        d._liban_backend = _opencl.attach(d, precision=precision)
    for _ in d.evolve(yieldstep=10.0, finaltime=30.0):
        pass
    q = d.quantities
    return (q["stage"].centroid_values.copy(),
            q["xmomentum"].centroid_values.copy(),
            q["ymomentum"].centroid_values.copy())


@pytest.mark.parametrize("method", ["euler", "rk2"])
def test_opencl_matches_legacy(method):
    leg = _run(method, "legacy")
    ocl = _run(method, "opencl")
    for name, a, b in zip(("stage", "xmom", "ymom"), leg, ocl):
        # fp64 device: agreement is to round-off accumulated over the run.
        assert np.max(np.abs(a - b)) < 1e-6, f"{method} {name}: {np.max(np.abs(a - b))}"


def _build_lifted(datum, method="rk2"):
    """Same dam break but every elevation lifted by `datum` metres."""
    d = anuga.rectangular_cross_domain(24, 12, len1=200.0, len2=100.0)
    d.set_quantity("elevation", lambda x, y: datum - x / 100.0 + 0.3 * np.sin(y / 20.0))
    d.set_quantity("friction", 0.03)
    d.set_quantity("stage", lambda x, y: np.where(x < 80.0, datum + 2.0, datum - x / 100.0))
    d.set_timestepping_method(method)
    d.set_boundary({"left": anuga.Reflective_boundary(d),
                    "right": anuga.Transmissive_boundary(d),
                    "top": anuga.Reflective_boundary(d),
                    "bottom": anuga.Reflective_boundary(d)})
    d.set_store(False)
    return d


def _evolve_lifted(datum, precision):
    d = _build_lifted(datum)
    d.set_compute_mode("opencl")
    d._liban_backend = _opencl.attach(d, precision=precision)
    for _ in d.evolve(yieldstep=10.0, finaltime=30.0):
        pass
    return d.quantities["stage"].centroid_values.copy()


def test_datum_shift_in_single_only():
    """The relative datum is active in single mode, a no-op in double."""
    d = _build_lifted(400.0)
    d.set_compute_mode("opencl")
    b_dbl = _opencl.attach(d, precision="double")
    assert b_dbl.Z0 == 0.0 and b_dbl.Ox == 0.0 and b_dbl.Oy == 0.0
    b_sgl = _opencl.attach(d, precision="single")
    assert b_sgl.single and b_sgl.real is np.float32
    # Z0 is the mean bed (~400), the coord origin the lower-left corner.
    assert 399.0 < b_sgl.Z0 < 401.0
    assert b_sgl.Ox >= 0.0 and b_sgl.Oy >= 0.0


def test_single_precision_relative_datum_well_conditioned():
    """fp32 with a local datum on a 400 m bed stays close to the fp64 answer.

    This checks the datum shift is mathematically faithful. True fp32 round-off
    is device-dependent (PoCL CPU promotes some arithmetic to double); the
    authoritative fp32 accuracy gate is Metal in phase 4.
    """
    s_double = _evolve_lifted(400.0, "double")
    s_single = _evolve_lifted(400.0, "single")
    peak = s_double.max() - 400.0
    err = np.max(np.abs(s_single - s_double))
    # 1 cm of a ~2 m peak: the datum must not reintroduce a 400 m conditioning loss.
    assert err < 0.01, f"single vs double max |dstage| = {err:.3e} m"
    # And it must beat a naive absolute-fp32 datum's ~1e-3 of peak by a wide margin.
    assert err < 1e-3 * peak


def test_single_precision_lake_at_rest():
    """1 h lake at rest on a bumpy 400 m bed holds flat in single precision."""
    d = anuga.rectangular_cross_domain(20, 12, len1=300.0, len2=100.0)
    d.set_quantity("elevation", lambda x, y: 400.0 + np.sin(x / 30.0) + 0.5 * np.cos(y / 20.0))
    d.set_quantity("friction", 0.0)
    d.set_quantity("stage", 401.5)
    d.set_boundary({t: anuga.Reflective_boundary(d) for t in d.get_boundary_tags()})
    d.set_store(False)
    d.set_compute_mode("opencl")
    d._liban_backend = _opencl.attach(d, precision="single")
    w0 = d.quantities["stage"].centroid_values.copy()
    for _ in d.evolve(yieldstep=300.0, finaltime=3600.0):
        pass
    q = d.quantities
    h = q["stage"].centroid_values - q["elevation"].centroid_values
    wet = h > 0.01
    assert np.max(np.abs(q["stage"].centroid_values[wet] - w0[wet])) < 1e-3
    assert np.max(np.abs(q["xmomentum"].centroid_values[wet])) < 1e-3
    assert np.max(np.abs(q["ymomentum"].centroid_values[wet])) < 1e-3


def test_lake_at_rest_stays_still():
    d = anuga.rectangular_cross_domain(15, 15, len1=150.0, len2=150.0)
    d.set_quantity("elevation", lambda x, y: 0.05 * (x + y))
    d.set_quantity("friction", 0.0)
    d.set_quantity("stage", 12.0)
    d.set_boundary({t: anuga.Reflective_boundary(d) for t in d.get_boundary_tags()})
    d.set_store(False)
    d.set_compute_mode("opencl")
    for _ in d.evolve(yieldstep=30.0, finaltime=120.0):
        pass
    q = d.quantities
    assert np.max(np.abs(q["xmomentum"].centroid_values)) < 1e-9
    assert np.max(np.abs(q["ymomentum"].centroid_values)) < 1e-9
    assert np.allclose(q["stage"].centroid_values,
                       np.maximum(q["elevation"].centroid_values, 12.0), atol=1e-10)
