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


def _run(method, mode):
    d = _build(method)
    d.set_compute_mode(mode)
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
