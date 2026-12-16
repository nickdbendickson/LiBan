"""LiBan Metal back end vs ANUGA legacy (fp64), in single precision.

On a Mac with a Metal GPU these run on the GPU. Everywhere else they run the
same generated .metal kernels compiled as C++ on the CPU ("cpu-emulation"),
which checks the generated kernel code and the driver's argument packing but
not Metal's compiler. They skip if neither is possible (no C++ compiler).
"""
import shutil

import numpy as np
import pytest

import anuga
from liban import _metal

if _metal.metal_available():
    DEVICE = None
elif shutil.which("c++") or shutil.which("g++") or shutil.which("clang++"):
    DEVICE = _metal.EMULATION
else:
    DEVICE = "skip"

pytestmark = pytest.mark.skipif(DEVICE == "skip", reason="no Metal GPU and no C++ compiler")


def _build(method, datum=0.0, nx=20, ny=10):
    d = anuga.rectangular_cross_domain(nx, ny, len1=200.0, len2=100.0)
    d.set_quantity("elevation", lambda x, y: datum - x / 100.0 + 0.3 * np.sin(y / 20.0))
    d.set_quantity("friction", 0.03)
    d.set_quantity("stage", lambda x, y: np.where(x < 80.0, datum + 2.0, datum - x / 100.0))
    d.set_timestepping_method(method)
    d.set_boundary({"left": anuga.Reflective_boundary(d),
                    "right": anuga.Transmissive_boundary(d),
                    "top": anuga.Reflective_boundary(d),
                    "bottom": anuga.Dirichlet_boundary([datum - 1.0, 0.0, 0.0])})
    d.set_store(False)
    return d


def _run(d, mode):
    d.set_compute_mode(mode)
    if mode == "metal":
        d._liban_backend = _metal.attach(d, device=DEVICE)
    for _ in d.evolve(yieldstep=10.0, finaltime=30.0):
        pass
    q = d.quantities
    return (q["stage"].centroid_values.copy(),
            q["xmomentum"].centroid_values.copy(),
            q["ymomentum"].centroid_values.copy())


@pytest.mark.parametrize("method", ["euler", "rk2"])
@pytest.mark.parametrize("datum", [0.0, 400.0])
def test_metal_matches_legacy(method, datum):
    leg = _run(_build(method, datum), "legacy")
    met = _run(_build(method, datum), "metal")
    total_leg = leg[0].sum()
    for name, a, b in zip(("stage", "xmom", "ymom"), leg, met):
        # fp32 with the local datum: well under a centimetre on a 2 m dam break.
        assert np.max(np.abs(a - b)) < 5e-3, f"{method} {datum} {name}: {np.max(np.abs(a - b))}"
    assert abs(met[0].sum() - total_leg) / len(leg[0]) < 1e-3


def test_metal_is_single_with_datum():
    d = _build("rk2", 400.0)
    d.set_compute_mode("metal")
    b = _metal.attach(d, device=DEVICE)
    assert b.single and b.real is np.float32 and b.precision == "single"
    assert 399.0 < b.Z0 < 401.0
    with pytest.raises(RuntimeError):
        _metal.attach(d, device=DEVICE, precision="double")


def test_metal_lake_at_rest():
    d = anuga.rectangular_cross_domain(20, 12, len1=300.0, len2=100.0)
    d.set_quantity("elevation", lambda x, y: 400.0 + np.sin(x / 30.0) + 0.5 * np.cos(y / 20.0))
    d.set_quantity("friction", 0.0)
    d.set_quantity("stage", 401.5)
    d.set_boundary({t: anuga.Reflective_boundary(d) for t in d.get_boundary_tags()})
    d.set_store(False)
    d.set_compute_mode("metal")
    d._liban_backend = _metal.attach(d, device=DEVICE)
    w0 = d.quantities["stage"].centroid_values.copy()
    for _ in d.evolve(yieldstep=300.0, finaltime=1800.0):
        pass
    q = d.quantities
    h = q["stage"].centroid_values - q["elevation"].centroid_values
    wet = h > 0.01
    assert np.max(np.abs(q["stage"].centroid_values[wet] - w0[wet])) < 1e-3
    assert np.max(np.abs(q["xmomentum"].centroid_values[wet])) < 1e-3


def test_pack_order_and_types():
    params, bufs = _metal.MetalBackend._pack((np.int64(7), np.int32(1), np.float32(0.5), 2.0))
    assert bufs == []
    assert params == np.array([7, 1], "<i4").tobytes() + np.array([0.5, 2.0], "<f4").tobytes()
    with pytest.raises(OverflowError):
        _metal.MetalBackend._pack((np.int64(2**40),))
