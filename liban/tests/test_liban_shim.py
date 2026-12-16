"""LiBan seed checks: the anuga shim and the back-end registry."""

import numpy as np

import liban


def test_version_and_anuga_base():
    assert liban.__version__ == "0.1.0"
    assert liban.anuga_version.startswith("4.2")


def test_shim_exposes_anuga_api():
    import anuga
    assert liban.Domain is anuga.Domain
    assert liban.rectangular_cross_domain is anuga.rectangular_cross_domain


def test_cpu_backends_always_available():
    have = liban.available_backends()
    assert "legacy" in have and "unified" in have
    names = [b["name"] for b in liban.backend_info()]
    assert names == ["legacy", "unified", "opencl", "metal"]


def test_small_run_through_shim_matches_anuga():
    import anuga

    def run(mod):
        d = mod.rectangular_cross_domain(10, 10, len1=100.0, len2=100.0)
        d.set_quantity("elevation", lambda x, y: -x / 100.0)
        d.set_quantity("stage", lambda x, y: np.where(x < 50.0, 0.5, -x / 100.0))
        d.set_boundary({t: mod.Reflective_boundary(d) for t in d.get_boundary_tags()})
        d.set_store(False)
        for _ in d.evolve(yieldstep=5.0, finaltime=5.0):
            pass
        return d.quantities["stage"].centroid_values.copy()

    np.testing.assert_array_equal(run(liban), run(anuga))
