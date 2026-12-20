"""LiBan: ANUGA's time-step safeguards on the device (#10).

ANUGA's ``update_timestep`` stops a run whose time step has fallen under
``evolve_min_timestep`` (a degenerate mesh or state would otherwise step
forever without advancing) and, when asked to, damps isolated racing
triangles before the update. The device step must do both.
"""
import numpy as np
import pytest

import anuga
from liban._device import isolated_degenerate_cells
from liban.tests._devices import BACKENDS, attach, backend_id, tol


def _domain():
    d = anuga.rectangular_cross_domain(20, 10, len1=200.0, len2=100.0)
    d.set_quantity("elevation", lambda x, y: 2.0 - x / 100.0 + 0.2 * np.sin(y / 15.0))
    d.set_quantity("friction", 0.03)
    d.set_quantity("stage", lambda x, y: np.where(x < 50.0, 3.0, 2.0 - x / 100.0))
    d.set_boundary({"left": anuga.Reflective_boundary(d),
                    "right": anuga.Transmissive_boundary(d),
                    "top": anuga.Reflective_boundary(d),
                    "bottom": anuga.Reflective_boundary(d)})
    d.set_store(False)
    return d


def _legacy_damped_cells(speeds):
    """The cells ANUGA's own routine zeroes for this max_speed array."""
    d = _domain()
    d.set_compute_mode("legacy")
    d.protect_against_isolated_degenerate_timesteps = True
    d._ensure_work_arrays()                 # max_speed is allocated on first use
    d.max_speed[:] = speeds
    d.quantities["xmomentum"].set_values(1.0)
    d.apply_protection_against_isolated_degenerate_timesteps()
    return np.flatnonzero(d.quantities["xmomentum"].centroid_values == 0.0)


def _speeds(n, racing):
    rng = np.random.default_rng(7)
    speeds = 1.0 + 0.5 * rng.random(n)
    speeds[list(racing)] = 50.0
    return speeds


def test_isolated_cells_match_anuga_routine():
    n = len(_domain())
    for racing in ([], [3], [3, 17, n - 1]):
        speeds = _speeds(n, racing)
        got = isolated_degenerate_cells(speeds)
        assert list(got) == list(_legacy_damped_cells(speeds)) == sorted(racing)
    # Under 10 m/s nothing happens; a spread of speeds is not "isolated".
    assert isolated_degenerate_cells(_speeds(n, []) * 5.0).size == 0
    spread = np.linspace(0.0, 50.0, n)
    assert isolated_degenerate_cells(spread).size == 0
    assert _legacy_damped_cells(spread).size == 0


@pytest.mark.skipif(not BACKENDS, reason="no device back end here")
@pytest.mark.parametrize("backend", BACKENDS[:1], ids=backend_id)
def test_too_small_timestep_stops_the_run(backend):
    """A floor above the CFL step: legacy raises, so must the device (it
    used to take the tiny steps silently)."""
    mode, arg = backend

    def run(dev):
        d = _domain()
        if dev:
            attach(d, mode, arg)
        d.set_evolve_min_timestep(10.0)
        with pytest.raises(Exception, match="Too small timestep"):
            for _ in d.evolve(yieldstep=10.0, finaltime=20.0):
                pass
    run(False)
    run(True)


@pytest.mark.skipif(not BACKENDS, reason="no device back end here")
@pytest.mark.parametrize("backend", BACKENDS, ids=backend_id)
def test_isolated_degenerate_protection_runs_on_the_device(backend):
    mode, arg = backend
    d = _domain()
    b = attach(d, mode, arg)
    d.protect_against_isolated_degenerate_timesteps = True
    d._ensure_work_arrays()                 # the host max_speed array
    n = b.n
    racing = [5, n // 2]
    b._write(b.max_speed, _speeds(n, racing).astype(b.real))
    b._write(b.xmom_cv, np.full(n, 0.7, dtype=b.real))
    b._write(b.ymom_cv, np.full(n, -0.4, dtype=b.real))
    b._protect_isolated_degenerate()
    out = np.empty(n, dtype=b.real)
    for buf, value in ((b.xmom_cv, 0.7), (b.ymom_cv, -0.4)):
        b._read(buf, out)
        assert np.all(out[racing] == 0.0)
        keep = np.ones(n, dtype=bool)
        keep[racing] = False
        assert np.allclose(out[keep], value)
    b._read(b.max_speed, out)
    assert np.all(out[racing] == 0.0)
    assert np.all(d.max_speed[racing] == 0.0)
    # Off (the default) the step state is left alone.
    d.protect_against_isolated_degenerate_timesteps = False
    b._write(b.max_speed, _speeds(n, racing).astype(b.real))
    b._write(b.xmom_cv, np.full(n, 0.7, dtype=b.real))
    b._protect_isolated_degenerate()
    b._read(b.xmom_cv, out)
    assert np.allclose(out, 0.7)


@pytest.mark.skipif(not BACKENDS, reason="no device back end here")
@pytest.mark.parametrize("backend", BACKENDS[:1], ids=backend_id)
def test_protection_enabled_matches_legacy_on_a_normal_run(backend):
    mode, arg = backend

    def run(dev):
        d = _domain()
        d.protect_against_isolated_degenerate_timesteps = True
        if dev:
            attach(d, mode, arg)
        for _ in d.evolve(yieldstep=10.0, finaltime=20.0):
            pass
        return d.quantities["stage"].centroid_values.copy()
    assert float(np.max(np.abs(run(False) - run(True)))) < tol(mode, arg)


@pytest.mark.skipif(not BACKENDS, reason="no device back end here")
@pytest.mark.parametrize("backend", BACKENDS, ids=backend_id)
def test_protection_firing_matches_legacy(backend):
    """One cell racing at 50 m/s in a domain at rest trips the histogram
    test; legacy and the device must damp it the same way. Legacy computes
    the Manning term before it zeroes the momentum and the device after,
    but legacy's update divides that term by the (zeroed) centroid value, so
    both leave the protected cells with ``dt * explicit_update``."""
    mode, arg = backend

    def run(dev, protect):
        d = _domain()
        d.set_timestepping_method("euler")
        d.protect_against_isolated_degenerate_timesteps = protect
        xy = d.centroid_coordinates
        k = int(np.argmin((xy[:, 0] - 30.0) ** 2 + (xy[:, 1] - 50.0) ** 2))
        d.quantities["xmomentum"].set_values(50.0, indices=[k], location="centroids")
        if dev:
            attach(d, mode, arg)
        for _ in d.evolve(yieldstep=0.02, finaltime=0.02):
            pass
        return k, [d.quantities[q].centroid_values.copy()
                   for q in ("stage", "xmomentum", "ymomentum")]

    k, legacy = run(False, True)
    _, device = run(True, True)
    _, unprotected = run(False, False)
    # The protection fired: without it the racing cell keeps most of its momentum.
    assert unprotected[1][k] > 30.0 and abs(legacy[1][k]) < 10.0
    assert abs(unprotected[1][k] - device[1][k]) > 30.0
    for want, got in zip(legacy, device):
        assert float(np.max(np.abs(want - got))) < tol(mode, arg)
