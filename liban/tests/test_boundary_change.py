"""LiBan: domain.set_boundary() after the back end is built reaches the device (#9).

A deck may switch a tag mid-run (a downstream edge from transmissive to a
tailwater hydrograph, say) or replace a Time_boundary with a new object.
ANUGA legacy applies the new condition at the next step; the device must
not keep the edge lists and boundary objects it captured when built.
"""
import numpy as np
import pytest

import anuga
from liban.tests._devices import BACKENDS, attach, backend_id, skip_without_backend, tol

skip_without_backend()


def _domain():
    d = anuga.rectangular_cross_domain(40, 20, len1=200.0, len2=100.0)
    d.set_quantity("elevation", lambda x, y: 2.0 - x / 100.0 + 0.2 * np.sin(y / 15.0))
    d.set_quantity("friction", 0.03)
    d.set_quantity("stage", lambda x, y: np.where(x < 50.0, 3.0, 2.0 - x / 100.0))
    d.set_boundary({"left": anuga.Reflective_boundary(d),
                    "right": anuga.Transmissive_boundary(d),
                    "top": anuga.Reflective_boundary(d),
                    "bottom": anuga.Reflective_boundary(d)})
    d.set_store(False)
    return d


def _evolve(d, on_yield, finaltime=40.0):
    for t in d.evolve(yieldstep=10.0, finaltime=finaltime):
        on_yield(d, t)
    q = d.quantities
    return (q["stage"].centroid_values.copy(), q["xmomentum"].centroid_values.copy(),
            q["ymomentum"].centroid_values.copy())


def _same(ref, got, mode, arg, floor=0.0):
    for name, a, b in zip(("stage", "xmom", "ymom"), ref, got):
        err = float(np.max(np.abs(a - b)))
        assert err < max(tol(mode, arg), floor), f"{name}: max diff {err:.3e}"


def _close_right_edge(d, t):
    if 19.0 < t < 21.0:
        d.set_boundary({"right": anuga.Reflective_boundary(d)})


@pytest.mark.parametrize("backend", BACKENDS, ids=backend_id)
def test_boundary_kind_changed_mid_run(backend):
    """Transmissive -> Reflective on the outflow edge after 20 s: the wave
    must come back on the device as it does in legacy."""
    mode, arg = backend
    ref = _evolve(_domain(), _close_right_edge)
    dev = _domain()
    b = attach(dev, mode, arg)
    assert "Transmissive_boundary" in b.bdry
    got = _evolve(dev, _close_right_edge)
    assert "Transmissive_boundary" not in b.bdry and "Reflective_boundary" in b.bdry
    _same(ref, got, mode, arg)


class _Tide:
    def __init__(self, level):
        self.level = level

    def __call__(self, t):
        return [self.level, 0.0, 0.0]


def _run_time_boundary(d):
    d.set_boundary({"right": anuga.Time_boundary(d, _Tide(0.3))})

    def on_yield(dom, t):
        if 19.0 < t < 21.0:
            dom.set_boundary({"right": anuga.Time_boundary(dom, _Tide(1.5))})
    return _evolve(d, on_yield)


@pytest.mark.parametrize("backend", BACKENDS, ids=backend_id)
def test_time_boundary_object_replaced_mid_run(backend):
    """A new Time_boundary object on the same tag: its values, not the old
    object's, must be the ones evaluated every step."""
    mode, arg = backend
    ref = _run_time_boundary(_domain())
    dev = _domain()
    attach(dev, mode, arg)
    got = _run_time_boundary(dev)
    # Prescribed-value boundaries agree with legacy to ~1e-4 in fp64 on the
    # device whether set before or after it is built (a pre-existing gap, not
    # the stale object, which leaves the stage off by decimetres).
    _same(ref, got, mode, arg, floor=1e-3)


@pytest.mark.parametrize("backend", BACKENDS[:1], ids=backend_id)
def test_unsupported_boundary_set_mid_run_is_refused(backend):
    mode, arg = backend
    d = _domain()
    attach(d, mode, arg)
    gen = d.evolve(yieldstep=10.0, finaltime=40.0)
    next(gen)
    next(gen)
    d.set_boundary({"right": anuga.Transmissive_momentum_set_stage_boundary(d, lambda t: 1.0)})
    with pytest.raises(NotImplementedError, match="boundary types not on the device"):
        next(gen)
