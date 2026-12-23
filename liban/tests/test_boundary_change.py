"""LiBan: domain.set_boundary() after the back end is built reaches the device (#9).

A deck may switch a tag mid-run (a downstream edge from transmissive to a
tailwater hydrograph, say) or replace a Time_boundary with a new object.
ANUGA legacy applies the new condition at the next step; the device must
not keep the edge lists and boundary objects it captured when built.
"""
import numpy as np
import pytest

import anuga
from anuga.operators.base_operator import Operator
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


def _same(ref, got, mode, arg):
    for name, a, b in zip(("stage", "xmom", "ymom"), ref, got):
        err = float(np.max(np.abs(a - b)))
        assert err < tol(mode, arg), f"{name}: max diff {err:.3e}"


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
    _same(ref, got, mode, arg)


def _run_dirichlet_changed(d, how):
    B = anuga.Dirichlet_boundary([0.3, 0.0, 0.0])
    d.set_boundary({"right": B})

    def on_yield(dom, t):
        if 19.0 < t < 21.0:
            if how == "new array":
                B.dirichlet_values = np.array([1.5, 0.0, 0.0])
            else:
                B.dirichlet_values[0] = 1.5
            if how != "in place":
                dom.set_boundary({"right": B})
    return _evolve(d, on_yield)


@pytest.mark.parametrize("backend", BACKENDS, ids=backend_id)
@pytest.mark.parametrize("how", ["in place", "in place, set again", "new array"])
def test_dirichlet_values_changed_mid_run(how, backend):
    """The same Dirichlet object with a new level (a tailwater raised at a
    yield): legacy reads the object every step, so the device must see it."""
    mode, arg = backend
    ref = _run_dirichlet_changed(_domain(), how)
    dev = _domain()
    attach(dev, mode, arg)
    got = _run_dirichlet_changed(dev, how)
    _same(ref, got, mode, arg)


@pytest.mark.parametrize("backend", BACKENDS, ids=backend_id)
@pytest.mark.parametrize("method", ["euler", "rk2"])
@pytest.mark.parametrize("kind", ["Dirichlet", "Time", "None"])
def test_first_step_starts_from_the_domains_boundary_values(kind, method, backend):
    """The limiter reads prescribed edges before the step writes them, and a
    tag mapped to None is never written: the device used to start both at 0
    (at the mean bed in single precision, where None let water pour in)."""
    mode, arg = backend

    def run(dev):
        d = _domain()
        d.set_timestepping_method(method)
        d.set_boundary({"right": {"Dirichlet": lambda: anuga.Dirichlet_boundary([0.5, 0.0, 0.0]),
                                  "Time": lambda: anuga.Time_boundary(d, _Tide(0.5)),
                                  "None": lambda: None}[kind]()})
        if dev:
            attach(d, mode, arg)
        return _evolve(d, lambda dom, t: None, finaltime=20.0)
    _same(run(False), run(True), mode, arg)


class _NoOp(Operator):
    """An operator LiBan does not know: every step copies the state to the host and back."""

    def __call__(self):
        pass

    def parallel_safe(self):
        return True


@pytest.mark.parametrize("backend", BACKENDS, ids=backend_id)
def test_host_operator_does_not_bring_back_old_boundary_values(backend):
    """With a host operator the state and the boundary values go to the domain
    and back every step. They must come off the device first, or the limiter
    would see a moving tide as it was at the last yield, up to 40 s ago."""
    mode, arg = backend

    def run(dev):
        d = _domain()
        d.set_boundary({"right": anuga.Time_boundary(d, lambda t: [0.3 + 0.03 * t, 0.0, 0.0])})
        _NoOp(d)
        if dev:
            attach(d, mode, arg)
        for _ in d.evolve(yieldstep=40.0, finaltime=40.0):
            pass
        q = d.quantities
        return tuple(q[n].centroid_values.copy() for n in ("stage", "xmomentum", "ymomentum"))
    _same(run(False), run(True), mode, arg)


class _OwnLevel(_NoOp):
    """Drives the right edge itself, through the domain's boundary values."""

    def __call__(self):
        d = self.domain
        d.quantities["stage"].boundary_values[d.tag_boundary_cells["right"]] = \
            0.6 + 0.03 * d.get_time()


@pytest.mark.parametrize("backend", BACKENDS, ids=backend_id)
def test_operator_may_write_the_values_of_a_none_tag(backend):
    """ANUGA leaves a None tag to the script. Legacy uses what an operator
    writes there at the next step, not only what is there at a yield."""
    mode, arg = backend

    def run(dev):
        d = _domain()
        d.set_boundary({"right": None})
        _OwnLevel(d)
        if dev:
            attach(d, mode, arg)
        return _evolve(d, lambda dom, t: None)
    _same(run(False), run(True), mode, arg)


class _SwitchOff(_NoOp):
    """Maps the right edge to None during a step, between two yields."""

    def __call__(self):
        if self.domain.get_time() > 15.0 and self.domain.boundary_map["right"] is not None:
            self.domain.set_boundary({"right": None})


@pytest.mark.parametrize("backend", BACKENDS, ids=backend_id)
def test_tag_set_to_none_between_yields_keeps_its_last_values(backend):
    """ANUGA never updates a None tag, so the edge holds the level it had at the
    switch. The next yield must not put the previous yield's level back."""
    mode, arg = backend

    def run(dev):
        d = _domain()
        d.set_boundary({"right": anuga.Time_boundary(d, lambda t: [0.3 + 0.05 * t, 0.0, 0.0])})
        _SwitchOff(d)
        if dev:
            attach(d, mode, arg)
        out = _evolve(d, lambda dom, t: None)
        assert d.boundary_map["right"] is None
        return out
    _same(run(False), run(True), mode, arg)


@pytest.mark.parametrize("backend", BACKENDS, ids=backend_id)
def test_time_functions_may_share_one_array(backend):
    """Two functions that fill and return the same array: legacy copies each
    result before it calls the next, so each edge keeps its own level."""
    mode, arg = backend

    def run(dev):
        d = _domain()
        work = np.zeros(3)

        def level(value):
            def f(t):
                work[0] = value
                return work
            return f
        d.set_boundary({"left": anuga.Time_boundary(d, level(2.6)),
                        "right": anuga.Time_boundary(d, level(0.4))})
        if dev:
            attach(d, mode, arg)
        return _evolve(d, lambda dom, t: None)
    _same(run(False), run(True), mode, arg)


@pytest.mark.parametrize("backend", BACKENDS, ids=backend_id)
def test_edge_values_at_a_yield_follow_a_moving_level(backend):
    """At a yield ANUGA extrapolates to edges and vertices with the last step's
    boundary values. A gauge beside the edge reads the result."""
    mode, arg = backend

    def run(dev):
        d = _domain()
        d.set_boundary({"right": anuga.Time_boundary(d, lambda t: [0.8 + 0.03 * t, 0.0, 0.0])})
        if dev:
            attach(d, mode, arg)
        seen = []

        def on_yield(dom, t):
            q = dom.quantities["stage"]
            seen.append(np.concatenate([q.edge_values.ravel(), q.vertex_values.ravel()]))
        _evolve(d, on_yield)
        return np.array(seen)
    err = float(np.max(np.abs(run(False) - run(True))))
    # Tighter than tol() in single precision: the fault itself was a few mm.
    assert err < (1e-6 if arg == "double" else 5e-4), f"edge or vertex stage: max diff {err:.3e}"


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
