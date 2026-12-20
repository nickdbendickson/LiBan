"""LiBan: a Rate_operator's device state follows the host operator (#8).

ANUGA's legacy Rate_operator reads its rate live on every call: a gridded
rain Quantity updated at each yield, ``set_rate()`` mid-run, an operator
taken out of the domain's list. The device kernel keeps a copy of the rate
array, the cell indices and their areas; each case here changes the operator
between yields and must still give ANUGA legacy's answer.
"""
import numpy as np
import pytest

import anuga
from liban import _operators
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


def _result(d):
    return d.quantities["stage"].centroid_values.copy(), float(d.fractional_step_volume_integral)


def _same(ref, got, mode, arg):
    err = float(np.max(np.abs(ref[0] - got[0])))
    assert err < tol(mode, arg), f"stage: max diff {err:.3e}"
    vol_tol = 1e-9 if tol(mode, arg) < 1e-5 else 2e-3
    assert abs(ref[1] - got[1]) <= vol_tol * max(abs(ref[1]), 1.0), (ref[1], got[1])


def _evolve(d, on_yield, finaltime=30.0):
    for t in d.evolve(yieldstep=10.0, finaltime=finaltime):
        on_yield(d, t)
    return _result(d)


def _rain_array(d, scale):
    return scale * (0.5 + d.centroid_coordinates[:, 0] / 200.0)


def _run_changing_rate(d, kind):
    """Rain from a Quantity or centroid array, changed in place after 10 s."""
    if kind == "quantity":
        rain = anuga.Quantity(d)
        rain.set_values(_rain_array(d, 1.0e-3), location="centroids")
        op = anuga.Rate_operator(d, rate=rain)
    else:
        op = anuga.Rate_operator(d, rate=_rain_array(d, 1.0e-3))

    def on_yield(dom, t):
        if 9.0 < t < 11.0:
            if kind == "quantity":
                rain.set_values(_rain_array(dom, 6.0e-3), location="centroids")
            else:
                op.rate[:] = _rain_array(dom, 6.0e-3)
    return _evolve(d, on_yield)


@pytest.mark.parametrize("backend", BACKENDS, ids=backend_id)
@pytest.mark.parametrize("kind", ["quantity", "centroid_array"])
def test_in_place_rate_change_reaches_the_device(kind, backend):
    mode, arg = backend
    ref = _run_changing_rate(_domain(), kind)
    dev = _domain()
    attach(dev, mode, arg)
    got = _run_changing_rate(dev, kind)
    _same(ref, got, mode, arg)


def _run_set_rate(d, new_rate):
    op = anuga.Rate_operator(d, rate=1.0e-4)

    def on_yield(dom, t):
        if 9.0 < t < 11.0:
            op.set_rate(new_rate(dom))
    return _evolve(d, on_yield)


@pytest.mark.parametrize("backend", BACKENDS, ids=backend_id)
def test_set_rate_scalar_to_quantity_mid_run(backend):
    """A scalar operator given a Quantity by set_rate() keeps running (it
    used to read a 'rmin' the scalar state never had: KeyError)."""
    mode, arg = backend

    def quantity(dom):
        q = anuga.Quantity(dom)
        q.set_values(_rain_array(dom, 5.0e-3), location="centroids")
        return q
    ref = _run_set_rate(_domain(), quantity)
    dev = _domain()
    attach(dev, mode, arg)
    got = _run_set_rate(dev, quantity)
    _same(ref, got, mode, arg)


@pytest.mark.parametrize("backend", BACKENDS, ids=backend_id)
def test_set_rate_to_spatial_function_leaves_the_device_path(backend):
    """set_rate() to an (x, y) function re-plans the operator onto the host."""
    mode, arg = backend
    ref = _run_set_rate(_domain(), lambda dom: (lambda x, y: 2.0e-3 * (x > 100.0)))
    dev = _domain()
    b = attach(dev, mode, arg)
    got = _run_set_rate(dev, lambda dom: (lambda x, y: 2.0e-3 * (x > 100.0)))
    _same(ref, got, mode, arg)
    plan = dict(b._ops.describe())
    assert plan["Rate_operator"] != _operators.DEVICE_RATE


@pytest.mark.parametrize("backend", BACKENDS[:1], ids=backend_id)
def test_removed_operator_drops_its_device_state(backend):
    mode, arg = backend

    def run(d):
        op = anuga.Rate_operator(d, rate=2.0e-3, polygon=[[20, 20], [80, 20], [80, 80], [20, 80]])

        def on_yield(dom, t):
            if 9.0 < t < 11.0:
                dom.fractional_step_operators.remove(op)
        return op, _evolve(d, on_yield)
    _, ref = run(_domain())
    dev = _domain()
    b = attach(dev, mode, arg)
    op, got = run(dev)
    _same(ref, got, mode, arg)
    assert id(op) not in b._ops._rate
