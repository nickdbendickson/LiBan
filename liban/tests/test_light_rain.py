"""LiBan: light rain on deep water, and small inflows, arrive in single precision too.

One step of 5 mm/h is about 1e-7 m. The depth of a 30 m lake is stored to 2e-6 m
in single precision, so the rain was rounded away at every step, where it lands
and where it spreads to, while the full volume was booked. In a closed lake the
volume gained must be the volume booked, whatever path the operator takes.
"""
import numpy as np
import pytest

import anuga
from anuga.operators.base_operator import Operator
from anuga.rain.raster_rate_operator import Raster_rate_operator
from liban import _operators
from liban.tests._devices import BACKENDS, attach, backend_id, skip_without_backend

skip_without_backend()

RATE = 5.0 / 3.6e6                  # 5 mm/h in m/s
BOX = [[60, 60], [140, 60], [140, 140], [60, 140]]


class _Raster:
    times = np.array([0.0, 1000.0])
    time_step = 1000.0

    def extract_data_at_locations(self, points):
        return np.full((2, len(points)), RATE * 1000.0)


class _NoOp(Operator):
    """Unknown to LiBan: the whole state goes to the host and back every step."""

    def __call__(self):
        pass

    def parallel_safe(self):
        return True


def _spatial(x, y):
    return RATE + 0.0 * x


# name: (operators, path of the rain, seconds between yields)
CASES = {
    "everywhere": (lambda d: anuga.Rate_operator(d, rate=RATE), _operators.DEVICE_RATE, 10.0),
    "yield every step": (lambda d: anuga.Rate_operator(d, rate=RATE), _operators.DEVICE_RATE, 0.2),
    "in a box": (lambda d: anuga.Rate_operator(d, rate=RATE, polygon=BOX), _operators.DEVICE_RATE, 10.0),
    "extraction in a box": (lambda d: anuga.Rate_operator(d, rate=-RATE, polygon=BOX),
                            _operators.DEVICE_RATE, 10.0),
    "spatial in a box": (lambda d: anuga.Rate_operator(d, rate=_spatial, polygon=BOX),
                         _operators.FOOTPRINT, 10.0),
    "raster in a box": (lambda d: Raster_rate_operator(d, _Raster(), polygon=BOX), _operators.HOST, 10.0),
    "beside a host operator": (lambda d: (anuga.Rate_operator(d, rate=RATE), _NoOp(d)), None, 10.0),
}


def _lake(method="rk2", depth=30.0, n=12, length=200.0):
    d = anuga.rectangular_cross_domain(n, n, len1=length, len2=length)
    d.set_store(False)
    d.set_timestepping_method(method)
    d.set_quantity("elevation", -depth)
    d.set_quantity("friction", 0.03)
    d.set_quantity("stage", 0.0)
    d.set_boundary({t: anuga.Reflective_boundary(d) for t in d.get_boundary_tags()})
    return d


def _volume(d):
    q = d.quantities
    return float(np.sum((q["stage"].centroid_values - q["elevation"].centroid_values) * d.areas))


@pytest.mark.parametrize("backend", BACKENDS, ids=backend_id)
@pytest.mark.parametrize("method", ["euler", "rk2"])
@pytest.mark.parametrize("case", CASES)
def test_volume_gained_is_the_volume_booked(case, method, backend):
    operators, path, yieldstep = CASES[case]
    d = _lake(method)
    operators(d)
    b = attach(d, *backend)
    start = _volume(d)
    for _ in d.evolve(yieldstep=yieldstep, finaltime=20.0):
        pass
    if path is not None:
        assert path in dict(b._ops.describe()).values()
    booked = float(d.fractional_step_volume_integral)
    assert abs(booked) > 0.1
    assert (_volume(d) - start) / booked == pytest.approx(1.0, abs=1e-3)


@pytest.mark.parametrize("backend", BACKENDS, ids=backend_id)
def test_the_first_upload_keeps_the_remainder(backend):
    """10.1 m has no exact single precision value: what the first upload rounds
    off must be kept, or the volume is out by one offset per cell."""
    d = _lake(depth=10.1)
    anuga.Rate_operator(d, rate=RATE)
    attach(d, *backend)
    start = _volume(d)
    for _ in d.evolve(yieldstep=10.0, finaltime=10.0):
        pass
    assert (_volume(d) - start) / d.fractional_step_volume_integral == pytest.approx(1.0, abs=1e-3)


@pytest.mark.parametrize("backend", BACKENDS, ids=backend_id)
def test_a_rebuilt_back_end_carries_on_exactly(backend):
    """A resumed run rebuilds the back end from the host state."""
    def run(rebuild):
        d = _lake()
        d.set_quantity("stage", lambda x, y: 0.05 * np.cos(np.pi * x / 200.0))
        anuga.Rate_operator(d, rate=RATE)
        attach(d, *backend)
        for t in d.evolve(yieldstep=5.0, finaltime=10.0):
            if rebuild and t == 5.0:
                attach(d, *backend)
        return [d.quantities[k].centroid_values.copy() for k in ("stage", "xmomentum", "ymomentum")]

    for whole, resumed in zip(run(False), run(True)):
        np.testing.assert_array_equal(resumed, whole)


@pytest.mark.parametrize("backend", BACKENDS, ids=backend_id)
@pytest.mark.parametrize("method", ["euler", "rk2"])
def test_a_small_inflow_spreads_in_full(method, backend):
    """The inlet's own cells rise enough; the far cells it spreads to do not."""
    d = _lake(method, n=20, length=1000.0)
    anuga.Inlet_operator(d, [[100.0, 480.0], [100.0, 520.0]], Q=0.1)
    attach(d, *backend)
    start = _volume(d)
    for _ in d.evolve(yieldstep=60.0, finaltime=120.0):
        pass
    booked = float(d.fractional_step_volume_integral)
    assert booked == pytest.approx(12.0, rel=1e-6)
    assert (_volume(d) - start) / booked == pytest.approx(1.0, abs=2e-3)


@pytest.mark.parametrize("backend", BACKENDS, ids=backend_id)
def test_only_operators_change_the_arithmetic(backend):
    """The remainder is kept in single precision only, and only once an operator
    may add water: a run without one stays as it was."""
    d = _lake()
    b = attach(d, *backend)
    for _ in d.evolve(yieldstep=1.0, finaltime=1.0):
        pass
    assert not b.carry
    rain = anuga.Rate_operator(d, rate=RATE)
    for _ in d.evolve(yieldstep=1.0, finaltime=2.0, skip_initial_step=True):
        pass
    assert rain.cumulative_influx > 0.0
    assert bool(b.carry) == bool(b.single)
