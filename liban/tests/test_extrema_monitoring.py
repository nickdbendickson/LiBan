"""LiBan: monitored extrema are per step on the device, as in legacy (#11).

``set_quantities_to_be_monitored`` records a quantity's maximum and minimum,
where and when, after every step. The device brings the centroids back at
yields only, so a peak between two yields used to be missed: the recorded
maximum was the larger of the two yield snapshots and its time one of theirs.
"""
import numpy as np
import pytest

import anuga
from liban.tests._devices import BACKENDS, attach, backend_id, skip_without_backend, tol

skip_without_backend()

BOX = [[80.0, 30.0], [120.0, 30.0], [120.0, 70.0], [80.0, 70.0]]
FINAL = 45.0


def _domain(monitor=True):
    d = anuga.rectangular_cross_domain(40, 20, len1=200.0, len2=100.0)
    d.set_quantity("elevation", 0.0)
    d.set_quantity("friction", 0.03)
    d.set_quantity("stage", 0.2)                   # a sheet of water: real CFL steps
    d.set_boundary({"left": anuga.Reflective_boundary(d),
                    "right": anuga.Transmissive_boundary(d),
                    "top": anuga.Reflective_boundary(d),
                    "bottom": anuga.Reflective_boundary(d)})
    d.set_store(False)
    # 15 s of heavy rain on a box of the flat bed: the stage there peaks when
    # the rain stops and has spread out by the end of the run.
    anuga.Rate_operator(d, rate=lambda t: 0.01 if t < 15.0 else 0.0, polygon=BOX)
    if monitor:
        d.set_quantities_to_be_monitored("stage")
    return d


def _run(d):
    for _ in d.evolve(yieldstep=FINAL, finaltime=FINAL):      # one yield: the end
        pass
    return dict(d.quantities_to_be_monitored["stage"])


@pytest.mark.parametrize("backend", BACKENDS, ids=backend_id)
def test_peak_between_yields_is_recorded(backend):
    mode, arg = backend
    ref = _run(_domain())
    assert 5.0 < ref["max_time"] < FINAL - 5.0, ref       # the peak is mid-run
    dev = _domain()
    attach(dev, mode, arg)
    got = _run(dev)
    assert abs(got["max"] - ref["max"]) < tol(mode, arg), (ref, got)
    assert abs(got["max_time"] - ref["max_time"]) < 2.0, (ref, got)
    assert np.hypot(*(np.subtract(got["max_location"], ref["max_location"]))) < 10.0


@pytest.mark.parametrize("backend", BACKENDS[:1], ids=backend_id)
def test_centroids_pulled_only_when_monitoring(backend):
    mode, arg = backend
    for monitor in (False, True):
        d = _domain(monitor)
        b = attach(d, mode, arg)
        calls = []
        pull = b.pull_centroids
        b.pull_centroids = lambda: (calls.append(1), pull())
        for _ in d.evolve(yieldstep=10.0, finaltime=10.0):
            pass
        assert (len(calls) > 0) == monitor
        if monitor:
            assert len(calls) >= d.number_of_steps
