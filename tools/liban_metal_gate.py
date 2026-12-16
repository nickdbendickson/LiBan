"""LiBan gate on a Mac: ANUGA fp64 (CPU) vs LiBan fp32 on the Apple GPU,
through OpenCL (Apple's deprecated driver) and through native Metal.

Two scenarios: the plain dam break, and the same dam break with operators
(rain over the whole mesh, an inflow line, a culvert through the dam), which
exercises phase 5's device rain and per-cell culvert/inlet path.

Reference = ANUGA legacy on the CPU in double precision. Each GPU run must stay
within 10 mm of it in depth and 0.5% in volume at every yield. Prints wall
times so Metal can be compared with OpenCL on the same GPU.

Usage: python tools/liban_metal_gate.py [triangles] [datum_m] [sim_s] [--plain|--ops]
"""
import sys
import time
import traceback
import warnings

warnings.filterwarnings("ignore")
import numpy as np  # noqa: E402

import anuga  # noqa: E402
import liban  # noqa: E402
from liban import _metal  # noqa: E402

ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
TRI = int(ARGS[0]) if len(ARGS) > 0 else 200000
DATUM = float(ARGS[1]) if len(ARGS) > 1 else 400.0
SIM = float(ARGS[2]) if len(ARGS) > 2 else 120.0
SCENARIOS = [x for x in ("plain", "ops") if f"--{x}" in sys.argv] or ["plain", "ops"]

print(f"LiBan {liban.__version__} (ANUGA {liban.anuga_version})")
print(f"Metal GPUs: {_metal.list_devices() or 'none'}")
ocl_gpu = None
try:
    import pyopencl as cl
    from liban import _opencl
    for p in cl.get_platforms():
        for d in p.get_devices():
            if d.type & cl.device_type.GPU and ocl_gpu is None:
                ocl_gpu = d.name
    print(f"OpenCL GPU: {ocl_gpu or 'none'}")
except Exception as e:  # pragma: no cover
    print(f"OpenCL unavailable: {e}")


def build(ops=False):
    L, W = 4000.0, 1200.0
    area = L * W / TRI * 1.55

    def topo(x, y):
        z = 10.0 - 0.002 * x + 0.004 * np.abs(y - W / 2) ** 1.3 / 10.0
        dam = np.exp(-((x - 800.0) / 15.0) ** 2) * 9.0
        breach = np.exp(-((y - W / 2) / 60.0) ** 2)
        return z + dam * (1.0 - breach) + DATUM

    d = anuga.create_domain_from_regions(
        [[0, 0], [L, 0], [L, W], [0, W]],
        boundary_tags={"bottom": [0], "right": [1], "top": [2], "left": [3]},
        maximum_triangle_area=area, verbose=False)
    d.set_quantity("elevation", topo, location="centroids")
    d.set_quantity("friction", 0.05, location="centroids")
    d.set_quantity("stage", lambda x, y: np.where(x < 800.0, DATUM + 16.0, topo(x, y)),
                   location="centroids")
    d.set_name("metal_gate")
    d.set_store(False)
    d.set_boundary({"bottom": anuga.Reflective_boundary(d), "top": anuga.Reflective_boundary(d),
                    "left": anuga.Reflective_boundary(d), "right": anuga.Transmissive_boundary(d)})
    if ops:
        # Rain everywhere (varying in time), an inflow line into the reservoir,
        # and a box culvert through the dam well away from the breach.
        anuga.Rate_operator(d, rate=lambda t: 2.0e-4 * (1.0 + np.sin(t / 20.0)))
        anuga.Inlet_operator(d, [[200.0, 300.0], [200.0, 900.0]], Q=40.0)
        anuga.Boyd_box_operator(d, end_points=[[760.0, 200.0], [840.0, 200.0]], losses=1.5,
                                width=4.0, height=2.0, apron=4.0, enquiry_gap=10.0,
                                manning=0.013, use_momentum_jet=True, use_velocity_head=True)
    return d


def run(mode, ops=False):
    d = build(ops)
    d.set_compute_mode(mode)
    # Build the device back end (and compile its kernels) before the clock starts.
    if mode == "opencl":
        d._liban_backend = _opencl.attach(d, device=ocl_gpu, precision="single", verbose=True)
    elif mode == "metal":
        d._liban_backend = _metal.attach(d, verbose=True)
    snaps, t0 = [], time.perf_counter()
    for _ in d.evolve(yieldstep=SIM / 4.0, finaltime=SIM):
        q = d.quantities
        h = q["stage"].centroid_values - q["elevation"].centroid_values
        snaps.append((h.copy(), float(np.sum(h * d.areas))))
    return snaps, time.perf_counter() - t0, d.number_of_triangles


def compare(label, ref, got):
    worst_d, worst_v = 0.0, 0.0
    for i, ((hr, vr), (hg, vg)) in enumerate(zip(ref, got)):
        dd = float(np.max(np.abs(hr - hg)))
        dv = abs(vr - vg) / max(abs(vr), 1.0)
        worst_d, worst_v = max(worst_d, dd), max(worst_v, dv)
        print(f"  {label} yield {i}: max|dh|={dd:.3e} m   dvol={dv:.2e}")
    ok = worst_d <= 1e-2 and worst_v <= 5e-3 and len(ref) == len(got)
    return ok, worst_d, worst_v


def scenario(ops):
    tag = "with rain + inflow + culvert" if ops else "plain dam break"
    print(f"\n##### {tag} #####")
    print("=== reference: ANUGA legacy (CPU, fp64) ===")
    ref, t_ref, n = run("legacy", ops)
    results = {}
    if ocl_gpu:
        print("=== LiBan OpenCL fp32 on the Apple GPU ===")
        try:
            results["OpenCL"] = run("opencl", ops)
        except Exception:
            traceback.print_exc()
    print("=== LiBan Metal fp32 on the Apple GPU ===")
    try:
        results["Metal"] = run("metal", ops)
    except Exception:
        traceback.print_exc()
        print("\nMETAL FAILED: paste everything from 'LiBan Metal' down.")
    print(f"\n{n} triangles, {SIM:.0f} s simulated, {tag}")
    print(f"ANUGA legacy CPU fp64 : {t_ref:7.1f} s")
    for k, (_, t, _) in results.items():
        print(f"LiBan {k:6s} fp32 GPU : {t:7.1f} s   ({t_ref / max(t, 1e-9):.2f}x vs CPU)")
    if "OpenCL" in results and "Metal" in results:
        print(f"Metal vs OpenCL       : {results['OpenCL'][1] / max(results['Metal'][1], 1e-9):.2f}x")
    ok_all = "Metal" in results
    for k, (snaps, _, _) in results.items():
        ok, wd, wv = compare(k, ref, snaps)
        ok_all = ok_all and ok
        print(f"GATE {'PASS' if ok else 'FAIL'} {k} ({tag}): worst max|dh| = {wd * 1000:.3f} mm (<= 10 mm), "
              f"worst dvol = {wv:.2e} (<= 0.5%)")
    return ok_all


all_ok = all([scenario(ops) for ops in (x == "ops" for x in SCENARIOS)])
sys.exit(0 if all_ok else 1)
