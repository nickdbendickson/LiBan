"""LiBan gate: 200k-triangle dam-break on a high datum.

phase 2 (default): OpenCL fp64 vs ANUGA legacy -- pass = max depth diff <= 1 mm.
phase 3 (--single): OpenCL fp32 with the local datum vs OpenCL fp64 -- pass =
  max depth diff <= 1 cm and volume within 0.5%. On a device that promotes fp32
  to double (e.g. PoCL CPU) this is optimistic; the authoritative fp32 gate is
  Metal in phase 4.
phase 4 (--metal): Metal fp32 with the local datum vs ANUGA legacy fp64 -- pass =
  max depth diff <= 1 cm and volume within 0.5%. Runs on the Apple GPU, or with
  LIBAN_METAL_DEVICE=cpu-emulation on the CPU (kernel check only, not speed).
Run: python tools/liban_gate_bench.py [triangles] [zoffset_m] [sim_s] [--single|--metal]
"""
import sys
import time
import numpy as np
import anuga
from liban import _opencl

SINGLE = "--single" in sys.argv
METAL = "--metal" in sys.argv
args = [a for a in sys.argv[1:] if not a.startswith("--")]
TRI = int(args[0]) if len(args) > 0 else 200000
ZOFF = float(args[1]) if len(args) > 1 else 400.0
SIM = float(args[2]) if len(args) > 2 else 120.0


def build():
    L, W = 4000.0, 1200.0
    area = L * W / TRI * 1.55
    def topo(x, y):
        z = 10.0 - 0.002 * x
        z = z + 0.004 * np.abs(y - W / 2) ** 1.3 / 10.0
        dam = np.exp(-((x - 800.0) / 15.0) ** 2) * 9.0
        breach = np.exp(-((y - W / 2) / 60.0) ** 2)
        return z + dam * (1.0 - breach) + ZOFF
    d = anuga.create_domain_from_regions(
        [[0, 0], [L, 0], [L, W], [0, W]],
        boundary_tags={"bottom": [0], "right": [1], "top": [2], "left": [3]},
        maximum_triangle_area=area, verbose=False)
    d.set_quantity("elevation", topo, location="centroids")
    d.set_quantity("friction", 0.05, location="centroids")
    d.set_quantity("stage", lambda x, y: np.where(x < 800.0, ZOFF + 16.0, topo(x, y)),
                   location="centroids")
    d.set_name("gate"); d.set_store(False)
    d.set_boundary({"bottom": anuga.Reflective_boundary(d), "top": anuga.Reflective_boundary(d),
                    "left": anuga.Reflective_boundary(d), "right": anuga.Transmissive_boundary(d)})
    return d


def run(mode, precision=None):
    d = build()
    d.set_compute_mode(mode)
    if mode == "opencl" and precision is not None:
        d._liban_backend = _opencl.attach(d, precision=precision, verbose=True)
    if mode == "metal":
        from liban import _metal
        d._liban_backend = _metal.attach(d, verbose=True)
    snaps, t0 = [], time.perf_counter()
    for _ in d.evolve(yieldstep=SIM / 4.0, finaltime=SIM):
        q = d.quantities
        h = q["stage"].centroid_values - q["elevation"].centroid_values
        snaps.append((q["stage"].centroid_values.copy(), h.copy(),
                      float(np.sum(h * d.areas))))
    return snaps, time.perf_counter() - t0, d.number_of_triangles


if METAL:
    ref, t_ref, n = run("legacy")
    cmp, t_cmp, _ = run("metal")
    reflabel, cmplabel = "legacy-fp64", "metal-fp32"
    depth_gate, vol_gate = 1e-2, 5e-3
elif SINGLE:
    ref, t_ref, n = run("opencl", "double")
    cmp, t_cmp, _ = run("opencl", "single")
    reflabel, cmplabel = "opencl-fp64", "opencl-fp32"
    depth_gate, vol_gate = 1e-2, 5e-3
else:
    ref, t_ref, n = run("legacy")
    cmp, t_cmp, _ = run("opencl")
    reflabel, cmplabel = "legacy", "opencl"
    depth_gate, vol_gate = 1e-3, 1e-4

print(f"{n} triangles, {SIM:.0f} s sim")
print(f"{reflabel} {t_ref:.1f}s  {cmplabel} {t_cmp:.1f}s")
worst_depth, worst_vol = 0.0, 0.0
for i, ((sl, hl, vl), (so, ho, vo)) in enumerate(zip(ref, cmp)):
    dd = float(np.max(np.abs(hl - ho)))
    worst_depth = max(worst_depth, dd)
    dv = abs(vl - vo) / max(abs(vl), 1.0)
    worst_vol = max(worst_vol, dv)
    print(f"  yield {i}: max|dh|={dd:.3e} m  vol {reflabel}={vl:.3f} {cmplabel}={vo:.3f}  dvol={dv:.2e}")
ok = worst_depth <= depth_gate and worst_vol <= vol_gate
print(f"GATE {'PASS' if ok else 'FAIL'}: worst max|dh| = {worst_depth*1000:.4f} mm (<= {depth_gate*1000:.0f} mm), "
      f"worst dvol = {worst_vol:.2e} (<= {vol_gate:.1e})")
sys.exit(0 if ok else 1)
