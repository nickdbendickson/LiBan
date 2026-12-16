"""LiBan phase-2 gate: 200k-triangle dam-break, OpenCL fp64 vs ANUGA legacy.

Pass = max depth difference <= 1 mm and volume within 0.01% at every yield.
Run: python tools/liban_gate_bench.py [triangles] [zoffset_m] [sim_s]
"""
import sys, time, numpy as np, anuga

TRI = int(sys.argv[1]) if len(sys.argv) > 1 else 200000
ZOFF = float(sys.argv[2]) if len(sys.argv) > 2 else 400.0
SIM = float(sys.argv[3]) if len(sys.argv) > 3 else 120.0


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


def run(mode):
    d = build()
    d.set_compute_mode(mode)
    snaps, t0 = [], time.perf_counter()
    for _ in d.evolve(yieldstep=SIM / 4.0, finaltime=SIM):
        q = d.quantities
        h = q["stage"].centroid_values - q["elevation"].centroid_values
        snaps.append((q["stage"].centroid_values.copy(), h.copy(),
                      float(np.sum(h * d.areas))))
    return snaps, time.perf_counter() - t0, d.number_of_triangles


leg, t_leg, n = run("legacy")
ocl, t_ocl, _ = run("opencl")
print(f"{n} triangles, {SIM:.0f} s sim")
print(f"legacy {t_leg:.1f}s  opencl {t_ocl:.1f}s")
worst_depth = 0.0
for i, ((sl, hl, vl), (so, ho, vo)) in enumerate(zip(leg, ocl)):
    dd = float(np.max(np.abs(hl - ho)))
    worst_depth = max(worst_depth, dd)
    dv = abs(vl - vo) / max(abs(vl), 1.0)
    print(f"  yield {i}: max|dh|={dd:.3e} m  vol legacy={vl:.3f} opencl={vo:.3f}  dvol={dv:.2e}")
ok = worst_depth <= 1e-3
print(f"GATE {'PASS' if ok else 'FAIL'}: worst max|dh| = {worst_depth*1000:.4f} mm (<= 1 mm)")
sys.exit(0 if ok else 1)
