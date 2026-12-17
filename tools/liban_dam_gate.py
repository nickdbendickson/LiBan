"""LiBan phase 6 gate: a real dam break, ANUGA legacy (CPU, fp64) vs LiBan on the GPU.

Reads a TRITON-style deck -- an ESRI ASCII DEM (metres, local coordinates),
a breach hydrograph (time h, discharge m3/s per breach cell) and the breach
cell locations -- builds one ANUGA mesh over the DEM, and runs the same model
with every compute mode asked for. Each GPU run is compared with ANUGA legacy
on what a dam-break study reports:

* max-depth envelope (sampled every --sample seconds): max and 99th-percentile
  |difference| over cells either run wets;
* flooded area at 1 ft (0.3048 m) depth: critical success index (CSI) of the
  two footprints, and the area ratio;
* water volume at the end, against inflow minus outflow.

Gate (per GPU run): CSI >= 0.98, area within 2%, p99 |dh| <= 3 cm,
volume within 0.5%.

Usage:
  python tools/liban_dam_gate.py DECK_DIR [--tri N] [--hours H] [--sample S]
                                [--modes legacy,metal,opencl] [--n 0.06]

DECK_DIR holds *.dem (ASC), *.hyg and *.src as written for TRITON.
"""
import argparse
import glob
import os
import sys
import time
import traceback
import warnings

warnings.filterwarnings("ignore")
import numpy as np  # noqa: E402

import anuga  # noqa: E402

FT = 0.3048


def read_deck(deck):
    def one(pat):
        hits = sorted(glob.glob(os.path.join(deck, pat)))
        if not hits:
            sys.exit(f"no {pat} in {deck}")
        return hits[0]
    dem_path, hyg_path, src_path = one("*.dem"), one("*.hyg"), one("*.src")
    hdr = {}
    with open(dem_path) as f:
        for _ in range(6):
            k, v = f.readline().split()
            hdr[k.lower()] = float(v)
    z = np.loadtxt(dem_path, skiprows=6)
    nod = hdr.get("nodata_value", -9999.0)
    if np.any(z == nod):
        z = np.where(z == nod, np.nan, z)
        z = np.where(np.isnan(z), np.nanmax(z), z)    # walls at no-data
    hyg = np.loadtxt(hyg_path, delimiter=",", comments="%")
    src = np.loadtxt(src_path, delimiter=",", comments="%", ndmin=2)
    return hdr, z, hyg, src


def build(hdr, z, hyg, src, tri, manning):
    from scipy.interpolate import RegularGridInterpolator
    nr, nc = z.shape
    cs = hdr["cellsize"]
    x0, y0 = hdr["xllcorner"], hdr["yllcorner"]
    L, W = nc * cs, nr * cs
    # Cell centres; rows are stored north first.
    xs = x0 + (np.arange(nc) + 0.5) * cs
    ys = y0 + (np.arange(nr) + 0.5) * cs
    interp = RegularGridInterpolator((ys, xs), z[::-1, :], bounds_error=False, fill_value=None)
    d = anuga.create_domain_from_regions(
        [[x0, y0], [x0 + L, y0], [x0 + L, y0 + W], [x0, y0 + W]],
        boundary_tags={"bottom": [0], "right": [1], "top": [2], "left": [3]},
        maximum_triangle_area=L * W / tri * 1.55, verbose=False)
    cc = d.centroid_coordinates
    bed = interp(np.column_stack([cc[:, 1], cc[:, 0]]))
    d.set_quantity("elevation", bed, location="centroids")
    d.set_quantity("stage", bed, location="centroids")       # dry start
    d.set_quantity("friction", manning, location="centroids")
    d.set_name("dam_gate")
    d.set_store(False)
    d.set_minimum_storable_height(0.01)
    # Open edges: water leaves; nothing comes in.
    d.set_boundary({t: anuga.Transmissive_boundary(d) for t in ("bottom", "right", "top", "left")})
    # Breach: all breach cells feed one inflow box around them.
    t_s = hyg[:, 0] * 3600.0
    q = hyg[:, 1:].sum(axis=1)
    pad = 1.5 * cs
    bx0, by0 = src[:, 0].min() - pad, src[:, 1].min() - pad
    bx1, by1 = src[:, 0].max() + pad, src[:, 1].max() + pad
    box = [[bx0, by0], [bx1, by0], [bx1, by1], [bx0, by1]]
    anuga.Inlet_operator(d, box, Q=lambda t: float(np.interp(t, t_s, q, right=0.0)), default=0.0)
    inflow = float(np.trapezoid(q, t_s))
    return d, inflow


def run(mode, deck, args):
    hdr, z, hyg, src = deck
    d, inflow = build(hdr, z, hyg, src, args.tri, args.n)
    d.set_compute_mode("legacy" if mode == "legacy" else mode)
    if mode == "metal":
        from liban import _metal
        d._liban_backend = _metal.attach(d, verbose=True)
    elif mode == "opencl":
        from liban import _opencl
        d._liban_backend = _opencl.attach(d, precision=args.precision, verbose=True)
    q = d.quantities
    envelope = np.zeros(d.number_of_elements)
    t0 = time.perf_counter()
    for t in d.evolve(yieldstep=args.sample, finaltime=args.hours * 3600.0):
        h = q["stage"].centroid_values - q["elevation"].centroid_values
        np.maximum(envelope, h, out=envelope)
        if args.progress and int(t) % 3600 == 0:
            print(f"    {mode}: t = {t / 3600:.1f} h, {time.perf_counter() - t0:.0f} s wall", flush=True)
    wall = time.perf_counter() - t0
    h = q["stage"].centroid_values - q["elevation"].centroid_values
    vol = float(np.sum(np.maximum(h, 0.0) * d.areas))
    out = -float(d.get_boundary_flux_integral())
    return {"env": envelope, "wall": wall, "vol": vol, "areas": d.areas.copy(),
            "inflow": inflow, "outflow": out, "n": d.number_of_elements}


def compare(ref, got):
    a = ref["areas"]
    wet = (ref["env"] > 0.01) | (got["env"] > 0.01)
    dh = np.abs(ref["env"] - got["env"])[wet]
    fa, fb = ref["env"] >= FT, got["env"] >= FT
    both = float(a[fa & fb].sum())
    either = float(a[fa | fb].sum())
    csi = both / either if either > 0 else 1.0
    area_ratio = float(a[fb].sum()) / max(float(a[fa].sum()), 1e-9)
    dvol = abs(ref["vol"] - got["vol"]) / max(ref["vol"], 1.0)
    return {"max_dh": float(dh.max()) if dh.size else 0.0,
            "p99_dh": float(np.percentile(dh, 99)) if dh.size else 0.0,
            "csi": csi, "area_ratio": area_ratio, "dvol": dvol,
            "flooded_km2": float(a[fa].sum()) / 1e6}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("deck")
    ap.add_argument("--tri", type=int, default=200000)
    ap.add_argument("--hours", type=float, default=6.0)
    ap.add_argument("--sample", type=float, default=300.0)
    ap.add_argument("--modes", default="legacy,metal,opencl")
    ap.add_argument("--precision", default="single")
    ap.add_argument("--n", type=float, default=0.06)
    ap.add_argument("--progress", action="store_true")
    args = ap.parse_args()
    deck = read_deck(args.deck)
    modes = [m for m in args.modes.split(",") if m]
    if "legacy" not in modes:
        modes.insert(0, "legacy")
    print(f"Deck {args.deck}: DEM {deck[1].shape[1]}x{deck[1].shape[0]} @ {deck[0]['cellsize']:.0f} m, "
          f"peak inflow {deck[2][:, 1:].sum(axis=1).max():.0f} m3/s; {args.hours:g} h simulated, "
          f"Manning {args.n}")
    res = {}
    for m in modes:
        print(f"=== {m} ===", flush=True)
        try:
            res[m] = run(m, deck, args)
        except Exception:
            traceback.print_exc()
            print(f"{m.upper()} FAILED")
    if "legacy" not in res:
        sys.exit("reference run failed")
    ref = res["legacy"]
    print(f"\n{ref['n']} triangles. Inflow {ref['inflow'] / 1e6:.3f} Mm3")
    print(f"ANUGA legacy CPU fp64 : {ref['wall']:8.1f} s   flooded (>= 1 ft) "
          f"{compare(ref, ref)['flooded_km2']:.2f} km2, end volume {ref['vol'] / 1e6:.3f} Mm3, "
          f"out {ref['outflow'] / 1e6:.3f} Mm3")
    ok_all = len(res) > 1
    for m, r in res.items():
        if m == "legacy":
            continue
        c = compare(ref, r)
        ok = c["csi"] >= 0.98 and abs(c["area_ratio"] - 1.0) <= 0.02 and c["p99_dh"] <= 0.03 \
            and c["dvol"] <= 5e-3
        ok_all = ok_all and ok
        print(f"LiBan {m:7s}         : {r['wall']:8.1f} s   ({ref['wall'] / max(r['wall'], 1e-9):.2f}x vs CPU)")
        print(f"  GATE {'PASS' if ok else 'FAIL'} {m}: CSI {c['csi']:.4f} (>= 0.98), area ratio "
              f"{c['area_ratio']:.4f}, max-depth |dh| p99 {c['p99_dh'] * 100:.2f} cm (<= 3 cm), "
              f"max {c['max_dh'] * 100:.2f} cm, volume {c['dvol']:.2e} (<= 0.5%)")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
