#!/usr/bin/env python3
"""Generate LiBan's OpenCL kernels from ANUGA's unified C kernel layer.

LiBan does not hand-copy ANUGA's numerics. This script slices the loop bodies
of the unified kernels (anuga/shallow_water/gpu/core_kernels.c) and the device
helpers (gpu_device_helpers.h) and wraps each loop body in an OpenCL kernel, so
the OpenCL back end runs the same expressions in the same order as ANUGA's C.
Run it again after rebasing on a new ANUGA release:

    python tools/gen_liban_opencl.py            # writes liban/_opencl/kernels/anuga_de.cl
    python tools/gen_liban_opencl.py --check    # CI: fail if the committed file is stale

Copyright 2026 PierreD. Apache License 2.0. Derived from ANUGA (see NOTICE).
"""
import argparse
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GPU = os.path.join(ROOT, "anuga", "shallow_water", "gpu")
OUT = os.path.join(ROOT, "liban", "_opencl", "kernels", "anuga_de.cl")


def read(name):
    with open(os.path.join(GPU, name)) as f:
        return f.read()


def block_after(text, start_pat, what):
    """Return the text inside the braces that follow the first match of start_pat."""
    m = re.search(start_pat, text)
    if not m:
        sys.exit(f"gen_liban_opencl: could not find {what} ({start_pat!r}); ANUGA changed, update the generator")
    i = text.index("{", m.end() - 1)
    depth = 0
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[i + 1:j]
    sys.exit(f"gen_liban_opencl: unbalanced braces in {what}")


def function_text(text, signature_pat, what):
    m = re.search(signature_pat, text)
    if not m:
        sys.exit(f"gen_liban_opencl: could not find {what}")
    body = block_after(text[m.start():], signature_pat, what)
    head = text[m.start():text.index("{", m.start())]
    return head + "{" + body + "}\n"


def function_body(text, signature_pat, what):
    m = re.search(signature_pat, text)
    if not m:
        sys.exit(f"gen_liban_opencl: could not find {what}")
    return block_after(text[m.start():], signature_pat, what)


def loop_body(func_body, loop_pat, what):
    return block_after(func_body, loop_pat, what)


def helpers():
    h = read("gpu_device_helpers.h")
    a = re.search(r"^#pragma omp declare target", h, re.M).end()
    b = [m.start() for m in re.finditer(r"^#pragma omp end declare target", h, re.M)][-1]
    h = h[a:b]
    h = h.replace("static const double GPU_TINY = 1.0e-100;", "#define GPU_TINY 1.0e-100")
    return h


def generate():
    core = read("core_kernels.c")
    hdr = read("core_kernels.h")

    dry = function_text(hdr, r"static inline int core_dry_among_dry_neighbours\(", "core_dry_among_dry_neighbours")
    dry = dry.replace("const double *height_cv", "__global const double *height_cv")
    ader = function_text(core, r"static inline double core_ader_friction_factor\(", "core_ader_friction_factor")
    cell_upd = function_text(core, r"static inline void gpu_cell_forcing_update\(", "gpu_cell_forcing_update")
    cell_upd = cell_upd.replace("double * restrict ", "__global double * restrict ")

    prep = loop_body(function_body(core, r"double core_prepare_step_on\(", "core_prepare_step_on"),
                     r"for \(anuga_int q = 0; q < loop_n; q\+\+\) \{", "prepare loop")
    edge = loop_body(function_body(core, r"void core_extrapolate_edge_pass_on\(", "core_extrapolate_edge_pass_on"),
                     r"for \(anuga_int q = 0; q < loop_n; q\+\+\) \{", "edge loop")
    flux = loop_body(function_body(core, r"double core_compute_fluxes_central\(", "core_compute_fluxes_central"),
                     r"for \(anuga_int k = 0; k < n; k\+\+\) \{", "flux loop")
    upd = loop_body(function_body(core, r"void core_forcing_and_update_on\(", "core_forcing_and_update_on"),
                    r"for \(anuga_int q = 0; q < loop_n; q\+\+\) \{", "forcing loop")

    G = "__global double * restrict "
    GI = "__global const anuga_int * restrict "
    GG = "__global const anuga_geom_t * restrict "
    NOTR = ("    /* LiBan: passive tracers are not on the OpenCL path yet (n_tracers == 0). */\n"
            "    const anuga_int n_tracers = 0;\n")

    out = []
    out.append(PREAMBLE)
    out.append(helpers())
    out.append(dry)
    out.append(ader)
    out.append(cell_upd)

    # ---- prepare: RK2 backup + protect + extrapolate centroid pass
    out.append(f"""
__kernel void liban_prepare_step(
    const anuga_int n, const int do_backup, const int zero_eu,
    const double minimum_allowed_height, const anuga_int extrapolate_velocity_second_order,
    {G}stage_cv, {G}xmom_cv, {G}ymom_cv, {G}bed_cv, {G}height_cv,
    {GG}areas, {G}x_centroid_work, {G}y_centroid_work,
    {G}stage_bk, {G}xmom_bk, {G}ymom_bk,
    {G}stage_eu, {G}xmom_eu, {G}ymom_eu, {G}mass_error_cell)
{{
    const anuga_int q = get_global_id(0);
    if (q >= n) return;
    __global const anuga_int *iter = 0;   /* ANUGA's active-set list: LiBan runs every cell */
{NOTR}    __global double *t_cons = 0, *t_cv = 0, *t_bk = 0, *t_eu = 0;
    double mass_error = 0.0;
    {{{prep}}}
    mass_error_cell[q] = mass_error;
}}
""")

    # ---- edge pass: second-order reconstruction
    out.append(f"""
__kernel void liban_extrapolate_edges(
    const anuga_int n, const double predictor_dt,
    const double minimum_allowed_height, const anuga_int extrapolate_velocity_second_order, const double g_pred,
    const double beta_w, const double beta_w_dry, const double beta_uh, const double beta_uh_dry,
    const double beta_vh, const double beta_vh_dry, const int sloped_mannings,
    {G}stage_cv, {G}xmom_cv, {G}ymom_cv, {G}bed_cv, {G}height_cv,
    {G}stage_ev, {G}xmom_ev, {G}ymom_ev, {G}bed_ev, {G}height_ev, {G}friction_cv,
    {GG}centroid_coords, {GG}edge_coords,
    {GI}surrogate_neighbours, {GI}number_of_boundaries,
    {G}x_centroid_work, {G}y_centroid_work,
    {GI}neighbours, {GI}boundary_limit_mask,
    {G}stage_bv, {G}xmom_bv, {G}ymom_bv)
{{
    const anuga_int q = get_global_id(0);
    if (q >= n) return;
    __global const anuga_int *iter = 0;   /* ANUGA's active-set list: LiBan runs every cell */
    const double a_tmp = ANUGA_HFACTOR_A;
    const double b_tmp = ANUGA_HFACTOR_B;
    const double c_tmp = 1.0 / (a_tmp - b_tmp);
    const double d_tmp = 1.0 - (c_tmp * a_tmp);
{NOTR}    const double beta_tracer = 0.0;
    __global double *t_cv = 0, *t_ev = 0;
    {{{edge}}}
}}
""")

    # ---- fluxes: cell-based central-upwind, per-cell timestep out
    out.append(f"""
__kernel void liban_compute_fluxes(
    const anuga_int n, const double g, const double epsilon, const anuga_int low_froude,
    const int reconstruct_z, const int substep_count,
    {G}stage_cv, {G}bed_cv, {G}height_cv,
    {G}stage_ev, {G}xmom_ev, {G}ymom_ev, {G}height_ev, {G}bed_ev,
    {G}stage_bv, {G}xmom_bv, {G}ymom_bv,
    {G}stage_eu, {G}xmom_eu, {G}ymom_eu,
    {GI}neighbours, {GI}neighbour_edges,
    {GG}normals, {GG}edgelengths, {GG}radii, {GG}areas,
    {G}max_speed_array, {GI}tri_full_flag, const int have_tri_full_flag,
    const anuga_int n_riverwall_edges, const anuga_int ncol_riverwall_hp,
    {GI}edge_flux_type, {GI}edge_river_wall_counter, {G}riverwall_elevation,
    {GI}riverwall_rowIndex, {G}riverwall_hydraulic_properties,
    {G}cell_timestep, {G}cell_boundary_flux)
{{
    const anuga_int k = get_global_id(0);
    if (k >= n) return;
    if (!have_tri_full_flag) tri_full_flag = 0;
    if (n_riverwall_edges == 0) {{
        edge_flux_type = 0; edge_river_wall_counter = 0; riverwall_elevation = 0;
        riverwall_rowIndex = 0; riverwall_hydraulic_properties = 0;
    }}
{NOTR}    const anuga_int t_bl = 0;
    __global double *t_eu = 0, *t_ev = 0, *t_bv = 0, *t_bf = 0, *t_sf = 0;
    double local_timestep = 1.0e+100;
    double boundary_flux_sum_substep = 0.0;
    {{{flux}}}
    cell_timestep[k] = local_timestep;
    cell_boundary_flux[k] = boundary_flux_sum_substep;
}}
""")

    # ---- forcing (flat Manning) + update + optional RK2 average
    out.append(f"""
__kernel void liban_forcing_and_update(
    const anuga_int n, const double timestep, const int apply_manning, const int do_saxpy,
    const double a, const double b, const double g, const double minimum_allowed_height,
    {G}stage_cv, {G}xmom_cv, {G}ymom_cv, {G}bed_cv, {G}height_cv, {G}friction_cv,
    {G}stage_eu, {G}xmom_eu, {G}ymom_eu,
    {G}stage_siu, {G}xmom_siu, {G}ymom_siu,
    {G}stage_bk, {G}xmom_bk, {G}ymom_bk)
{{
    const anuga_int q = get_global_id(0);
    if (q >= n) return;
    __global const anuga_int *iter = 0;   /* ANUGA's active-set list: LiBan runs every cell */
    const double seven_thirds = ANUGA_SEVEN_THIRDS;
{NOTR}    __global double *t_cons = 0, *t_eu = 0, *t_bk = 0;
    {{{upd}}}
}}
""")
    out.append(HANDWRITTEN)
    preamble = out[0]
    src = "".join(out[1:])
    # Device-side helpers are plain C; OpenCL needs the qualifier dropped.
    src = src.replace("#pragma omp declare target", "").replace("#pragma omp end declare target", "")
    # Working precision: ANUGA's bodies are written in `double`. LiBan compiles
    # the SAME source two ways -- the default fp64 build (REAL = double) that
    # reproduces ANUGA exactly, and an fp32 build (-D LIBAN_SINGLE, REAL = float)
    # for devices without double precision (Apple Metal). fp32 is only sound
    # with the relative-datum shift the back end applies (stage and coordinates
    # near zero); see liban/_opencl. Every `double` token below is the working
    # type, so retype them all to REAL and let the header pick float or double.
    src = re.sub(r"\bdouble\b", "REAL", src)
    src = re.sub(r"\banuga_geom_t\b", "REAL", src)
    return preamble + src


PREAMBLE = r"""// GENERATED by tools/gen_liban_opencl.py from ANUGA 4.2 anuga/shallow_water/gpu/
// (core_kernels.c, core_kernels.h, gpu_device_helpers.h). Do not edit by hand:
// change the generator or the ANUGA source and regenerate.
//
// Copyright 2004-2026 Australian National University, Geoscience Australia and
// the ANUGA contributors; LiBan changes copyright 2026 PierreD.
// Licensed under the Apache License, Version 2.0 (see LICENSE.txt and NOTICE).
//
// REAL is the working floating type. Default: fp64 (bit-for-bit ANUGA).
// -D LIBAN_SINGLE builds in float for devices without fp64 (Apple Metal);
// the host must then store stage and coordinates relative to a local datum.
#ifdef LIBAN_SINGLE
typedef float REAL;
// ANUGA's bodies mix bare `0.0`/`1.0e-6` literals (double) with REAL values.
// Without fp64 that makes fmax/fmin/sqrt/pow/fabs ambiguous, so route them
// through REAL-typed wrappers that cast both operands. Defined before the
// macros, so each wrapper's own body still binds the real float builtin.
static inline REAL _liban_fmax(REAL a, REAL b) { return fmax(a, b); }
static inline REAL _liban_fmin(REAL a, REAL b) { return fmin(a, b); }
static inline REAL _liban_sqrt(REAL a) { return sqrt(a); }
static inline REAL _liban_fabs(REAL a) { return fabs(a); }
static inline REAL _liban_pow(REAL a, REAL b) { return pow(a, b); }
#define fmax(a, b) _liban_fmax((REAL)(a), (REAL)(b))
#define fmin(a, b) _liban_fmin((REAL)(a), (REAL)(b))
#define sqrt(a) _liban_sqrt((REAL)(a))
#define fabs(a) _liban_fabs((REAL)(a))
#define pow(a, b) _liban_pow((REAL)(a), (REAL)(b))
#else
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
typedef double REAL;
#endif
typedef long anuga_int;
#define ANUGA_SEVEN_THIRDS (7.0 / 3.0)
#define ANUGA_HFACTOR_A 0.3
#define ANUGA_HFACTOR_B 0.1
"""

HANDWRITTEN = r"""
// ---------------------------------------------------------------------------
// LiBan hand-written kernels (not in ANUGA's core layer): boundaries, which
// ANUGA evaluates in gpu_boundaries.c with the same per-edge arithmetic, and
// the time-step reduction.
// ---------------------------------------------------------------------------

// Reflective_boundary (gpu_evaluate_reflective_boundary)
__kernel void liban_bdry_reflective(
    const int num_edges, __global const int *boundary_indices, __global const int *vol_ids,
    __global const int *edge_ids,
    __global const double *stage_ev, __global const double *bed_ev, __global const double *height_ev,
    __global const double *xmom_ev, __global const double *ymom_ev, __global const double *normals,
    __global double *stage_bv, __global double *bed_bv, __global double *height_bv,
    __global double *xmom_bv, __global double *ymom_bv)
{
    const int k = get_global_id(0);
    if (k >= num_edges) return;
    int bid = boundary_indices[k];
    int vid = vol_ids[k];
    int eid = edge_ids[k];
    stage_bv[bid] = stage_ev[3 * vid + eid];
    bed_bv[bid] = bed_ev[3 * vid + eid];
    height_bv[bid] = height_ev[3 * vid + eid];
    double n1 = normals[vid * 6 + 2 * eid];
    double n2 = normals[vid * 6 + 2 * eid + 1];
    double q1 = xmom_ev[3 * vid + eid];
    double q2 = ymom_ev[3 * vid + eid];
    double r1 = -q1 * n1 - q2 * n2;
    double r2 = -q1 * n2 + q2 * n1;
    xmom_bv[bid] = n1 * r1 - n2 * r2;
    ymom_bv[bid] = n2 * r1 + n1 * r2;
}

// Transmissive_boundary (gpu_evaluate_transmissive_boundary)
__kernel void liban_bdry_transmissive(
    const int num_edges, const int use_centroid, __global const int *boundary_indices,
    __global const int *vol_ids, __global const int *edge_ids,
    __global const double *stage_cv, __global const double *xmom_cv, __global const double *ymom_cv,
    __global const double *bed_cv, __global const double *height_cv,
    __global const double *stage_ev, __global const double *xmom_ev, __global const double *ymom_ev,
    __global const double *bed_ev, __global const double *height_ev,
    __global double *stage_bv, __global double *xmom_bv, __global double *ymom_bv,
    __global double *bed_bv, __global double *height_bv)
{
    const int k = get_global_id(0);
    if (k >= num_edges) return;
    int bid = boundary_indices[k];
    int vid = vol_ids[k];
    int eid = edge_ids[k];
    if (use_centroid) {
        stage_bv[bid] = stage_cv[vid];
        xmom_bv[bid] = xmom_cv[vid];
        ymom_bv[bid] = ymom_cv[vid];
        bed_bv[bid] = bed_cv[vid];
        height_bv[bid] = height_cv[vid];
    } else {
        stage_bv[bid] = stage_ev[3 * vid + eid];
        xmom_bv[bid] = xmom_ev[3 * vid + eid];
        ymom_bv[bid] = ymom_ev[3 * vid + eid];
        bed_bv[bid] = bed_ev[3 * vid + eid];
        height_bv[bid] = height_ev[3 * vid + eid];
    }
}

// Dirichlet_boundary and Time_boundary (gpu_evaluate_dirichlet_boundary /
// gpu_evaluate_time_boundary): per-edge values set by the host.
__kernel void liban_bdry_values(
    const int num_edges, __global const int *boundary_indices, __global const int *vol_ids,
    __global const int *edge_ids,
    __global const double *stage_values, __global const double *xmom_values,
    __global const double *ymom_values,
    __global const double *bed_ev, __global const double *height_ev,
    __global double *stage_bv, __global double *xmom_bv, __global double *ymom_bv,
    __global double *bed_bv, __global double *height_bv)
{
    const int k = get_global_id(0);
    if (k >= num_edges) return;
    int bid = boundary_indices[k];
    int vid = vol_ids[k];
    int eid = edge_ids[k];
    stage_bv[bid] = stage_values[k];
    xmom_bv[bid] = xmom_values[k];
    ymom_bv[bid] = ymom_values[k];
    bed_bv[bid] = bed_ev[3 * vid + eid];
    height_bv[bid] = height_ev[3 * vid + eid];
}

// Minimum of x[0..n) per work-group; the host (or a second pass) finishes it.
__kernel void liban_min_reduce(const anuga_int n, __global const double *x,
                               __global double *out, __local double *scratch)
{
    const size_t gid = get_global_id(0);
    const size_t lid = get_local_id(0);
    const size_t gsz = get_global_size(0);
    double v = 1.0e+100;
    for (size_t i = gid; i < (size_t)n; i += gsz) v = fmin(v, x[i]);
    scratch[lid] = v;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (size_t s = get_local_size(0) / 2; s > 0; s >>= 1) {
        if (lid < s) scratch[lid] = fmin(scratch[lid], scratch[lid + s]);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) out[get_group_id(0)] = scratch[0];
}
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    src = generate()
    if a.check:
        with open(OUT) as f:
            if f.read() != src:
                sys.exit("liban/_opencl/kernels/anuga_de.cl is stale: run tools/gen_liban_opencl.py")
        print("anuga_de.cl up to date")
        return
    with open(OUT, "w") as f:
        f.write(src)
    print("wrote", os.path.relpath(OUT, ROOT), len(src.splitlines()), "lines")


if __name__ == "__main__":
    main()
