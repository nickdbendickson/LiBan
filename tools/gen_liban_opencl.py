#!/usr/bin/env python3
"""Generate LiBan's OpenCL and Metal kernels from ANUGA's unified C kernel layer.

LiBan does not hand-copy ANUGA's numerics. This script slices the loop bodies
of the unified kernels (anuga/shallow_water/gpu/core_kernels.c) and the device
helpers (gpu_device_helpers.h) and wraps each loop body in an OpenCL kernel, so
the OpenCL back end runs the same expressions in the same order as ANUGA's C.
Run it again after rebasing on a new ANUGA release:

    python tools/gen_liban_opencl.py            # writes liban/_opencl/kernels/anuga_de.cl
                                                #    and liban/_metal/kernels/anuga_de.metal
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


def generate_parts():
    core = read("core_kernels.c")
    hdr = read("core_kernels.h")

    dry = function_text(hdr, r"static inline int core_dry_among_dry_neighbours\(", "core_dry_among_dry_neighbours")
    dry = dry.replace("const double *height_cv", "__global const double *height_cv")
    ader = function_text(core, r"static inline double core_ader_friction_factor\(", "core_ader_friction_factor")
    cell_upd = function_text(core, r"static inline void gpu_cell_forcing_update\(", "gpu_cell_forcing_update")
    cell_upd = cell_upd.replace("double * restrict ", "__global double * restrict ")
    # ANUGA legacy's update_conserved_quantities clamps negative-depth cells
    # (stage = bed, momentum 0) after every update, before the RK2 average
    # (_openmp_fix_negative_cells). The fused unified loop leaves that to the
    # next step's protect, which is the same thing unless an operator runs in
    # between: rain on a cell left below its bed is then lost to the clamp.
    # LiBan clamps here, as legacy does (serial: every cell is a full cell).
    anchor = "    if (do_saxpy) {"
    if cell_upd.count(anchor) != 1:
        sys.exit("gen_liban_opencl: RK2 average not found in gpu_cell_forcing_update; update the generator")
    cell_upd = cell_upd.replace(anchor, (
        "    /* LiBan: legacy's fix_negative_cells, before the RK2 average */\n"
        "    if (stage_new - bed_cv[k] < 0.0) {\n"
        "        stage_new = bed_cv[k];\n"
        "        xmom_new = 0.0;\n"
        "        ymom_new = 0.0;\n"
        "    }\n\n") + anchor)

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
    const int use_depth, const int backup_depth, const int carry,
    {G}stage_cv, {G}xmom_cv, {G}ymom_cv, {G}bed_cv, {G}height_cv, {G}friction_cv,
    {G}stage_eu, {G}xmom_eu, {G}ymom_eu,
    {G}stage_siu, {G}xmom_siu, {G}ymom_siu,
    {G}stage_bk, {G}xmom_bk, {G}ymom_bk,
    {G}depth_cv, {G}depth_bk, {G}depth_rem, {G}rem_bk)
{{
    const anuga_int q = get_global_id(0);
    if (q >= n) return;
    __global const anuga_int *iter = 0;   /* ANUGA's active-set list: LiBan runs every cell */
    const double seven_thirds = ANUGA_SEVEN_THIRDS;
    /* Single precision: depth is carried as its own variable (use_depth). In
       fp32 a stage of tens of metres above the datum resolves depth only to a
       few micrometres, near ANUGA's dry threshold, so thin sheets would gain
       and lose water by rounding. The water-depth update is the stage update
       (the bed does not move), done on the depth itself; stage is then the
       bed plus that depth. Same equations, full fp32 precision in depth. */
    const double depth_old = use_depth ? depth_cv[q] : 0.0;
{NOTR}    __global double *t_cons = 0, *t_eu = 0, *t_bk = 0;
    {{{upd}}}
    if (use_depth) {{
        double h = depth_old;
        double rem = 0.0;
        if (backup_depth) depth_bk[q] = h;
        if (carry) {{
            /* The same update, keeping what each addition drops to rounding in
               depth_rem for the next one (Knuth's TwoSum: exact without fast
               math). Light rain on deep water is smaller than that rounding,
               both where it lands and where it spreads to. */
            rem = depth_rem[q];
            if (backup_depth) rem_bk[q] = rem;
            double add = timestep * stage_eu[q] + rem;
            double sum = h + add;
            double got = sum - h;
            rem = (h - (sum - got)) + (add - got);
            h = sum;
            if (do_saxpy) {{
                h = a * h;
                add = b * depth_bk[q];
                sum = h + add;
                got = sum - h;
                rem = ((h - (sum - got)) + (add - got)) + (a * rem + b * rem_bk[q]);
                h = sum;
            }}
        }} else {{
            h = h + timestep * stage_eu[q];
            if (do_saxpy) h = a * h + b * depth_bk[q];
        }}
        if (h < 0.0) {{
            h = 0.0;
            rem = 0.0;
            xmom_cv[q] = 0.0;
            ymom_cv[q] = 0.0;
        }}
        depth_cv[q] = h;
        if (carry) depth_rem[q] = rem;
        stage_cv[q] = bed_cv[q] + h;
        height_cv[q] = h;
    }}
}}
""")
    out.append(HANDWRITTEN)
    preamble = out[0]
    body = _retype("".join(out[1:]))
    return preamble, body


def _retype(src):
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
    return src


def generate():
    """The OpenCL program: ANUGA's loop bodies + boundary kernels + min reduce."""
    preamble, body = generate_parts()
    return preamble + body + _retype(REDUCE_CL)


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

// Outflow-only edge (a boundary object with liban_kind = "outflow", e.g. the
// DWR Runner's Outflow_boundary): transmissive, but where the copied momentum
// points into the domain its normal component is mirrored (a wall), so the
// edge never lets water in. inward[k] = 1 where it was mirrored.
__kernel void liban_bdry_outflow(
    const int num_edges, const int use_centroid, __global const int *boundary_indices,
    __global const int *vol_ids, __global const int *edge_ids,
    __global const double *stage_cv, __global const double *xmom_cv, __global const double *ymom_cv,
    __global const double *bed_cv, __global const double *height_cv,
    __global const double *stage_ev, __global const double *xmom_ev, __global const double *ymom_ev,
    __global const double *bed_ev, __global const double *height_ev, __global const double *normals,
    __global double *stage_bv, __global double *xmom_bv, __global double *ymom_bv,
    __global double *bed_bv, __global double *height_bv, __global int *inward)
{
    const int k = get_global_id(0);
    if (k >= num_edges) return;
    int bid = boundary_indices[k];
    int vid = vol_ids[k];
    int eid = edge_ids[k];
    double xm, ym;
    if (use_centroid) {
        stage_bv[bid] = stage_cv[vid];
        xm = xmom_cv[vid];
        ym = ymom_cv[vid];
        bed_bv[bid] = bed_cv[vid];
        height_bv[bid] = height_cv[vid];
    } else {
        stage_bv[bid] = stage_ev[3 * vid + eid];
        xm = xmom_ev[3 * vid + eid];
        ym = ymom_ev[3 * vid + eid];
        bed_bv[bid] = bed_ev[3 * vid + eid];
        height_bv[bid] = height_ev[3 * vid + eid];
    }
    double n1 = normals[vid * 6 + 2 * eid];
    double n2 = normals[vid * 6 + 2 * eid + 1];
    double un = xm * n1 + ym * n2;
    int inw = (un < 0.0) ? 1 : 0;
    if (inw) {
        xm = xm - 2.0 * un * n1;
        ym = ym - 2.0 * un * n2;
    }
    xmom_bv[bid] = xm;
    ymom_bv[bid] = ym;
    inward[k] = inw;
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

// ---------------------------------------------------------------------------
// Fractional-step operators (phase 5)
// ---------------------------------------------------------------------------

// Rate_operator: rain or extraction on a set of cells, the per-cell arithmetic
// of ANUGA's gpu_rate_operator_apply / gpu_rate_operator_apply_array. The rate
// is one scalar, or per cell from a full-domain array. A negative rate removes
// at most the water there and scales the momentum with the depth. influx[k]
// (the volume added at cell k) is written only when the host needs it.
// Single precision (use_depth): what rounding drops from the new depth is kept in
// depth_rem for the next addition, as in liban_forcing_and_update.
__kernel void liban_rate_operator(
    const int num_indices, const double ft, const double rate_scalar,
    const int have_array, const int want_influx, const int use_depth,
    __global const int *indices, __global const double *rate_array,
    __global const double *areas,
    __global double *stage_cv, __global double *xmom_cv, __global double *ymom_cv,
    __global const double *bed_cv, __global double *influx, __global double *depth_cv,
    __global double *depth_rem)
{
    const int k = get_global_id(0);
    if (k >= num_indices) return;
    int i = indices[k];
    double rate = have_array ? rate_array[i] : rate_scalar;
    double local_rate = ft * rate;
    double height = use_depth ? depth_cv[i] : stage_cv[i] - bed_cv[i];
    double actual_rate = local_rate;
    if (rate < 0.0) {
        actual_rate = (local_rate > -height) ? local_rate : -height;
        double scale_factor = (actual_rate < 0.0) ? (actual_rate + height) / (height + 1.0e-10) : 1.0;
        xmom_cv[i] *= scale_factor;
        ymom_cv[i] *= scale_factor;
    }
    if (use_depth) {
        double add = actual_rate + depth_rem[i];
        double h = height + add;
        double got = h - height;
        double rem = (height - (h - got)) + (add - got);   /* exact: Knuth's TwoSum */
        if (h < 0.0) {                    /* an earlier step rounded up: still owed */
            rem += h;
            h = 0.0;
        }
        depth_cv[i] = h;
        depth_rem[i] = rem;
        stage_cv[i] = bed_cv[i] + h;
    } else {
        stage_cv[i] += actual_rate;
    }
    if (want_influx) influx[k] = actual_rate * areas[k];
}

// Running maxima (an operator with liban_kind = "envelope", e.g. the DWR
// Runner's Envelope), once per step on every cell: max depth, max wet water
// surface (where deeper than wet_depth), max speed (where at least vmin_depth
// deep) and the first time (t_hours) the depth reached arrival_depth (arr is
// NaN until then).
__kernel void liban_envelope(
    const int n, const double t_hours, const double vmin_depth, const double arrival_depth,
    const double wet_depth, const int use_depth,
    __global const double *stage_cv, __global const double *bed_cv,
    __global const double *xmom_cv, __global const double *ymom_cv, __global const double *depth_cv,
    __global double *hmax, __global double *vmax, __global double *wmax, __global double *arr)
{
    const int i = get_global_id(0);
    if (i >= n) return;
    double h = use_depth ? depth_cv[i] : stage_cv[i] - bed_cv[i];
    double w = use_depth ? bed_cv[i] + h : stage_cv[i];
    if (h > hmax[i]) hmax[i] = h;
    if (h > wet_depth && w > wmax[i]) wmax[i] = w;
    if (h >= vmin_depth) {
        double xm = xmom_cv[i];
        double ym = ymom_cv[i];
        double sp = sqrt(xm * xm + ym * ym) / h;
        if (sp > vmax[i]) vmax[i] = sp;
    }
    double a = arr[i];
    if (a != a && h >= arrival_depth) arr[i] = t_hours;
}

// The cells a host-side operator touches: out[j] = src[idx[j]] ...
__kernel void liban_gather(const int m, __global const int *idx,
                           __global const double *src, __global double *out)
{
    const int j = get_global_id(0);
    if (j >= m) return;
    out[j] = src[idx[j]];
}

// ... and back: dst[idx[j]] = vals[j].
__kernel void liban_scatter(const int m, __global const int *idx,
                            __global const double *vals, __global double *dst)
{
    const int j = get_global_id(0);
    if (j >= m) return;
    dst[idx[j]] = vals[j];
}
"""

REDUCE_CL = r"""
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

// Sum of x[0..n) per work-group (the boundary flux of a substep).
__kernel void liban_sum_reduce(const anuga_int n, __global const double *x,
                               __global double *out, __local double *scratch)
{
    const size_t gid = get_global_id(0);
    const size_t lid = get_local_id(0);
    const size_t gsz = get_global_size(0);
    double v = 0.0;
    for (size_t i = gid; i < (size_t)n; i += gsz) v += x[i];
    scratch[lid] = v;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (size_t s = get_local_size(0) / 2; s > 0; s >>= 1) {
        if (lid < s) scratch[lid] = scratch[lid] + scratch[lid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) out[get_group_id(0)] = scratch[0];
}
"""


# ---------------------------------------------------------------------------
# Metal: the same sliced bodies, rewritten as Metal Shading Language
# ---------------------------------------------------------------------------
# MSL is C++14 with address spaces and no fp64, so the OpenCL text needs only
# mechanical changes:
#   * each __kernel's scalar arguments move into one struct passed at
#     [[buffer(0)]] (every field is 4 bytes: REAL = float, anuga_int = int, so
#     the host packs them in argument order with no padding); its pointer
#     arguments become [[buffer(1..)]] in argument order;
#   * __global -> device, and pointers in helper functions (private arrays in
#     OpenCL) get the explicit `thread` address space MSL requires;
#   * unsuffixed floating literals become float literals; ones outside the
#     float range become INFINITY or FLT_MIN (OpenCL's fp32 build rounds them
#     to inf and 0; FLT_MIN keeps the divide-by-zero guards they stand for);
#   * get_global_id(0) -> the thread index; the min reduction is hand-written.
# The host (liban/_metal) passes arguments in exactly the OpenCL order, so one
# driver drives both. LIBAN_METAL_CPU_EMU compiles the same file as plain C++
# on a CPU, which lets CI run the Metal kernels without a Mac.

OUT_METAL = os.path.join(ROOT, "liban", "_metal", "kernels", "anuga_de.metal")

METAL_PREAMBLE = r"""// GENERATED by tools/gen_liban_opencl.py from ANUGA 4.2 anuga/shallow_water/gpu/
// (core_kernels.c, core_kernels.h, gpu_device_helpers.h), via the same sliced
// loop bodies as liban/_opencl/kernels/anuga_de.cl. Do not edit by hand.
//
// Copyright 2004-2026 Australian National University, Geoscience Australia and
// the ANUGA contributors; LiBan changes copyright 2026 PierreD.
// Licensed under the Apache License, Version 2.0 (see LICENSE.txt and NOTICE).
//
// Metal has no fp64: REAL is float, and the host stores stage and coordinates
// relative to a local datum (see liban/_opencl, single precision).
#ifdef LIBAN_METAL_CPU_EMU
// Plain C++ on a CPU (tests): address spaces and attributes vanish.
#include <cmath>
#include <cfloat>
#include <cstdint>
using std::fmax; using std::fmin; using std::sqrt; using std::fabs; using std::pow;
typedef unsigned int uint;
#define kernel
#define device
#define thread
#define threadgroup
#define constant const
#define LIBAN_ATTR(x)
#else
#include <metal_stdlib>
using namespace metal;
#pragma METAL fp contract(off)
#define LIBAN_ATTR(x) [[x]]
#endif
#define restrict __restrict
#ifndef NULL
#define NULL nullptr
#endif
typedef float REAL;
typedef int anuga_int;
// ANUGA's bodies mix literals and REAL values; keep every call in float.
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
#define ANUGA_SEVEN_THIRDS (7.0f / 3.0f)
#define ANUGA_HFACTOR_A 0.3f
#define ANUGA_HFACTOR_B 0.1f
"""

REDUCE_METAL = r"""
// Minimum (and sum) of x[0..n) per threadgroup of LIBAN_REDUCE_LOCAL threads;
// the host finishes them over the groups.
#define LIBAN_REDUCE_LOCAL 64
struct liban_min_reduce_params { anuga_int n; };
#ifndef LIBAN_METAL_CPU_EMU
kernel void liban_min_reduce(
    constant liban_min_reduce_params& _p [[buffer(0)]],
    device const REAL *x [[buffer(1)]],
    device REAL *out [[buffer(2)]],
    uint gid [[thread_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint group [[threadgroup_position_in_grid]],
    uint gsz [[threads_per_grid]])
{
    threadgroup REAL scratch[LIBAN_REDUCE_LOCAL];
    REAL v = INFINITY;
    for (uint i = gid; i < (uint)_p.n; i += gsz) v = fmin(v, x[i]);
    scratch[lid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = LIBAN_REDUCE_LOCAL / 2; s > 0; s >>= 1) {
        if (lid < s) scratch[lid] = fmin(scratch[lid], scratch[lid + s]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lid == 0) out[group] = scratch[0];
}

struct liban_sum_reduce_params { anuga_int n; };
kernel void liban_sum_reduce(
    constant liban_sum_reduce_params& _p [[buffer(0)]],
    device const REAL *x [[buffer(1)]],
    device REAL *out [[buffer(2)]],
    uint gid [[thread_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint group [[threadgroup_position_in_grid]],
    uint gsz [[threads_per_grid]])
{
    threadgroup REAL scratch[LIBAN_REDUCE_LOCAL];
    REAL v = 0.0f;
    for (uint i = gid; i < (uint)_p.n; i += gsz) v += x[i];
    scratch[lid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = LIBAN_REDUCE_LOCAL / 2; s > 0; s >>= 1) {
        if (lid < s) scratch[lid] = scratch[lid] + scratch[lid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lid == 0) out[group] = scratch[0];
}
#endif
"""

_FLOAT_LIT = re.compile(
    r"(?<![\w.])((?:\d+\.\d*|\.\d+)(?:[eE][-+]?\d+)?|\d+[eE][-+]?\d+)(?![\w.])")


def _float_literal(m):
    v = float(m.group(1))
    if v > 3.4028234e38:
        return "INFINITY"
    if 0.0 < v < 1.1754944e-38:
        return "FLT_MIN"
    return m.group(1) + "f"


def _split_args(text):
    out, depth, cur = [], 0, ""
    for ch in text:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if ch == "," and depth == 0:
            out.append(cur)
            cur = ""
        else:
            cur += ch
    if cur.strip():
        out.append(cur)
    return [" ".join(a.split()) for a in out]


def _metal_kernel(name, args, body):
    """One OpenCL kernel -> (MSL kernel text, emu wrapper text)."""
    scalars, bufs = [], []
    for a in args:
        if "*" in a:
            typ, var = a.rsplit("*", 1)
            bufs.append((typ.strip(), var.replace("restrict", "").strip(), " restrict" if "restrict" in var else ""))
        else:
            parts = a.replace("const ", "").split()
            scalars.append((" ".join(parts[:-1]), parts[-1]))
    if not scalars:
        sys.exit(f"gen_liban_opencl: kernel {name} has no scalar arguments")
    fields = "".join(f"    {t} {v};\n" for t, v in scalars)
    params = [f"constant {name}_params& _p LIBAN_ATTR(buffer(0))"]
    params += [f"{t} *_b_{v} LIBAN_ATTR(buffer({i + 1}))" for i, (t, v, _) in enumerate(bufs)]
    params.append("uint _gid LIBAN_ATTR(thread_position_in_grid)")
    prologue = "".join(f"    const {t} {v} = _p.{v};\n" for t, v in scalars)
    prologue += "".join(f"    {t} *{r} {v} = _b_{v};\n" for t, v, r in bufs)
    body = body.replace("get_global_id(0)", "_gid")
    kern = (f"struct {name}_params {{\n{fields}}};\n"
            f"kernel void {name}(\n    " + ",\n    ".join(params) + ")\n{\n" + prologue + body + "}\n")
    casts = ", ".join(f"({t} *)b[{i}]" for i, (t, _, _) in enumerate(bufs))
    emu = (f'extern "C" void emu_{name}(const void *p, void **b, uint n) {{\n'
           f"    for (uint i = 0; i < n; i++) {name}(*(const {name}_params *)p, {casts}, i);\n}}\n")
    return kern, emu, (len(scalars), len(bufs))


def generate_metal():
    _, body = generate_parts()
    src = body.replace("__global ", "device ").replace("#define GPU_TINY 1.0e-100", "#define GPU_TINY FLT_MIN")
    # Helper-function pointers (OpenCL private memory) need MSL's `thread`.
    src = re.sub(r"(?<!device )(?<!device const )\bREAL \* restrict", "thread REAL * restrict", src)
    src = _FLOAT_LIT.sub(_float_literal, src)
    out, emus, pos = [], [], 0
    for m in re.finditer(r"__kernel void (\w+)\(", src):
        out.append(src[pos:m.start()])
        close = src.index(")", m.end())
        while src.count("(", m.end(), close) > src.count(")", m.end(), close):
            close = src.index(")", close + 1)
        args = _split_args(src[m.end():close])
        lb = src.index("{", close)
        depth, j = 0, lb
        for j in range(lb, len(src)):
            depth += {"{": 1, "}": -1}.get(src[j], 0)
            if depth == 0:
                break
        kern, emu, _ = _metal_kernel(m.group(1), args, src[lb + 1:j])
        out.append(kern)
        emus.append(emu)
        pos = j + 1
    out.append(src[pos:])
    text = "".join(out)
    if "__kernel" in text or "__global" in text or "get_global_id" in text:
        sys.exit("gen_liban_opencl: Metal rewrite left OpenCL syntax behind")
    emu = "\n#ifdef LIBAN_METAL_CPU_EMU\n" + "".join(emus) + "#endif\n"
    return METAL_PREAMBLE + text + REDUCE_METAL + emu


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    stale = []
    for path, src in ((OUT, generate()), (OUT_METAL, generate_metal())):
        rel = os.path.relpath(path, ROOT)
        if a.check:
            with open(path) as f:
                if f.read() != src:
                    stale.append(rel)
            continue
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            f.write(src)
        print("wrote", rel, len(src.splitlines()), "lines")
    if stale:
        sys.exit(f"stale generated kernels: {stale}: run tools/gen_liban_opencl.py")
    if a.check:
        print("generated kernels up to date")


if __name__ == "__main__":
    main()
