#!/usr/bin/env python3
"""
build_gt3_car.py (v9) — Procedural Porsche 911 GT3 R (#17) for Headless Blender 5.0.1
Final surgical polish pass over v8 preserving all v8 winners:
  1. Opens both headlight teardrop cavities in GT3_Body_Main so pitch-black bucket,
     bi-LED projector & 4 glowing quad LED DRLs are 100% unobstructed
  2. Flips the 4 mirrored decals (Nose DUNLOP, Plate GT3-R #17, Sunstrip GRAN TURISMO,
     all 4 wheel DUNLOP sidewalls) & shifts lower bumper GRAN TURISMO +0.10m forward
  3. Opens cockpit cavity & adds pitch-black matte inner cabin tub (firewall, floorpan,
     rear bulkhead/deck, inner door cards, roof liner) — zero yellow interior
  4. Rich acid lime-yellow (#A0B008 -> [0.60, 0.68, 0.025]), deep jet matte-black carbon,
     -0.42 exposure, and 3D diagonal swept rear-quarter GT3 R graphic
  5. Open flush recessed D-shaped rear brake intake (3 internal vanes) & deep pitch-black
     front radiator intake mouth (5 recessed dark vertical vanes)
  6. Recessed pitch-black lower rear valance cutout with 5 clearly visible tapered
     matte-carbon diffuser strakes flanking dual angled titanium exhaust tips
  7. Single watertight curved red monobloc brake caliper with zero spoke/rotor clipping
"""

import argparse
import json
import math
import os
import sys
import time

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector


# =============================================================================
# 1. CLI & GLOBAL VEHICLE DIMENSIONS (Porsche 911 GT3 R 992, meters)
# =============================================================================

Y_FRONT_AXLE = 1.280
Y_REAR_AXLE = -1.230
R_TIRE_F = 0.340
R_TIRE_R = 0.355
W_TIRE_F = 0.310
W_TIRE_R = 0.340
X_WHEEL_F = 0.835
X_WHEEL_R = 0.850

CAR_COLLECTION_NAME = "GT3_Car"
STUDIO_COLLECTION_NAME = "GT3_Studio"


def parse_args():
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    parser = argparse.ArgumentParser(description="Build & render Porsche 911 GT3 R v9")
    parser.add_argument("--out", type=str, default="./out_gt3_v9")
    parser.add_argument("--samples", type=int, default=48)
    parser.add_argument("--res-x", type=int, default=1280)
    parser.add_argument("--res-y", type=int, default=720)
    parser.add_argument(
        "--shot",
        type=str,
        default="all",
        choices=["all", "1", "2", "3", "4", "export"],
    )
    return parser.parse_args(argv)


# =============================================================================
# 2. CATMULL-ROM SPLINE MATH & PARAMETRIC 911 GT3 R PROFILE CURVES
# =============================================================================

def eval_catmull_rom_1d(pts, x_val):
    """Evaluate a C1-smooth Catmull-Rom spline given sorted (x, y) control points."""
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    n = len(xs)
    if x_val <= xs[0]:
        return ys[0]
    if x_val >= xs[-1]:
        return ys[-1]

    i = 0
    for k in range(n - 1):
        if xs[k] <= x_val <= xs[k + 1]:
            i = k
            break

    x0, x1 = xs[i], xs[i + 1]
    y0, y1 = ys[i], ys[i + 1]
    h = x1 - x0
    t = (x_val - x0) / max(h, 1e-8)

    if i == 0:
        m0 = (ys[1] - ys[0]) / max(xs[1] - xs[0], 1e-8)
    else:
        m0 = (ys[i + 1] - ys[i - 1]) / max(xs[i + 1] - xs[i - 1], 1e-8)

    if i == n - 2:
        m1 = (ys[-1] - ys[-2]) / max(xs[-1] - xs[-2], 1e-8)
    else:
        m1 = (ys[i + 2] - ys[i]) / max(xs[i + 2] - xs[i], 1e-8)

    t2 = t * t
    t3 = t2 * t
    return (
        (2 * t3 - 3 * t2 + 1) * y0
        + (t3 - 2 * t2 + t) * h * m0
        + (-2 * t3 + 3 * t2) * y1
        + (t3 - t2) * h * m1
    )


def smoothstep(edge0, edge1, x):
    t = max(0.0, min(1.0, (x - edge0) / max(edge1 - edge0, 1e-8)))
    return t * t * (3.0 - 2.0 * t)


CTRL_Z_SILL = [
    (-2.28, 0.240), (-2.05, 0.165), (-1.65, 0.115), (-0.75, 0.105),
    (0.00, 0.105), (0.80, 0.105), (1.70, 0.110), (2.15, 0.125), (2.28, 0.190),
]

CTRL_Z_CENTERLINE = [
    (-2.28, 0.640), (-2.12, 0.840), (-1.82, 0.905), (-1.35, 0.945),
    (-0.80, 0.960), (0.00, 0.870), (0.75, 0.855), (1.05, 0.780),
    (1.45, 0.680), (1.85, 0.545), (2.14, 0.390), (2.28, 0.265),
]

CTRL_Z_FENDER_PEAK = [
    (-2.28, 0.620), (-2.05, 0.825), (-1.55, 0.920), (-1.15, 0.935),
    (-0.65, 0.895), (0.05, 0.870), (0.72, 0.865), (1.22, 0.860),
    (1.60, 0.785), (1.92, 0.635), (2.16, 0.440), (2.28, 0.265),
]

CTRL_Z_BELTLINE = [
    (-2.28, 0.630), (-2.00, 0.835), (-1.50, 0.910), (-0.90, 0.900),
    (-0.20, 0.875), (0.45, 0.865), (0.85, 0.845), (1.28, 0.790),
    (1.68, 0.680), (2.05, 0.455), (2.28, 0.265),
]

CTRL_HW_SILL = [
    (-2.28, 0.560), (-2.05, 0.830), (-1.60, 0.945), (-1.20, 0.980),
    (-0.65, 0.910), (0.05, 0.895), (0.72, 0.915), (1.28, 0.955),
    (1.75, 0.925), (2.08, 0.815), (2.24, 0.620), (2.28, 0.440),
]

CTRL_HW_HAUNCH = [
    (-2.28, 0.620), (-2.05, 0.880), (-1.60, 0.990), (-1.20, 1.025),
    (-0.65, 0.960), (0.05, 0.930), (0.72, 0.950), (1.28, 1.005),
    (1.75, 0.960), (2.08, 0.845), (2.24, 0.640), (2.28, 0.440),
]

CTRL_HW_SHOULDER = [
    (-2.28, 0.550), (-2.05, 0.800), (-1.60, 0.900), (-1.15, 0.920),
    (-0.55, 0.865), (0.10, 0.835), (0.75, 0.855), (1.28, 0.895),
    (1.75, 0.845), (2.08, 0.720), (2.24, 0.540), (2.28, 0.380),
]

CTRL_Z_ROOF_CENTER = [
    (-1.86, 0.895), (-1.55, 0.965), (-1.18, 1.065), (-0.78, 1.180),
    (-0.38, 1.255), (-0.04, 1.278), (0.26, 1.245), (0.56, 1.075), (0.86, 0.845),
]

CTRL_HW_ROOF_RAIL = [
    (-1.86, 0.520), (-1.55, 0.555), (-1.15, 0.585), (-0.72, 0.605),
    (-0.30, 0.618), (0.05, 0.615), (0.32, 0.595), (0.60, 0.640), (0.86, 0.705),
]

CTRL_HW_GLASS_BASE = [
    (-1.86, 0.640), (-1.45, 0.735), (-0.95, 0.790), (-0.40, 0.815),
    (0.15, 0.805), (0.55, 0.785), (0.86, 0.740),
]


def z_sill(y):
    return eval_catmull_rom_1d(CTRL_Z_SILL, y)


def z_centerline(y):
    return eval_catmull_rom_1d(CTRL_Z_CENTERLINE, y)


def z_fender_peak(y):
    return eval_catmull_rom_1d(CTRL_Z_FENDER_PEAK, y)


def z_beltline(y):
    return eval_catmull_rom_1d(CTRL_Z_BELTLINE, y)


def hw_sill(y):
    return eval_catmull_rom_1d(CTRL_HW_SILL, y)


def hw_haunch(y):
    return eval_catmull_rom_1d(CTRL_HW_HAUNCH, y)


def hw_shoulder(y):
    return eval_catmull_rom_1d(CTRL_HW_SHOULDER, y)


def z_roof_center(y):
    return eval_catmull_rom_1d(CTRL_Z_ROOF_CENTER, y)


def hw_roof_rail(y):
    return eval_catmull_rom_1d(CTRL_HW_ROOF_RAIL, y)


def hw_glass_base(y):
    return eval_catmull_rom_1d(CTRL_HW_GLASS_BASE, y)


def z_roof_at(y, x):
    """Smooth lateral roof crown (+0.058m arch across X) on the 911 teardrop dome."""
    zc = z_roof_center(y)
    rw = max(hw_roof_rail(y), 0.1)
    u = min(1.0, abs(x) / rw)
    crown_scale = 0.058 * smoothstep(-1.86, -1.35, y) * (1.0 - smoothstep(0.45, 0.86, y))
    crown_scale = max(crown_scale, 0.022)
    return zc - crown_scale * (1.0 - math.cos(u * math.pi * 0.5))


def hood_duct_depth(x, y):
    """Smooth 3D U-shaped hood air-extractor dip: y in [+0.82..+1.56], |x| <= 0.34."""
    ax = abs(x)
    if y < 0.78 or y > 1.62 or ax > 0.38:
        return 0.0
    lat = 1.0 - smoothstep(0.20, 0.35, ax)
    lon_front = 1.0 - smoothstep(1.40, 1.60, y)
    lon_rear = smoothstep(0.80, 1.02, y)
    floor_curve = 0.85 + 0.15 * math.cos(min(1.0, ax / 0.28) * math.pi * 0.5)
    return -0.102 * lat * lon_front * lon_rear * floor_curve


def wheel_arch_lift(y, z_in):
    """Smoothly lift lower body edge around front and rear circular wheel arches."""
    z_out = z_in
    for y_ax, r_tire, r_pad in (
        (Y_FRONT_AXLE, R_TIRE_F, 0.042),
        (Y_REAR_AXLE, R_TIRE_R, 0.046),
    ):
        r_arch = r_tire + r_pad
        dy = y - y_ax
        if abs(dy) < r_arch:
            z_arch = r_tire + math.sqrt(max(0.0, r_arch * r_arch - dy * dy)) * 0.96
            if z_arch > z_out:
                z_out = z_arch
    return z_out


# =============================================================================
# 3. BLENDER HELPERS & FIXED BLENDER 5.0.1 NUMPY -> PNG -> PACK PIPELINE
# =============================================================================

TEXTURE_STATS = {}


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def get_or_create_collection(name):
    if name in bpy.data.collections:
        return bpy.data.collections[name]
    col = bpy.data.collections.new(name)
    bpy.context.scene.collection.children.link(col)
    return col


def link_obj(obj, col_name=CAR_COLLECTION_NAME):
    col = get_or_create_collection(col_name)
    for c in list(obj.users_collection):
        c.objects.unlink(obj)
    col.objects.link(obj)
    return obj


def set_bsdf(bsdf, name, val):
    if name in bsdf.inputs:
        bsdf.inputs[name].default_value = val


def set_smooth(mesh):
    for p in mesh.polygons:
        p.use_smooth = True


def finalize_bmesh(bm, name, mat=None, col_name=CAR_COLLECTION_NAME, smooth=True):
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    if smooth:
        set_smooth(mesh)
    obj = bpy.data.objects.new(name, mesh)
    link_obj(obj, col_name)
    if mat is not None:
        if len(obj.data.materials) == 0:
            obj.data.materials.append(mat)
        else:
            obj.data.materials[0] = mat
    return obj


def add_mirror_modifier(obj, merge_thresh=0.004, bisect=True):
    mod = obj.modifiers.new(name="MirrorX", type="MIRROR")
    mod.use_axis = (True, False, False)
    mod.use_bisect_axis = (bisect, False, False)
    mod.use_clip = True
    mod.merge_threshold = merge_thresh
    return mod


def add_subsurf_modifier(obj, levels=2, render_levels=2):
    mod = obj.modifiers.new(name="Subsurf", type="SUBSURF")
    mod.levels = levels
    mod.render_levels = render_levels
    return mod


def add_weighted_normal(obj):
    mod = obj.modifiers.new(name="WeightedNormal", type="WEIGHTED_NORMAL")
    mod.keep_sharp = True
    return mod


def numpy_to_blender_image(name, rgba_float, tex_dir, colorspace="sRGB"):
    """
    Blender 5.0.1-safe NumPy -> PNG -> Reload -> Pack pipeline:
      1. Write pixels via foreach_set() + img.update()
      2. Save real PNG to disk (prevents Blender 5.0 empty-buffer pack bug!)
      3. Reload PNG via bpy.data.images.load(), set colorspace, pack(), remove temp datablock
      4. Record & verify non-zero RGB/A min/mean/max stats
    """
    os.makedirs(tex_dir, exist_ok=True)
    arr = np.clip(np.asarray(rgba_float, dtype=np.float32), 0.0, 1.0)
    h, w, _ = arr.shape

    rgb = arr[:, :, :3]
    alpha = arr[:, :, 3]
    stats = {
        "shape": [int(h), int(w)],
        "rgb_min": round(float(rgb.min()), 4),
        "rgb_mean": round(float(rgb.mean()), 4),
        "rgb_max": round(float(rgb.max()), 4),
        "a_min": round(float(alpha.min()), 4),
        "a_mean": round(float(alpha.mean()), 4),
        "a_max": round(float(alpha.max()), 4),
    }
    TEXTURE_STATS[name] = stats
    assert stats["a_max"] > 0.5 and (stats["rgb_max"] > 0.02 or stats["a_mean"] > 0.01), (
        f"Empty texture generated: {name} -> {stats}"
    )

    tmp_name = f"__tmp_{name}"
    if tmp_name in bpy.data.images:
        bpy.data.images.remove(bpy.data.images[tmp_name])
    if name in bpy.data.images:
        bpy.data.images.remove(bpy.data.images[name])

    tmp_img = bpy.data.images.new(tmp_name, width=w, height=h, alpha=True, float_buffer=False)
    flipped = np.ascontiguousarray(arr[::-1, :, :], dtype=np.float32)
    tmp_img.pixels.foreach_set(flipped.ravel())
    tmp_img.update()

    png_path = os.path.abspath(os.path.join(tex_dir, f"{name}.png"))
    tmp_img.filepath_raw = png_path
    tmp_img.file_format = "PNG"
    tmp_img.save()

    loaded = bpy.data.images.load(png_path, check_existing=False)
    loaded.name = name
    try:
        loaded.colorspace_settings.name = colorspace
    except Exception:
        pass
    loaded.pack()
    bpy.data.images.remove(tmp_img)
    return loaded


# =============================================================================
# 4. PURE-NUMPY VECTOR FONT & SUPERSAMPLED LIVERY / ROTOR / TIRE GENERATORS
# =============================================================================

FONT_STROKES = {
    "A": [((0.08, 0.0), (0.50, 1.0)), ((0.50, 1.0), (0.92, 0.0)), ((0.22, 0.34), (0.78, 0.34))],
    "B": [((0.12, 0.0), (0.12, 1.0)), ((0.12, 1.0), (0.72, 1.0)), ((0.72, 1.0), (0.88, 0.85)),
          ((0.88, 0.85), (0.88, 0.62)), ((0.88, 0.62), (0.70, 0.52)), ((0.12, 0.52), (0.74, 0.52)),
          ((0.74, 0.52), (0.90, 0.38)), ((0.90, 0.38), (0.90, 0.14)), ((0.90, 0.14), (0.72, 0.0)),
          ((0.72, 0.0), (0.12, 0.0))],
    "C": [((0.88, 0.82), (0.70, 1.0)), ((0.70, 1.0), (0.30, 1.0)), ((0.30, 1.0), (0.12, 0.78)),
          ((0.12, 0.78), (0.12, 0.22)), ((0.12, 0.22), (0.30, 0.0)), ((0.30, 0.0), (0.70, 0.0)),
          ((0.70, 0.0), (0.88, 0.18))],
    "D": [((0.12, 0.0), (0.12, 1.0)), ((0.12, 1.0), (0.64, 1.0)), ((0.64, 1.0), (0.88, 0.76)),
          ((0.88, 0.76), (0.88, 0.24)), ((0.88, 0.24), (0.64, 0.0)), ((0.64, 0.0), (0.12, 0.0))],
    "E": [((0.14, 0.0), (0.14, 1.0)), ((0.14, 1.0), (0.88, 1.0)), ((0.14, 0.52), (0.76, 0.52)),
          ((0.14, 0.0), (0.88, 0.0))],
    "G": [((0.88, 0.82), (0.70, 1.0)), ((0.70, 1.0), (0.28, 1.0)), ((0.28, 1.0), (0.12, 0.78)),
          ((0.12, 0.78), (0.12, 0.22)), ((0.12, 0.22), (0.28, 0.0)), ((0.28, 0.0), (0.74, 0.0)),
          ((0.74, 0.0), (0.88, 0.18)), ((0.88, 0.18), (0.88, 0.48)), ((0.88, 0.48), (0.50, 0.48))],
    "I": [((0.26, 1.0), (0.74, 1.0)), ((0.50, 1.0), (0.50, 0.0)), ((0.26, 0.0), (0.74, 0.0))],
    "L": [((0.16, 1.0), (0.16, 0.0)), ((0.16, 0.0), (0.88, 0.0))],
    "M": [((0.10, 0.0), (0.10, 1.0)), ((0.10, 1.0), (0.50, 0.36)), ((0.50, 0.36), (0.90, 1.0)),
          ((0.90, 1.0), (0.90, 0.0))],
    "N": [((0.14, 0.0), (0.14, 1.0)), ((0.14, 1.0), (0.86, 0.0)), ((0.86, 0.0), (0.86, 1.0))],
    "O": [((0.30, 1.0), (0.70, 1.0)), ((0.70, 1.0), (0.88, 0.78)), ((0.88, 0.78), (0.88, 0.22)),
          ((0.88, 0.22), (0.70, 0.0)), ((0.70, 0.0), (0.30, 0.0)), ((0.30, 0.0), (0.12, 0.22)),
          ((0.12, 0.22), (0.12, 0.78)), ((0.12, 0.78), (0.30, 1.0))],
    "P": [((0.14, 0.0), (0.14, 1.0)), ((0.14, 1.0), (0.72, 1.0)), ((0.72, 1.0), (0.88, 0.84)),
          ((0.88, 0.84), (0.88, 0.58)), ((0.88, 0.58), (0.72, 0.44)), ((0.72, 0.44), (0.14, 0.44))],
    "R": [((0.14, 0.0), (0.14, 1.0)), ((0.14, 1.0), (0.72, 1.0)), ((0.72, 1.0), (0.88, 0.84)),
          ((0.88, 0.84), (0.88, 0.60)), ((0.88, 0.60), (0.72, 0.46)), ((0.72, 0.46), (0.14, 0.46)),
          ((0.52, 0.46), (0.88, 0.0))],
    "S": [((0.86, 0.84), (0.70, 1.0)), ((0.70, 1.0), (0.28, 1.0)), ((0.28, 1.0), (0.12, 0.84)),
          ((0.12, 0.84), (0.12, 0.66)), ((0.12, 0.66), (0.28, 0.54)), ((0.28, 0.54), (0.72, 0.46)),
          ((0.72, 0.46), (0.88, 0.34)), ((0.88, 0.34), (0.88, 0.14)), ((0.88, 0.14), (0.70, 0.0)),
          ((0.70, 0.0), (0.28, 0.0)), ((0.28, 0.0), (0.12, 0.16))],
    "T": [((0.08, 1.0), (0.92, 1.0)), ((0.50, 1.0), (0.50, 0.0))],
    "U": [((0.14, 1.0), (0.14, 0.24)), ((0.14, 0.24), (0.30, 0.0)), ((0.30, 0.0), (0.70, 0.0)),
          ((0.70, 0.0), (0.86, 0.24)), ((0.86, 0.24), (0.86, 1.0))],
    "0": [((0.30, 1.0), (0.70, 1.0)), ((0.70, 1.0), (0.86, 0.78)), ((0.86, 0.78), (0.86, 0.22)),
          ((0.86, 0.22), (0.70, 0.0)), ((0.70, 0.0), (0.30, 0.0)), ((0.30, 0.0), (0.14, 0.22)),
          ((0.14, 0.22), (0.14, 0.78)), ((0.14, 0.78), (0.30, 1.0))],
    "1": [((0.26, 0.78), (0.54, 1.0)), ((0.54, 1.0), (0.54, 0.0)), ((0.24, 0.0), (0.82, 0.0))],
    "2": [((0.14, 0.78), (0.30, 1.0)), ((0.30, 1.0), (0.72, 1.0)), ((0.72, 1.0), (0.86, 0.80)),
          ((0.86, 0.80), (0.86, 0.62)), ((0.86, 0.62), (0.14, 0.0)), ((0.14, 0.0), (0.88, 0.0))],
    "3": [((0.16, 0.84), (0.32, 1.0)), ((0.32, 1.0), (0.72, 1.0)), ((0.72, 1.0), (0.86, 0.82)),
          ((0.86, 0.82), (0.86, 0.64)), ((0.86, 0.64), (0.66, 0.52)), ((0.40, 0.52), (0.68, 0.52)),
          ((0.68, 0.52), (0.88, 0.38)), ((0.88, 0.38), (0.88, 0.16)), ((0.88, 0.16), (0.70, 0.0)),
          ((0.70, 0.0), (0.28, 0.0)), ((0.28, 0.0), (0.14, 0.16))],
    "4": [((0.72, 0.0), (0.72, 1.0)), ((0.72, 1.0), (0.12, 0.34)), ((0.12, 0.34), (0.90, 0.34))],
    "7": [((0.12, 1.0), (0.88, 1.0)), ((0.88, 1.0), (0.34, 0.0))],
    "8": [((0.30, 1.0), (0.70, 1.0)), ((0.70, 1.0), (0.84, 0.82)), ((0.84, 0.82), (0.84, 0.64)),
          ((0.84, 0.64), (0.68, 0.52)), ((0.32, 0.52), (0.68, 0.52)), ((0.32, 0.52), (0.16, 0.64)),
          ((0.16, 0.64), (0.16, 0.82)), ((0.16, 0.82), (0.30, 1.0)), ((0.68, 0.52), (0.88, 0.38)),
          ((0.88, 0.38), (0.88, 0.16)), ((0.88, 0.16), (0.70, 0.0)), ((0.70, 0.0), (0.30, 0.0)),
          ((0.30, 0.0), (0.12, 0.16)), ((0.12, 0.16), (0.12, 0.38)), ((0.12, 0.38), (0.32, 0.52))],
    "#": [((0.30, 0.0), (0.42, 1.0)), ((0.62, 0.0), (0.74, 1.0)),
          ((0.12, 0.34), (0.88, 0.34)), ((0.16, 0.66), (0.92, 0.66))],
    "-": [((0.18, 0.50), (0.82, 0.50))],
    ":": [((0.48, 0.72), (0.52, 0.72)), ((0.48, 0.28), (0.52, 0.28))],
    ".": [((0.46, 0.08), (0.54, 0.08))],
    " ": [],
}


def draw_capsule_aa(img, p0, p1, radius, color):
    """Draw an anti-aliased capsule segment onto (H, W, 4) float32 image (y=0 top)."""
    h, w, _ = img.shape
    x0, y0 = p0
    x1, y1 = p1
    pad = int(math.ceil(radius + 2.0))
    ix0 = max(0, int(math.floor(min(x0, x1))) - pad)
    ix1 = min(w, int(math.ceil(max(x0, x1))) + pad + 1)
    iy0 = max(0, int(math.floor(min(y0, y1))) - pad)
    iy1 = min(h, int(math.ceil(max(y0, y1))) + pad + 1)
    if ix0 >= ix1 or iy0 >= iy1:
        return

    yy, xx = np.mgrid[iy0:iy1, ix0:ix1]
    dx = x1 - x0
    dy = y1 - y0
    l2 = dx * dx + dy * dy
    if l2 < 1e-6:
        dist = np.sqrt((xx - x0) ** 2 + (yy - y0) ** 2)
    else:
        t = np.clip(((xx - x0) * dx + (yy - y0) * dy) / l2, 0.0, 1.0)
        px = x0 + t * dx
        py = y0 + t * dy
        dist = np.sqrt((xx - px) ** 2 + (yy - py) ** 2)

    cov = np.clip(radius + 0.75 - dist, 0.0, 1.0)
    alpha = cov * color[3]
    dst = img[iy0:iy1, ix0:ix1]
    out_a = alpha + dst[:, :, 3] * (1.0 - alpha)
    safe_a = np.where(out_a > 1e-6, out_a, 1.0)
    for c in range(3):
        dst[:, :, c] = (color[c] * alpha + dst[:, :, c] * dst[:, :, 3] * (1.0 - alpha)) / safe_a
    dst[:, :, 3] = out_a


def draw_text_aa(img, text, cx, cy, char_w, char_h, stroke_r, color, italic=0.14, tracking=1.22):
    text = text.upper()
    n = len(text)
    if n == 0:
        return
    step = char_w * tracking
    total_w = step * (n - 1) + char_w
    start_x = cx - total_w * 0.5
    top_y = cy - char_h * 0.5
    for idx, ch in enumerate(text):
        strokes = FONT_STROKES.get(ch, [])
        bx = start_x + idx * step
        for (u0, v0), (u1, v1) in strokes:
            x0 = bx + u0 * char_w + (v0 - 0.5) * italic * char_w
            y0 = top_y + (1.0 - v0) * char_h
            x1 = bx + u1 * char_w + (v1 - 0.5) * italic * char_w
            y1 = top_y + (1.0 - v1) * char_h
            draw_capsule_aa(img, (x0, y0), (x1, y1), stroke_r, color)


def gen_body_livery_tex(tex_dir, size=2048):
    """
    2048x2048 sRGB body livery:
      - Rich saturated acid lime-yellow (#A0B008 -> [0.60, 0.68, 0.025]) base
      - Deep jet matte-black carbon ([0.015, 0.017, 0.020]) U-duct + TWO bold racing stripes
        wrapping continuously from the U-dip toward the front nose
      - Front fender louver accent + rear deck surround (diagonal side sweep added in 3D shader)
    """
    lime = np.array([0.600, 0.680, 0.025, 1.0], dtype=np.float32)    # Rich acid lime-yellow #A0B008
    carbon = np.array([0.015, 0.017, 0.020, 1.0], dtype=np.float32)  # Deep jet matte-black carbon
    img = np.empty((size, size, 4), dtype=np.float32)
    img[:, :] = lime

    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    x_m = (xx / (size - 1.0) - 0.5) * 2.16
    y_m = (0.5 - yy / (size - 1.0)) * 4.64
    ax = np.abs(x_m)

    # 1) Deep matte-carbon hood U-duct trough
    hood_duct = (y_m > 0.76) & (y_m < 1.56) & (ax < 0.34)
    # 2) Two bold deep-black racing stripes extending continuously from U-duct toward the nose
    t_fwd = np.clip((y_m - 1.44) / (2.14 - 1.44), 0.0, 1.0)
    inner_edge = 0.088 + 0.058 * t_fwd
    outer_edge = 0.365 - 0.045 * t_fwd
    hood_stripes = (y_m >= 1.38) & (y_m <= 2.14) & (ax >= inner_edge) & (ax <= outer_edge)
    hood_pin = (y_m >= 1.12) & (y_m <= 2.10) & (ax >= outer_edge + 0.028) & (ax <= outer_edge + 0.052)

    # 3) Rear tail deck & upper rear fender carbon (diagonal side-flank sweep handled in 3D shader)
    rear_tail = (y_m < -1.72) & (ax < 0.85)

    # 4) Front fender louver vent surround patch
    fender_louver_patch = (y_m > 1.04) & (y_m < 1.48) & (ax > 0.68) & (ax < 0.93)

    mask_carbon = hood_duct | hood_stripes | hood_pin | rear_tail | fender_louver_patch

    weave = 0.004 * np.sin((xx + yy) * 0.65) * np.sin((xx - yy) * 0.65)
    for c in range(3):
        img[:, :, c] = np.where(mask_carbon, np.clip(carbon[c] + weave, 0.008, 0.032), img[:, :, c])
    img[:, :, 3] = 1.0

    return numpy_to_blender_image("GT3_Livery_2K", img, tex_dir, colorspace="sRGB")


def gen_door_number_decal(tex_dir, size=1024):
    """Crisp #17 door panel with GRAN TURISMO top band, DUNLOP bottom band, and border."""
    img = np.zeros((size, size, 4), dtype=np.float32)
    pad_x, pad_y = int(size * 0.10), int(size * 0.08)
    x0, x1 = pad_x, size - pad_x
    y0, y1 = pad_y, size - pad_y

    lime_bg = np.array([0.60, 0.68, 0.025, 1.0], dtype=np.float32)
    black = np.array([0.04, 0.045, 0.05, 1.0], dtype=np.float32)
    white = np.array([0.96, 0.96, 0.96, 1.0], dtype=np.float32)

    img[y0:y1, x0:x1] = lime_bg
    bw = int(size * 0.022)
    img[y0 : y0 + bw, x0:x1] = black
    img[y1 - bw : y1, x0:x1] = black
    img[y0:y1, x0 : x0 + bw] = black
    img[y0:y1, x1 - bw : x1] = black

    top_h = int(size * 0.15)
    img[y0 : y0 + top_h, x0:x1] = black
    draw_text_aa(img, "GRAN TURISMO", size * 0.50, y0 + top_h * 0.52,
                 size * 0.044, size * 0.078, size * 0.0085, white, italic=0.10, tracking=1.22)

    draw_text_aa(img, "17", size * 0.50, size * 0.52,
                 size * 0.25, size * 0.42, size * 0.032, black, italic=0.16, tracking=1.18)

    bot_h = int(size * 0.14)
    img[y1 - bot_h : y1, x0:x1] = black
    draw_text_aa(img, "DUNLOP", size * 0.50, y1 - bot_h * 0.48,
                 size * 0.072, size * 0.082, size * 0.011, lime_bg, italic=0.14, tracking=1.25)

    return numpy_to_blender_image("GT3_Door_Number_17", img, tex_dir, colorspace="sRGB")


def gen_text_decal(tex_dir, name, text, w=1024, h=256, fg=(0.04, 0.045, 0.05, 1.0),
                   bg=(0.0, 0.0, 0.0, 0.0), border=False, italic=0.14):
    img = np.empty((h, w, 4), dtype=np.float32)
    img[:, :] = np.array(bg, dtype=np.float32)
    if border:
        bw = max(6, h // 18)
        col_b = np.array([0.05, 0.055, 0.06, 1.0], dtype=np.float32)
        img[:bw, :] = col_b
        img[-bw:, :] = col_b
        img[:, :bw] = col_b
        img[:, -bw:] = col_b
    n = max(len(text), 1)
    char_w = min(w * 0.78 / (n * 1.22), h * 0.62)
    char_h = min(h * 0.66, char_w * 1.45)
    stroke_r = max(3.5, char_h * 0.115)
    draw_text_aa(img, text, w * 0.5, h * 0.52, char_w, char_h, stroke_r, fg, italic=italic, tracking=1.22)
    return numpy_to_blender_image(name, img, tex_dir, colorspace="sRGB")


def gen_d_arrow_decal(tex_dir, size=512):
    """Bold Dunlop 'D' arrow + twin diagonal matte-carbon aero stripes flowing into rear scoop."""
    img = np.zeros((size, size, 4), dtype=np.float32)
    black = (0.04, 0.045, 0.05, 1.0)
    draw_capsule_aa(img, (size * 0.08, size * 0.92), (size * 0.88, size * 0.34), size * 0.042, black)
    draw_capsule_aa(img, (size * 0.24, size * 0.96), (size * 0.94, size * 0.48), size * 0.026, black)
    draw_capsule_aa(img, (size * 0.14, size * 0.14), (size * 0.58, size * 0.14), size * 0.036, black)
    draw_capsule_aa(img, (size * 0.58, size * 0.14), (size * 0.80, size * 0.36), size * 0.036, black)
    draw_capsule_aa(img, (size * 0.80, size * 0.36), (size * 0.58, size * 0.58), size * 0.036, black)
    draw_capsule_aa(img, (size * 0.58, size * 0.58), (size * 0.14, size * 0.58), size * 0.036, black)
    draw_capsule_aa(img, (size * 0.14, size * 0.58), (size * 0.14, size * 0.14), size * 0.036, black)
    draw_text_aa(img, "D", size * 0.44, size * 0.36, size * 0.22, size * 0.28, size * 0.030, black, italic=0.14)
    return numpy_to_blender_image("GT3_D_Arrow_Decal", img, tex_dir, colorspace="sRGB")


def gen_tire_sidewall_tex(tex_dir, size=1024):
    """1024x1024 tire sidewall texture with upright yellow DUNLOP arcs at top & bottom."""
    img = np.empty((size, size, 4), dtype=np.float32)
    rubber = np.array([0.078, 0.082, 0.090, 1.0], dtype=np.float32)
    yellow = np.array([0.88, 0.90, 0.08, 1.0], dtype=np.float32)
    img[:, :] = rubber

    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    cx = cy = size * 0.5
    dx = (xx - cx) / (size * 0.5)
    dy = (cy - yy) / (size * 0.5)
    r = np.sqrt(dx * dx + dy * dy)

    rib = 0.012 * np.sin(r * 95.0) * ((r > 0.62) & (r < 0.94))
    for c in range(3):
        img[:, :, c] = np.clip(img[:, :, c] + rib, 0.02, 0.20)

    ang = np.arctan2(dy, dx)
    ring_band = (r > 0.77) & (r < 0.805)
    side_arcs = ring_band & ((np.abs(ang) < 0.42) | (np.abs(np.abs(ang) - math.pi) < 0.42))
    img[side_arcs] = yellow

    def draw_arc_text(word, center_angle, radius_frac, clockwise=True):
        n = len(word)
        span = 1.05
        r_px = radius_frac * size * 0.5
        ch_h = size * 0.072
        ch_w = size * 0.052
        stroke_r = size * 0.0085
        for idx, ch in enumerate(word):
            frac = (idx / max(n - 1, 1)) - 0.5
            theta = center_angle - frac * span if clockwise else center_angle + frac * span
            if clockwise:
                tx, ty = math.sin(theta), math.cos(theta)
                rx, ry = math.cos(theta), -math.sin(theta)
            else:
                tx, ty = -math.sin(theta), -math.cos(theta)
                rx, ry = -math.cos(theta), math.sin(theta)
            base_x = cx + math.cos(theta) * r_px
            base_y = cy - math.sin(theta) * r_px
            for (u0, v0), (u1, v1) in FONT_STROKES.get(ch, []):
                lu0, lv0 = (u0 - 0.5) * ch_w, (v0 - 0.5) * ch_h
                lu1, lv1 = (u1 - 0.5) * ch_w, (v1 - 0.5) * ch_h
                p0 = (base_x + lu0 * tx + lv0 * rx, base_y + lu0 * ty + lv0 * ry)
                p1 = (base_x + lu1 * tx + lv1 * rx, base_y + lu1 * ty + lv1 * ry)
                draw_capsule_aa(img, p0, p1, stroke_r, yellow)

    draw_arc_text("DUNLOP", math.pi * 0.5, 0.80, clockwise=True)
    draw_arc_text("DUNLOP", -math.pi * 0.5, 0.80, clockwise=False)
    img[:, :, 3] = 1.0

    return numpy_to_blender_image("GT3_Tire_Sidewall", img, tex_dir, colorspace="sRGB")


def gen_brake_rotor_tex(tex_dir, size=1024):
    """Cross-drilled brushed-steel brake rotor texture via pure NumPy."""
    img = np.ones((size, size, 4), dtype=np.float32)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    cx = cy = size * 0.5
    dx = (xx - cx) / (size * 0.5)
    dy = (yy - cy) / (size * 0.5)
    r = np.sqrt(dx * dx + dy * dy)
    ang = np.arctan2(dy, dx)

    steel = 0.58 + 0.06 * np.sin(r * 160.0) + 0.04 * np.cos(ang * 2.0)
    steel = np.where(r < 0.44, 0.14, steel)

    hole_mask = np.zeros_like(r, dtype=bool)
    for k in range(12):
        base_a = k * (2.0 * math.pi / 12.0)
        for j in range(4):
            hr = 0.54 + j * 0.105
            ha = base_a + j * 0.095
            hx = hr * math.cos(ha)
            hy = hr * math.sin(ha)
            hole_mask |= ((dx - hx) ** 2 + (dy - hy) ** 2) < (0.017 ** 2)

    steel = np.where(hole_mask, 0.03, steel)
    img[:, :, 0] = np.clip(steel, 0.02, 0.86)
    img[:, :, 1] = np.clip(steel * 0.99, 0.02, 0.86)
    img[:, :, 2] = np.clip(steel * 1.02, 0.02, 0.88)
    img[:, :, 3] = 1.0
    return numpy_to_blender_image("GT3_Brake_Rotor", img, tex_dir, colorspace="sRGB")


def gen_motec_display_tex(tex_dir, w=512, h=256):
    """Glowing MoTeC digital lap-timer display + green/yellow/red RPM shift LED bar."""
    img = np.zeros((h, w, 4), dtype=np.float32)
    img[:, :] = np.array([0.02, 0.03, 0.04, 1.0], dtype=np.float32)

    for i in range(12):
        x0 = int(w * (0.06 + i * 0.075))
        x1 = int(x0 + w * 0.055)
        y0, y1 = int(h * 0.08), int(h * 0.22)
        col = (0.08, 0.95, 0.18, 1.0) if i < 5 else ((0.98, 0.85, 0.06, 1.0) if i < 9 else (0.98, 0.10, 0.08, 1.0))
        img[y0:y1, x0:x1] = col

    draw_text_aa(img, "3", w * 0.50, h * 0.62, w * 0.16, h * 0.48, 7.0, (0.98, 0.92, 0.12, 1.0), italic=0.05)
    draw_text_aa(img, "248", w * 0.20, h * 0.56, w * 0.055, h * 0.22, 4.0, (0.15, 0.92, 0.98, 1.0), italic=0.05)
    draw_text_aa(img, "1:42.8", w * 0.80, h * 0.56, w * 0.042, h * 0.18, 3.2, (0.95, 0.95, 0.95, 1.0), italic=0.04)
    img[:, :, 3] = 1.0
    return numpy_to_blender_image("GT3_MoTeC_Display", img, tex_dir, colorspace="sRGB")


# =============================================================================
# 5. PBR MATERIALS LIBRARY (BLENDER 5.0.1 + CYCLES TRANSPARENT-SHADOW GLASS)
# =============================================================================

def build_materials(tex_dir):
    mats = {}

    def make_principled(name):
        if name in bpy.data.materials:
            bpy.data.materials.remove(bpy.data.materials[name])
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        nt = m.node_tree
        bsdf = nt.nodes.get("Principled BSDF")
        return m, nt, bsdf

    def make_cycles_thin_glass(name, tint_rgb, gloss_roughness, fresnel_blend):
        """
        Thin automotive glass / polycarbonate cover shader:
          Transparent BSDF + Fresnel-weighted Glossy reflections + Is-Shadow-Ray bypass
          so studio light enters the headlight bucket & cockpit cleanly!
        """
        if name in bpy.data.materials:
            bpy.data.materials.remove(bpy.data.materials[name])
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        nt = m.node_tree
        nt.nodes.clear()

        n_out = nt.nodes.new("ShaderNodeOutputMaterial")
        n_lp = nt.nodes.new("ShaderNodeLightPath")
        n_tr_cam = nt.nodes.new("ShaderNodeBsdfTransparent")
        n_tr_cam.inputs["Color"].default_value = (tint_rgb[0], tint_rgb[1], tint_rgb[2], 1.0)
        n_tr_shd = nt.nodes.new("ShaderNodeBsdfTransparent")
        n_tr_shd.inputs["Color"].default_value = (0.96, 0.97, 0.98, 1.0)

        n_gl = nt.nodes.new("ShaderNodeBsdfGlossy")
        n_gl.inputs["Color"].default_value = (0.96, 0.98, 1.0, 1.0)
        n_gl.inputs["Roughness"].default_value = gloss_roughness

        n_lw = nt.nodes.new("ShaderNodeLayerWeight")
        n_lw.inputs["Blend"].default_value = fresnel_blend

        n_mix_vis = nt.nodes.new("ShaderNodeMixShader")
        nt.links.new(n_lw.outputs["Fresnel"], n_mix_vis.inputs["Fac"])
        nt.links.new(n_tr_cam.outputs["BSDF"], n_mix_vis.inputs[1])
        nt.links.new(n_gl.outputs["BSDF"], n_mix_vis.inputs[2])

        n_mix_shd = nt.nodes.new("ShaderNodeMixShader")
        nt.links.new(n_lp.outputs["Is Shadow Ray"], n_mix_shd.inputs["Fac"])
        nt.links.new(n_mix_vis.outputs["Shader"], n_mix_shd.inputs[1])
        nt.links.new(n_tr_shd.outputs["BSDF"], n_mix_shd.inputs[2])
        nt.links.new(n_mix_shd.outputs["Shader"], n_out.inputs["Surface"])
        return m

    # 1) Main Body Livery (Rich Acid Lime-Yellow #A0B008 + Deep Jet Matte-Black Carbon)
    #    Combines 2K hood/louver/deck livery texture with 3D diagonal swept GT3 R rear-quarter graphic!
    m_body, nt, bsdf = make_principled("Mat_Body_Livery")
    tex_img = gen_body_livery_tex(tex_dir, 2048)
    n_tex = nt.nodes.new("ShaderNodeTexImage")
    n_tex.image = tex_img
    n_uv = nt.nodes.new("ShaderNodeUVMap")
    n_uv.uv_map = "LiveryUV"
    nt.links.new(n_uv.outputs["UV"], n_tex.inputs["Vector"])

    # 3D diagonal swept rear-quarter carbon boundary:
    #   At side skirt (z=0.12): sweeps forward to y=-0.34
    #   At rear scoop (z=0.52): flows smoothly into y=-0.65
    #   At shoulder   (z=0.84): sweeps back to y=-0.90 (matching LEFT reference!)
    n_tc_b = nt.nodes.new("ShaderNodeTexCoord")
    n_sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(n_tc_b.outputs["Object"], n_sep.inputs["Vector"])

    n_z_map = nt.nodes.new("ShaderNodeMapRange")
    n_z_map.clamp = True
    n_z_map.inputs["From Min"].default_value = 0.12
    n_z_map.inputs["From Max"].default_value = 0.84
    n_z_map.inputs["To Min"].default_value = -0.34
    n_z_map.inputs["To Max"].default_value = -0.90
    nt.links.new(n_sep.outputs["Z"], n_z_map.inputs["Value"])

    n_sub_y = nt.nodes.new("ShaderNodeMath")
    n_sub_y.operation = "SUBTRACT"
    nt.links.new(n_z_map.outputs["Result"], n_sub_y.inputs[0])
    nt.links.new(n_sep.outputs["Y"], n_sub_y.inputs[1])

    n_rear_mask = nt.nodes.new("ShaderNodeMapRange")
    n_rear_mask.clamp = True
    n_rear_mask.inputs["From Min"].default_value = -0.012
    n_rear_mask.inputs["From Max"].default_value = 0.012
    n_rear_mask.inputs["To Min"].default_value = 0.0
    n_rear_mask.inputs["To Max"].default_value = 1.0
    nt.links.new(n_sub_y.outputs["Value"], n_rear_mask.inputs["Value"])

    n_chk_b = nt.nodes.new("ShaderNodeTexChecker")
    n_chk_b.inputs["Scale"].default_value = 280.0
    n_chk_b.inputs["Color1"].default_value = (0.005, 0.006, 0.007, 1.0)
    n_chk_b.inputs["Color2"].default_value = (0.010, 0.011, 0.014, 1.0)
    nt.links.new(n_tc_b.outputs["Object"], n_chk_b.inputs["Vector"])

    n_mix_col = nt.nodes.new("ShaderNodeMix")
    n_mix_col.data_type = "RGBA"
    rgba_in = [s for s in n_mix_col.inputs if s.type == "RGBA"]
    rgba_out = [s for s in n_mix_col.outputs if s.type == "RGBA"][0]
    nt.links.new(n_rear_mask.outputs["Result"], n_mix_col.inputs[0])
    nt.links.new(n_tex.outputs["Color"], rgba_in[0])
    nt.links.new(n_chk_b.outputs["Color"], rgba_in[1])
    nt.links.new(rgba_out, bsdf.inputs["Base Color"])

    # Drive Roughness (0.36 carbon / 0.14 lime) & Coat Weight (0.14 carbon / 1.0 lime) from final color luma
    n_bw = nt.nodes.new("ShaderNodeRGBToBW")
    nt.links.new(rgba_out, n_bw.inputs["Color"])

    n_cr_r = nt.nodes.new("ShaderNodeValToRGB")
    n_cr_r.color_ramp.elements[0].position = 0.05
    n_cr_r.color_ramp.elements[0].color = (0.36, 0.36, 0.36, 1.0)
    n_cr_r.color_ramp.elements[1].position = 0.20
    n_cr_r.color_ramp.elements[1].color = (0.14, 0.14, 0.14, 1.0)
    nt.links.new(n_bw.outputs["Val"], n_cr_r.inputs["Fac"])
    nt.links.new(n_cr_r.outputs["Color"], bsdf.inputs["Roughness"])

    n_cr_c = nt.nodes.new("ShaderNodeValToRGB")
    n_cr_c.color_ramp.elements[0].position = 0.05
    n_cr_c.color_ramp.elements[0].color = (0.14, 0.14, 0.14, 1.0)
    n_cr_c.color_ramp.elements[1].position = 0.20
    n_cr_c.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)
    nt.links.new(n_bw.outputs["Val"], n_cr_c.inputs["Fac"])
    if "Coat Weight" in bsdf.inputs:
        nt.links.new(n_cr_c.outputs["Color"], bsdf.inputs["Coat Weight"])

    set_bsdf(bsdf, "Metallic", 0.05)
    set_bsdf(bsdf, "Coat Roughness", 0.025)
    set_bsdf(bsdf, "Specular IOR Level", 0.48)
    mats["body"] = m_body

    # 2) Solid Acid Lime-Yellow Paint (matching sRGB #A0B008 -> linear [0.33, 0.43, 0.002])
    m, _, bsdf = make_principled("Mat_Lime_Paint")
    set_bsdf(bsdf, "Base Color", (0.33, 0.43, 0.002, 1.0))
    set_bsdf(bsdf, "Metallic", 0.05)
    set_bsdf(bsdf, "Roughness", 0.14)
    set_bsdf(bsdf, "Coat Weight", 1.0)
    set_bsdf(bsdf, "Coat Roughness", 0.025)
    mats["lime"] = m

    # 3) Deep Jet Satin-Carbon Fiber (#111316 — dark jet carbon, zero pale grey washout!)
    m, nt, bsdf = make_principled("Mat_Matte_Carbon")
    n_tc = nt.nodes.new("ShaderNodeTexCoord")
    n_chk = nt.nodes.new("ShaderNodeTexChecker")
    n_chk.inputs["Scale"].default_value = 260.0
    n_chk.inputs["Color1"].default_value = (0.005, 0.006, 0.007, 1.0)
    n_chk.inputs["Color2"].default_value = (0.011, 0.012, 0.015, 1.0)
    nt.links.new(n_tc.outputs["Object"], n_chk.inputs["Vector"])
    nt.links.new(n_chk.outputs["Color"], bsdf.inputs["Base Color"])
    set_bsdf(bsdf, "Metallic", 0.04)
    set_bsdf(bsdf, "Roughness", 0.38)
    set_bsdf(bsdf, "Coat Weight", 0.14)
    set_bsdf(bsdf, "Coat Roughness", 0.16)
    set_bsdf(bsdf, "Specular IOR Level", 0.28)
    mats["carbon"] = m

    # 4) Satin Black Trim
    m, _, bsdf = make_principled("Mat_Satin_Black")
    set_bsdf(bsdf, "Base Color", (0.009, 0.010, 0.013, 1.0))
    set_bsdf(bsdf, "Metallic", 0.10)
    set_bsdf(bsdf, "Roughness", 0.36)
    set_bsdf(bsdf, "Specular IOR Level", 0.35)
    mats["satin_black"] = m

    # 5) Deep Pitch-Black Headlight Bucket & Grille Cavity (#050608)
    m, _, bsdf = make_principled("Mat_Gloss_Black")
    set_bsdf(bsdf, "Base Color", (0.003, 0.004, 0.005, 1.0))
    set_bsdf(bsdf, "Metallic", 0.08)
    set_bsdf(bsdf, "Roughness", 0.10)
    set_bsdf(bsdf, "Coat Weight", 0.65)
    set_bsdf(bsdf, "Coat Roughness", 0.04)
    mats["gloss_black"] = m

    # 6) Tinted Low-E Automotive Glass (transparent-shadow bypass reveals interior sharply!)
    mats["glass"] = make_cycles_thin_glass("Mat_Glass_Tinted", (0.36, 0.40, 0.44), 0.015, 0.22)

    # 7) Crystal-Clear Polycarbonate Headlight Cover
    mats["polycarb"] = make_cycles_thin_glass("Mat_Polycarb_Clear", (0.94, 0.96, 0.98), 0.010, 0.14)

    # 8) Headlight Projector Convex Glass Lens
    m, _, bsdf = make_principled("Mat_Projector_Lens")
    set_bsdf(bsdf, "Base Color", (0.88, 0.94, 1.0, 1.0))
    set_bsdf(bsdf, "Roughness", 0.02)
    set_bsdf(bsdf, "Metallic", 0.15)
    set_bsdf(bsdf, "Coat Weight", 1.0)
    set_bsdf(bsdf, "Emission Color", (0.82, 0.91, 1.0, 1.0))
    set_bsdf(bsdf, "Emission Strength", 2.8)
    mats["projector_lens"] = m

    # 9) Porsche Quad LED DRL Emissive Optics (crisp bright white)
    m, _, bsdf = make_principled("Mat_LED_DRL")
    set_bsdf(bsdf, "Base Color", (1.0, 1.0, 1.0, 1.0))
    set_bsdf(bsdf, "Roughness", 0.04)
    set_bsdf(bsdf, "Emission Color", (0.95, 0.98, 1.0, 1.0))
    set_bsdf(bsdf, "Emission Strength", 28.0)
    mats["led_drl"] = m

    # 10) Rear Crimson LED Taillight Bar
    m, _, bsdf = make_principled("Mat_LED_Tail")
    set_bsdf(bsdf, "Base Color", (0.75, 0.01, 0.01, 1.0))
    set_bsdf(bsdf, "Roughness", 0.04)
    set_bsdf(bsdf, "Coat Weight", 1.0)
    set_bsdf(bsdf, "Emission Color", (1.0, 0.032, 0.012, 1.0))
    set_bsdf(bsdf, "Emission Strength", 16.0)
    mats["led_tail"] = m

    # 11) Chrome / Polished Aluminum
    m, _, bsdf = make_principled("Mat_Chrome")
    set_bsdf(bsdf, "Base Color", (0.85, 0.88, 0.90, 1.0))
    set_bsdf(bsdf, "Metallic", 1.0)
    set_bsdf(bsdf, "Roughness", 0.06)
    mats["chrome"] = m

    # 12) Titanium Exhaust Tips
    m, _, bsdf = make_principled("Mat_Titanium")
    set_bsdf(bsdf, "Base Color", (0.46, 0.43, 0.40, 1.0))
    set_bsdf(bsdf, "Metallic", 0.95)
    set_bsdf(bsdf, "Roughness", 0.18)
    mats["titanium"] = m

    # 13) Tire Rubber (with explicit UVMap -> DUNLOP sidewall texture)
    m, nt, bsdf = make_principled("Mat_Tire_Sidewall")
    t_img = gen_tire_sidewall_tex(tex_dir, 1024)
    n_uv = nt.nodes.new("ShaderNodeUVMap")
    n_uv.uv_map = "UVMap"
    n_tex = nt.nodes.new("ShaderNodeTexImage")
    n_tex.image = t_img
    nt.links.new(n_uv.outputs["UV"], n_tex.inputs["Vector"])
    nt.links.new(n_tex.outputs["Color"], bsdf.inputs["Base Color"])
    set_bsdf(bsdf, "Roughness", 0.78)
    set_bsdf(bsdf, "Specular IOR Level", 0.24)
    mats["tire_sidewall"] = m

    m, _, bsdf = make_principled("Mat_Tire_Tread")
    set_bsdf(bsdf, "Base Color", (0.012, 0.013, 0.015, 1.0))
    set_bsdf(bsdf, "Roughness", 0.80)
    set_bsdf(bsdf, "Specular IOR Level", 0.22)
    mats["tire_tread"] = m

    # 14) Satin-Black 10-Spoke Alloy Rim (#16181D)
    m, _, bsdf = make_principled("Mat_Alloy_Wheel")
    set_bsdf(bsdf, "Base Color", (0.014, 0.016, 0.022, 1.0))
    set_bsdf(bsdf, "Metallic", 0.82)
    set_bsdf(bsdf, "Roughness", 0.28)
    mats["wheel_alloy"] = m

    # 15) Anodized Red Center-Lock Nut
    m, _, bsdf = make_principled("Mat_Red_Centerlock")
    set_bsdf(bsdf, "Base Color", (0.68, 0.015, 0.020, 1.0))
    set_bsdf(bsdf, "Metallic", 0.88)
    set_bsdf(bsdf, "Roughness", 0.22)
    mats["red_nut"] = m

    # 16) Red Racing Brake Caliper
    m, _, bsdf = make_principled("Mat_Red_Caliper")
    set_bsdf(bsdf, "Base Color", (0.72, 0.018, 0.020, 1.0))
    set_bsdf(bsdf, "Metallic", 0.20)
    set_bsdf(bsdf, "Roughness", 0.18)
    set_bsdf(bsdf, "Coat Weight", 1.0)
    set_bsdf(bsdf, "Coat Roughness", 0.04)
    mats["red_caliper"] = m

    # 17) Cross-Drilled Brushed-Steel Brake Rotor (explicit UVMap)
    m, nt, bsdf = make_principled("Mat_Brake_Rotor")
    r_img = gen_brake_rotor_tex(tex_dir, 1024)
    n_uv = nt.nodes.new("ShaderNodeUVMap")
    n_uv.uv_map = "UVMap"
    n_tex = nt.nodes.new("ShaderNodeTexImage")
    n_tex.image = r_img
    nt.links.new(n_uv.outputs["UV"], n_tex.inputs["Vector"])
    nt.links.new(n_tex.outputs["Color"], bsdf.inputs["Base Color"])
    set_bsdf(bsdf, "Metallic", 0.90)
    set_bsdf(bsdf, "Roughness", 0.28)
    mats["brake_rotor"] = m

    # 18) Interior Alcantara (#0A0B0D), Roll Cage, Red Harness, MoTeC Display
    m, _, bsdf = make_principled("Mat_Alcantara")
    set_bsdf(bsdf, "Base Color", (0.006, 0.007, 0.009, 1.0))
    set_bsdf(bsdf, "Roughness", 0.92)
    mats["alcantara"] = m

    m, _, bsdf = make_principled("Mat_RollCage")
    set_bsdf(bsdf, "Base Color", (0.014, 0.015, 0.018, 1.0))
    set_bsdf(bsdf, "Metallic", 0.35)
    set_bsdf(bsdf, "Roughness", 0.42)
    mats["rollcage"] = m

    m, _, bsdf = make_principled("Mat_Red_Harness")
    set_bsdf(bsdf, "Base Color", (0.62, 0.018, 0.022, 1.0))
    set_bsdf(bsdf, "Roughness", 0.78)
    mats["red_harness"] = m

    m, nt, bsdf = make_principled("Mat_MoTeC")
    motec_img = gen_motec_display_tex(tex_dir, 512, 256)
    n_uv = nt.nodes.new("ShaderNodeUVMap")
    n_uv.uv_map = "UVMap"
    n_tex = nt.nodes.new("ShaderNodeTexImage")
    n_tex.image = motec_img
    nt.links.new(n_uv.outputs["UV"], n_tex.inputs["Vector"])
    nt.links.new(n_tex.outputs["Color"], bsdf.inputs["Base Color"])
    if "Emission Color" in bsdf.inputs:
        nt.links.new(n_tex.outputs["Color"], bsdf.inputs["Emission Color"])
    set_bsdf(bsdf, "Emission Strength", 5.5)
    set_bsdf(bsdf, "Roughness", 0.08)
    mats["motec"] = m

    # 19) Projected Vinyl Decals (explicit UVMap + clean Alpha cutout!)
    def make_decal_mat(name, img, roughness=0.16, coat=0.75):
        md, dnt, dbsdf = make_principled(name)
        duv = dnt.nodes.new("ShaderNodeUVMap")
        duv.uv_map = "UVMap"
        dt = dnt.nodes.new("ShaderNodeTexImage")
        dt.image = img
        dt.extension = "CLIP"
        dnt.links.new(duv.outputs["UV"], dt.inputs["Vector"])
        dnt.links.new(dt.outputs["Color"], dbsdf.inputs["Base Color"])
        dnt.links.new(dt.outputs["Alpha"], dbsdf.inputs["Alpha"])
        set_bsdf(dbsdf, "Metallic", 0.04)
        set_bsdf(dbsdf, "Roughness", roughness)
        set_bsdf(dbsdf, "Coat Weight", coat)
        set_bsdf(dbsdf, "Coat Roughness", 0.04)
        return md

    mats["decal_door17"] = make_decal_mat("Mat_Decal_Door17", gen_door_number_decal(tex_dir, 1024))
    mats["decal_nose_dunlop"] = make_decal_mat(
        "Mat_Decal_Nose_Dunlop",
        gen_text_decal(tex_dir, "GT3_Nose_Dunlop", "DUNLOP", w=1024, h=256, fg=(0.04, 0.045, 0.05, 1.0)),
    )
    mats["decal_bumper_gt"] = make_decal_mat(
        "Mat_Decal_Bumper_GT",
        gen_text_decal(tex_dir, "GT3_Bumper_GT", "GRAN TURISMO", w=1024, h=220, fg=(0.04, 0.045, 0.05, 1.0)),
    )
    mats["decal_sunstrip"] = make_decal_mat(
        "Mat_Decal_Sunstrip",
        gen_text_decal(
            tex_dir,
            "GT3_Sunstrip_GT",
            "GRAN TURISMO",
            w=1024,
            h=200,
            fg=(0.95, 0.96, 0.97, 1.0),
            bg=(0.025, 0.028, 0.032, 0.96),
            italic=0.08,
        ),
        roughness=0.10,
    )
    mats["decal_plate"] = make_decal_mat(
        "Mat_Decal_Plate",
        gen_text_decal(
            tex_dir,
            "GT3_License_Plate",
            "GT3-R #17",
            w=1024,
            h=260,
            fg=(0.06, 0.07, 0.10, 1.0),
            bg=(0.94, 0.95, 0.96, 1.0),
            border=True,
            italic=0.04,
        ),
        roughness=0.22,
        coat=0.4,
    )
    mats["decal_d_arrow"] = make_decal_mat("Mat_Decal_D_Arrow", gen_d_arrow_decal(tex_dir, 512))

    # 20) Studio Cyclorama (Bright Neutral Light Grey #ECECEC-#F2F2F2)
    m, _, bsdf = make_principled("Mat_Studio_Cyc")
    set_bsdf(bsdf, "Base Color", (0.86, 0.86, 0.87, 1.0))
    set_bsdf(bsdf, "Roughness", 0.86)
    set_bsdf(bsdf, "Specular IOR Level", 0.18)
    mats["studio"] = m

    return mats


# =============================================================================
# 6. SPLINE-LOFTED BODY SHELL (44 x 18 QUAD GRID + MIRROR + SUBSURF)
# =============================================================================

def eval_body_cross_section(y):
    zs = z_sill(y)
    zc = z_centerline(y)
    zf = z_fender_peak(y)
    zb = z_beltline(y)
    xs = hw_sill(y)
    xh = hw_haunch(y)
    xsh = hw_shoulder(y)

    z_arch_sill = wheel_arch_lift(y, zs)
    in_arch = z_arch_sill > zs + 0.015
    x_valley = xsh * 0.62

    pts = []
    pts.append((max(0.0, xs - 0.12), y, z_arch_sill))
    pts.append((xs, y, z_arch_sill + (0.012 if not in_arch else 0.005)))

    z_mid = max(z_arch_sill + 0.04, zs + (zf - zs) * 0.50)
    for k in range(1, 5):
        t = k / 4.0
        ang = t * math.pi * 0.5
        x_val = xs + (xh - xs) * math.sin(ang)
        z_val = z_arch_sill + (z_mid - z_arch_sill) * (t ** 0.92)
        pts.append((x_val, y, z_val))

    for k in range(1, 5):
        t = k / 4.0
        ang = t * math.pi * 0.5
        x_val = xh - (xh - xsh) * (1.0 - math.cos(ang))
        z_val = z_mid + (zf - z_mid) * math.sin(ang)
        pts.append((x_val, y, z_val))

    for k in range(1, 4):
        t = k / 3.0
        x_val = xsh + (x_valley - xsh) * t
        blend = 0.5 - 0.5 * math.cos(t * math.pi)
        z_val = zf + (zb - zf) * blend + hood_duct_depth(x_val, y)
        pts.append((x_val, y, z_val))

    for k in range(1, 6):
        t = k / 5.0
        x_val = 0.0 if k == 5 else x_valley * (1.0 - t)
        blend = 0.5 - 0.5 * math.cos(t * math.pi)
        z_val = zb + (zc - zb) * blend + 0.012 * math.sin(t * math.pi) + hood_duct_depth(x_val, y)
        pts.append((x_val, y, z_val))

    return pts


def build_body_shell(mats):
    ys = sorted(set(
        list(np.linspace(-2.28, -1.75, 7))
        + list(np.linspace(-1.75, -0.75, 11))
        + list(np.linspace(-0.75, 0.75, 10))
        + list(np.linspace(0.75, 1.78, 12))
        + list(np.linspace(1.78, 2.28, 8))
    ))

    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("LiveryUV")
    grid = []

    for y in ys:
        sec = eval_body_cross_section(y)
        grid.append([bm.verts.new(Vector(p)) for p in sec])

    ny = len(grid)
    nu = len(grid[0])

    for iy in range(ny - 1):
        for iu in range(nu - 1):
            bm.faces.new((grid[iy][iu], grid[iy + 1][iu], grid[iy + 1][iu + 1], grid[iy][iu + 1]))

    for end_idx, y_cap, reverse in ((0, -2.305, False), (ny - 1, 2.305, True)):
        end_row = grid[end_idx]
        cap_verts = [bm.verts.new(Vector((0.0, y_cap, end_row[iu].co.z))) for iu in range(nu)]
        for iu in range(nu - 1):
            a, b = end_row[iu], end_row[iu + 1]
            c, d = cap_verts[iu + 1], cap_verts[iu]
            try:
                bm.faces.new((a, d, c, b) if reverse else (a, b, c, d))
            except ValueError:
                pass

    for f in bm.faces:
        for loop in f.loops:
            co = loop.vert.co
            u = co.x / 2.16 + 0.5
            v = co.y / 4.64 + 0.5
            loop[uv_layer].uv = (max(0.0, min(1.0, u)), max(0.0, min(1.0, v)))

    body = finalize_bmesh(bm, "GT3_Body_Main", mats["body"])
    add_mirror_modifier(body, merge_thresh=0.005, bisect=True)
    add_subsurf_modifier(body, levels=2, render_levels=2)
    add_weighted_normal(body)

    # Underbody flat floor pan
    bm_fl = bmesh.new()
    fl_pts = [
        (0.0, -2.15, 0.115), (0.78, -2.15, 0.115),
        (0.84, -0.70, 0.105), (0.84, 0.78, 0.105),
        (0.76, 2.10, 0.115), (0.0, 2.10, 0.115),
    ]
    bm_fl.faces.new([bm_fl.verts.new(Vector(p)) for p in fl_pts])
    floor_obj = finalize_bmesh(bm_fl, "GT3_Underbody_Floor", mats["carbon"], smooth=False)
    add_mirror_modifier(floor_obj, merge_thresh=0.004, bisect=True)

    # Deep recessed wheel-well liners
    for tag, y_ax, r_t, x_w in (
        ("Front", Y_FRONT_AXLE, R_TIRE_F, X_WHEEL_F),
        ("Rear", Y_REAR_AXLE, R_TIRE_R, X_WHEEL_R),
    ):
        bm_ww = bmesh.new()
        r_ww = r_t + 0.042
        n_ang = 20
        ring_out, ring_in = [], []
        for i in range(n_ang + 1):
            ang = -0.15 * math.pi + (1.30 * math.pi) * (i / n_ang)
            yy = y_ax + r_ww * math.cos(ang)
            zz = max(0.11, r_t + r_ww * math.sin(ang))
            ring_out.append(bm_ww.verts.new(Vector((x_w + 0.11, yy, zz))))
            ring_in.append(bm_ww.verts.new(Vector((x_w - 0.24, yy, zz))))
        for i in range(n_ang):
            bm_ww.faces.new((ring_out[i], ring_out[i + 1], ring_in[i + 1], ring_in[i]))
        center_in = bm_ww.verts.new(Vector((x_w - 0.24, y_ax, r_t)))
        for i in range(n_ang):
            bm_ww.faces.new((ring_in[i], ring_in[i + 1], center_in))
        ww_obj = finalize_bmesh(bm_ww, f"GT3_WheelWell_{tag}", mats["satin_black"])
        add_mirror_modifier(ww_obj, merge_thresh=0.002, bisect=False)

    return body


def build_hood_extractor_internals(mats):
    """Recessed matte-carbon trough floor + angled radiator cooling louver grille inside U-dip."""
    bm = bmesh.new()
    for k in range(7):
        y0 = 0.95 + k * 0.072
        y1 = y0 + 0.046
        x_w = 0.275 - 0.025 * (k / 6.0)
        zc0 = z_centerline(y0) + hood_duct_depth(0.0, y0) + 0.004
        zc1 = z_centerline(y1) + hood_duct_depth(0.0, y1) + 0.018
        th = 0.005
        v = [
            bm.verts.new(Vector((0.0, y0, zc0))),
            bm.verts.new(Vector((x_w, y0, zc0 + 0.006))),
            bm.verts.new(Vector((x_w, y1, zc1 + 0.006))),
            bm.verts.new(Vector((0.0, y1, zc1))),
            bm.verts.new(Vector((0.0, y0, zc0 - th))),
            bm.verts.new(Vector((x_w, y0, zc0 + 0.006 - th))),
            bm.verts.new(Vector((x_w, y1, zc1 + 0.006 - th))),
            bm.verts.new(Vector((0.0, y1, zc1 - th))),
        ]
        bm.faces.new((v[0], v[1], v[2], v[3]))
        bm.faces.new((v[4], v[7], v[6], v[5]))
        bm.faces.new((v[0], v[4], v[5], v[1]))
        bm.faces.new((v[2], v[6], v[7], v[3]))
        bm.faces.new((v[1], v[5], v[6], v[2]))
    obj = finalize_bmesh(bm, "GT3_Hood_Radiator_Louvers", mats["carbon"], smooth=False)
    add_mirror_modifier(obj, merge_thresh=0.002, bisect=True)
    return obj


# =============================================================================
# 7. SMOOTH ORGANIC 911 TEARDROP GREENHOUSE (PRESERVED FROM v7/v8!)
# =============================================================================

def build_greenhouse(mats):
    def make_dome_strip(name, y_start, y_end, ny, nx, mat, z_off=0.0, x_scale=1.0):
        bm = bmesh.new()
        ys = np.linspace(y_start, y_end, ny)
        grid = []
        for y in ys:
            rw = hw_roof_rail(y) * x_scale
            row = []
            for ix in range(nx):
                frac = ix / (nx - 1.0)
                x = 0.0 if ix == 0 else rw * frac
                z = z_roof_at(y, x) + z_off
                row.append(bm.verts.new(Vector((x, y, z))))
            grid.append(row)
        for iy in range(ny - 1):
            for ix in range(nx - 1):
                bm.faces.new((grid[iy][ix], grid[iy + 1][ix], grid[iy + 1][ix + 1], grid[iy][ix + 1]))
        obj = finalize_bmesh(bm, name, mat)
        add_mirror_modifier(obj, merge_thresh=0.004, bisect=True)
        add_subsurf_modifier(obj, levels=2, render_levels=2)
        return obj

    windshield = make_dome_strip("GT3_Windshield_Glass", 0.24, 0.86, 12, 10, mats["glass"], z_off=-0.004, x_scale=0.985)
    roof = make_dome_strip("GT3_Roof_Panel", -0.80, 0.26, 14, 10, mats["carbon"], z_off=0.003, x_scale=1.00)
    rear_glass = make_dome_strip("GT3_Rear_Glass", -1.84, -0.78, 14, 10, mats["glass"], z_off=-0.004, x_scale=0.98)

    bm_sg = bmesh.new()
    ys_s = np.linspace(-1.42, 0.62, 18)
    grid_s = []
    for y in ys_s:
        x_bot = hw_glass_base(y) - 0.008
        z_bot = z_beltline(y) - 0.015
        x_top = hw_roof_rail(y) - 0.008
        z_top = z_roof_at(y, x_top) - 0.006
        row = []
        for k in range(6):
            t = k / 5.0
            bulge = 0.022 * math.sin(t * math.pi)
            x = x_bot + (x_top - x_bot) * t + bulge
            z = z_bot + (z_top - z_bot) * t
            row.append(bm_sg.verts.new(Vector((x, y, z))))
        grid_s.append(row)
    for iy in range(len(grid_s) - 1):
        for ix in range(5):
            bm_sg.faces.new((grid_s[iy][ix], grid_s[iy + 1][ix], grid_s[iy + 1][ix + 1], grid_s[iy][ix + 1]))
    side_glass = finalize_bmesh(bm_sg, "GT3_Side_Glass", mats["glass"])
    add_mirror_modifier(side_glass, merge_thresh=0.002, bisect=False)
    add_subsurf_modifier(side_glass, levels=2, render_levels=2)

    def add_tube_along_curve(bm, pts, radius=0.022, segs=10):
        rings = []
        n = len(pts)
        for i, p in enumerate(pts):
            if i == 0:
                t_vec = (pts[1] - pts[0]).normalized()
            elif i == n - 1:
                t_vec = (pts[-1] - pts[-2]).normalized()
            else:
                t_vec = (pts[i + 1] - pts[i - 1]).normalized()
            up = Vector((0, 0, 1)) if abs(t_vec.z) < 0.9 else Vector((0, 1, 0))
            n1 = t_vec.cross(up).normalized()
            n2 = t_vec.cross(n1).normalized()
            rings.append([bm.verts.new(p + (n1 * math.cos(2.0 * math.pi * s / segs) + n2 * math.sin(2.0 * math.pi * s / segs)) * radius)
                          for s in range(segs)])
        for i in range(n - 1):
            for s in range(segs):
                sn = (s + 1) % segs
                bm.faces.new((rings[i][s], rings[i + 1][s], rings[i + 1][sn], rings[i][sn]))

    bm_fr = bmesh.new()
    arch_pts = [Vector((hw_roof_rail(y) + 0.004, y, z_roof_at(y, hw_roof_rail(y) + 0.004) + 0.002))
                for y in np.linspace(-1.84, 0.86, 26)]
    add_tube_along_curve(bm_fr, arch_pts, radius=0.024, segs=10)

    belt_pts = [Vector((hw_glass_base(y) + 0.002, y, z_beltline(y) - 0.005))
                for y in np.linspace(-1.48, 0.72, 18)]
    add_tube_along_curve(bm_fr, belt_pts, radius=0.014, segs=8)

    y_b = -0.34
    bp_pts = []
    for k in range(7):
        t = k / 6.0
        xb = hw_glass_base(y_b) + (hw_roof_rail(y_b) - hw_glass_base(y_b)) * t + 0.024 * math.sin(t * math.pi)
        zb = z_beltline(y_b) + (z_roof_at(y_b, hw_roof_rail(y_b)) - z_beltline(y_b)) * t
        bp_pts.append(Vector((xb, y_b, zb)))
    add_tube_along_curve(bm_fr, bp_pts, radius=0.018, segs=8)

    for y_bar, rad in ((0.25, 0.015), (0.86, 0.016), (-0.78, 0.014), (-1.84, 0.016)):
        rw = hw_roof_rail(y_bar) + 0.004
        bar_pts = [Vector((rw * (ix / 8.0), y_bar, z_roof_at(y_bar, rw * (ix / 8.0)) + 0.002)) for ix in range(9)]
        add_tube_along_curve(bm_fr, bar_pts, radius=rad, segs=8)

    frame_obj = finalize_bmesh(bm_fr, "GT3_Greenhouse_Frame", mats["satin_black"])
    add_mirror_modifier(frame_obj, merge_thresh=0.003, bisect=True)
    return windshield, roof, rear_glass, side_glass, frame_obj


# =============================================================================
# 8. SURFACE RAY-CAST HELPERS
# =============================================================================

def sample_body_surface(body_eval, x, y, z_start=2.0, direction=Vector((0.0, 0.0, -1.0))):
    hit, loc, norm, _ = body_eval.ray_cast(Vector((x, y, z_start)), direction.normalized())
    if hit:
        return loc.copy(), norm.normalized()
    return Vector((x, y, z_fender_peak(y))), Vector((0.15 if x >= 0 else -0.15, 0.45, 0.88)).normalized()


def make_tangent_basis(normal, prefer_fwd=Vector((0.0, 1.0, 0.0))):
    n = normal.normalized()
    ty = prefer_fwd - n * prefer_fwd.dot(n)
    if ty.length < 1e-5:
        ty = Vector((0.0, 0.0, 1.0)) - n * n.z
    ty.normalize()
    tx = ty.cross(n).normalized()
    ty = n.cross(tx).normalized()
    return tx, ty, n


# =============================================================================
# 9. DEEP 6-LAYER 3D LED MATRIX HEADLIGHTS & SURGICAL BODY CAVITY CUTOUTS
# =============================================================================

def build_headlight_unit(body_eval, mats, side=-1):
    """
    Deepened 6-layer Porsche 911 GT3 LED Matrix headlight with transparent-shadow
    polycarbonate cover; returns its local frame so bake_and_cut_body_openings()
    opens the fender cleanly inside the bezel ring!
    """
    tag = "L" if side < 0 else "R"
    x_hl = side * 0.725
    y_hl = 1.775
    p_surf, n_surf = sample_body_surface(body_eval, x_hl, y_hl)
    tx, ty, n_out = make_tangent_basis(n_surf, prefer_fwd=Vector((0.0, 1.0, -0.35)))
    rot_m = Matrix((
        (tx.x, ty.x, n_out.x, p_surf.x),
        (tx.y, ty.y, n_out.y, p_surf.y),
        (tx.z, ty.z, n_out.z, p_surf.z),
        (0.0,  0.0,  0.0,     1.0),
    ))

    rx = 0.136
    ry = 0.200

    def teardrop_xy(theta, scale=1.0):
        taper = 1.0 - 0.12 * math.sin(theta)
        return rx * scale * taper * math.cos(theta), ry * scale * math.sin(theta)

    # Layer 1: Deepened Gloss Pitch-Black (#050608) Teardrop Bucket (-0.075m deep)
    bm_b = bmesh.new()
    segs = 32
    r_rim, r_mid, r_bot = [], [], []
    for i in range(segs):
        a = 2.0 * math.pi * i / segs
        x0, y0 = teardrop_xy(a, 1.00)
        x1, y1 = teardrop_xy(a, 0.90)
        x2, y2 = teardrop_xy(a, 0.72)
        r_rim.append(bm_b.verts.new(Vector((x0, y0, 0.004))))
        r_mid.append(bm_b.verts.new(Vector((x1, y1, -0.036))))
        r_bot.append(bm_b.verts.new(Vector((x2, y2, -0.075))))
    for i in range(segs):
        ni = (i + 1) % segs
        bm_b.faces.new((r_rim[i], r_rim[ni], r_mid[ni], r_mid[i]))
        bm_b.faces.new((r_mid[i], r_mid[ni], r_bot[ni], r_bot[i]))
    bm_b.faces.new(r_bot)
    bmesh.ops.transform(bm_b, matrix=rot_m, verts=bm_b.verts)
    bucket = finalize_bmesh(bm_b, f"GT3_Headlight_Bucket_{tag}", mats["gloss_black"])

    # Layer 2: Raised Chamfered Satin-Black Outer Bezel Trim Ring (seals fender cutout cleanly)
    bm_bz = bmesh.new()
    b_o1, b_o2, b_i2, b_i1 = [], [], [], []
    for i in range(segs):
        a = 2.0 * math.pi * i / segs
        xo, yo = teardrop_xy(a, 1.065)
        xi, yi = teardrop_xy(a, 0.920)
        b_o1.append(bm_bz.verts.new(Vector((xo, yo, -0.016))))
        b_o2.append(bm_bz.verts.new(Vector((xo, yo, 0.011))))
        b_i2.append(bm_bz.verts.new(Vector((xi, yi, 0.013))))
        b_i1.append(bm_bz.verts.new(Vector((xi, yi, -0.020))))
    for i in range(segs):
        ni = (i + 1) % segs
        bm_bz.faces.new((b_o1[i], b_o1[ni], b_o2[ni], b_o2[i]))
        bm_bz.faces.new((b_o2[i], b_o2[ni], b_i2[ni], b_i2[i]))
        bm_bz.faces.new((b_i2[i], b_i2[ni], b_i1[ni], b_i1[i]))
    bmesh.ops.transform(bm_bz, matrix=rot_m, verts=bm_bz.verts)
    finalize_bmesh(bm_bz, f"GT3_Headlight_Bezel_{tag}", mats["satin_black"])

    # Layer 3: Central Bi-LED Projector Barrel + Convex Lens
    bm_pr = bmesh.new()
    bmesh.ops.create_cone(
        bm_pr, cap_ends=True, cap_tris=False, segments=24,
        radius1=0.056, radius2=0.048, depth=0.055,
        matrix=Matrix.Translation((0.0, 0.008, -0.042)),
    )
    bmesh.ops.transform(bm_pr, matrix=rot_m, verts=bm_pr.verts)
    finalize_bmesh(bm_pr, f"GT3_Headlight_ProjectorBarrel_{tag}", mats["chrome"])

    bm_ln = bmesh.new()
    bmesh.ops.create_uvsphere(
        bm_ln, u_segments=20, v_segments=12, radius=0.042,
        matrix=Matrix.Translation((0.0, 0.008, -0.016)) @ Matrix.Diagonal((1.0, 1.0, 0.55, 1.0)),
    )
    bmesh.ops.transform(bm_ln, matrix=rot_m, verts=bm_ln.verts)
    finalize_bmesh(bm_ln, f"GT3_Headlight_ProjectorLens_{tag}", mats["projector_lens"])

    # Layer 4: 4 Sculpted Porsche Quad LED DRL Pods (metallic collars + bright crisp white optics)
    drl_offsets = [(-0.072, 0.078), (0.072, 0.078), (-0.068, -0.062), (0.068, -0.062)]
    bm_col = bmesh.new()
    bm_led = bmesh.new()
    for ox, oy in drl_offsets:
        bmesh.ops.create_cone(
            bm_col, cap_ends=True, cap_tris=False, segments=16,
            radius1=0.022, radius2=0.019, depth=0.036,
            matrix=Matrix.Translation((ox, oy, -0.040)),
        )
        bmesh.ops.create_cube(
            bm_led, size=1.0,
            matrix=Matrix.Translation((ox, oy, -0.018))
            @ Matrix.Diagonal((0.028, 0.016, 0.011, 1.0)),
        )
    bmesh.ops.transform(bm_col, matrix=rot_m, verts=bm_col.verts)
    bmesh.ops.transform(bm_led, matrix=rot_m, verts=bm_led.verts)
    finalize_bmesh(bm_col, f"GT3_Headlight_DRLCollars_{tag}", mats["chrome"])
    finalize_bmesh(bm_led, f"GT3_Headlight_DRLOptics_{tag}", mats["led_drl"], smooth=False)

    # Layer 5: Internal Cooling Fins & Indicator Strip
    bm_fin = bmesh.new()
    for fk in (-0.118, -0.138):
        bmesh.ops.create_cube(
            bm_fin, size=1.0,
            matrix=Matrix.Translation((0.0, fk, -0.042))
            @ Matrix.Diagonal((0.120, 0.006, 0.006, 1.0)),
        )
    bmesh.ops.transform(bm_fin, matrix=rot_m, verts=bm_fin.verts)
    finalize_bmesh(bm_fin, f"GT3_Headlight_Fins_{tag}", mats["chrome"], smooth=False)

    # Layer 6: Curved Domed Crystal-Clear Polycarbonate Outer Cover
    bm_cv = bmesh.new()
    rings = []
    n_rad = 6
    for ir in range(n_rad):
        frac = (ir + 1) / float(n_rad)
        dome_z = 0.008 + 0.020 * math.cos(frac * math.pi * 0.5)
        rings.append([bm_cv.verts.new(Vector((*teardrop_xy(2.0 * math.pi * i / segs, frac * 0.995), dome_z)))
                      for i in range(segs)])
    apex = bm_cv.verts.new(Vector((0.0, 0.0, 0.029)))
    for i in range(segs):
        ni = (i + 1) % segs
        bm_cv.faces.new((apex, rings[0][i], rings[0][ni]))
    for ir in range(n_rad - 1):
        for i in range(segs):
            ni = (i + 1) % segs
            bm_cv.faces.new((rings[ir][i], rings[ir + 1][i], rings[ir + 1][ni], rings[ir][ni]))
    bmesh.ops.transform(bm_cv, matrix=rot_m, verts=bm_cv.verts)
    cover = finalize_bmesh(bm_cv, f"GT3_Headlight_Cover_{tag}", mats["polycarb"])
    add_subsurf_modifier(cover, levels=1, render_levels=2)

    hl_frame = {"rot_m": rot_m, "rot_m_inv": rot_m.inverted(), "n_out": n_out, "rx": rx, "ry": ry}
    return bucket, cover, p_surf, hl_frame


def bake_and_cut_body_openings(body_obj, hl_frames, mats):
    """
    Bake Mirror + Subsurf onto GT3_Body_Main (~18k smooth quads preserving LiveryUV), then
    surgically open:
      1) Both headlight teardrop cavities (so pitch-black bucket, projector & 4 LEDs are 100% visible!)
      2) Greenhouse cockpit cavity (eliminating the yellow floor/deck inside the windows!)
      3) Both D-shaped rear brake intake pockets
      4) Front radiator intake mouth
      5) Rear lower valance / diffuser cutout
    """
    depsgraph = bpy.context.evaluated_depsgraph_get()
    ev = body_obj.evaluated_get(depsgraph)
    baked_mesh = bpy.data.meshes.new_from_object(ev)
    old_mesh = body_obj.data
    body_obj.modifiers.clear()
    body_obj.data = baked_mesh
    if len(baked_mesh.materials) == 0:
        baked_mesh.materials.append(mats["body"])
    if old_mesh.users == 0:
        bpy.data.meshes.remove(old_mesh)

    bm = bmesh.new()
    bm.from_mesh(baked_mesh)

    def hl_norm_r(lp, rx, ry):
        u = lp.x / rx
        v = lp.y / ry
        r0 = math.hypot(u, v)
        sin_a = max(-1.0, min(1.0, v / max(r0, 1e-6)))
        taper = 1.0 - 0.12 * sin_a
        return math.hypot(u / taper, v)

    def in_rear_d_scoop(p):
        if abs(p.x) < 0.78:
            return False
        if not (0.355 < p.z < 0.675 and -0.905 < p.y < -0.680):
            return False
        dz = (p.z - 0.515) / 0.162
        if abs(dz) >= 1.0:
            return False
        y_back = -0.680 - 0.220 * math.sqrt(max(0.0, 1.0 - dz * dz))
        return p.y > y_back

    faces_to_del = []
    for f in bm.faces:
        c = f.calc_center_median()
        remove = False

        # 1) Headlight teardrop cavities (L & R)
        for hf in hl_frames:
            lp = hf["rot_m_inv"] @ c
            if lp.z > -0.09 and hl_norm_r(lp, hf["rx"], hf["ry"]) < 0.985:
                remove = True
                break

        # 2) Cockpit greenhouse opening (removes yellow deck inside glass!)
        if not remove and (-1.68 < c.y < 0.78) and (c.z > 0.66):
            if abs(c.x) < hw_glass_base(c.y) - 0.028:
                remove = True

        # 3) D-shaped rear brake intake pockets (L & R)
        if not remove and in_rear_d_scoop(c):
            remove = True

        # 4) Front radiator intake mouth
        if not remove and (abs(c.x) < 0.71) and (c.y > 1.90) and (c.z < 0.318 - 0.04 * (c.x ** 2)):
            remove = True

        # 5) Rear lower valance / diffuser cutout
        if not remove and (abs(c.x) < 0.65) and (c.y < -1.90) and (c.z < 0.340):
            remove = True

        if remove:
            faces_to_del.append(f)

    bmesh.ops.delete(bm, geom=faces_to_del, context="FACES")

    # Tuck any surviving rim vertex just inside the headlight bezel cleanly inward along -n_out
    for v in bm.verts:
        for hf in hl_frames:
            lp = hf["rot_m_inv"] @ v.co
            if lp.z > -0.09 and hl_norm_r(lp, hf["rx"], hf["ry"]) < 1.015:
                v.co -= hf["n_out"] * 0.020
                break

    bm.to_mesh(baked_mesh)
    bm.free()
    set_smooth(baked_mesh)
    add_weighted_normal(body_obj)
    print(f"[BODY CUTOUTS] Opened {len(faces_to_del)} faces on GT3_Body_Main (headlights, cabin, scoops, grilles)")


# =============================================================================
# 10. CLEAN EXTERIOR AERO (OPEN GRILLES, FLUSH D-SCOOP, ZERO PROTRUSIONS!)
# =============================================================================

def build_front_bumper_and_aero(mats):
    # 1) Deep Pitch-Black (#060709) Recessed Radiator Intake Grille + 5 Thin Recessed Vertical Vanes
    bm_m = bmesh.new()
    xs = np.linspace(0.0, 0.74, 14)
    top_f, bot_f, top_b, bot_b = [], [], [], []
    for x in xs:
        y_f = 2.255 - 0.25 * (x ** 2)
        y_b = y_f - 0.18
        z_t = 0.332 - 0.04 * (x ** 2)
        z_b = 0.104
        top_f.append(bm_m.verts.new(Vector((x, y_f, z_t))))
        bot_f.append(bm_m.verts.new(Vector((x, y_f, z_b))))
        top_b.append(bm_m.verts.new(Vector((x, y_b, z_t))))
        bot_b.append(bm_m.verts.new(Vector((x, y_b, z_b))))
    for i in range(len(xs) - 1):
        bm_m.faces.new((top_b[i], top_b[i + 1], bot_b[i + 1], bot_b[i]))
        bm_m.faces.new((top_f[i], top_f[i + 1], top_b[i + 1], top_b[i]))
        bm_m.faces.new((bot_b[i], bot_b[i + 1], bot_f[i + 1], bot_f[i]))
    bm_m.faces.new((top_f[-1], bot_f[-1], bot_b[-1], top_b[-1]))
    for xv in (0.0, 0.24, 0.48):
        y_f = 2.255 - 0.25 * (xv ** 2)
        bmesh.ops.create_cube(
            bm_m, size=1.0,
            matrix=Matrix.Translation((xv, y_f - 0.095, 0.215))
            @ Matrix.Diagonal((0.010, 0.12, 0.210, 1.0)),
        )
    mouth = finalize_bmesh(bm_m, "GT3_Front_Intake_Mouth", mats["gloss_black"], smooth=False)
    add_mirror_modifier(mouth, merge_thresh=0.003, bisect=True)

    # 2) Tight Flush Matte-Carbon Front Splitter + Sleek Small Upturned End Fences
    bm_sp = bmesh.new()
    sp_xs = np.linspace(0.0, 0.90, 16)
    f_t, f_b, r_t, r_b = [], [], [], []
    for x in sp_xs:
        yf = 2.330 - 0.38 * (x ** 2)
        yr = 2.010 - 0.24 * (x ** 2)
        f_t.append(bm_sp.verts.new(Vector((x, yf, 0.104))))
        f_b.append(bm_sp.verts.new(Vector((x, yf, 0.088))))
        r_t.append(bm_sp.verts.new(Vector((x, yr, 0.104))))
        r_b.append(bm_sp.verts.new(Vector((x, yr, 0.088))))
    for i in range(len(sp_xs) - 1):
        bm_sp.faces.new((f_t[i], f_t[i + 1], r_t[i + 1], r_t[i]))
        bm_sp.faces.new((r_b[i], r_b[i + 1], f_b[i + 1], f_b[i]))
        bm_sp.faces.new((f_b[i], f_b[i + 1], f_t[i + 1], f_t[i]))
    bmesh.ops.create_cube(
        bm_sp, size=1.0,
        matrix=Matrix.Translation((0.905, 1.94, 0.125))
        @ Matrix.Rotation(math.radians(-8), 4, "Y")
        @ Matrix.Diagonal((0.008, 0.18, 0.068, 1.0)),
    )
    splitter = finalize_bmesh(bm_sp, "GT3_Front_Splitter", mats["carbon"])
    add_mirror_modifier(splitter, merge_thresh=0.003, bisect=True)

    # 3) 2 Pairs of Razor-Thin Curved Carbon Dive-Plane Canards (hugging bumper, y > 1.72!)
    bm_cn = bmesh.new()
    for z_base, y_c, span in ((0.22, 1.96, 0.26), (0.34, 1.90, 0.22)):
        c_pts = []
        for k in range(8):
            t = k / 7.0
            yy = y_c - span * 0.5 + span * t
            x_in = hw_haunch(yy) - 0.035
            x_out = x_in + 0.052 * (math.sin(t * math.pi) ** 0.75)
            zz = z_base + 0.038 * (1.0 - t)
            c_pts.append((x_in, x_out, yy, zz))
        top_in, top_out, bot_in, bot_out = [], [], [], []
        for xi, xo, yy, zz in c_pts:
            top_in.append(bm_cn.verts.new(Vector((xi, yy, zz + 0.0035))))
            top_out.append(bm_cn.verts.new(Vector((xo, yy, zz + 0.010))))
            bot_in.append(bm_cn.verts.new(Vector((xi, yy, zz - 0.0035))))
            bot_out.append(bm_cn.verts.new(Vector((xo, yy, zz + 0.003))))
        for i in range(len(c_pts) - 1):
            bm_cn.faces.new((top_in[i], top_in[i + 1], top_out[i + 1], top_out[i]))
            bm_cn.faces.new((bot_out[i], bot_out[i + 1], bot_in[i + 1], bot_in[i]))
            bm_cn.faces.new((top_out[i], top_out[i + 1], bot_out[i + 1], bot_out[i]))
    canards = finalize_bmesh(bm_cn, "GT3_Front_Canards", mats["carbon"])
    add_mirror_modifier(canards, merge_thresh=0.002, bisect=False)

    # 4) Upright Front License Plate ("GT3-R #17" — flipped U so it reads upright from front!)
    bm_pl = bmesh.new()
    pw, ph, pd = 0.245, 0.062, 0.008
    uv_pl = bm_pl.loops.layers.uv.new("UVMap")
    v_f = [
        bm_pl.verts.new(Vector((-pw, 2.275, 0.295 - ph))),
        bm_pl.verts.new(Vector(( pw, 2.275, 0.295 - ph))),
        bm_pl.verts.new(Vector(( pw, 2.265, 0.295 + ph))),
        bm_pl.verts.new(Vector((-pw, 2.265, 0.295 + ph))),
    ]
    v_b = [bm_pl.verts.new(v.co + Vector((0.0, -pd, 0.0))) for v in v_f]
    ff = bm_pl.faces.new(v_f)
    for loop, uv in zip(ff.loops, ((1.0, 0.0), (0.0, 0.0), (0.0, 1.0), (1.0, 1.0))):
        loop[uv_pl].uv = uv
    bm_pl.faces.new((v_b[3], v_b[2], v_b[1], v_b[0]))
    for i in range(4):
        ni = (i + 1) % 4
        bm_pl.faces.new((v_f[i], v_b[i], v_b[ni], v_f[ni]))
    finalize_bmesh(bm_pl, "GT3_Front_License_Plate", mats["decal_plate"], smooth=False)


def build_fender_louvers(body_eval, mats):
    """6 thin (0.006m) angled matte-carbon slats seated flush/tangent on front fender crown."""
    bm = bmesh.new()
    for side in (-1, 1):
        for k in range(6):
            yk = 1.09 + k * 0.056
            xk = side * 0.805
            p, n = sample_body_surface(body_eval, xk, yk)
            tx, ty, n_out = make_tangent_basis(n, prefer_fwd=Vector((0.0, 1.0, 0.0)))
            rot_m = Matrix((
                (tx.x, ty.x, n_out.x, p.x + n_out.x * 0.002),
                (tx.y, ty.y, n_out.y, p.y + n_out.y * 0.002),
                (tx.z, ty.z, n_out.z, p.z + n_out.z * 0.002),
                (0.0,  0.0,  0.0,     1.0),
            ))
            slat_m = rot_m @ Matrix.Rotation(math.radians(-22), 4, "X") @ Matrix.Diagonal((0.145, 0.036, 0.006, 1.0))
            bmesh.ops.create_cube(bm, size=1.0, matrix=slat_m)
    return finalize_bmesh(bm, "GT3_Front_Fender_Louvers", mats["carbon"], smooth=False)


def build_side_skirts_and_rear_scoop(body_eval, mats):
    # 1) Sleek Full-Length Matte-Carbon Side-Skirt Blade + Thin Tapered Vertical Aero Fin
    bm = bmesh.new()
    ys = np.linspace(-0.82, 0.86, 16)
    r_it, r_ot, r_ib, r_ob = [], [], [], []
    for y in ys:
        x_in = hw_sill(y) - 0.04
        x_out = hw_sill(y) + 0.048
        r_it.append(bm.verts.new(Vector((x_in, y, 0.114))))
        r_ot.append(bm.verts.new(Vector((x_out, y, 0.109))))
        r_ib.append(bm.verts.new(Vector((x_in, y, 0.095))))
        r_ob.append(bm.verts.new(Vector((x_out, y, 0.095))))
    for i in range(len(ys) - 1):
        bm.faces.new((r_it[i], r_it[i + 1], r_ot[i + 1], r_ot[i]))
        bm.faces.new((r_ob[i], r_ob[i + 1], r_ib[i + 1], r_ib[i]))
        bm.faces.new((r_ot[i], r_ot[i + 1], r_ob[i + 1], r_ob[i]))

    b_pts = [
        (0.955, -0.82, 0.095), (0.962, -0.82, 0.215),
        (0.952, -0.70, 0.155), (0.945, -0.62, 0.109),
    ]
    vf = [bm.verts.new(Vector(p)) for p in b_pts]
    vb = [bm.verts.new(Vector((p[0] - 0.008, p[1], p[2]))) for p in b_pts]
    bm.faces.new(vf)
    bm.faces.new(list(reversed(vb)))
    for i in range(4):
        ni = (i + 1) % 4
        bm.faces.new((vf[i], vf[ni], vb[ni], vb[i]))

    skirt = finalize_bmesh(bm, "GT3_Side_Skirts", mats["carbon"])
    add_mirror_modifier(skirt, merge_thresh=0.002, bisect=False)

    # 2) Flush-Integrated Deeply Recessed D-Shaped Matte-Black Rear Brake Scoop
    #    Matches the exact D-shaped body cutout: thin flush dark bezel lip + deep pitch-black cavity
    #    + 3 thin horizontal internal vanes tucked strictly INSIDE the recess!
    bm_sc = bmesh.new()
    n_arc = 16
    d_pts = []
    for i in range(n_arc + 1):
        ang = -math.pi * 0.5 + math.pi * (i / n_arc)
        yy = -0.680 - 0.228 * math.cos(ang)
        zz = 0.515 + 0.168 * math.sin(ang)
        d_pts.append((yy, zz))
    for i in range(1, 6):
        t = i / 6.0
        d_pts.append((-0.680, 0.515 + 0.168 * (1.0 - 2.0 * t)))

    lip_out, lip_in, cav_back = [], [], []
    for yy, zz in d_pts:
        hit, loc, _, _ = body_eval.ray_cast(Vector((1.40, yy, zz)), Vector((-1.0, 0.0, 0.0)))
        x_surf = loc.x if hit else hw_haunch(yy)
        dy = yy - (-0.76)
        dz = zz - 0.515
        lip_out.append(bm_sc.verts.new(Vector((x_surf + 0.005, -0.76 + dy * 1.08, 0.515 + dz * 1.06))))
        lip_in.append(bm_sc.verts.new(Vector((x_surf + 0.004, yy, zz))))
        cav_back.append(bm_sc.verts.new(Vector((x_surf - 0.075, yy, zz))))
    n_dp = len(d_pts)
    for i in range(n_dp):
        ni = (i + 1) % n_dp
        bm_sc.faces.new((lip_out[i], lip_out[ni], lip_in[ni], lip_in[i]))
        bm_sc.faces.new((lip_in[i], lip_in[ni], cav_back[ni], cav_back[i]))
    bm_sc.faces.new(list(reversed(cav_back)))

    for zk in (0.435, 0.515, 0.595):
        hit, loc, _, _ = body_eval.ray_cast(Vector((1.40, -0.77, zk)), Vector((-1.0, 0.0, 0.0)))
        x_surf = loc.x if hit else hw_haunch(-0.77)
        bmesh.ops.create_cube(
            bm_sc, size=1.0,
            matrix=Matrix.Translation((x_surf - 0.036, -0.77, zk))
            @ Matrix.Diagonal((0.052, 0.165, 0.006, 1.0)),
        )
    scoop = finalize_bmesh(bm_sc, "GT3_Rear_Brake_Scoop", mats["gloss_black"], smooth=False)
    add_mirror_modifier(scoop, merge_thresh=0.002, bisect=False)

    # 3) Crisp Subtle Door Shutline Seam & Flush Racing Door Pull Pocket
    bm_dl = bmesh.new()
    for y_seam in (0.58, -0.44):
        pts_s = []
        for zz in np.linspace(0.16, 0.84, 12):
            hit, loc, norm, _ = body_eval.ray_cast(Vector((1.40, y_seam, zz)), Vector((-1.0, 0.0, 0.0)))
            if hit:
                pts_s.append(loc + norm.normalized() * 0.0012)
        for i in range(len(pts_s) - 1):
            p0, p1 = pts_s[i], pts_s[i + 1]
            mid = (p0 + p1) * 0.5
            d = p1 - p0
            rot_q = d.to_track_quat("Z", "X").to_matrix().to_4x4()
            bmesh.ops.create_cube(
                bm_dl, size=1.0,
                matrix=Matrix.Translation(mid) @ rot_q @ Matrix.Diagonal((0.003, 0.004, d.length + 0.002, 1.0)),
            )
    hit, loc, norm, _ = body_eval.ray_cast(Vector((1.40, -0.28, 0.72)), Vector((-1.0, 0.0, 0.0)))
    if hit:
        bmesh.ops.create_cube(
            bm_dl, size=1.0,
            matrix=Matrix.Translation(loc + norm.normalized() * 0.002)
            @ Matrix.Diagonal((0.008, 0.11, 0.024, 1.0)),
        )
    door_trim = finalize_bmesh(bm_dl, "GT3_Door_Shutlines", mats["satin_black"], smooth=False)
    add_mirror_modifier(door_trim, merge_thresh=0.002, bisect=False)

    return skirt, scoop


def build_wing_mirrors(mats):
    bm_st = bmesh.new()
    bmesh.ops.create_cube(
        bm_st, size=1.0,
        matrix=Matrix.Translation((0.865, 0.455, 0.875))
        @ Matrix.Rotation(math.radians(24), 4, "Y")
        @ Matrix.Diagonal((0.12, 0.045, 0.018, 1.0)),
    )
    bmesh.ops.create_uvsphere(
        bm_st, u_segments=16, v_segments=10, radius=1.0,
        matrix=Matrix.Translation((0.945, 0.445, 0.900))
        @ Matrix.Diagonal((0.075, 0.052, 0.032, 1.0)),
    )
    stalk = finalize_bmesh(bm_st, "GT3_Mirror_Lower", mats["satin_black"])
    add_mirror_modifier(stalk, merge_thresh=0.002, bisect=False)

    bm_cp = bmesh.new()
    bmesh.ops.create_uvsphere(
        bm_cp, u_segments=16, v_segments=10, radius=1.0,
        matrix=Matrix.Translation((0.945, 0.450, 0.918))
        @ Matrix.Diagonal((0.076, 0.054, 0.024, 1.0)),
    )
    cap = finalize_bmesh(bm_cp, "GT3_Mirror_UpperCap", mats["lime"])
    add_mirror_modifier(cap, merge_thresh=0.002, bisect=False)


# =============================================================================
# 11. CURVED RECESSED REAR TAILLIGHT BAR, LOWER VALANCE DIFFUSER & WING
# =============================================================================

def build_rear_fascia_and_wing(body_eval, mats):
    def sample_rear_y(x, z):
        hit, loc, _, _ = body_eval.ray_cast(Vector((x, -2.80, z)), Vector((0.0, 1.0, 0.0)))
        if hit:
            return loc.y
        return -2.29 + 0.28 * (x ** 2)

    # 1) Sleek Curved Matte-Black Horizontal Rear Fascia Band hugging exact bumper Y(X)
    bm_rf = bmesh.new()
    xs = np.linspace(0.0, 0.72, 18)
    rt, rb = [], []
    for x in xs:
        yt = sample_rear_y(x, 0.745) - 0.004
        yb = sample_rear_y(x, 0.675) - 0.004
        rt.append(bm_rf.verts.new(Vector((x, yt, 0.745))))
        rb.append(bm_rf.verts.new(Vector((x, yb, 0.675))))
    for i in range(len(xs) - 1):
        bm_rf.faces.new((rt[i], rt[i + 1], rb[i + 1], rb[i]))
    rf = finalize_bmesh(bm_rf, "GT3_Rear_Fascia_Band", mats["satin_black"])
    add_mirror_modifier(rf, merge_thresh=0.003, bisect=True)

    # 2) Slim Continuous Crimson-Red LED Taillight Bar curved & recessed cleanly inside fascia
    bm_tl = bmesh.new()
    xs_t = np.linspace(0.0, 0.68, 18)
    t_top, t_bot, t_btop, t_bbot = [], [], [], []
    for x in xs_t:
        y_bar = sample_rear_y(x, 0.710) - 0.009
        t_top.append(bm_tl.verts.new(Vector((x, y_bar, 0.721))))
        t_bot.append(bm_tl.verts.new(Vector((x, y_bar, 0.699))))
        t_btop.append(bm_tl.verts.new(Vector((x, y_bar + 0.014, 0.721))))
        t_bbot.append(bm_tl.verts.new(Vector((x, y_bar + 0.014, 0.699))))
    for i in range(len(xs_t) - 1):
        bm_tl.faces.new((t_top[i], t_top[i + 1], t_bot[i + 1], t_bot[i]))
        bm_tl.faces.new((t_btop[i], t_btop[i + 1], t_top[i + 1], t_top[i]))
        bm_tl.faces.new((t_bot[i], t_bot[i + 1], t_bbot[i + 1], t_bbot[i]))
    tl = finalize_bmesh(bm_tl, "GT3_Rear_LED_Tailbar", mats["led_tail"])
    add_mirror_modifier(tl, merge_thresh=0.003, bisect=True)

    # 3) Recessed Pitch-Black Lower Rear Valance Cutout + 5 Clearly Visible Tapered Diffuser Strakes
    bm_val = bmesh.new()
    val_xs = np.linspace(0.0, 0.68, 14)
    vt_f, vt_b, vb_b = [], [], []
    for x in val_xs:
        y_surf = sample_rear_y(x, 0.345) - 0.004
        y_in = y_surf + 0.14
        vt_f.append(bm_val.verts.new(Vector((x, y_surf, 0.352))))
        vt_b.append(bm_val.verts.new(Vector((x, y_in, 0.345))))
        vb_b.append(bm_val.verts.new(Vector((x, y_in, 0.115))))
    for i in range(len(val_xs) - 1):
        bm_val.faces.new((vt_f[i], vt_f[i + 1], vt_b[i + 1], vt_b[i]))
        bm_val.faces.new((vt_b[i], vt_b[i + 1], vb_b[i + 1], vb_b[i]))
    bm_val.faces.new((vt_f[-1], vt_b[-1], vb_b[-1]))
    valance = finalize_bmesh(bm_val, "GT3_Rear_Lower_Valance", mats["gloss_black"], smooth=False)
    add_mirror_modifier(valance, merge_thresh=0.003, bisect=True)

    bm_df = bmesh.new()
    df_xs = np.linspace(0.0, 0.66, 14)
    f_v, r_v = [], []
    for x in df_xs:
        y_rear = sample_rear_y(x, 0.300) + 0.025
        f_v.append(bm_df.verts.new(Vector((x, -1.88, 0.112))))
        r_v.append(bm_df.verts.new(Vector((x, y_rear, 0.295))))
    for i in range(len(df_xs) - 1):
        bm_df.faces.new((f_v[i], f_v[i + 1], r_v[i + 1], r_v[i]))
    for sx in (0.0, 0.24, 0.48):
        y_rear = sample_rear_y(sx, 0.240) + 0.008
        y_front = -1.90
        s_poly = [
            (y_front, 0.112), (y_rear, 0.120), (y_rear + 0.022, 0.315), (y_front, 0.200),
        ]
        vl = [bm_df.verts.new(Vector((sx - 0.007, y, z))) for y, z in s_poly]
        vr = [bm_df.verts.new(Vector((sx + 0.007, y, z))) for y, z in s_poly]
        bm_df.faces.new(vl)
        bm_df.faces.new(list(reversed(vr)))
        for i in range(4):
            ni = (i + 1) % 4
            bm_df.faces.new((vl[i], vl[ni], vr[ni], vr[i]))
    diffuser = finalize_bmesh(bm_df, "GT3_Rear_Diffuser", mats["carbon"], smooth=False)
    add_mirror_modifier(diffuser, merge_thresh=0.003, bisect=True)

    # 4) Dual Angled Thin-Wall Titanium Exhaust Tips flanking the center strake
    bm_ex = bmesh.new()
    y_ex = sample_rear_y(0.125, 0.275) + 0.010
    bmesh.ops.create_cone(
        bm_ex, cap_ends=False, cap_tris=False, segments=24,
        radius1=0.044, radius2=0.041, depth=0.16,
        matrix=Matrix.Translation((0.125, y_ex, 0.275))
        @ Matrix.Rotation(math.radians(95), 4, "X"),
    )
    exhaust = finalize_bmesh(bm_ex, "GT3_Rear_Exhausts", mats["titanium"])
    add_mirror_modifier(exhaust, merge_thresh=0.002, bisect=False)

    # 5) Race-Spec Swan-Neck GT3 Rear Wing:
    #    Cambered NACA airfoil main plane + vertical Gurney flap + bolted clevis + sculpted endplates
    bm_w = bmesh.new()
    n_prof = 20
    chord = 0.32
    prof_pts = []
    for i in range(n_prof):
        a = 2.0 * math.pi * i / n_prof
        u = 0.5 * (1.0 - math.cos(a))
        yt = 0.025 * (1.45 * math.sqrt(max(u, 1e-5)) - 0.62 * u - 0.55 * u * u)
        yc = -0.028 * math.sin(u * math.pi)
        zz = yc + (yt if i < n_prof // 2 else -yt)
        yy = -2.02 - u * chord
        prof_pts.append((yy, zz))

    w_xs = np.linspace(0.0, 0.93, 14)
    rings = []
    for x in w_xs:
        z_lift = 1.155 + 0.024 * (x ** 2)
        y_sweep = -0.038 * (x ** 2)
        rings.append([bm_w.verts.new(Vector((x, py + y_sweep, pz + z_lift))) for (py, pz) in prof_pts])
    for ix in range(len(rings) - 1):
        for ip in range(n_prof):
            np_i = (ip + 1) % n_prof
            bm_w.faces.new((rings[ix][ip], rings[ix + 1][ip], rings[ix + 1][np_i], rings[ix][np_i]))
    bm_w.faces.new(rings[-1])

    gf_t, gf_b = [], []
    for x in w_xs:
        z_te = 1.155 + 0.024 * (x ** 2) + 0.002
        y_te = -2.02 - chord - 0.038 * (x ** 2)
        gf_b.append(bm_w.verts.new(Vector((x, y_te, z_te))))
        gf_t.append(bm_w.verts.new(Vector((x, y_te - 0.004, z_te + 0.015))))
    for ix in range(len(w_xs) - 1):
        bm_w.faces.new((gf_b[ix], gf_b[ix + 1], gf_t[ix + 1], gf_t[ix]))

    wing = finalize_bmesh(bm_w, "GT3_Rear_Wing_Blade", mats["carbon"])
    add_mirror_modifier(wing, merge_thresh=0.003, bisect=True)
    add_subsurf_modifier(wing, levels=1, render_levels=2)

    # Twin S-Curved Swan-Neck Pylons + Decklid Mounting Plinths + Bolted Top Clevis
    bm_py = bmesh.new()
    px = 0.345
    py_spine = [
        (-1.76, 0.895, 0.095), (-1.86, 0.985, 0.085), (-1.94, 1.105, 0.075),
        (-2.00, 1.215, 0.068), (-2.10, 1.235, 0.060), (-2.16, 1.185, 0.052),
    ]
    pw_half = 0.011
    for i in range(len(py_spine) - 1):
        y0, z0, c0 = py_spine[i]
        y1, z1, c1 = py_spine[i + 1]
        v = [
            bm_py.verts.new(Vector((px - pw_half, y0 + c0 * 0.5, z0))),
            bm_py.verts.new(Vector((px + pw_half, y0 + c0 * 0.5, z0))),
            bm_py.verts.new(Vector((px + pw_half, y0 - c0 * 0.5, z0))),
            bm_py.verts.new(Vector((px - pw_half, y0 - c0 * 0.5, z0))),
            bm_py.verts.new(Vector((px - pw_half, y1 + c1 * 0.5, z1))),
            bm_py.verts.new(Vector((px + pw_half, y1 + c1 * 0.5, z1))),
            bm_py.verts.new(Vector((px + pw_half, y1 - c1 * 0.5, z1))),
            bm_py.verts.new(Vector((px - pw_half, y1 - c1 * 0.5, z1))),
        ]
        bm_py.faces.new((v[0], v[1], v[5], v[4]))
        bm_py.faces.new((v[1], v[2], v[6], v[5]))
        bm_py.faces.new((v[2], v[3], v[7], v[6]))
        bm_py.faces.new((v[3], v[0], v[4], v[7]))
    bmesh.ops.create_cube(
        bm_py, size=1.0,
        matrix=Matrix.Translation((px, -1.76, 0.905)) @ Matrix.Diagonal((0.044, 0.145, 0.026, 1.0)),
    )
    bmesh.ops.create_cube(
        bm_py, size=1.0,
        matrix=Matrix.Translation((px, -2.14, 1.176)) @ Matrix.Diagonal((0.036, 0.105, 0.026, 1.0)),
    )
    pylons = finalize_bmesh(bm_py, "GT3_Wing_SwanNeck_Pylons", mats["satin_black"])
    add_mirror_modifier(pylons, merge_thresh=0.002, bisect=False)

    bm_bl = bmesh.new()
    for by in (-2.11, -2.17):
        bmesh.ops.create_cone(
            bm_bl, cap_ends=True, cap_tris=False, segments=6,
            radius1=0.007, radius2=0.007, depth=0.042,
            matrix=Matrix.Translation((px, by, 1.178)) @ Matrix.Rotation(math.radians(90), 4, "Y"),
        )
    bolts = finalize_bmesh(bm_bl, "GT3_Wing_Clevis_Bolts", mats["chrome"], smooth=False)
    add_mirror_modifier(bolts, merge_thresh=0.002, bisect=False)

    bm_ep = bmesh.new()
    ep_x = 0.935
    ep_poly = [
        (-1.95, 1.245), (-2.36, 1.268), (-2.43, 1.175), (-2.40, 1.075),
        (-2.22, 1.045), (-2.16, 1.080), (-1.99, 1.095),
    ]
    v_o = [bm_ep.verts.new(Vector((ep_x + 0.009, y, z))) for y, z in ep_poly]
    v_i = [bm_ep.verts.new(Vector((ep_x - 0.009, y, z))) for y, z in ep_poly]
    bm_ep.faces.new(v_o)
    bm_ep.faces.new(list(reversed(v_i)))
    n_ep = len(ep_poly)
    for i in range(n_ep):
        ni = (i + 1) % n_ep
        bm_ep.faces.new((v_o[i], v_o[ni], v_i[ni], v_i[i]))
    ep = finalize_bmesh(bm_ep, "GT3_Wing_Endplates", mats["carbon"], smooth=False)
    add_mirror_modifier(ep, merge_thresh=0.002, bisect=False)

    bm_ea = bmesh.new()
    bmesh.ops.create_cube(
        bm_ea, size=1.0,
        matrix=Matrix.Translation((ep_x + 0.011, -2.18, 1.182)) @ Matrix.Diagonal((0.004, 0.30, 0.020, 1.0)),
    )
    ea = finalize_bmesh(bm_ea, "GT3_Wing_Endplate_Accent", mats["lime"], smooth=False)
    add_mirror_modifier(ea, merge_thresh=0.002, bisect=False)


# =============================================================================
# 12. PITCH-BLACK INNER CABIN TUB & HIGH-DETAIL COCKPIT (100% CLAMPED!)
# =============================================================================

def clamp_inside_cabin(p):
    y = max(-1.50, min(0.76, p.y))
    x_lim = max(0.10, hw_roof_rail(y) - 0.045)
    x = max(-x_lim, min(x_lim, p.x))
    z_lim = z_roof_at(y, x) - 0.042
    z = max(0.16, min(z_lim, p.z))
    return Vector((x, y, z))


def build_interior_cockpit(mats):
    # 0) Tight Pitch-Black Matte Inner Cabin Tub (NO yellow body interior visible through glass!)
    bm_tub = bmesh.new()
    bmesh.ops.create_cube(
        bm_tub, size=1.0,
        matrix=Matrix.Translation((0.0, -0.02, 0.145)) @ Matrix.Diagonal((1.48, 1.62, 0.025, 1.0)),
    )
    bmesh.ops.create_cube(
        bm_tub, size=1.0,
        matrix=Matrix.Translation((0.0, 0.76, 0.45))
        @ Matrix.Rotation(math.radians(10), 4, "X")
        @ Matrix.Diagonal((1.36, 0.05, 0.62, 1.0)),
    )
    bmesh.ops.create_cube(
        bm_tub, size=1.0,
        matrix=Matrix.Translation((0.0, -0.56, 0.45))
        @ Matrix.Rotation(math.radians(-12), 4, "X")
        @ Matrix.Diagonal((1.42, 0.05, 0.62, 1.0)),
    )
    ys_rd = np.linspace(-1.72, -0.56, 10)
    rd_grid = []
    for y in ys_rd:
        xw = max(0.25, hw_glass_base(y) - 0.03)
        z_d = min(z_beltline(y) - 0.025, z_roof_at(y, 0.0) - 0.08)
        rd_grid.append([bm_tub.verts.new(Vector((x, y, z_d))) for x in np.linspace(-xw, xw, 6)])
    for iy in range(len(rd_grid) - 1):
        for ix in range(5):
            bm_tub.faces.new((rd_grid[iy][ix], rd_grid[iy + 1][ix], rd_grid[iy + 1][ix + 1], rd_grid[iy][ix + 1]))
    ys_dc = np.linspace(-0.62, 0.78, 10)
    for side_s in (-1, 1):
        dc_top, dc_bot = [], []
        for y in ys_dc:
            x_in = side_s * (hw_glass_base(y) - 0.042)
            dc_top.append(bm_tub.verts.new(Vector((x_in, y, z_beltline(y) - 0.012))))
            dc_bot.append(bm_tub.verts.new(Vector((x_in, y, 0.145))))
        for iy in range(len(ys_dc) - 1):
            bm_tub.faces.new((dc_bot[iy], dc_bot[iy + 1], dc_top[iy + 1], dc_top[iy]))
    ys_hl = np.linspace(-0.78, 0.24, 10)
    hl_grid = []
    for y in ys_hl:
        rw = hw_roof_rail(y) - 0.025
        hl_grid.append([bm_tub.verts.new(Vector((x, y, z_roof_at(y, x) - 0.014))) for x in np.linspace(-rw, rw, 8)])
    for iy in range(len(hl_grid) - 1):
        for ix in range(7):
            bm_tub.faces.new((hl_grid[iy][ix], hl_grid[iy][ix + 1], hl_grid[iy + 1][ix + 1], hl_grid[iy + 1][ix]))
    finalize_bmesh(bm_tub, "GT3_Interior_CabinTub", mats["alcantara"], smooth=False)

    def add_clamped_tube(bm, pts, r=0.020, segs=8):
        cpts = [clamp_inside_cabin(Vector(p)) for p in pts]
        rings = []
        n = len(cpts)
        for i, p in enumerate(cpts):
            t_v = (cpts[min(i + 1, n - 1)] - cpts[max(i - 1, 0)]).normalized()
            up = Vector((0, 0, 1)) if abs(t_v.z) < 0.9 else Vector((0, 1, 0))
            n1 = t_v.cross(up).normalized()
            n2 = t_v.cross(n1).normalized()
            rings.append([bm.verts.new(p + (n1 * math.cos(2 * math.pi * s / segs) + n2 * math.sin(2 * math.pi * s / segs)) * r)
                          for s in range(segs)])
        for i in range(n - 1):
            for s in range(segs):
                sn = (s + 1) % segs
                bm.faces.new((rings[i][s], rings[i + 1][s], rings[i + 1][sn], rings[i][sn]))

    bm_rc = bmesh.new()
    rail_pts = [(hw_roof_rail(y) - 0.055, y, z_roof_at(y, hw_roof_rail(y) - 0.055) - 0.050)
                for y in np.linspace(-1.20, 0.56, 12)]
    add_clamped_tube(bm_rc, rail_pts, r=0.020)
    add_clamped_tube(bm_rc, [(0.56, 0.56, 0.96), (0.60, 0.62, 0.62), (0.60, 0.62, 0.22)], r=0.020)
    hoop_pts = [(0.58, -0.34, 0.22), (0.56, -0.34, 0.85), (0.53, -0.34, 1.15), (0.28, -0.34, 1.19), (0.0, -0.34, 1.20)]
    add_clamped_tube(bm_rc, hoop_pts, r=0.021)
    add_clamped_tube(bm_rc, [(0.0, 0.25, 1.18), (0.28, 0.25, 1.16), (0.52, 0.25, 1.12)], r=0.018)
    add_clamped_tube(bm_rc, [(0.0, -0.34, 0.72), (0.56, -0.34, 0.72)], r=0.018)
    add_clamped_tube(bm_rc, [(0.62, 0.52, 0.54), (0.62, -0.32, 0.30)], r=0.016)
    add_clamped_tube(bm_rc, [(0.62, 0.52, 0.30), (0.62, -0.32, 0.54)], r=0.016)
    rollcage = finalize_bmesh(bm_rc, "GT3_Interior_RollCage", mats["rollcage"])
    add_mirror_modifier(rollcage, merge_thresh=0.003, bisect=True)

    bm_dg = bmesh.new()
    add_clamped_tube(bm_dg, [(-0.52, -0.34, 1.13), (0.52, -0.34, 0.32)], r=0.018)
    finalize_bmesh(bm_dg, "GT3_Interior_RollCage_Diag", mats["rollcage"])

    bm_net = bmesh.new()
    y_net_f, y_net_r = 0.24, -0.26

    def net_pt(u, v):
        yy = y_net_r + (y_net_f - y_net_r) * u
        z_top = z_roof_at(yy, hw_roof_rail(yy)) - 0.052
        z_bot = z_beltline(yy) + 0.025
        zz = z_bot + (z_top - z_bot) * v
        x_g = -(hw_glass_base(yy) + (hw_roof_rail(yy) - hw_glass_base(yy)) * v - 0.035)
        return Vector((x_g, yy, zz))

    for iv in range(5):
        add_clamped_tube(bm_net, [net_pt(k / 6.0, iv / 4.0) for k in range(7)], r=0.006, segs=6)
    for iu in range(6):
        add_clamped_tube(bm_net, [net_pt(iu / 5.0, k / 4.0) for k in range(5)], r=0.006, segs=6)
    win_net = finalize_bmesh(bm_net, "GT3_Interior_WindowNet", mats["satin_black"])

    bm_st = bmesh.new()
    sx = -0.34
    bmesh.ops.create_cube(bm_st, size=1.0, matrix=Matrix.Translation((sx, 0.05, 0.28)) @ Matrix.Diagonal((0.42, 0.44, 0.08, 1.0)))
    bmesh.ops.create_cube(
        bm_st, size=1.0,
        matrix=Matrix.Translation((sx, -0.18, 0.64))
        @ Matrix.Rotation(math.radians(-16), 4, "X")
        @ Matrix.Diagonal((0.42, 0.09, 0.72, 1.0)),
    )
    for dx in (-0.19, 0.19):
        bmesh.ops.create_cube(
            bm_st, size=1.0,
            matrix=Matrix.Translation((sx + dx, -0.12, 0.90))
            @ Matrix.Diagonal((0.045, 0.22, 0.18, 1.0)),
        )
    finalize_bmesh(bm_st, "GT3_Interior_BucketSeat", mats["carbon"])

    bm_hn = bmesh.new()
    for dx in (-0.11, 0.11):
        add_clamped_tube(bm_hn, [(sx + dx, -0.33, 0.72), (sx + dx, -0.13, 0.78), (sx + dx * 0.8, -0.02, 0.48)], r=0.014, segs=6)
    finalize_bmesh(bm_hn, "GT3_Interior_RedHarness", mats["red_harness"])

    bm_db = bmesh.new()
    bmesh.ops.create_cube(bm_db, size=1.0, matrix=Matrix.Translation((0.0, 0.56, 0.72)) @ Matrix.Diagonal((1.26, 0.34, 0.16, 1.0)))
    bmesh.ops.create_cube(bm_db, size=1.0, matrix=Matrix.Translation((sx, 0.50, 0.82)) @ Matrix.Diagonal((0.32, 0.22, 0.09, 1.0)))
    finalize_bmesh(bm_db, "GT3_Interior_Dashboard", mats["alcantara"])

    bm_cn = bmesh.new()
    bmesh.ops.create_cube(
        bm_cn, size=1.0,
        matrix=Matrix.Translation((0.0, 0.22, 0.42))
        @ Matrix.Rotation(math.radians(18), 4, "X")
        @ Matrix.Diagonal((0.20, 0.48, 0.14, 1.0)),
    )
    bmesh.ops.create_cone(
        bm_cn, cap_ends=True, cap_tris=False, segments=12,
        radius1=0.010, radius2=0.008, depth=0.22,
        matrix=Matrix.Translation((-0.05, 0.24, 0.56)),
    )
    bmesh.ops.create_uvsphere(bm_cn, u_segments=12, v_segments=8, radius=0.022, matrix=Matrix.Translation((-0.05, 0.24, 0.68)))
    finalize_bmesh(bm_cn, "GT3_Interior_Console", mats["carbon"])

    bm_mo = bmesh.new()
    uv_m = bm_mo.loops.layers.uv.new("UVMap")
    mw, mh = 0.105, 0.052
    mv = [
        bm_mo.verts.new(Vector((sx - mw, 0.405, 0.785 - mh))),
        bm_mo.verts.new(Vector((sx + mw, 0.405, 0.785 - mh))),
        bm_mo.verts.new(Vector((sx + mw, 0.415, 0.785 + mh))),
        bm_mo.verts.new(Vector((sx - mw, 0.415, 0.785 + mh))),
    ]
    mf = bm_mo.faces.new(mv)
    for loop, uv in zip(mf.loops, ((0, 0), (1, 0), (1, 1), (0, 1))):
        loop[uv_m].uv = uv
    finalize_bmesh(bm_mo, "GT3_Interior_MoTeC", mats["motec"], smooth=False)

    bm_sw = bmesh.new()
    wy, wz = 0.27, 0.735
    bmesh.ops.create_cone(
        bm_sw, cap_ends=True, cap_tris=False, segments=12,
        radius1=0.022, radius2=0.022, depth=0.18,
        matrix=Matrix.Translation((sx, wy + 0.09, wz + 0.02)) @ Matrix.Rotation(math.radians(82), 4, "X"),
    )
    for ang_deg in np.linspace(-75, 75, 10):
        a = math.radians(ang_deg)
        for s_side in (-1, 1):
            bmesh.ops.create_uvsphere(
                bm_sw, u_segments=8, v_segments=6, radius=0.015,
                matrix=Matrix.Translation((sx + s_side * 0.135 * math.cos(a), wy, wz + 0.115 * math.sin(a))),
            )
    bmesh.ops.create_cube(bm_sw, size=1.0, matrix=Matrix.Translation((sx, wy, wz)) @ Matrix.Diagonal((0.18, 0.025, 0.10, 1.0)))
    finalize_bmesh(bm_sw, "GT3_Interior_SteeringWheel", mats["alcantara"])

    bm_yp = bmesh.new()
    bmesh.ops.create_cube(bm_yp, size=1.0, matrix=Matrix.Translation((sx, wy, wz + 0.112)) @ Matrix.Diagonal((0.022, 0.022, 0.022, 1.0)))
    finalize_bmesh(bm_yp, "GT3_Interior_WheelTopStripe", mats["lime"], smooth=False)

    bm_pd = bmesh.new()
    for dx in (-0.11, 0.11):
        bmesh.ops.create_cube(bm_pd, size=1.0, matrix=Matrix.Translation((sx + dx, wy + 0.025, wz + 0.02)) @ Matrix.Diagonal((0.035, 0.008, 0.075, 1.0)))
    finalize_bmesh(bm_pd, "GT3_Interior_PaddleShifters", mats["chrome"], smooth=False)

    bm_rm = bmesh.new()
    bmesh.ops.create_cube(bm_rm, size=1.0, matrix=Matrix.Translation((0.0, 0.34, 1.13)) @ Matrix.Diagonal((0.18, 0.025, 0.048, 1.0)))
    finalize_bmesh(bm_rm, "GT3_Interior_RearviewMirror", mats["satin_black"], smooth=False)

    bm_wp = bmesh.new()
    wp_pts = [Vector((0.02 - 0.28 * (k / 9.0), 0.84 - 0.44 * (k / 9.0),
                      z_roof_at(0.84 - 0.44 * (k / 9.0), 0.02 - 0.28 * (k / 9.0)) + 0.006))
              for k in range(10)]
    for i in range(len(wp_pts) - 1):
        p0, p1 = wp_pts[i], wp_pts[i + 1]
        mid = (p0 + p1) * 0.5
        d = p1 - p0
        rot_q = d.to_track_quat("Y", "Z").to_matrix().to_4x4()
        bmesh.ops.create_cube(bm_wp, size=1.0, matrix=Matrix.Translation(mid) @ rot_q @ Matrix.Diagonal((0.012, d.length + 0.004, 0.010, 1.0)))
    finalize_bmesh(bm_wp, "GT3_Windshield_Wiper", mats["satin_black"], smooth=False)

    return win_net


# =============================================================================
# 13. 4 CENTER-LOCK 10-SPOKE WHEELS & ZERO-CLIPPING MONOBLOC BRAKES
# =============================================================================

def build_single_wheel(name, center, r_outer, width, side, is_front, mats):
    cx, cy, cz = center
    r_rim = r_outer * 0.675
    hw = width * 0.5

    # 1) Lathe-Revolved Profiled Tire (min_z_m == 0.0 exact, upright DUNLOP on all 4 wheels!)
    bm_t = bmesh.new()
    uv_t = bm_t.loops.layers.uv.new("UVMap")
    prof = [
        (-hw * 0.88, r_rim * 0.99),
        (-hw * 1.01, r_rim + (r_outer - r_rim) * 0.45),
        (-hw * 0.95, r_outer - 0.010),
        (-hw * 0.55, r_outer),
        (-hw * 0.48, r_outer - 0.004),
        (-hw * 0.42, r_outer),
        (-hw * 0.04, r_outer),
        ( 0.00,      r_outer - 0.004),
        ( hw * 0.04, r_outer),
        ( hw * 0.42, r_outer),
        ( hw * 0.48, r_outer - 0.004),
        ( hw * 0.55, r_outer),
        ( hw * 0.95, r_outer - 0.010),
        ( hw * 1.02, r_rim + (r_outer - r_rim) * 0.48),
        ( hw * 0.90, r_rim * 0.99),
    ]
    if side < 0:
        prof = [(-px, pr) for (px, pr) in reversed(prof)]

    n_seg = 48
    rings = []
    for s in range(n_seg):
        a = 2.0 * math.pi * s / n_seg
        ca, sa = math.cos(a), math.sin(a)
        rings.append([bm_t.verts.new(Vector((cx + px, cy + pr * ca, cz + pr * sa))) for (px, pr) in prof])

    n_p = len(prof)
    for s in range(n_seg):
        ns = (s + 1) % n_seg
        for ip in range(n_p - 1):
            f = bm_t.faces.new((rings[s][ip], rings[ns][ip], rings[ns][ip + 1], rings[s][ip + 1]))
            is_outer_sw = (ip >= n_p - 4) if side > 0 else (ip <= 2)
            f.material_index = 0 if is_outer_sw else 1
            for loop in f.loops:
                co = loop.vert.co
                dy = (co.y - cy) / r_outer
                dz = (co.z - cz) / r_outer
                u = 0.5 + (-dy * 0.5 if side < 0 else dy * 0.5)
                v = 0.5 + dz * 0.5
                loop[uv_t].uv = (u, v)

    tire_obj = finalize_bmesh(bm_t, f"{name}_Tire", mats["tire_sidewall"])
    tire_obj.data.materials.append(mats["tire_tread"])

    # 2) Satin-Black 10-Spoke Deep-Concave Alloy Rim
    bm_r = bmesh.new()
    b_prof = [
        (-hw * 0.86, r_rim * 0.99),
        ( hw * 0.84, r_rim * 0.99),
        ( hw * 0.90, r_rim * 1.02),
        ( hw * 0.84, r_rim * 0.94),
        (-hw * 0.82, r_rim * 0.92),
    ]
    if side < 0:
        b_prof = [(-px, pr) for (px, pr) in reversed(b_prof)]
    b_rings = []
    for s in range(36):
        a = 2.0 * math.pi * s / 36
        ca, sa = math.cos(a), math.sin(a)
        b_rings.append([bm_r.verts.new(Vector((cx + px, cy + pr * ca, cz + pr * sa))) for (px, pr) in b_prof])
    for s in range(36):
        ns = (s + 1) % 36
        for ip in range(len(b_prof) - 1):
            bm_r.faces.new((b_rings[s][ip], b_rings[ns][ip], b_rings[ns][ip + 1], b_rings[s][ip + 1]))

    hub_x = cx + side * (hw * 0.34)
    outer_spoke_x = cx + side * (hw * 0.80)
    bmesh.ops.create_cone(
        bm_r, cap_ends=True, cap_tris=False, segments=24,
        radius1=0.064, radius2=0.058, depth=0.065,
        matrix=Matrix.Translation((hub_x, cy, cz)) @ Matrix.Rotation(math.radians(90), 4, "Y"),
    )
    for k in range(10):
        pair = k // 2
        off = -0.14 if (k % 2 == 0) else 0.14
        a_out = pair * (2.0 * math.pi / 5.0) + off
        a_in = pair * (2.0 * math.pi / 5.0) + off * 0.35
        p0 = Vector((hub_x + side * 0.015, cy + 0.052 * math.cos(a_in), cz + 0.052 * math.sin(a_in)))
        p1 = Vector((outer_spoke_x, cy + r_rim * 0.94 * math.cos(a_out), cz + r_rim * 0.94 * math.sin(a_out)))
        mid = (p0 + p1) * 0.5
        d = p1 - p0
        rot_q = d.to_track_quat("Z", "X").to_matrix().to_4x4()
        bmesh.ops.create_cube(
            bm_r, size=1.0,
            matrix=Matrix.Translation(mid) @ rot_q @ Matrix.Diagonal((0.020, 0.013, d.length, 1.0)),
        )
    finalize_bmesh(bm_r, f"{name}_Rim", mats["wheel_alloy"])

    # 3) 3D Beveled Anodized-Red Hex Center-Lock Nut
    bm_n = bmesh.new()
    bmesh.ops.create_cone(
        bm_n, cap_ends=True, cap_tris=False, segments=6,
        radius1=0.035, radius2=0.029, depth=0.040,
        matrix=Matrix.Translation((hub_x + side * 0.032, cy, cz)) @ Matrix.Rotation(math.radians(90), 4, "Y"),
    )
    finalize_bmesh(bm_n, f"{name}_CenterLock", mats["red_nut"], smooth=False)

    # 4) Cross-Drilled Brushed-Steel Brake Rotor (cleanly recessed behind 10-spoke rim!)
    bm_br = bmesh.new()
    uv_br = bm_br.loops.layers.uv.new("UVMap")
    r_disc = r_rim * 0.78
    disc_x = cx - side * (hw * 0.22)
    bmesh.ops.create_cone(
        bm_br, cap_ends=True, cap_tris=False, segments=36,
        radius1=r_disc, radius2=r_disc, depth=0.022,
        matrix=Matrix.Translation((disc_x, cy, cz)) @ Matrix.Rotation(math.radians(90), 4, "Y"),
    )
    for f in bm_br.faces:
        for loop in f.loops:
            co = loop.vert.co
            loop[uv_br].uv = (0.5 + (co.y - cy) / (2.0 * r_disc), 0.5 + (co.z - cz) / (2.0 * r_disc))
    finalize_bmesh(bm_br, f"{name}_BrakeRotor", mats["brake_rotor"])

    # 5) Single Watertight Curved Red Monobloc Brake Caliper (clean axial clearance, ZERO clipping!)
    bm_cal = bmesh.new()
    cal_dir = -1.0 if is_front else 1.0
    base_ang = math.pi if cal_dir < 0 else 0.0
    n_arc = 10
    r_in = r_disc * 0.76
    r_out = r_disc * 1.06
    x_in = disc_x - side * 0.020
    x_out = disc_x + side * 0.024
    rings_cal = []
    for i in range(n_arc + 1):
        ang = base_ang + math.radians(-32.0 + 64.0 * (i / n_arc))
        ca, sa = math.cos(ang), math.sin(ang)
        rings_cal.append([
            bm_cal.verts.new(Vector((x_in,  cy + r_in  * ca, cz + r_in  * sa))),
            bm_cal.verts.new(Vector((x_out, cy + r_in  * ca, cz + r_in  * sa))),
            bm_cal.verts.new(Vector((x_out, cy + r_out * ca, cz + r_out * sa))),
            bm_cal.verts.new(Vector((x_in,  cy + r_out * ca, cz + r_out * sa))),
        ])
    for i in range(n_arc):
        for k in range(4):
            nk = (k + 1) % 4
            bm_cal.faces.new((rings_cal[i][k], rings_cal[i + 1][k], rings_cal[i + 1][nk], rings_cal[i][nk]))
    bm_cal.faces.new(rings_cal[0])
    bm_cal.faces.new(list(reversed(rings_cal[-1])))
    finalize_bmesh(bm_cal, f"{name}_BrakeCaliper", mats["red_caliper"], smooth=False)
    return tire_obj


def build_all_wheels(mats):
    tires = []
    specs = [
        ("GT3_Wheel_FL", (-X_WHEEL_F, Y_FRONT_AXLE, R_TIRE_F), R_TIRE_F, W_TIRE_F, -1, True),
        ("GT3_Wheel_FR", ( X_WHEEL_F, Y_FRONT_AXLE, R_TIRE_F), R_TIRE_F, W_TIRE_F,  1, True),
        ("GT3_Wheel_RL", (-X_WHEEL_R, Y_REAR_AXLE,  R_TIRE_R), R_TIRE_R, W_TIRE_R, -1, False),
        ("GT3_Wheel_RR", ( X_WHEEL_R, Y_REAR_AXLE,  R_TIRE_R), R_TIRE_R, W_TIRE_R,  1, False),
    ]
    for name, c, r, w, side, is_f in specs:
        tires.append(build_single_wheel(name, c, r, w, side, is_f, mats))
    return tires


# =============================================================================
# 14. STRICTLY CLAMPED SURFACE-CONFORMING UPRIGHT VINYL DECALS
# =============================================================================

def build_projected_decal(body_eval, name, mat, u_pts, v_pts, ray_fn, fallback_fn, n_offset=0.0025):
    """Project an (nu x nv) quad patch onto body_eval; misses clamp cleanly to body skin."""
    bm = bmesh.new()
    uv_l = bm.loops.layers.uv.new("UVMap")
    nu, nv = len(u_pts), len(v_pts)
    grid = []
    for iv, vv in enumerate(v_pts):
        row = []
        for iu, uu in enumerate(u_pts):
            orig, d_vec = ray_fn(uu, vv)
            hit, loc, norm, _ = body_eval.ray_cast(orig, d_vec.normalized())
            p = (loc + norm.normalized() * n_offset) if hit else fallback_fn(uu, vv)
            row.append(bm.verts.new(p))
        grid.append(row)
    for iv in range(nv - 1):
        for iu in range(nu - 1):
            f = bm.faces.new((grid[iv][iu], grid[iv][iu + 1], grid[iv + 1][iu + 1], grid[iv + 1][iu]))
            uvs = [
                (iu / (nu - 1.0), iv / (nv - 1.0)),
                ((iu + 1) / (nu - 1.0), iv / (nv - 1.0)),
                ((iu + 1) / (nu - 1.0), (iv + 1) / (nv - 1.0)),
                (iu / (nu - 1.0), (iv + 1) / (nv - 1.0)),
            ]
            for loop, uv in zip(f.loops, uvs):
                loop[uv_l].uv = uv
    return finalize_bmesh(bm, name, mat)


def build_surface_decals(body_eval, mats):
    for side, tag in ((-1, "L"), (1, "R")):
        # 1) Upright #17 Door Panels (both sides — preserved from v8!)
        u_vals = np.linspace(0.36, -0.34, 10) if side < 0 else np.linspace(-0.34, 0.36, 10)
        v_vals = np.linspace(0.24, 0.72, 8)
        build_projected_decal(
            body_eval, f"GT3_Decal_Door17_{tag}", mats["decal_door17"],
            u_vals, v_vals,
            lambda y, z, s=side: (Vector((s * 1.40, y, z)), Vector((-s, 0.0, 0.0))),
            lambda y, z, s=side: Vector((s * (hw_haunch(y) + 0.002), y, z)),
            n_offset=0.0028,
        )

        # 2) Bold 'D' Arrow + Twin Diagonal Carbon Stripes flowing into rear scoop
        u_d = np.linspace(-0.34, -0.74, 8) if side < 0 else np.linspace(-0.74, -0.34, 8)
        v_d = np.linspace(0.22, 0.72, 8)
        build_projected_decal(
            body_eval, f"GT3_Decal_DArrow_{tag}", mats["decal_d_arrow"],
            u_d, v_d,
            lambda y, z, s=side: (Vector((s * 1.40, y, z)), Vector((-s, 0.0, 0.0))),
            lambda y, z, s=side: Vector((s * (hw_haunch(y) + 0.002), y, z)),
            n_offset=0.0026,
        )

        # 3) Lower Front Bumper GRAN TURISMO (shifted +0.10m forward & slightly narrower — unclipped!)
        u_gt = np.linspace(2.12, 1.86, 8) if side < 0 else np.linspace(1.86, 2.12, 8)
        v_gt = np.linspace(0.29, 0.38, 5)
        build_projected_decal(
            body_eval, f"GT3_Decal_BumperGT_{tag}", mats["decal_bumper_gt"],
            u_gt, v_gt,
            lambda y, z, s=side: (Vector((s * 1.35, y, z)), Vector((-s, -0.22, 0.0))),
            lambda y, z, s=side: Vector((s * (hw_haunch(y) + 0.002), y, z)),
            n_offset=0.0028,
        )

    # 4) Upper Yellow Nose DUNLOP (flipped u: +0.42 -> -0.42 so it reads upright from front!)
    u_dn = np.linspace(0.42, -0.42, 12)
    v_dn = np.linspace(2.14, 1.92, 6)
    build_projected_decal(
        body_eval, "GT3_Decal_Nose_DUNLOP", mats["decal_nose_dunlop"],
        u_dn, v_dn,
        lambda x, y: (Vector((x, y, 1.40)), Vector((0.0, 0.0, -1.0))),
        lambda x, y: Vector((x, y, z_centerline(y) + 0.003)),
        n_offset=0.0030,
    )

    # 5) Upright GRAN TURISMO Windshield Sunstrip (flipped u: +rw -> -rw so it reads upright!)
    bm_ss = bmesh.new()
    uv_ss = bm_ss.loops.layers.uv.new("UVMap")
    ys_ss = np.linspace(0.39, 0.25, 5)
    grid_ss = []
    for y in ys_ss:
        rw = hw_roof_rail(y) * 0.96
        xs_ss = np.linspace(rw, -rw, 14)
        grid_ss.append([bm_ss.verts.new(Vector((x, y, z_roof_at(y, x) + 0.001))) for x in xs_ss])
    for iy in range(len(grid_ss) - 1):
        for ix in range(len(grid_ss[0]) - 1):
            f = bm_ss.faces.new((grid_ss[iy][ix], grid_ss[iy][ix + 1], grid_ss[iy + 1][ix + 1], grid_ss[iy + 1][ix]))
            nu, nv = len(grid_ss[0]) - 1, len(grid_ss) - 1
            for loop, uv in zip(f.loops, [
                (ix / nu, iy / nv), ((ix + 1) / nu, iy / nv),
                ((ix + 1) / nu, (iy + 1) / nv), (ix / nu, (iy + 1) / nv),
            ]):
                loop[uv_ss].uv = uv
    finalize_bmesh(bm_ss, "GT3_Windshield_Sunstrip", mats["decal_sunstrip"])


# =============================================================================
# 15. BRIGHT LIGHT-GREY STUDIO CYCLORAMA, 3-POINT SOFTBOXES & CAMERAS
# =============================================================================

def build_studio_and_lighting(mats):
    bm = bmesh.new()
    n_rad = 18
    n_ang = 48
    rings = []
    for ir in range(1, n_rad + 1):
        t = ir / float(n_rad)
        if t < 0.55:
            r = 30.0 * (t / 0.55)
            z = 0.0
        else:
            u = (t - 0.55) / 0.45
            ang = u * math.pi * 0.5
            r = 30.0 + 9.0 * math.sin(ang)
            z = 9.0 * (1.0 - math.cos(ang)) + 15.0 * (u ** 2.2)
        rings.append([bm.verts.new(Vector((r * math.cos(2.0 * math.pi * ia / n_ang),
                                           r * math.sin(2.0 * math.pi * ia / n_ang), z)))
                      for ia in range(n_ang)])
    center_v = bm.verts.new(Vector((0.0, 0.0, 0.0)))
    for ia in range(n_ang):
        nia = (ia + 1) % n_ang
        bm.faces.new((center_v, rings[0][ia], rings[0][nia]))
    for ir in range(n_rad - 1):
        for ia in range(n_ang):
            nia = (ia + 1) % n_ang
            bm.faces.new((rings[ir][ia], rings[ir + 1][ia], rings[ir + 1][nia], rings[ir][nia]))
    finalize_bmesh(bm, "Studio_Cyclorama", mats["studio"], col_name=STUDIO_COLLECTION_NAME)

    world = bpy.data.worlds.new("GT3_Studio_World")
    bpy.context.scene.world = world
    if not world.node_tree:
        try:
            world.use_nodes = True
        except Exception:
            pass
    if world.node_tree:
        bg = world.node_tree.nodes.get("Background")
        if bg:
            bg.inputs["Color"].default_value = (0.76, 0.77, 0.78, 1.0)
            bg.inputs["Strength"].default_value = 0.55

    def add_softbox(name, loc, target, energy, size_x, size_y, color=(1.0, 1.0, 1.0)):
        ldata = bpy.data.lights.new(name=name, type="AREA")
        ldata.shape = "RECTANGLE"
        ldata.size = size_x
        ldata.size_y = size_y
        ldata.energy = energy
        ldata.color = color
        lobj = bpy.data.objects.new(name=name, object_data=ldata)
        lobj.location = Vector(loc)
        lobj.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
        link_obj(lobj, STUDIO_COLLECTION_NAME)
        return lobj

    add_softbox("Light_Overhead_Softbox", (0.0, 0.25, 5.4), (0.0, 0.0, 0.6), 1450.0, 9.5, 4.0)
    add_softbox("Light_Key_FrontLeft", (-6.2, 5.2, 3.2), (0.0, 0.2, 0.55), 1150.0, 5.2, 3.0, (1.0, 0.99, 0.97))
    add_softbox("Light_Rim_RearRight", (6.5, -5.5, 3.0), (0.0, -0.3, 0.6), 620.0, 5.5, 2.8, (0.97, 0.98, 1.0))
    add_softbox("Light_Fill_RearLeft", (-6.0, -5.2, 2.6), (0.0, -0.5, 0.55), 480.0, 4.5, 2.5)
    add_softbox("Light_Backdrop_Wash_1", (0.0, 0.0, 8.5), (12.0, -12.0, 4.0), 4200.0, 14.0, 8.0)
    add_softbox("Light_Backdrop_Wash_2", (0.0, 0.0, 8.5), (-12.0, 12.0, 4.0), 3600.0, 14.0, 8.0)


def configure_render(samples, res_x, res_y):
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.02
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    scene.cycles.max_bounces = 8
    scene.cycles.diffuse_bounces = 4
    scene.cycles.glossy_bounces = 4
    scene.cycles.transmission_bounces = 6
    scene.cycles.transparent_max_bounces = 10
    scene.render.resolution_x = res_x
    scene.render.resolution_y = res_y
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"

    try:
        scene.view_settings.view_transform = "AgX"
        scene.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        try:
            scene.view_settings.view_transform = "AgX"
            scene.view_settings.look = "None"
        except Exception:
            pass
    scene.view_settings.exposure = -0.42


def make_camera(name, loc, target, lens=52.0):
    cdata = bpy.data.cameras.new(name)
    cdata.lens = lens
    cdata.sensor_width = 36.0
    cdata.clip_start = 0.05
    cdata.clip_end = 200.0
    cobj = bpy.data.objects.new(name, cdata)
    cobj.location = Vector(loc)
    cobj.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    link_obj(cobj, STUDIO_COLLECTION_NAME)
    return cobj


# =============================================================================
# 16. SANITY CHECKS, TEXTURE STATS, METRICS & GLB EXPORT
# =============================================================================

def compute_car_metrics():
    depsgraph = bpy.context.evaluated_depsgraph_get()
    col = bpy.data.collections.get(CAR_COLLECTION_NAME)
    total_tris = 0
    total_objs = 0
    min_co = Vector((1e9, 1e9, 1e9))
    max_co = Vector((-1e9, -1e9, -1e9))
    sub_boxes = {}

    for obj in col.objects:
        if obj.type != "MESH":
            continue
        total_objs += 1
        ev = obj.evaluated_get(depsgraph)
        mesh = ev.to_mesh()
        mesh.calc_loop_triangles()
        total_tris += len(mesh.loop_triangles)
        omin = Vector((1e9, 1e9, 1e9))
        omax = Vector((-1e9, -1e9, -1e9))
        mat_w = ev.matrix_world
        for v in mesh.vertices:
            wco = mat_w @ v.co
            for i in range(3):
                if wco[i] < omin[i]:
                    omin[i] = wco[i]
                if wco[i] > omax[i]:
                    omax[i] = wco[i]
                if wco[i] < min_co[i]:
                    min_co[i] = wco[i]
                if wco[i] > max_co[i]:
                    max_co[i] = wco[i]
        ev.to_mesh_clear()
        sub_boxes[obj.name] = (omin, omax)

    dims = max_co - min_co
    return {
        "total_car_tris": int(total_tris),
        "total_objects": int(total_objs),
        "blender_version": bpy.app.version_string,
        "dimensions_xyz_m": [round(dims.x, 4), round(dims.y, 4), round(dims.z, 4)],
        "min_z_m": round(min_co.z, 5),
        "sub_boxes": sub_boxes,
    }


def print_sanity_summary(metrics, hl_surf_l):
    sb = metrics["sub_boxes"]
    print("\n================ GT3 v9 SUB-ASSEMBLY & TEXTURE SANITY SUMMARY ================")
    print(f"Blender Version : {metrics['blender_version']}")
    print(f"Car Objects     : {metrics['total_objects']} | Evaluated Tris: {metrics['total_car_tris']:,}")
    print(f"Dimensions XYZ  : {metrics['dimensions_xyz_m']} m")
    print(f"Global min_z_m  : {metrics['min_z_m']:.5f} m (target == 0.00000)")

    for wname in ("GT3_Wheel_FL_Tire", "GT3_Wheel_FR_Tire", "GT3_Wheel_RL_Tire", "GT3_Wheel_RR_Tire"):
        if wname in sb:
            print(f"  {wname:24s}: min_z={sb[wname][0].z:.5f} m, max_z={sb[wname][1].z:.4f} m")

    roof_max_z = sb["GT3_Roof_Panel"][1].z if "GT3_Roof_Panel" in sb else 1.28
    net_max_z = sb["GT3_Interior_WindowNet"][1].z if "GT3_Interior_WindowNet" in sb else 0.0
    cage_max_z = sb["GT3_Interior_RollCage"][1].z if "GT3_Interior_RollCage" in sb else 0.0
    hl_max_z = sb["GT3_Headlight_Cover_L"][1].z if "GT3_Headlight_Cover_L" in sb else 0.0
    louver_max_z = sb["GT3_Front_Fender_Louvers"][1].z if "GT3_Front_Fender_Louvers" in sb else 0.0

    print(f"  Roof Panel max_z        : {roof_max_z:.4f} m")
    print(f"  Window Net max_z        : {net_max_z:.4f} m  (<= roof: {net_max_z <= roof_max_z - 0.02})")
    print(f"  Roll Cage  max_z        : {cage_max_z:.4f} m  (<= roof: {cage_max_z <= roof_max_z - 0.02})")
    print(f"  Headlight L surface z   : {hl_surf_l.z:.4f} m | Cover max_z: {hl_max_z:.4f} m")
    print(f"  Fender Louvers max_z    : {louver_max_z:.4f} m")
    print("  Generated Texture RGB/A Stats (disk PNG -> reload -> pack):")
    for tname, st in TEXTURE_STATS.items():
        print(
            f"    {tname:22s} {st['shape'][1]:4d}x{st['shape'][0]:<4d} | "
            f"RGB(min={st['rgb_min']:.3f}, mean={st['rgb_mean']:.3f}, max={st['rgb_max']:.3f}) | "
            f"A(min={st['a_min']:.3f}, mean={st['a_mean']:.3f}, max={st['a_max']:.3f})"
        )
    print("==============================================================================\n")

    assert net_max_z <= roof_max_z - 0.015, f"Window net ({net_max_z:.3f}) pokes above roof ({roof_max_z:.3f})!"
    assert cage_max_z <= roof_max_z - 0.015, f"Roll cage ({cage_max_z:.3f}) pokes above roof ({roof_max_z:.3f})!"
    assert abs(metrics["min_z_m"]) < 0.005, f"Car min_z_m ({metrics['min_z_m']:.5f}) is not grounded at 0.0!"


def export_glb(out_dir, metrics):
    col = bpy.data.collections.get(CAR_COLLECTION_NAME)
    bpy.ops.object.select_all(action="DESELECT")
    for obj in col.objects:
        obj.select_set(True)
    glb_path = os.path.join(out_dir, "gt3_racecar.glb")
    t0 = time.time()
    bpy.ops.export_scene.gltf(
        filepath=glb_path,
        export_format="GLB",
        use_selection=True,
        export_apply=True,
        export_yup=True,
    )
    dt = time.time() - t0
    out_meta = {
        "total_car_tris": metrics["total_car_tris"],
        "total_objects": metrics["total_objects"],
        "blender_version": metrics["blender_version"],
        "dimensions_xyz_m": metrics["dimensions_xyz_m"],
        "min_z_m": metrics["min_z_m"],
        "glb_path": glb_path,
        "glb_size_bytes": os.path.getsize(glb_path) if os.path.exists(glb_path) else 0,
        "export_s": round(dt, 2),
        "texture_stats": TEXTURE_STATS,
    }
    with open(os.path.join(out_dir, "gt3_export_metrics.json"), "w") as f:
        json.dump(out_meta, f, indent=2)
    print(f"[EXPORT] Wrote {glb_path} ({out_meta['glb_size_bytes']:,} bytes) in {dt:.2f}s")


# =============================================================================
# 17. MAIN ENTRY POINT
# =============================================================================

def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    tex_dir = os.path.join(args.out, "_tex_cache")
    os.makedirs(tex_dir, exist_ok=True)

    clear_scene()
    mats = build_materials(tex_dir)

    body_obj = build_body_shell(mats)
    build_hood_extractor_internals(mats)
    build_greenhouse(mats)

    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    body_eval = body_obj.evaluated_get(depsgraph)

    _, _, hl_surf_l, hl_frame_l = build_headlight_unit(body_eval, mats, side=-1)
    _, _, _, hl_frame_r = build_headlight_unit(body_eval, mats, side=1)

    build_front_bumper_and_aero(mats)
    build_fender_louvers(body_eval, mats)
    build_side_skirts_and_rear_scoop(body_eval, mats)
    build_wing_mirrors(mats)
    build_rear_fascia_and_wing(body_eval, mats)

    build_interior_cockpit(mats)
    build_all_wheels(mats)
    build_surface_decals(body_eval, mats)

    # Bake Mirror+Subsurf and open headlight, cockpit, rear scoop, front grille & rear valance cavities
    bake_and_cut_body_openings(body_obj, [hl_frame_l, hl_frame_r], mats)

    build_studio_and_lighting(mats)
    configure_render(args.samples, args.res_x, args.res_y)

    bpy.context.view_layer.update()
    metrics = compute_car_metrics()
    print_sanity_summary(metrics, hl_surf_l)

    if args.shot == "export":
        export_glb(args.out, metrics)
        return

    shots = {
        "1": (
            "shot_01_front_3quarter.png",
            make_camera("Cam_Shot1", (-5.65, 6.05, 1.24), (0.0, -0.02, 0.56), lens=52.0),
        ),
        "2": (
            "shot_02_side_profile.png",
            make_camera("Cam_Shot2", (-8.50, 0.0, 0.72), (0.0, 0.0, 0.64), lens=55.0),
        ),
        "3": (
            "shot_03_rear_3quarter.png",
            make_camera("Cam_Shot3", (-5.55, -5.95, 1.26), (0.0, -0.05, 0.60), lens=52.0),
        ),
        "4": (
            "shot_04_detail_wheel_headlight.png",
            make_camera("Cam_Shot4", (-2.55, 2.65, 0.88), (-0.78, 1.48, 0.48), lens=60.0),
        ),
    }

    to_run = ["1", "2", "3", "4"] if args.shot == "all" else [args.shot]
    scene = bpy.context.scene
    for s_key in to_run:
        fname, cam = shots[s_key]
        scene.camera = cam
        out_png = os.path.join(args.out, fname)
        scene.render.filepath = out_png
        t0 = time.time()
        bpy.ops.render.render(write_still=True)
        render_s = round(time.time() - t0, 2)
        shot_meta = {
            "total_car_tris": metrics["total_car_tris"],
            "total_objects": metrics["total_objects"],
            "blender_version": metrics["blender_version"],
            "dimensions_xyz_m": metrics["dimensions_xyz_m"],
            "min_z_m": metrics["min_z_m"],
            "render_s": render_s,
            "shot": s_key,
            "output_png": out_png,
        }
        meta_path = os.path.join(args.out, f"gt3_metrics_shot_{s_key}.json")
        with open(meta_path, "w") as f:
            json.dump(shot_meta, f, indent=2)
        print(f"[RENDER] Shot {s_key} -> {out_png} ({render_s}s)")


if __name__ == "__main__":
    main()
