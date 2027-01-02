#!/usr/bin/env python3
"""
build_gt3_car.py (v7) — Procedural Porsche 911 GT3 R (#17) for Headless Blender 5.0.1
Spline-lofted compound-curved bodywork, smooth 911 teardrop greenhouse, deep U-shaped
hood extractor, 6-layer tangent-mounted 3D LED Matrix headlights, full clamped cockpit,
center-lock 10-spoke wheels with cross-drilled brakes, pure-NumPy 2048x2048 livery,
and bright light-grey studio cyclorama (Cycles + OIDN + AgX).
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
from mathutils import Euler, Matrix, Vector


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
    parser = argparse.ArgumentParser(description="Build & render Porsche 911 GT3 R v7")
    parser.add_argument("--out", type=str, default="./out_gt3_v7")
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
    h00 = 2 * t3 - 3 * t2 + 1
    h10 = t3 - 2 * t2 + t
    h01 = -2 * t3 + 3 * t2
    h11 = t3 - t2
    return h00 * y0 + h10 * h * m0 + h01 * y1 + h11 * h * m1


def smoothstep(edge0, edge1, x):
    t = max(0.0, min(1.0, (x - edge0) / max(edge1 - edge0, 1e-8)))
    return t * t * (3.0 - 2.0 * t)


# Longitudinal control curves (Y from rear -2.28 to front +2.28)
CTRL_Z_SILL = [
    (-2.28, 0.240),
    (-2.05, 0.165),
    (-1.65, 0.115),
    (-0.75, 0.105),
    (0.00, 0.105),
    (0.80, 0.105),
    (1.70, 0.110),
    (2.15, 0.125),
    (2.28, 0.190),
]

CTRL_Z_CENTERLINE = [
    (-2.28, 0.640),
    (-2.12, 0.840),
    (-1.82, 0.905),
    (-1.35, 0.945),
    (-0.80, 0.960),
    (0.00, 0.870),
    (0.75, 0.855),
    (1.05, 0.780),
    (1.45, 0.680),
    (1.85, 0.545),
    (2.14, 0.390),
    (2.28, 0.265),
]

CTRL_Z_FENDER_PEAK = [
    (-2.28, 0.620),
    (-2.05, 0.825),
    (-1.55, 0.920),
    (-1.15, 0.935),
    (-0.65, 0.895),
    (0.05, 0.870),
    (0.72, 0.865),
    (1.22, 0.860),  # Iconic raised 911 front fender barrel
    (1.60, 0.785),
    (1.92, 0.635),
    (2.16, 0.440),
    (2.28, 0.265),
]

CTRL_Z_BELTLINE = [
    (-2.28, 0.630),
    (-2.00, 0.835),
    (-1.50, 0.910),
    (-0.90, 0.900),
    (-0.20, 0.875),
    (0.45, 0.865),
    (0.85, 0.845),
    (1.28, 0.790),
    (1.68, 0.680),
    (2.05, 0.455),
    (2.28, 0.265),
]

CTRL_HW_SILL = [
    (-2.28, 0.560),
    (-2.05, 0.830),
    (-1.60, 0.945),
    (-1.20, 0.980),
    (-0.65, 0.910),
    (0.05, 0.895),
    (0.72, 0.915),
    (1.28, 0.955),
    (1.75, 0.925),
    (2.08, 0.815),
    (2.24, 0.620),
    (2.28, 0.440),
]

CTRL_HW_HAUNCH = [
    (-2.28, 0.620),
    (-2.05, 0.880),
    (-1.60, 0.990),
    (-1.20, 1.025),  # Muscular 911 GT3 R rear haunch
    (-0.65, 0.960),
    (0.05, 0.930),   # Pinched waist at doors
    (0.72, 0.950),
    (1.28, 1.005),   # Wide front GT3 R fender flare
    (1.75, 0.960),
    (2.08, 0.845),
    (2.24, 0.640),
    (2.28, 0.440),
]

CTRL_HW_SHOULDER = [
    (-2.28, 0.550),
    (-2.05, 0.800),
    (-1.60, 0.900),
    (-1.15, 0.920),
    (-0.55, 0.865),
    (0.10, 0.835),
    (0.75, 0.855),
    (1.28, 0.895),
    (1.75, 0.845),
    (2.08, 0.720),
    (2.24, 0.540),
    (2.28, 0.380),
]

# Greenhouse (Classic continuous 911 teardrop dome from y=+0.86 to y=-1.86)
CTRL_Z_ROOF_CENTER = [
    (-1.86, 0.895),
    (-1.55, 0.965),
    (-1.18, 1.065),
    (-0.78, 1.180),
    (-0.38, 1.255),
    (-0.04, 1.278),  # Smooth domed peak over driver
    (0.26, 1.245),   # Windshield header — tangent continuous
    (0.56, 1.075),
    (0.86, 0.845),   # Windshield base
]

CTRL_HW_ROOF_RAIL = [
    (-1.86, 0.520),
    (-1.55, 0.555),
    (-1.15, 0.585),
    (-0.72, 0.605),
    (-0.30, 0.618),
    (0.05, 0.615),
    (0.32, 0.595),
    (0.60, 0.640),
    (0.86, 0.705),
]

CTRL_HW_GLASS_BASE = [
    (-1.86, 0.640),
    (-1.45, 0.735),
    (-0.95, 0.790),
    (-0.40, 0.815),
    (0.15, 0.805),
    (0.55, 0.785),
    (0.86, 0.740),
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
# 3. BLENDER HELPERS & SCENE MANAGEMENT
# =============================================================================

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


def numpy_to_blender_image(name, rgba_float, colorspace="sRGB"):
    """Upload an (H, W, 4) float32 numpy array [0..1] into a packed Blender Image."""
    h, w, _ = rgba_float.shape
    if name in bpy.data.images:
        bpy.data.images.remove(bpy.data.images[name])
    img = bpy.data.images.new(name, width=w, height=h, alpha=True)
    flipped = np.ascontiguousarray(rgba_float[::-1, :, :], dtype=np.float32)
    img.pixels.foreach_set(flipped.ravel())
    try:
        img.colorspace_settings.name = colorspace
    except Exception:
        pass
    img.pack()
    return img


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
    """Draw anti-aliased upright vector text centered at (cx, cy) (y=0 top)."""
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


def gen_body_livery_tex(size=2048):
    """
    2048x2048 sRGB top-down/UV body livery:
      u in [0..1] maps X from -1.08 to +1.08
      v in [0..1] maps Y from -2.32 (rear) to +2.32 (front)
    """
    lime = np.array([0.722, 0.776, 0.055, 1.0], dtype=np.float32)    # #B8C60E
    carbon = np.array([0.067, 0.075, 0.086, 1.0], dtype=np.float32)  # #111316
    img = np.empty((size, size, 4), dtype=np.float32)
    img[:, :] = lime

    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    x_m = (xx / (size - 1.0) - 0.5) * 2.16
    y_m = (0.5 - yy / (size - 1.0)) * 4.64
    ax = np.abs(x_m)

    hood_center = (y_m > 0.76) & (y_m < 1.68) & (ax < 0.34)
    stripe_band = (y_m > 1.35) & (y_m < 2.12) & (ax > 0.20) & (ax < 0.42)
    taper_center = (y_m > 1.55) & (y_m < 1.98) & (ax < 0.30 - 0.22 * (y_m - 1.55))
    rear_sweep = (y_m < -0.78 - 0.55 * (1.0 - np.clip(ax / 0.95, 0.0, 1.0))) & (ax > 0.48)
    rear_deck_center = (y_m < -1.78) & (ax < 0.65)
    fender_louver_patch = (y_m > 1.02) & (y_m < 1.52) & (ax > 0.64) & (ax < 0.94)

    mask_carbon = (
        hood_center | stripe_band | taper_center | rear_sweep | rear_deck_center | fender_louver_patch
    )

    weave = 0.014 * np.sin((xx + yy) * 0.65) * np.sin((xx - yy) * 0.65)
    for c in range(3):
        img[:, :, c] = np.where(mask_carbon, np.clip(carbon[c] + weave, 0.02, 0.15), img[:, :, c])

    return numpy_to_blender_image("GT3_Livery_2K", img, colorspace="sRGB")


def gen_door_number_decal(size=1024):
    """Crisp #17 door panel with GRAN TURISMO top band, DUNLOP bottom band, and border."""
    img = np.zeros((size, size, 4), dtype=np.float32)
    pad_x, pad_y = int(size * 0.10), int(size * 0.08)
    x0, x1 = pad_x, size - pad_x
    y0, y1 = pad_y, size - pad_y

    lime_bg = np.array([0.74, 0.80, 0.07, 1.0], dtype=np.float32)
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

    return numpy_to_blender_image("GT3_Door_Number_17", img, colorspace="sRGB")


def gen_text_decal(name, text, w=1024, h=256, fg=(0.04, 0.045, 0.05, 1.0),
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
    return numpy_to_blender_image(name, img, colorspace="sRGB")


def gen_d_arrow_decal(size=512):
    """Angled Dunlop 'D' arrow emblem flowing into the rear brake scoop."""
    img = np.zeros((size, size, 4), dtype=np.float32)
    black = (0.04, 0.045, 0.05, 1.0)
    draw_capsule_aa(img, (size * 0.14, size * 0.22), (size * 0.62, size * 0.22), size * 0.045, black)
    draw_capsule_aa(img, (size * 0.62, size * 0.22), (size * 0.86, size * 0.50), size * 0.045, black)
    draw_capsule_aa(img, (size * 0.86, size * 0.50), (size * 0.62, size * 0.78), size * 0.045, black)
    draw_capsule_aa(img, (size * 0.62, size * 0.78), (size * 0.14, size * 0.78), size * 0.045, black)
    draw_capsule_aa(img, (size * 0.14, size * 0.78), (size * 0.14, size * 0.22), size * 0.045, black)
    draw_text_aa(img, "D", size * 0.48, size * 0.50, size * 0.28, size * 0.36, size * 0.036, black, italic=0.14)
    return numpy_to_blender_image("GT3_D_Arrow_Decal", img, colorspace="sRGB")


def gen_tire_sidewall_tex(size=1024):
    """1024x1024 tire sidewall texture with upright yellow DUNLOP arcs at top & bottom."""
    img = np.empty((size, size, 4), dtype=np.float32)
    rubber = np.array([0.078, 0.082, 0.090, 1.0], dtype=np.float32)
    yellow = np.array([0.86, 0.88, 0.09, 1.0], dtype=np.float32)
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

    return numpy_to_blender_image("GT3_Tire_Sidewall", img, colorspace="sRGB")


def gen_brake_rotor_tex(size=1024):
    """Cross-drilled brushed-steel brake rotor texture via pure NumPy."""
    img = np.ones((size, size, 4), dtype=np.float32)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    cx = cy = size * 0.5
    dx = (xx - cx) / (size * 0.5)
    dy = (yy - cy) / (size * 0.5)
    r = np.sqrt(dx * dx + dy * dy)
    ang = np.arctan2(dy, dx)

    steel = 0.56 + 0.06 * np.sin(r * 160.0) + 0.04 * np.cos(ang * 2.0)
    hat_mask = r < 0.44
    steel = np.where(hat_mask, 0.14, steel)

    hole_mask = np.zeros_like(r, dtype=bool)
    for k in range(12):
        base_a = k * (2.0 * math.pi / 12.0)
        for j in range(4):
            hr = 0.54 + j * 0.105
            ha = base_a + j * 0.095
            hx = hr * math.cos(ha)
            hy = hr * math.sin(ha)
            d2 = (dx - hx) ** 2 + (dy - hy) ** 2
            hole_mask |= d2 < (0.017 ** 2)

    steel = np.where(hole_mask, 0.03, steel)
    img[:, :, 0] = np.clip(steel, 0.02, 0.85)
    img[:, :, 1] = np.clip(steel * 0.99, 0.02, 0.85)
    img[:, :, 2] = np.clip(steel * 1.02, 0.02, 0.88)
    img[:, :, 3] = 1.0
    return numpy_to_blender_image("GT3_Brake_Rotor", img, colorspace="sRGB")


def gen_motec_display_tex(w=512, h=256):
    """Glowing MoTeC digital lap-timer display + green/yellow/red RPM shift LED bar."""
    img = np.zeros((h, w, 4), dtype=np.float32)
    img[:, :] = np.array([0.02, 0.03, 0.04, 1.0], dtype=np.float32)

    for i in range(12):
        x0 = int(w * (0.06 + i * 0.075))
        x1 = int(x0 + w * 0.055)
        y0, y1 = int(h * 0.08), int(h * 0.22)
        if i < 5:
            col = (0.08, 0.95, 0.18, 1.0)
        elif i < 9:
            col = (0.98, 0.85, 0.06, 1.0)
        else:
            col = (0.98, 0.10, 0.08, 1.0)
        img[y0:y1, x0:x1] = col

    draw_text_aa(img, "3", w * 0.50, h * 0.62, w * 0.16, h * 0.48, 7.0, (0.98, 0.92, 0.12, 1.0), italic=0.05)
    draw_text_aa(img, "248", w * 0.20, h * 0.56, w * 0.055, h * 0.22, 4.0, (0.15, 0.92, 0.98, 1.0), italic=0.05)
    draw_text_aa(img, "1:42.8", w * 0.80, h * 0.56, w * 0.042, h * 0.18, 3.2, (0.95, 0.95, 0.95, 1.0), italic=0.04)
    return numpy_to_blender_image("GT3_MoTeC_Display", img, colorspace="sRGB")


# =============================================================================
# 5. PBR MATERIALS LIBRARY (BLENDER 5.0.1)
# =============================================================================

def build_materials():
    mats = {}

    def make_principled(name):
        if name in bpy.data.materials:
            bpy.data.materials.remove(bpy.data.materials[name])
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        nt = m.node_tree
        bsdf = nt.nodes.get("Principled BSDF")
        return m, nt, bsdf

    # 1) Main Body Livery (Acid Lime-Yellow #B8C60E + Matte Carbon via 2K texture)
    # Calibrated Roughness=0.18, Coat Roughness=0.04 -> crisp reflections, ZERO decklid blowout
    m_body, nt, bsdf = make_principled("Mat_Body_Livery")
    tex_img = gen_body_livery_tex(2048)
    n_tex = nt.nodes.new("ShaderNodeTexImage")
    n_tex.image = tex_img
    n_uv = nt.nodes.new("ShaderNodeUVMap")
    n_uv.uv_map = "LiveryUV"
    nt.links.new(n_uv.outputs["UV"], n_tex.inputs["Vector"])
    nt.links.new(n_tex.outputs["Color"], bsdf.inputs["Base Color"])

    n_bw = nt.nodes.new("ShaderNodeRGBToBW")
    nt.links.new(n_tex.outputs["Color"], n_bw.inputs["Color"])

    n_cr_r = nt.nodes.new("ShaderNodeValToRGB")
    n_cr_r.color_ramp.elements[0].position = 0.15
    n_cr_r.color_ramp.elements[0].color = (0.38, 0.38, 0.38, 1.0)
    n_cr_r.color_ramp.elements[1].position = 0.35
    n_cr_r.color_ramp.elements[1].color = (0.18, 0.18, 0.18, 1.0)
    nt.links.new(n_bw.outputs["Val"], n_cr_r.inputs["Fac"])
    nt.links.new(n_cr_r.outputs["Color"], bsdf.inputs["Roughness"])

    n_cr_c = nt.nodes.new("ShaderNodeValToRGB")
    n_cr_c.color_ramp.elements[0].position = 0.15
    n_cr_c.color_ramp.elements[0].color = (0.20, 0.20, 0.20, 1.0)
    n_cr_c.color_ramp.elements[1].position = 0.35
    n_cr_c.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)
    nt.links.new(n_bw.outputs["Val"], n_cr_c.inputs["Fac"])
    if "Coat Weight" in bsdf.inputs:
        nt.links.new(n_cr_c.outputs["Color"], bsdf.inputs["Coat Weight"])

    set_bsdf(bsdf, "Metallic", 0.08)
    set_bsdf(bsdf, "Coat Roughness", 0.04)
    set_bsdf(bsdf, "Specular IOR Level", 0.55)
    mats["body"] = m_body

    # 2) Solid Acid Lime-Yellow Paint (mirror caps, wing endplate accents)
    m, _, bsdf = make_principled("Mat_Lime_Paint")
    set_bsdf(bsdf, "Base Color", (0.52, 0.60, 0.008, 1.0))
    set_bsdf(bsdf, "Metallic", 0.08)
    set_bsdf(bsdf, "Roughness", 0.14)
    set_bsdf(bsdf, "Coat Weight", 1.0)
    set_bsdf(bsdf, "Coat Roughness", 0.025)
    mats["lime"] = m

    # 3) Matte Carbon Fiber
    m, nt, bsdf = make_principled("Mat_Matte_Carbon")
    set_bsdf(bsdf, "Base Color", (0.012, 0.014, 0.018, 1.0))
    set_bsdf(bsdf, "Metallic", 0.12)
    set_bsdf(bsdf, "Roughness", 0.34)
    set_bsdf(bsdf, "Coat Weight", 0.28)
    set_bsdf(bsdf, "Coat Roughness", 0.12)
    n_chk = nt.nodes.new("ShaderNodeTexChecker")
    n_chk.inputs["Scale"].default_value = 340.0
    n_chk.inputs["Color1"].default_value = (0.010, 0.012, 0.015, 1.0)
    n_chk.inputs["Color2"].default_value = (0.022, 0.025, 0.030, 1.0)
    nt.links.new(n_chk.outputs["Color"], bsdf.inputs["Base Color"])
    mats["carbon"] = m

    # 4) Satin Black Trim
    m, _, bsdf = make_principled("Mat_Satin_Black")
    set_bsdf(bsdf, "Base Color", (0.010, 0.011, 0.014, 1.0))
    set_bsdf(bsdf, "Metallic", 0.15)
    set_bsdf(bsdf, "Roughness", 0.34)
    mats["satin_black"] = m

    # 5) Deep Gloss Pitch-Black (#0A0C10 headlight bucket housing)
    m, _, bsdf = make_principled("Mat_Gloss_Black")
    set_bsdf(bsdf, "Base Color", (0.005, 0.006, 0.008, 1.0))
    set_bsdf(bsdf, "Metallic", 0.10)
    set_bsdf(bsdf, "Roughness", 0.06)
    set_bsdf(bsdf, "Coat Weight", 1.0)
    set_bsdf(bsdf, "Coat Roughness", 0.02)
    mats["gloss_black"] = m

    # 6) Tinted Low-E Automotive Glass
    m, _, bsdf = make_principled("Mat_Glass_Tinted")
    set_bsdf(bsdf, "Base Color", (0.14, 0.16, 0.18, 1.0))
    set_bsdf(bsdf, "Roughness", 0.015)
    set_bsdf(bsdf, "IOR", 1.52)
    set_bsdf(bsdf, "Transmission Weight", 0.78)
    set_bsdf(bsdf, "Coat Weight", 1.0)
    set_bsdf(bsdf, "Coat Roughness", 0.01)
    mats["glass"] = m

    # 7) Clear Polycarbonate Headlight Cover
    m, _, bsdf = make_principled("Mat_Polycarb_Clear")
    set_bsdf(bsdf, "Base Color", (0.98, 0.99, 1.0, 1.0))
    set_bsdf(bsdf, "Roughness", 0.015)
    set_bsdf(bsdf, "IOR", 1.49)
    set_bsdf(bsdf, "Transmission Weight", 0.92)
    set_bsdf(bsdf, "Coat Weight", 1.0)
    set_bsdf(bsdf, "Coat Roughness", 0.01)
    mats["polycarb"] = m

    # 8) Headlight Projector Glass Lens
    m, _, bsdf = make_principled("Mat_Projector_Lens")
    set_bsdf(bsdf, "Base Color", (0.92, 0.96, 1.0, 1.0))
    set_bsdf(bsdf, "Roughness", 0.01)
    set_bsdf(bsdf, "IOR", 1.55)
    set_bsdf(bsdf, "Transmission Weight", 0.90)
    set_bsdf(bsdf, "Emission Color", (0.85, 0.92, 1.0, 1.0))
    set_bsdf(bsdf, "Emission Strength", 1.5)
    mats["projector_lens"] = m

    # 9) Porsche Quad LED DRL Emissive Optics
    m, _, bsdf = make_principled("Mat_LED_DRL")
    set_bsdf(bsdf, "Base Color", (1.0, 1.0, 1.0, 1.0))
    set_bsdf(bsdf, "Roughness", 0.05)
    set_bsdf(bsdf, "Emission Color", (0.94, 0.97, 1.0, 1.0))
    set_bsdf(bsdf, "Emission Strength", 22.0)
    mats["led_drl"] = m

    # 10) Rear Crimson LED Taillight Bar
    m, _, bsdf = make_principled("Mat_LED_Tail")
    set_bsdf(bsdf, "Base Color", (0.75, 0.01, 0.01, 1.0))
    set_bsdf(bsdf, "Roughness", 0.04)
    set_bsdf(bsdf, "Coat Weight", 1.0)
    set_bsdf(bsdf, "Emission Color", (1.0, 0.035, 0.015, 1.0))
    set_bsdf(bsdf, "Emission Strength", 14.0)
    mats["led_tail"] = m

    # 11) Chrome / Polished Aluminum
    m, _, bsdf = make_principled("Mat_Chrome")
    set_bsdf(bsdf, "Base Color", (0.88, 0.90, 0.92, 1.0))
    set_bsdf(bsdf, "Metallic", 1.0)
    set_bsdf(bsdf, "Roughness", 0.05)
    mats["chrome"] = m

    # 12) Titanium Exhaust Tips
    m, _, bsdf = make_principled("Mat_Titanium")
    set_bsdf(bsdf, "Base Color", (0.48, 0.45, 0.42, 1.0))
    set_bsdf(bsdf, "Metallic", 0.95)
    set_bsdf(bsdf, "Roughness", 0.18)
    mats["titanium"] = m

    # 13) Tire Rubber (with DUNLOP sidewall texture)
    m, nt, bsdf = make_principled("Mat_Tire_Sidewall")
    t_img = gen_tire_sidewall_tex(1024)
    n_tex = nt.nodes.new("ShaderNodeTexImage")
    n_tex.image = t_img
    nt.links.new(n_tex.outputs["Color"], bsdf.inputs["Base Color"])
    set_bsdf(bsdf, "Roughness", 0.78)
    set_bsdf(bsdf, "Specular IOR Level", 0.25)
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

    # 17) Cross-Drilled Brushed-Steel Brake Rotor
    m, nt, bsdf = make_principled("Mat_Brake_Rotor")
    r_img = gen_brake_rotor_tex(1024)
    n_tex = nt.nodes.new("ShaderNodeTexImage")
    n_tex.image = r_img
    nt.links.new(n_tex.outputs["Color"], bsdf.inputs["Base Color"])
    set_bsdf(bsdf, "Metallic", 0.92)
    set_bsdf(bsdf, "Roughness", 0.26)
    mats["brake_rotor"] = m

    # 18) Interior Alcantara, Roll Cage, Red Harness, MoTeC Display
    m, _, bsdf = make_principled("Mat_Alcantara")
    set_bsdf(bsdf, "Base Color", (0.012, 0.013, 0.016, 1.0))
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
    motec_img = gen_motec_display_tex(512, 256)
    n_tex = nt.nodes.new("ShaderNodeTexImage")
    n_tex.image = motec_img
    nt.links.new(n_tex.outputs["Color"], bsdf.inputs["Base Color"])
    if "Emission Color" in bsdf.inputs:
        nt.links.new(n_tex.outputs["Color"], bsdf.inputs["Emission Color"])
    set_bsdf(bsdf, "Emission Strength", 4.5)
    set_bsdf(bsdf, "Roughness", 0.08)
    mats["motec"] = m

    # 19) Projected Vinyl Decals
    def make_decal_mat(name, img, roughness=0.16, coat=0.8):
        md, dnt, dbsdf = make_principled(name)
        dt = dnt.nodes.new("ShaderNodeTexImage")
        dt.image = img
        dt.extension = "CLIP"
        dnt.links.new(dt.outputs["Color"], dbsdf.inputs["Base Color"])
        dnt.links.new(dt.outputs["Alpha"], dbsdf.inputs["Alpha"])
        set_bsdf(dbsdf, "Roughness", roughness)
        set_bsdf(dbsdf, "Coat Weight", coat)
        set_bsdf(dbsdf, "Coat Roughness", 0.04)
        return md

    mats["decal_door17"] = make_decal_mat("Mat_Decal_Door17", gen_door_number_decal(1024))
    mats["decal_nose_dunlop"] = make_decal_mat(
        "Mat_Decal_Nose_Dunlop",
        gen_text_decal("GT3_Nose_Dunlop", "DUNLOP", w=1024, h=256, fg=(0.04, 0.045, 0.05, 1.0)),
    )
    mats["decal_bumper_gt"] = make_decal_mat(
        "Mat_Decal_Bumper_GT",
        gen_text_decal("GT3_Bumper_GT", "GRAN TURISMO", w=1024, h=220, fg=(0.04, 0.045, 0.05, 1.0)),
    )
    mats["decal_sunstrip"] = make_decal_mat(
        "Mat_Decal_Sunstrip",
        gen_text_decal(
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
    mats["decal_d_arrow"] = make_decal_mat("Mat_Decal_D_Arrow", gen_d_arrow_decal(512))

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
    """
    Return 18 (x, y, z) points for the RIGHT half (x >= 0) of the lower body shell
    at longitudinal station y, from underbody sill (i=0) around the sculpted convex
    fender/door flank, over the raised 911 fender peak, into the hood/decklid valley,
    ending cleanly on the centerline x = 0.0 (i=17).
    """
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
        row = [bm.verts.new(Vector(p)) for p in sec]
        grid.append(row)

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
# 7. SMOOTH ORGANIC 911 TEARDROP GREENHOUSE (ZERO TENT CORNERS!)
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
            ring = [bm.verts.new(p + (n1 * math.cos(2.0 * math.pi * s / segs) + n2 * math.sin(2.0 * math.pi * s / segs)) * radius)
                    for s in range(segs)]
            rings.append(ring)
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
# 8. SURFACE RAY-CAST HELPER (FOR FLUSH HEADLIGHTS, LOUVERS & DECALS)
# =============================================================================

def sample_body_surface(body_eval, x, y, z_start=2.0, direction=Vector((0.0, 0.0, -1.0))):
    """Ray-cast onto evaluated subdivided body mesh; returns (hit_point, world_normal)."""
    hit, loc, norm, _ = body_eval.ray_cast(Vector((x, y, z_start)), direction.normalized())
    if hit:
        return loc.copy(), norm.normalized()
    return Vector((x, y, z_fender_peak(y))), Vector((0.15 if x >= 0 else -0.15, 0.45, 0.88)).normalized()


def make_tangent_basis(normal, prefer_fwd=Vector((0.0, 1.0, 0.0))):
    """Build right-handed orthonormal basis (tx, ty, n) with n pointing outward."""
    n = normal.normalized()
    ty = prefer_fwd - n * prefer_fwd.dot(n)
    if ty.length < 1e-5:
        ty = Vector((0.0, 0.0, 1.0)) - n * n.z
    ty.normalize()
    tx = ty.cross(n).normalized()
    ty = n.cross(tx).normalized()
    return tx, ty, n


# =============================================================================
# 9. PHOTOREAL 6-LAYER 3D LED MATRIX HEADLIGHT UNIT (BOTH FRONT FENDERS)
# =============================================================================

def build_headlight_unit(body_eval, mats, side=-1):
    """
    Tangent-mounted 6-layer Porsche 911 GT3 LED Matrix headlight:
      1. Recessed deep gloss pitch-black teardrop bucket housing
      2. Chamfered satin-black outer bezel trim ring
      3. Central recessed chrome/black bi-LED projector barrel + convex glass lens
      4. 4 sculpted Porsche quad LED DRL pods (metallic collars + bright emissive optics)
      5. Thin horizontal internal cooling fins + indicator accent strip
      6. Curved domed clear polycarbonate outer cover sealing flush to fender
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

    rx = 0.132
    ry = 0.195

    def teardrop_xy(theta, scale=1.0):
        taper = 1.0 - 0.12 * math.sin(theta)
        return rx * scale * taper * math.cos(theta), ry * scale * math.sin(theta)

    # Layer 1: Recessed Deep Gloss Pitch-Black Teardrop Bucket Housing
    bm_b = bmesh.new()
    segs = 32
    r_rim, r_mid, r_bot = [], [], []
    for i in range(segs):
        a = 2.0 * math.pi * i / segs
        x0, y0 = teardrop_xy(a, 1.00)
        x1, y1 = teardrop_xy(a, 0.90)
        x2, y2 = teardrop_xy(a, 0.72)
        r_rim.append(bm_b.verts.new(Vector((x0, y0, 0.002))))
        r_mid.append(bm_b.verts.new(Vector((x1, y1, -0.028))))
        r_bot.append(bm_b.verts.new(Vector((x2, y2, -0.056))))
    for i in range(segs):
        ni = (i + 1) % segs
        bm_b.faces.new((r_rim[i], r_rim[ni], r_mid[ni], r_mid[i]))
        bm_b.faces.new((r_mid[i], r_mid[ni], r_bot[ni], r_bot[i]))
    bm_b.faces.new(r_bot)
    bmesh.ops.transform(bm_b, matrix=rot_m, verts=bm_b.verts)
    bucket = finalize_bmesh(bm_b, f"GT3_Headlight_Bucket_{tag}", mats["gloss_black"])

    # Layer 2: Chamfered Satin-Black Outer Bezel Trim Ring
    bm_bz = bmesh.new()
    b_o1, b_o2, b_i2, b_i1 = [], [], [], []
    for i in range(segs):
        a = 2.0 * math.pi * i / segs
        xo, yo = teardrop_xy(a, 1.045)
        xi, yi = teardrop_xy(a, 0.955)
        b_o1.append(bm_bz.verts.new(Vector((xo, yo, -0.006))))
        b_o2.append(bm_bz.verts.new(Vector((xo, yo, 0.007))))
        b_i2.append(bm_bz.verts.new(Vector((xi, yi, 0.009))))
        b_i1.append(bm_bz.verts.new(Vector((xi, yi, -0.008))))
    for i in range(segs):
        ni = (i + 1) % segs
        bm_bz.faces.new((b_o1[i], b_o1[ni], b_o2[ni], b_o2[i]))
        bm_bz.faces.new((b_o2[i], b_o2[ni], b_i2[ni], b_i2[i]))
        bm_bz.faces.new((b_i2[i], b_i2[ni], b_i1[ni], b_i1[i]))
    bmesh.ops.transform(bm_bz, matrix=rot_m, verts=bm_bz.verts)
    finalize_bmesh(bm_bz, f"GT3_Headlight_Bezel_{tag}", mats["satin_black"])

    # Layer 3: Central Recessed Chrome/Black Bi-LED Projector Barrel + Convex Glass Lens
    bm_pr = bmesh.new()
    bmesh.ops.create_cone(
        bm_pr, cap_ends=True, cap_tris=False, segments=24,
        radius1=0.052, radius2=0.044, depth=0.044,
        matrix=Matrix.Translation((0.0, 0.008, -0.032)),
    )
    bmesh.ops.transform(bm_pr, matrix=rot_m, verts=bm_pr.verts)
    finalize_bmesh(bm_pr, f"GT3_Headlight_ProjectorBarrel_{tag}", mats["chrome"])

    bm_ln = bmesh.new()
    bmesh.ops.create_uvsphere(
        bm_ln, u_segments=20, v_segments=12, radius=0.038,
        matrix=Matrix.Translation((0.0, 0.008, -0.012)) @ Matrix.Diagonal((1.0, 1.0, 0.55, 1.0)),
    )
    bmesh.ops.transform(bm_ln, matrix=rot_m, verts=bm_ln.verts)
    finalize_bmesh(bm_ln, f"GT3_Headlight_ProjectorLens_{tag}", mats["projector_lens"])

    # Layer 4: 4 Sculpted Porsche Quad LED DRL Pods
    drl_offsets = [(-0.068, 0.072), (0.068, 0.072), (-0.064, -0.058), (0.064, -0.058)]
    bm_col = bmesh.new()
    bm_led = bmesh.new()
    for ox, oy in drl_offsets:
        bmesh.ops.create_cone(
            bm_col, cap_ends=True, cap_tris=False, segments=16,
            radius1=0.020, radius2=0.017, depth=0.024,
            matrix=Matrix.Translation((ox, oy, -0.032)),
        )
        bmesh.ops.create_cube(
            bm_led, size=1.0,
            matrix=Matrix.Translation((ox, oy, -0.018))
            @ Matrix.Diagonal((0.024, 0.014, 0.009, 1.0)),
        )
    bmesh.ops.transform(bm_col, matrix=rot_m, verts=bm_col.verts)
    bmesh.ops.transform(bm_led, matrix=rot_m, verts=bm_led.verts)
    finalize_bmesh(bm_col, f"GT3_Headlight_DRLCollars_{tag}", mats["chrome"])
    finalize_bmesh(bm_led, f"GT3_Headlight_DRLOptics_{tag}", mats["led_drl"], smooth=False)

    # Layer 5: Subtle Horizontal Internal Cooling Fins / Indicator Accent Strip
    bm_fin = bmesh.new()
    for fk in (-0.115, -0.132):
        bmesh.ops.create_cube(
            bm_fin, size=1.0,
            matrix=Matrix.Translation((0.0, fk, -0.034))
            @ Matrix.Diagonal((0.115, 0.006, 0.005, 1.0)),
        )
    bmesh.ops.transform(bm_fin, matrix=rot_m, verts=bm_fin.verts)
    finalize_bmesh(bm_fin, f"GT3_Headlight_Fins_{tag}", mats["chrome"], smooth=False)

    # Layer 6: Curved Domed Clear Outer Polycarbonate Cover
    bm_cv = bmesh.new()
    rings = []
    n_rad = 6
    for ir in range(n_rad):
        frac = (ir + 1) / float(n_rad)
        dome_z = 0.005 + 0.020 * math.cos(frac * math.pi * 0.5)
        ring = []
        for i in range(segs):
            a = 2.0 * math.pi * i / segs
            xc, yc = teardrop_xy(a, frac * 0.995)
            ring.append(bm_cv.verts.new(Vector((xc, yc, dome_z))))
        rings.append(ring)
    apex = bm_cv.verts.new(Vector((0.0, 0.0, 0.026)))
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
    return bucket, cover, p_surf


# =============================================================================
# 10. EXTERIOR AERO: FRONT BUMPER, FENDER LOUVERS, SKIRTS, D-SCOOP, MIRRORS
# =============================================================================

def build_front_bumper_and_aero(mats):
    # 1) Wide Deep Recessed Matte-Black Lower Radiator Intake Mouth + Vertical Vanes
    bm_m = bmesh.new()
    xs = np.linspace(0.0, 0.74, 12)
    top_f, bot_f, top_b, bot_b = [], [], [], []
    for x in xs:
        y_f = 2.255 - 0.24 * (x ** 2)
        y_b = y_f - 0.13
        z_t = 0.315 - 0.04 * (x ** 2)
        z_b = 0.110
        top_f.append(bm_m.verts.new(Vector((x, y_f, z_t))))
        bot_f.append(bm_m.verts.new(Vector((x, y_f, z_b))))
        top_b.append(bm_m.verts.new(Vector((x, y_b, z_t))))
        bot_b.append(bm_m.verts.new(Vector((x, y_b, z_b))))
    for i in range(len(xs) - 1):
        bm_m.faces.new((top_b[i], top_b[i + 1], bot_b[i + 1], bot_b[i]))
        bm_m.faces.new((top_f[i], top_f[i + 1], top_b[i + 1], top_b[i]))
        bm_m.faces.new((bot_b[i], bot_b[i + 1], bot_f[i + 1], bot_f[i]))
    for xv in (0.18, 0.38, 0.58):
        y_f = 2.245 - 0.24 * (xv ** 2)
        bmesh.ops.create_cube(
            bm_m, size=1.0,
            matrix=Matrix.Translation((xv, y_f - 0.055, 0.21))
            @ Matrix.Diagonal((0.012, 0.11, 0.195, 1.0)),
        )
    mouth = finalize_bmesh(bm_m, "GT3_Front_Intake_Mouth", mats["satin_black"])
    add_mirror_modifier(mouth, merge_thresh=0.003, bisect=True)

    # 2) Thin Matte-Carbon Front Splitter with Upturned End Fences
    bm_sp = bmesh.new()
    sp_xs = np.linspace(0.0, 0.94, 16)
    f_t, f_b, r_t, r_b = [], [], [], []
    for x in sp_xs:
        yf = 2.335 - 0.36 * (x ** 2)
        yr = 2.020 - 0.22 * (x ** 2)
        f_t.append(bm_sp.verts.new(Vector((x, yf, 0.105))))
        f_b.append(bm_sp.verts.new(Vector((x, yf, 0.088))))
        r_t.append(bm_sp.verts.new(Vector((x, yr, 0.105))))
        r_b.append(bm_sp.verts.new(Vector((x, yr, 0.088))))
    for i in range(len(sp_xs) - 1):
        bm_sp.faces.new((f_t[i], f_t[i + 1], r_t[i + 1], r_t[i]))
        bm_sp.faces.new((r_b[i], r_b[i + 1], f_b[i + 1], f_b[i]))
        bm_sp.faces.new((f_b[i], f_b[i + 1], f_t[i + 1], f_t[i]))
    bmesh.ops.create_cube(
        bm_sp, size=1.0,
        matrix=Matrix.Translation((0.94, 1.91, 0.145))
        @ Matrix.Rotation(math.radians(-10), 4, "Y")
        @ Matrix.Diagonal((0.012, 0.26, 0.105, 1.0)),
    )
    splitter = finalize_bmesh(bm_sp, "GT3_Front_Splitter", mats["carbon"])
    add_mirror_modifier(splitter, merge_thresh=0.003, bisect=True)

    # 3) 2 Pairs of Razor-Thin Curved Carbon Dive-Plane Canards
    bm_cn = bmesh.new()
    for z_base, y_c, span in ((0.24, 1.94, 0.30), (0.36, 1.88, 0.26)):
        c_pts = []
        for k in range(8):
            t = k / 7.0
            yy = y_c - span * 0.5 + span * t
            x_in = hw_haunch(yy) - 0.03
            x_out = x_in + 0.065 * (math.sin(t * math.pi) ** 0.7)
            zz = z_base + 0.045 * (1.0 - t)
            c_pts.append((x_in, x_out, yy, zz))
        top_in, top_out, bot_in, bot_out = [], [], [], []
        for xi, xo, yy, zz in c_pts:
            top_in.append(bm_cn.verts.new(Vector((xi, yy, zz + 0.004))))
            top_out.append(bm_cn.verts.new(Vector((xo, yy, zz + 0.012))))
            bot_in.append(bm_cn.verts.new(Vector((xi, yy, zz - 0.004))))
            bot_out.append(bm_cn.verts.new(Vector((xo, yy, zz + 0.004))))
        for i in range(len(c_pts) - 1):
            bm_cn.faces.new((top_in[i], top_in[i + 1], top_out[i + 1], top_out[i]))
            bm_cn.faces.new((bot_out[i], bot_out[i + 1], bot_in[i + 1], bot_in[i]))
            bm_cn.faces.new((top_out[i], top_out[i + 1], bot_out[i + 1], bot_out[i]))
    canards = finalize_bmesh(bm_cn, "GT3_Front_Canards", mats["carbon"])
    add_mirror_modifier(canards, merge_thresh=0.002, bisect=False)

    # 4) Upright Front License Plate ("GT3-R #17")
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
    for loop, uv in zip(ff.loops, ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))):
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


def build_side_skirts_and_rear_scoop(mats):
    # 1) Full-Length Sculpted Matte-Carbon Side-Skirt Blade + Curved Rear Bargeboard Fin
    bm = bmesh.new()
    ys = np.linspace(-0.82, 0.86, 16)
    r_it, r_ot, r_ib, r_ob = [], [], [], []
    for y in ys:
        x_in = hw_sill(y) - 0.04
        x_out = hw_sill(y) + 0.055
        r_it.append(bm.verts.new(Vector((x_in, y, 0.118))))
        r_ot.append(bm.verts.new(Vector((x_out, y, 0.112))))
        r_ib.append(bm.verts.new(Vector((x_in, y, 0.095))))
        r_ob.append(bm.verts.new(Vector((x_out, y, 0.095))))
    for i in range(len(ys) - 1):
        bm.faces.new((r_it[i], r_it[i + 1], r_ot[i + 1], r_ot[i]))
        bm.faces.new((r_ob[i], r_ob[i + 1], r_ib[i + 1], r_ib[i]))
        bm.faces.new((r_ot[i], r_ot[i + 1], r_ob[i + 1], r_ob[i]))

    b_pts = [
        (0.955, -0.82, 0.095), (0.970, -0.82, 0.255),
        (0.950, -0.68, 0.190), (0.945, -0.58, 0.112),
    ]
    vf = [bm.verts.new(Vector(p)) for p in b_pts]
    vb = [bm.verts.new(Vector((p[0] - 0.012, p[1], p[2]))) for p in b_pts]
    bm.faces.new(vf)
    bm.faces.new(list(reversed(vb)))
    for i in range(4):
        ni = (i + 1) % 4
        bm.faces.new((vf[i], vf[ni], vb[ni], vb[i]))

    skirt = finalize_bmesh(bm, "GT3_Side_Skirts", mats["carbon"])
    add_mirror_modifier(skirt, merge_thresh=0.002, bisect=False)

    # 2) Flush-Integrated D-Shaped Matte-Black Rear Brake-Intake Scoop + 3 Horizontal Vanes
    bm_sc = bmesh.new()
    n_arc = 14
    outer_r, inner_r = [], []
    for i in range(n_arc + 1):
        ang = -math.pi * 0.5 + math.pi * (i / n_arc)
        yy = -0.78 - 0.13 * math.cos(ang)
        zz = 0.52 + 0.175 * math.sin(ang)
        xh = hw_haunch(yy)
        outer_r.append(bm_sc.verts.new(Vector((xh + 0.010, yy, zz))))
        inner_r.append(bm_sc.verts.new(Vector((xh - 0.045, yy + 0.02, zz))))
    for i in range(n_arc):
        bm_sc.faces.new((outer_r[i], outer_r[i + 1], inner_r[i + 1], inner_r[i]))
    bm_sc.faces.new(inner_r)
    for zk in (0.43, 0.52, 0.61):
        bmesh.ops.create_cube(
            bm_sc, size=1.0,
            matrix=Matrix.Translation((hw_haunch(-0.80) - 0.01, -0.80, zk))
            @ Matrix.Diagonal((0.045, 0.16, 0.007, 1.0)),
        )
    scoop = finalize_bmesh(bm_sc, "GT3_Rear_Brake_Scoop", mats["satin_black"])
    add_mirror_modifier(scoop, merge_thresh=0.002, bisect=False)
    return skirt, scoop


def build_wing_mirrors(mats):
    """Two-tone GT3 wing mirrors: matte-black stalk + black lower housing + lime-yellow upper cap."""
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
# 11. GLITCH-FREE REAR FASCIA, LED TAILBAR, DIFFUSER, EXHAUSTS & SWAN-NECK WING
# =============================================================================

def build_rear_fascia_and_wing(mats):
    # 1) Recessed Matte-Black Horizontal Rear Fascia Band
    bm_rf = bmesh.new()
    xs = np.linspace(0.0, 0.78, 14)
    rt, rb = [], []
    for x in xs:
        yy = -2.288 + 0.16 * (x ** 2)
        rt.append(bm_rf.verts.new(Vector((x, yy, 0.765))))
        rb.append(bm_rf.verts.new(Vector((x, yy, 0.635))))
    for i in range(len(xs) - 1):
        bm_rf.faces.new((rt[i], rt[i + 1], rb[i + 1], rb[i]))
    rf = finalize_bmesh(bm_rf, "GT3_Rear_Fascia_Band", mats["satin_black"])
    add_mirror_modifier(rf, merge_thresh=0.003, bisect=True)

    # 2) Bright Slim Continuous Crimson-Red LED Taillight Bar
    bm_tl = bmesh.new()
    xs_t = np.linspace(0.0, 0.74, 16)
    t_top, t_bot, t_btop, t_bbot = [], [], [], []
    for x in xs_t:
        yy = -2.302 + 0.16 * (x ** 2)
        t_top.append(bm_tl.verts.new(Vector((x, yy, 0.728))))
        t_bot.append(bm_tl.verts.new(Vector((x, yy, 0.696))))
        t_btop.append(bm_tl.verts.new(Vector((x, yy + 0.02, 0.728))))
        t_bbot.append(bm_tl.verts.new(Vector((x, yy + 0.02, 0.696))))
    for i in range(len(xs_t) - 1):
        bm_tl.faces.new((t_top[i], t_top[i + 1], t_bot[i + 1], t_bot[i]))
        bm_tl.faces.new((t_btop[i], t_btop[i + 1], t_top[i + 1], t_top[i]))
        bm_tl.faces.new((t_bot[i], t_bot[i + 1], t_bbot[i + 1], t_bbot[i]))
    tl = finalize_bmesh(bm_tl, "GT3_Rear_LED_Tailbar", mats["led_tail"])
    add_mirror_modifier(tl, merge_thresh=0.003, bisect=True)

    # 3) Aggressive Curved Matte-Carbon Rear Diffuser with 5 Thin Tapered Aero Strakes
    bm_df = bmesh.new()
    df_xs = np.linspace(0.0, 0.74, 12)
    f_v, r_v = [], []
    for x in df_xs:
        f_v.append(bm_df.verts.new(Vector((x, -1.92, 0.115))))
        r_v.append(bm_df.verts.new(Vector((x, -2.31 + 0.14 * (x ** 2), 0.285))))
    for i in range(len(df_xs) - 1):
        bm_df.faces.new((f_v[i], f_v[i + 1], r_v[i + 1], r_v[i]))
    for sx in (0.0, 0.26, 0.52):
        sw = 0.007
        y_rear = -2.305 + 0.14 * (sx ** 2)
        bmesh.ops.create_cube(
            bm_df, size=1.0,
            matrix=Matrix.Translation((sx, -2.11, 0.185))
            @ Matrix.Diagonal((sw * 2.0, abs(y_rear + 1.92), 0.155, 1.0)),
        )
    diffuser = finalize_bmesh(bm_df, "GT3_Rear_Diffuser", mats["carbon"])
    add_mirror_modifier(diffuser, merge_thresh=0.003, bisect=True)

    # 4) Dual Angled Titanium Exhaust Tips
    bm_ex = bmesh.new()
    bmesh.ops.create_cone(
        bm_ex, cap_ends=False, cap_tris=False, segments=20,
        radius1=0.044, radius2=0.042, depth=0.16,
        matrix=Matrix.Translation((0.145, -2.26, 0.305))
        @ Matrix.Rotation(math.radians(96), 4, "X"),
    )
    exhaust = finalize_bmesh(bm_ex, "GT3_Rear_Exhausts", mats["titanium"])
    add_mirror_modifier(exhaust, merge_thresh=0.002, bisect=False)

    # 5) Swan-Neck GT3 Rear Wing (NACA cambered airfoil + twin S-curved swan-neck pylons gripping TOP)
    bm_w = bmesh.new()
    n_prof = 18
    chord = 0.31
    prof_pts = []
    for i in range(n_prof):
        a = 2.0 * math.pi * i / n_prof
        u = 0.5 * (1.0 - math.cos(a))
        yt = 0.024 * (1.45 * math.sqrt(max(u, 1e-5)) - 0.62 * u - 0.55 * u * u)
        yc = -0.026 * math.sin(u * math.pi)
        zz = yc + (yt if i < n_prof // 2 else -yt)
        yy = -2.02 - u * chord
        prof_pts.append((yy, zz))

    w_xs = np.linspace(0.0, 0.93, 12)
    rings = []
    for x in w_xs:
        z_lift = 1.155 + 0.022 * (x ** 2)
        y_sweep = -0.035 * (x ** 2)
        rings.append([bm_w.verts.new(Vector((x, py + y_sweep, pz + z_lift))) for (py, pz) in prof_pts])
    for ix in range(len(rings) - 1):
        for ip in range(n_prof):
            np_i = (ip + 1) % n_prof
            bm_w.faces.new((rings[ix][ip], rings[ix + 1][ip], rings[ix + 1][np_i], rings[ix][np_i]))
    bm_w.faces.new(rings[-1])
    wing = finalize_bmesh(bm_w, "GT3_Rear_Wing_Blade", mats["carbon"])
    add_mirror_modifier(wing, merge_thresh=0.003, bisect=True)
    add_subsurf_modifier(wing, levels=1, render_levels=2)

    bm_py = bmesh.new()
    px = 0.345
    py_spine = [
        (-1.76, 0.895, 0.095),
        (-1.86, 0.985, 0.085),
        (-1.94, 1.105, 0.075),
        (-2.00, 1.215, 0.068),
        (-2.10, 1.235, 0.060),
        (-2.16, 1.185, 0.052),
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
        matrix=Matrix.Translation((px, -2.14, 1.175)) @ Matrix.Diagonal((0.032, 0.095, 0.028, 1.0)),
    )
    pylons = finalize_bmesh(bm_py, "GT3_Wing_SwanNeck_Pylons", mats["satin_black"])
    add_mirror_modifier(pylons, merge_thresh=0.002, bisect=False)

    bm_ep = bmesh.new()
    ep_x = 0.935
    ep_poly = [(-1.98, 1.245), (-2.38, 1.255), (-2.42, 1.065), (-2.04, 1.085)]
    v_o = [bm_ep.verts.new(Vector((ep_x + 0.008, y, z))) for y, z in ep_poly]
    v_i = [bm_ep.verts.new(Vector((ep_x - 0.008, y, z))) for y, z in ep_poly]
    bm_ep.faces.new(v_o)
    bm_ep.faces.new(list(reversed(v_i)))
    for i in range(4):
        ni = (i + 1) % 4
        bm_ep.faces.new((v_o[i], v_o[ni], v_i[ni], v_i[i]))
    ep = finalize_bmesh(bm_ep, "GT3_Wing_Endplates", mats["carbon"], smooth=False)
    add_mirror_modifier(ep, merge_thresh=0.002, bisect=False)

    bm_ea = bmesh.new()
    bmesh.ops.create_cube(
        bm_ea, size=1.0,
        matrix=Matrix.Translation((ep_x + 0.010, -2.20, 1.175)) @ Matrix.Diagonal((0.004, 0.28, 0.024, 1.0)),
    )
    ea = finalize_bmesh(bm_ea, "GT3_Wing_Endplate_Accent", mats["lime"], smooth=False)
    add_mirror_modifier(ea, merge_thresh=0.002, bisect=False)


# =============================================================================
# 12. HIGH-DETAIL VISIBLE COCKPIT INTERIOR (100% CLAMPED INSIDE GREENHOUSE!)
# =============================================================================

def clamp_inside_cabin(p):
    """Strictly clamp any interior point inside the 911 greenhouse bounds."""
    y = max(-1.50, min(0.76, p.y))
    x_lim = max(0.10, hw_roof_rail(y) - 0.045)
    x = max(-x_lim, min(x_lim, p.x))
    z_lim = z_roof_at(y, x) - 0.042
    z = max(0.16, min(z_lim, p.z))
    return Vector((x, y, z))


def build_interior_cockpit(mats):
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

    # 1) Multi-Point Welded Tubular Matte-Black Roll Cage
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

    # 2) Driver-Side Mesh Window Safety Net (STRICTLY INSIDE WINDOW OPENING!)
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
        v = iv / 4.0
        add_clamped_tube(bm_net, [net_pt(k / 6.0, v) for k in range(7)], r=0.006, segs=6)
    for iu in range(6):
        u = iu / 5.0
        add_clamped_tube(bm_net, [net_pt(u, k / 4.0) for k in range(5)], r=0.006, segs=6)
    win_net = finalize_bmesh(bm_net, "GT3_Interior_WindowNet", mats["satin_black"])

    # 3) Winged FIA Carbon Racing Bucket Seat + Red 6-Point Harness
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

    # 4) Matte-Alcantara Dashboard Cowl + Center Carbon Switch Console + Sequential Shifter
    bm_db = bmesh.new()
    bmesh.ops.create_cube(
        bm_db, size=1.0,
        matrix=Matrix.Translation((0.0, 0.56, 0.72)) @ Matrix.Diagonal((1.26, 0.34, 0.16, 1.0)),
    )
    bmesh.ops.create_cube(
        bm_db, size=1.0,
        matrix=Matrix.Translation((sx, 0.50, 0.82)) @ Matrix.Diagonal((0.32, 0.22, 0.09, 1.0)),
    )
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
    bmesh.ops.create_uvsphere(
        bm_cn, u_segments=12, v_segments=8, radius=0.022,
        matrix=Matrix.Translation((-0.05, 0.24, 0.68)),
    )
    finalize_bmesh(bm_cn, "GT3_Interior_Console", mats["carbon"])

    # Glowing MoTeC Digital Display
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

    # 5) Flat-Bottom GT3 Butterfly Steering Wheel + Yellow 12-o'clock Stripe + Aluminum Paddles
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
            px = sx + s_side * 0.135 * math.cos(a)
            pz = wz + 0.115 * math.sin(a)
            bmesh.ops.create_uvsphere(bm_sw, u_segments=8, v_segments=6, radius=0.015, matrix=Matrix.Translation((px, wy, pz)))
    bmesh.ops.create_cube(bm_sw, size=1.0, matrix=Matrix.Translation((sx, wy, wz)) @ Matrix.Diagonal((0.18, 0.025, 0.10, 1.0)))
    finalize_bmesh(bm_sw, "GT3_Interior_SteeringWheel", mats["alcantara"])

    bm_yp = bmesh.new()
    bmesh.ops.create_cube(bm_yp, size=1.0, matrix=Matrix.Translation((sx, wy, wz + 0.112)) @ Matrix.Diagonal((0.022, 0.022, 0.022, 1.0)))
    finalize_bmesh(bm_yp, "GT3_Interior_WheelTopStripe", mats["lime"], smooth=False)

    bm_pd = bmesh.new()
    for dx in (-0.11, 0.11):
        bmesh.ops.create_cube(bm_pd, size=1.0, matrix=Matrix.Translation((sx + dx, wy + 0.025, wz + 0.02)) @ Matrix.Diagonal((0.035, 0.008, 0.075, 1.0)))
    finalize_bmesh(bm_pd, "GT3_Interior_PaddleShifters", mats["chrome"], smooth=False)

    # 6) Interior Rearview Mirror
    bm_rm = bmesh.new()
    bmesh.ops.create_cube(bm_rm, size=1.0, matrix=Matrix.Translation((0.0, 0.34, 1.13)) @ Matrix.Diagonal((0.18, 0.025, 0.048, 1.0)))
    finalize_bmesh(bm_rm, "GT3_Interior_RearviewMirror", mats["satin_black"], smooth=False)

    # 7) Single Diagonal Exterior Windshield Wiper Blade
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
# 13. 4 CENTER-LOCK 10-SPOKE GT3 RACING WHEELS & CROSS-DRILLED BRAKES
# =============================================================================

def build_single_wheel(name, center, r_outer, width, side, is_front, mats):
    cx, cy, cz = center
    r_rim = r_outer * 0.675
    hw = width * 0.5

    # 1) Lathe-Revolved Profiled Tire (min_z_m == 0.0 exact)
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
                u = 0.5 + (dy * 0.5 if side < 0 else -dy * 0.5)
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

    hub_x = cx + side * (hw * 0.22)
    outer_spoke_x = cx + side * (hw * 0.78)
    bmesh.ops.create_cone(
        bm_r, cap_ends=True, cap_tris=False, segments=24,
        radius1=0.068, radius2=0.062, depth=0.075,
        matrix=Matrix.Translation((hub_x, cy, cz)) @ Matrix.Rotation(math.radians(90), 4, "Y"),
    )
    for k in range(10):
        pair = k // 2
        off = -0.14 if (k % 2 == 0) else 0.14
        a_out = pair * (2.0 * math.pi / 5.0) + off
        a_in = pair * (2.0 * math.pi / 5.0) + off * 0.35
        p0 = Vector((hub_x + side * 0.015, cy + 0.055 * math.cos(a_in), cz + 0.055 * math.sin(a_in)))
        p1 = Vector((outer_spoke_x, cy + r_rim * 0.94 * math.cos(a_out), cz + r_rim * 0.94 * math.sin(a_out)))
        mid = (p0 + p1) * 0.5
        d = p1 - p0
        rot_q = d.to_track_quat("Z", "X").to_matrix().to_4x4()
        bmesh.ops.create_cube(
            bm_r, size=1.0,
            matrix=Matrix.Translation(mid) @ rot_q @ Matrix.Diagonal((0.022, 0.014, d.length, 1.0)),
        )
    finalize_bmesh(bm_r, f"{name}_Rim", mats["wheel_alloy"])

    # 3) 3D Beveled Anodized-Red Hex Center-Lock Nut
    bm_n = bmesh.new()
    bmesh.ops.create_cone(
        bm_n, cap_ends=True, cap_tris=False, segments=6,
        radius1=0.036, radius2=0.030, depth=0.042,
        matrix=Matrix.Translation((hub_x + side * 0.035, cy, cz)) @ Matrix.Rotation(math.radians(90), 4, "Y"),
    )
    finalize_bmesh(bm_n, f"{name}_CenterLock", mats["red_nut"], smooth=False)

    # 4) Cross-Drilled Brushed-Steel Brake Rotor
    bm_br = bmesh.new()
    uv_br = bm_br.loops.layers.uv.new("UVMap")
    r_disc = r_rim * 0.80
    disc_x = cx + side * (hw * 0.05)
    bmesh.ops.create_cone(
        bm_br, cap_ends=True, cap_tris=False, segments=36,
        radius1=r_disc, radius2=r_disc, depth=0.028,
        matrix=Matrix.Translation((disc_x, cy, cz)) @ Matrix.Rotation(math.radians(90), 4, "Y"),
    )
    for f in bm_br.faces:
        for loop in f.loops:
            co = loop.vert.co
            loop[uv_br].uv = (0.5 + (co.y - cy) / (2.0 * r_disc), 0.5 + (co.z - cz) / (2.0 * r_disc))
    finalize_bmesh(bm_br, f"{name}_BrakeRotor", mats["brake_rotor"])

    # 5) Sculpted Red Multi-Piston Brake Caliper
    bm_cal = bmesh.new()
    cal_dir = -1.0 if is_front else 1.0
    cal_pts = []
    for i in range(9):
        ang = (math.pi if cal_dir < 0 else 0.0) + math.radians(-38 + i * 9.5)
        rr = r_disc * 0.90
        cal_pts.append((cy + rr * math.cos(ang), cz + rr * math.sin(ang)))
    for i in range(len(cal_pts) - 1):
        y0, z0 = cal_pts[i]
        y1, z1 = cal_pts[i + 1]
        mid_y, mid_z = (y0 + y1) * 0.5, (z0 + z1) * 0.5
        ang_s = math.atan2(z1 - z0, y1 - y0)
        bmesh.ops.create_cube(
            bm_cal, size=1.0,
            matrix=Matrix.Translation((disc_x + side * 0.008, mid_y, mid_z))
            @ Matrix.Rotation(ang_s, 4, "X")
            @ Matrix.Diagonal((0.068, 0.048, 0.056, 1.0)),
        )
    finalize_bmesh(bm_cal, f"{name}_BrakeCaliper", mats["red_caliper"])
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
# 14. RAY-CAST SURFACE-CONFORMING UPRIGHT VINYL DECALS
# =============================================================================

def build_projected_decal(body_eval, name, mat, u_pts, v_pts, ray_fn, n_offset=0.0025):
    """Project an (nu x nv) quad patch directly onto the evaluated body surface."""
    bm = bmesh.new()
    uv_l = bm.loops.layers.uv.new("UVMap")
    nu, nv = len(u_pts), len(v_pts)
    grid = []
    for iv, vv in enumerate(v_pts):
        row = []
        for iu, uu in enumerate(u_pts):
            orig, d_vec = ray_fn(uu, vv)
            hit, loc, norm, _ = body_eval.ray_cast(orig, d_vec.normalized())
            p = (loc + norm.normalized() * n_offset) if hit else (orig + d_vec.normalized() * 0.1)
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
        u_vals = np.linspace(0.36, -0.34, 10) if side < 0 else np.linspace(-0.34, 0.36, 10)
        v_vals = np.linspace(0.24, 0.72, 8)
        build_projected_decal(
            body_eval, f"GT3_Decal_Door17_{tag}", mats["decal_door17"],
            u_vals, v_vals,
            lambda y, z, s=side: (Vector((s * 1.40, y, z)), Vector((-s, 0.0, 0.0))),
            n_offset=0.0028,
        )

        u_d = np.linspace(-0.40, -0.68, 7) if side < 0 else np.linspace(-0.68, -0.40, 7)
        v_d = np.linspace(0.42, 0.70, 7)
        build_projected_decal(
            body_eval, f"GT3_Decal_DArrow_{tag}", mats["decal_d_arrow"],
            u_d, v_d,
            lambda y, z, s=side: (Vector((s * 1.40, y, z)), Vector((-s, 0.0, 0.0))),
            n_offset=0.0028,
        )

        u_gt = np.linspace(2.04, 1.66, 8) if side < 0 else np.linspace(1.66, 2.04, 8)
        v_gt = np.linspace(0.22, 0.33, 5)
        build_projected_decal(
            body_eval, f"GT3_Decal_BumperGT_{tag}", mats["decal_bumper_gt"],
            u_gt, v_gt,
            lambda y, z, s=side: (Vector((s * 1.35, y, z)), Vector((-s, -0.25, 0.0))),
            n_offset=0.0030,
        )

    u_dn = np.linspace(-0.42, 0.42, 12)
    v_dn = np.linspace(2.14, 1.92, 6)
    build_projected_decal(
        body_eval, "GT3_Decal_Nose_DUNLOP", mats["decal_nose_dunlop"],
        u_dn, v_dn,
        lambda x, y: (Vector((x, y, 1.40)), Vector((0.0, 0.0, -1.0))),
        n_offset=0.0030,
    )

    bm_ss = bmesh.new()
    uv_ss = bm_ss.loops.layers.uv.new("UVMap")
    ys_ss = np.linspace(0.39, 0.25, 5)
    grid_ss = []
    for y in ys_ss:
        rw = hw_roof_rail(y) * 0.96
        xs_ss = np.linspace(-rw, rw, 14)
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
    world.use_nodes = True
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
    scene.cycles.transparent_max_bounces = 8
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
    scene.view_settings.exposure = -0.15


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
# 16. SANITY CHECKS, METRICS & GLB EXPORT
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
    print("\n================ GT3 v7 SUB-ASSEMBLY SANITY SUMMARY ================")
    print(f"Blender Version : {metrics['blender_version']}")
    print(f"Car Objects     : {metrics['total_objects']} | Evaluated Tris: {metrics['total_car_tris']:,}")
    print(f"Dimensions XYZ  : {metrics['dimensions_xyz_m']} m")
    print(f"Global min_z_m  : {metrics['min_z_m']:.5f} m (target == 0.00000)")

    for wname in ("GT3_Wheel_FL_Tire", "GT3_Wheel_FR_Tire", "GT3_Wheel_RL_Tire", "GT3_Wheel_RR_Tire"):
        if wname in sb:
            print(f"  {wname:22s}: min_z={sb[wname][0].z:.5f} m, max_z={sb[wname][1].z:.4f} m")

    roof_max_z = sb["GT3_Roof_Panel"][1].z if "GT3_Roof_Panel" in sb else 1.28
    net_max_z = sb["GT3_Interior_WindowNet"][1].z if "GT3_Interior_WindowNet" in sb else 0.0
    cage_max_z = sb["GT3_Interior_RollCage"][1].z if "GT3_Interior_RollCage" in sb else 0.0
    hl_max_z = sb["GT3_Headlight_Cover_L"][1].z if "GT3_Headlight_Cover_L" in sb else 0.0
    louver_max_z = sb["GT3_Front_Fender_Louvers"][1].z if "GT3_Front_Fender_Louvers" in sb else 0.0

    print(f"  Roof Panel max_z      : {roof_max_z:.4f} m")
    print(f"  Window Net max_z      : {net_max_z:.4f} m  (<= roof: {net_max_z <= roof_max_z - 0.02})")
    print(f"  Roll Cage  max_z      : {cage_max_z:.4f} m  (<= roof: {cage_max_z <= roof_max_z - 0.02})")
    print(f"  Headlight L surface z : {hl_surf_l.z:.4f} m | Cover max_z: {hl_max_z:.4f} m")
    print(f"  Fender Louvers max_z  : {louver_max_z:.4f} m")
    print("====================================================================\n")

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

    clear_scene()
    mats = build_materials()

    body_obj = build_body_shell(mats)
    build_hood_extractor_internals(mats)
    build_greenhouse(mats)

    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    body_eval = body_obj.evaluated_get(depsgraph)

    _, _, hl_surf_l = build_headlight_unit(body_eval, mats, side=-1)
    build_headlight_unit(body_eval, mats, side=1)

    build_front_bumper_and_aero(mats)
    build_fender_louvers(body_eval, mats)
    build_side_skirts_and_rear_scoop(mats)
    build_wing_mirrors(mats)
    build_rear_fascia_and_wing(mats)

    build_interior_cockpit(mats)
    build_all_wheels(mats)
    build_surface_decals(body_eval, mats)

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
