#!/usr/bin/env python3
"""
Production-grade Blender 5.0.1 procedural studio GT3 race car generator (v4).
Model: Porsche 911 GT3 R (992-style) #17 Acid Chartreuse-Yellow (#B2BE0C) & Carbon Black.

Coordinate System:
    +Y = Forward (front splitter tip at Y = +2.30 m, rear tail at Y = -2.26 m)
    +X = Right (passenger side), -X = Left (driver side, faces hero 3/4 camera)
    +Z = Up, Z = 0.00 m = Studio floor plane (all 4 tires rest exactly at Z = 0.0)

Usage:
    blender -b --python build_gt3_car.py -- --out ./out --samples 48 --res-x 1280 --res-y 720 --shot all
"""

import argparse
import json
import math
import os
import shutil
import sys
import tempfile
import time

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector


# =============================================================================
# 1. GLOBAL DIMENSIONS & CONSTANTS (METRIC)
# =============================================================================

Y_FRONT_AXLE = 1.260
Y_REAR_AXLE = -1.190  # Wheelbase = 2.450 m

R_TIRE_FRONT = 0.340
W_TIRE_FRONT = 0.310
X_WHEEL_FRONT = 0.835

R_TIRE_REAR = 0.355
W_TIRE_REAR = 0.345
X_WHEEL_REAR = 0.835

R_RIM = 0.242
ARCH_CLEARANCE = 0.048

CAR_COLLECTION_NAME = "GT3_RaceCar"
STUDIO_COLLECTION_NAME = "Studio_Rig"


# =============================================================================
# 2. UTILITY HELPERS (BLENDER 5.0.1 SAFE)
# =============================================================================


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def get_or_create_collection(name, parent=None):
    if name in bpy.data.collections:
        return bpy.data.collections[name]
    col = bpy.data.collections.new(name)
    if parent is None:
        bpy.context.scene.collection.children.link(col)
    else:
        parent.children.link(col)
    return col


def link_to_collection(obj, col):
    for c in list(obj.users_collection):
        c.objects.unlink(obj)
    col.objects.link(obj)


def set_smooth(mesh_data, smooth=True):
    n = len(mesh_data.polygons)
    if n > 0:
        mesh_data.polygons.foreach_set("use_smooth", [smooth] * n)


def finalize_bmesh(
    bm, name, col, mat=None, smooth=True, mirror_x=False, subsurf=0, solidify=0.0
):
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    set_smooth(mesh, smooth=smooth)
    obj = bpy.data.objects.new(name, mesh)
    link_to_collection(obj, col)
    if mat is not None:
        if isinstance(mat, (list, tuple)):
            for m in mat:
                obj.data.materials.append(m)
        else:
            obj.data.materials.append(mat)
    if mirror_x:
        mod = obj.modifiers.new(name="MirrorX", type="MIRROR")
        mod.use_axis = (True, False, False)
        mod.use_clip = True
        mod.use_mirror_merge = True
        mod.merge_threshold = 0.002
    if solidify > 0.0:
        sol = obj.modifiers.new(name="Solidify", type="SOLIDIFY")
        sol.thickness = solidify
        sol.offset = 0.0
    if subsurf > 0:
        sub = obj.modifiers.new(name="Subsurf", type="SUBSURF")
        sub.levels = subsurf
        sub.render_levels = subsurf
    return obj


def set_bsdf_input(bsdf, name, value):
    if name in bsdf.inputs:
        bsdf.inputs[name].default_value = value


def srgb_to_linear_val(c):
    if c <= 0.04045:
        return c / 12.92
    return ((c + 0.055) / 1.055) ** 2.4


def hex_to_linear_rgba(hex_str, alpha=1.0):
    h = hex_str.lstrip("#")
    r = int(h[0:2], 16) / 255.0
    g = int(h[2:4], 16) / 255.0
    b = int(h[4:6], 16) / 255.0
    return (
        srgb_to_linear_val(r),
        srgb_to_linear_val(g),
        srgb_to_linear_val(b),
        alpha,
    )


def create_bpy_image_from_numpy(name, rgba_array, tex_dir, colorspace="sRGB"):
    arr = np.clip(np.ascontiguousarray(rgba_array, dtype=np.float32), 0.0, 1.0)
    h, w, _ = arr.shape
    img = bpy.data.images.new(
        name=name, width=w, height=h, alpha=True, float_buffer=False
    )
    img.pixels.foreach_set(arr.ravel())
    img.update()
    png_path = os.path.join(tex_dir, f"{name}.png")
    img.filepath_raw = png_path
    img.file_format = "PNG"
    img.save()
    img.reload()
    try:
        img.colorspace_settings.name = colorspace
    except Exception:
        pass
    img.pack()
    return img


# =============================================================================
# 3. RAZOR-SHARP SDF VECTOR STROKE FONT & ANTI-ALIASED LIVERY GENERATORS
# =============================================================================

VECTOR_GLYPHS = {
    "A": [[(0.05, 1.0), (0.50, 0.0), (0.95, 1.0)], [(0.22, 0.66), (0.78, 0.66)]],
    "D": [[(0.10, 0.0), (0.10, 1.0)], [(0.10, 0.0), (0.62, 0.0), (0.86, 0.20), (0.92, 0.50), (0.86, 0.80), (0.62, 1.0), (0.10, 1.0)]],
    "G": [[(0.90, 0.20), (0.70, 0.0), (0.28, 0.0), (0.08, 0.22), (0.08, 0.78), (0.28, 1.0), (0.72, 1.0), (0.90, 0.80), (0.90, 0.52), (0.52, 0.52)]],
    "I": [[(0.22, 0.0), (0.78, 0.0)], [(0.50, 0.0), (0.50, 1.0)], [(0.22, 1.0), (0.78, 1.0)]],
    "L": [[(0.12, 0.0), (0.12, 1.0), (0.90, 1.0)]],
    "M": [[(0.06, 1.0), (0.06, 0.0), (0.50, 0.58), (0.94, 0.0), (0.94, 1.0)]],
    "N": [[(0.10, 1.0), (0.10, 0.0), (0.90, 1.0), (0.90, 0.0)]],
    "O": [[(0.30, 0.0), (0.70, 0.0), (0.92, 0.22), (0.92, 0.78), (0.70, 1.0), (0.30, 1.0), (0.08, 0.78), (0.08, 0.22), (0.30, 0.0)]],
    "P": [[(0.12, 1.0), (0.12, 0.0), (0.68, 0.0), (0.90, 0.16), (0.90, 0.38), (0.68, 0.54), (0.12, 0.54)]],
    "R": [[(0.12, 1.0), (0.12, 0.0), (0.68, 0.0), (0.90, 0.16), (0.90, 0.36), (0.68, 0.52), (0.12, 0.52)], [(0.52, 0.52), (0.92, 1.0)]],
    "S": [[(0.88, 0.16), (0.70, 0.0), (0.26, 0.0), (0.10, 0.16), (0.10, 0.36), (0.28, 0.48), (0.72, 0.52), (0.90, 0.66), (0.90, 0.84), (0.72, 1.0), (0.26, 1.0), (0.08, 0.84)]],
    "T": [[(0.06, 0.0), (0.94, 0.0)], [(0.50, 0.0), (0.50, 1.0)]],
    "U": [[(0.10, 0.0), (0.10, 0.76), (0.30, 1.0), (0.70, 1.0), (0.90, 0.76), (0.90, 0.0)]],
    "1": [[(0.22, 0.20), (0.54, 0.0), (0.54, 1.0)], [(0.20, 1.0), (0.86, 1.0)]],
    "3": [[(0.12, 0.12), (0.30, 0.0), (0.72, 0.0), (0.88, 0.18), (0.88, 0.36), (0.68, 0.48), (0.38, 0.48)], [(0.68, 0.48), (0.90, 0.64), (0.90, 0.84), (0.72, 1.0), (0.28, 1.0), (0.10, 0.86)]],
    "7": [[(0.08, 0.0), (0.92, 0.0), (0.36, 1.0)]],
    "#": [[(0.32, 0.05), (0.22, 0.95)], [(0.74, 0.05), (0.64, 0.95)], [(0.08, 0.34), (0.92, 0.34)], [(0.04, 0.66), (0.88, 0.66)]],
    "-": [[(0.14, 0.50), (0.86, 0.50)]],
    " ": [],
}

# Saturated racing chartreuse-yellow (#B2BE0C) and deep carbon/rubber black (#141517)
SRGB_LIME = np.array([178.0 / 255.0, 190.0 / 255.0, 12.0 / 255.0, 1.0], dtype=np.float32)
SRGB_TIRE_BLK = np.array([20.0 / 255.0, 21.0 / 255.0, 23.0 / 255.0, 1.0], dtype=np.float32)
SRGB_DEEP_BLK = np.array([15.0 / 255.0, 16.0 / 255.0, 19.0 / 255.0, 1.0], dtype=np.float32)


def draw_sdf_text_np(
    canvas, text, x0, y0, char_w, char_h, color, stroke_r=None, italic=0.20, tracking=1.24
):
    h, w, _ = canvas.shape
    if stroke_r is None:
        stroke_r = max(1.6, min(char_w, char_h) * 0.13)
    aa = 1.15
    col = np.array(color, dtype=np.float32)

    segs = []
    cx = float(x0)
    for ch in text.upper():
        for poly in VECTOR_GLYPHS.get(ch, []):
            for k in range(len(poly) - 1):
                ux0, uy0 = poly[k]
                ux1, uy1 = poly[k + 1]
                segs.append((
                    cx + ux0 * char_w + (1.0 - uy0) * char_h * italic,
                    y0 + uy0 * char_h,
                    cx + ux1 * char_w + (1.0 - uy1) * char_h * italic,
                    y0 + uy1 * char_h,
                ))
        cx += char_w * (0.58 if ch == " " else tracking)

    if not segs:
        return

    pad = stroke_r + aa + 2.0
    xs_all = [p for s in segs for p in (s[0], s[2])]
    ys_all = [p for s in segs for p in (s[1], s[3])]
    ix1, ix2 = max(0, int(math.floor(min(xs_all) - pad))), min(w, int(math.ceil(max(xs_all) + pad)))
    iy1, iy2 = max(0, int(math.floor(min(ys_all) - pad))), min(h, int(math.ceil(max(ys_all) + pad)))
    if ix2 <= ix1 or iy2 <= iy1:
        return

    yy, xx = np.mgrid[iy1:iy2, ix1:ix2]
    xx_f, yy_f = xx.astype(np.float32), yy.astype(np.float32)
    min_d2 = np.full(xx_f.shape, 1e12, dtype=np.float32)

    for (x1, y1, x2, y2) in segs:
        dx, dy = x2 - x1, y2 - y1
        len2 = dx * dx + dy * dy
        if len2 < 1e-6:
            d2 = (xx_f - x1) ** 2 + (yy_f - y1) ** 2
        else:
            t = np.clip(((xx_f - x1) * dx + (yy_f - y1) * dy) / len2, 0.0, 1.0)
            d2 = (xx_f - (x1 + t * dx)) ** 2 + (yy_f - (y1 + t * dy)) ** 2
        min_d2 = np.minimum(min_d2, d2)

    alpha = np.clip((stroke_r + aa - np.sqrt(min_d2)) / (2.0 * aa), 0.0, 1.0)
    alpha = alpha * alpha * (3.0 - 2.0 * alpha)
    a3 = alpha[:, :, None]
    region = canvas[iy1:iy2, ix1:ix2]
    canvas[iy1:iy2, ix1:ix2, :3] = region[:, :, :3] * (1.0 - a3) + col[:3] * a3
    canvas[iy1:iy2, ix1:ix2, 3] = np.maximum(region[:, :, 3], alpha * col[3])


def draw_rect_np(canvas, x1, y1, x2, y2, color):
    h, w, _ = canvas.shape
    ix1, iy1 = max(0, int(x1)), max(0, int(y1))
    ix2, iy2 = min(w, int(x2)), min(h, int(y2))
    if ix2 > ix1 and iy2 > iy1:
        canvas[iy1:iy2, ix1:ix2] = np.array(color, dtype=np.float32)


def generate_body_livery_top_image(tex_dir):
    res = 2048
    img = np.empty((res, res, 4), dtype=np.float32)
    img[:, :] = SRGB_LIME

    vv, uu = np.mgrid[0:res, 0:res]
    x = (uu / float(res - 1)) * 2.30 - 1.15
    y = (vv / float(res - 1)) * 4.70 - 2.35
    ax = np.abs(x)

    # Twin bold gloss-black racing stripes flanking the deep U-shaped hood duct
    t_nose = np.clip((2.18 - y) / 1.80, 0.0, 1.0)
    inner_edge = 0.088 + 0.055 * t_nose
    outer_edge = 0.285 + 0.140 * t_nose
    img[(ax >= inner_edge) & (ax <= outer_edge) & (y >= -2.10) & (y <= 1.98)] = SRGB_DEEP_BLK
    img[(ax >= outer_edge + 0.025) & (ax <= outer_edge + 0.048) & (y >= 0.45) & (y <= 1.96)] = SRGB_DEEP_BLK

    # Black carbon roof cap & rear haunch / full-width dark rear bumper
    img[(y >= -1.05) & (y <= 0.46) & (ax <= 0.62)] = SRGB_DEEP_BLK
    rear_sweep_y = -0.68 - 0.50 * np.clip((0.96 - ax) / 0.52, 0.0, 1.0)
    img[(y <= rear_sweep_y) & (ax >= 0.45)] = SRGB_DEEP_BLK
    img[y <= -1.96] = SRGB_DEEP_BLK

    # Bold "DUNLOP" across the upper yellow nose right above the front plate (Y ~ +2.06)
    top_down = np.flipud(img).copy()
    draw_sdf_text_np(
        top_down, "DUNLOP", 635, 92, 98.0, 88.0, SRGB_DEEP_BLK, stroke_r=13.0, italic=0.18, tracking=1.22
    )

    return create_bpy_image_from_numpy("Livery_Body_Top_2048", np.flipud(top_down), tex_dir, colorspace="sRGB")


def generate_body_livery_side_image(tex_dir):
    w, h = 2048, 1024
    img = np.empty((h, w, 4), dtype=np.float32)
    img[:, :] = SRGB_LIME

    yy, xx = np.mgrid[0:h, 0:w]
    y_world = 2.35 - (xx / float(w - 1)) * 4.70
    z_world = (1.0 - yy / float(h - 1)) * 1.35

    # Sweeping black rear haunch & upper rear band
    haunch_edge = -0.50 - 0.80 * np.clip((z_world - 0.14) / 0.80, 0.0, 1.0)
    haunch_alpha = np.clip((haunch_edge - y_world) / 0.012, 0.0, 1.0)
    a3 = haunch_alpha[:, :, None]
    img[:, :, :3] = img[:, :, :3] * (1.0 - a3) + SRGB_DEEP_BLK[:3] * a3
    img[(y_world < -0.82) & (z_world >= 0.82)] = SRGB_DEEP_BLK

    # Diagonal black racing slash behind door panel
    slash_dist = np.abs((y_world + 0.44) * 1.15 + (z_world - 0.20) * 0.92)
    slash_a = np.clip((0.056 - slash_dist) / 0.008, 0.0, 1.0) * (
        (y_world >= -0.78) & (y_world <= -0.18) & (z_world >= 0.16) & (z_world <= 0.78)
    ).astype(np.float32)
    img[:, :, :3] = img[:, :, :3] * (1.0 - slash_a[:, :, None]) + SRGB_DEEP_BLK[:3] * slash_a[:, :, None]

    # Razor-sharp SDF Door #17 Number Panel
    bx1, by1, bx2, by2 = 812, 476, 1028, 826
    draw_rect_np(img, bx1, by1, bx2, by2, SRGB_DEEP_BLK)
    draw_rect_np(img, bx1 + 14, by1 + 56, bx2 - 14, by2 - 52, SRGB_LIME)
    draw_sdf_text_np(img, "GRAN TURISMO", bx1 + 16, by1 + 15, 13.5, 25.0, SRGB_LIME, stroke_r=2.1, italic=0.14, tracking=1.18)
    draw_sdf_text_np(img, "17", bx1 + 26, by1 + 88, 66.0, 152.0, SRGB_DEEP_BLK, stroke_r=11.5, italic=0.22, tracking=1.18)
    draw_sdf_text_np(img, "DUNLOP", bx1 + 26, by2 - 42, 23.0, 30.0, SRGB_LIME, stroke_r=3.6, italic=0.16, tracking=1.22)

    # Anti-aliased Dunlop D-Arrow Emblem
    cx, cy = 1105.0, 625.0
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    arc_a = np.clip((9.0 - np.abs(dist - 99.0)) / 1.8, 0.0, 1.0) * (xx > cx - 26.0).astype(np.float32)
    img[:, :, :3] = img[:, :, :3] * (1.0 - arc_a[:, :, None]) + SRGB_DEEP_BLK[:3] * arc_a[:, :, None]
    d_edge1 = (1226.0 - xx) * 0.56 - np.abs(yy - 625.0)
    d_edge2 = (xx - 1074.0) - np.abs(yy - 625.0) * 0.14
    diam_a = np.clip(np.minimum(d_edge1, d_edge2) / 1.8, 0.0, 1.0)
    img[:, :, :3] = img[:, :, :3] * (1.0 - diam_a[:, :, None]) + SRGB_DEEP_BLK[:3] * diam_a[:, :, None]
    draw_sdf_text_np(img, "D", 1094, 592, 46.0, 64.0, SRGB_LIME, stroke_r=7.2, italic=0.14, tracking=1.1)

    # Front fender "DUNLOP" above wheel arch & lifted "GRAN TURISMO" cleanly ABOVE upper canard!
    draw_sdf_text_np(img, "DUNLOP", 386, 456, 26.0, 40.0, SRGB_DEEP_BLK, stroke_r=4.2, italic=0.18, tracking=1.22)
    draw_sdf_text_np(img, "GRAN TURISMO", 148, 636, 13.5, 25.0, SRGB_DEEP_BLK, stroke_r=2.3, italic=0.16, tracking=1.18)
    draw_sdf_text_np(img, "GRAN TURISMO", 1340, 760, 13.0, 24.0, SRGB_LIME, stroke_r=2.1, italic=0.16, tracking=1.18)

    return create_bpy_image_from_numpy("Livery_Body_Side_2048", np.flipud(img), tex_dir, colorspace="sRGB")


def generate_sunstrip_image(tex_dir):
    w, h = 1024, 256
    img = np.empty((h, w, 4), dtype=np.float32)
    img[:, :] = SRGB_DEEP_BLK
    draw_sdf_text_np(img, "GRAN TURISMO", 78, 58, 62.0, 136.0, SRGB_LIME, stroke_r=9.5, italic=0.18, tracking=1.22)
    return create_bpy_image_from_numpy("Decal_Sunstrip", np.flipud(img), tex_dir, colorspace="sRGB")


def generate_license_plate_image(tex_dir):
    w, h = 1024, 256
    img = np.ones((h, w, 4), dtype=np.float32)
    img[:, :, 0:3] = 0.94
    blk = (0.04, 0.04, 0.05, 1.0)
    blue = (0.07, 0.20, 0.58, 1.0)
    yel = (0.95, 0.82, 0.14, 1.0)

    draw_rect_np(img, 0, 0, w, 12, blk)
    draw_rect_np(img, 0, h - 12, w, h, blk)
    draw_rect_np(img, 0, 0, 12, h, blk)
    draw_rect_np(img, w - 12, 0, w, h, blk)
    draw_rect_np(img, 12, 12, 118, h - 12, blue)
    draw_sdf_text_np(img, "D", 42, 142, 42.0, 68.0, (0.96, 0.96, 0.96, 1.0), stroke_r=6.5, italic=0.0)
    for k in range(8):
        ang = k * math.pi * 0.25
        sx, sy = int(65 + 24 * math.cos(ang)), int(78 + 24 * math.sin(ang))
        draw_rect_np(img, sx - 3, sy - 3, sx + 3, sy + 3, yel)
    draw_sdf_text_np(img, "GT3-R #17", 156, 54, 76.0, 148.0, blk, stroke_r=11.0, italic=0.06, tracking=1.22)
    return create_bpy_image_from_numpy("Decal_Front_Plate", np.flipud(img), tex_dir, colorspace="sRGB")


def generate_tire_sidewall_image(tex_dir):
    size = 1024
    img = np.empty((size, size, 4), dtype=np.float32)
    img[:, :] = SRGB_TIRE_BLK

    strip_w, strip_h = 1024, 192
    strip = np.zeros((strip_h, strip_w, 4), dtype=np.float32)
    draw_sdf_text_np(strip, "DUNLOP", 78, 22, 118.0, 146.0, (1.0, 1.0, 1.0, 1.0), stroke_r=16.5, italic=0.14, tracking=1.24)
    text_alpha = strip[:, :, 3]

    yy, xx = np.mgrid[0:size, 0:size]
    cx, cy = size * 0.5, size * 0.5
    dx = (xx - cx) / (size * 0.5)
    dy = (yy - cy) / (size * 0.5)
    r = np.sqrt(dx * dx + dy * dy)
    theta = np.arctan2(dy, dx)

    yel = np.array([0.92, 0.88, 0.12, 1.0], dtype=np.float32)
    r_inner, r_outer = 0.735, 0.905
    radial_band = (r >= r_inner) & (r <= r_outer)
    half_span = 0.72

    for center_ang, flip_arc in ((-math.pi * 0.5, False), (math.pi * 0.5, True)):
        ang_diff = np.arctan2(np.sin(theta - center_ang), np.cos(theta - center_ang))
        in_arc = radial_band & (np.abs(ang_diff) <= half_span)
        u = (ang_diff[in_arc] + half_span) / (2.0 * half_span)
        v = (r_outer - r[in_arc]) / (r_outer - r_inner)
        if flip_arc:
            u = 1.0 - u
            v = 1.0 - v
        ix = np.clip((u * (strip_w - 1)).astype(np.int32), 0, strip_w - 1)
        iy = np.clip((v * (strip_h - 1)).astype(np.int32), 0, strip_h - 1)
        a = text_alpha[iy, ix]
        ys, xs = np.where(in_arc)
        img[ys, xs, :3] = img[ys, xs, :3] * (1.0 - a[:, None]) + yel[:3] * a[:, None]

    for side_ang in (0.0, math.pi):
        ang_diff = np.arctan2(np.sin(theta - side_ang), np.cos(theta - side_ang))
        stripe = (r >= 0.808) & (r <= 0.838) & (np.abs(ang_diff) <= 0.42)
        img[stripe] = yel

    return create_bpy_image_from_numpy("Tire_Sidewall_Dunlop", np.flipud(img), tex_dir, colorspace="sRGB")


def generate_brake_rotor_image(tex_dir):
    size = 1024
    yy, xx = np.mgrid[0:size, 0:size]
    cx, cy = size * 0.5, size * 0.5
    dx = (xx - cx) / (size * 0.5)
    dy = (yy - cy) / (size * 0.5)
    r = np.sqrt(dx * dx + dy * dy)

    img = np.zeros((size, size, 4), dtype=np.float32)
    grooves = np.clip(0.56 + 0.09 * np.sin(r * 420.0) + 0.05 * np.sin(r * 980.0), 0.36, 0.76)
    img[:, :, 0] = grooves
    img[:, :, 1] = grooves * 0.99
    img[:, :, 2] = grooves * 0.97
    img[:, :, 3] = 1.0
    img[r < 0.46, 0:3] = 0.08

    for i in range(16):
        base_a = i * (2.0 * math.pi / 16.0)
        for j, hr in enumerate((0.55, 0.66, 0.77, 0.88)):
            a = base_a + j * 0.075
            hx, hy = hr * math.cos(a), hr * math.sin(a)
            img[((dx - hx) ** 2 + (dy - hy) ** 2) < (0.019 ** 2), 0:3] = 0.02

    return create_bpy_image_from_numpy("Brake_Rotor_Drilled", np.flipud(img), tex_dir, colorspace="sRGB")


def generate_motec_screen_image(tex_dir):
    """Crisp glowing MoTeC digital racing telemetry screen with RPM shift LED bar."""
    w, h = 512, 256
    img = np.zeros((h, w, 4), dtype=np.float32)
    img[:, :, 0:3] = 0.03
    img[:, :, 3] = 1.0
    # Top RPM shift LED bar: green -> yellow -> red
    for i in range(12):
        x1 = 24 + i * 39
        col = (0.10, 0.95, 0.25, 1.0) if i < 6 else ((0.98, 0.85, 0.10, 1.0) if i < 9 else (1.0, 0.12, 0.10, 1.0))
        draw_rect_np(img, x1, 14, x1 + 30, 38, col)
    # Cyan lap timer & gear readout
    draw_sdf_text_np(img, "17", 42, 74, 58.0, 118.0, (0.12, 0.92, 1.0, 1.0), stroke_r=7.0, italic=0.05)
    draw_sdf_text_np(img, "GT3-R", 220, 82, 34.0, 56.0, (0.95, 0.98, 0.25, 1.0), stroke_r=4.5, italic=0.08)
    draw_rect_np(img, 220, 162, 468, 198, (0.10, 0.72, 0.95, 1.0))
    return create_bpy_image_from_numpy("Cockpit_MoTeC_Screen", np.flipud(img), tex_dir, colorspace="sRGB")


# =============================================================================
# 4. MATERIALS LIBRARY (SATURATED #B2BE0C PAINT, CRYSTAL-CLEAR GLASS, COVE)
# =============================================================================


def build_materials(tex_dir):
    mats = {}

    tex_body_top = generate_body_livery_top_image(tex_dir)
    tex_body_side = generate_body_livery_side_image(tex_dir)
    tex_sunstrip = generate_sunstrip_image(tex_dir)
    tex_plate = generate_license_plate_image(tex_dir)
    tex_sidewall = generate_tire_sidewall_image(tex_dir)
    tex_rotor = generate_brake_rotor_image(tex_dir)
    tex_motec = generate_motec_screen_image(tex_dir)

    # 1. Main Body Livery Paint (#B2BE0C saturated chartreuse-yellow + gloss black)
    m_body = bpy.data.materials.new("Mat_Body_Livery")
    if hasattr(m_body, "use_nodes"):
        m_body.use_nodes = True
    nt = m_body.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")

    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep_obj = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Object"], sep_obj.inputs["Vector"])

    m_tx = nt.nodes.new("ShaderNodeMapRange")
    m_tx.inputs["From Min"].default_value = -1.15
    m_tx.inputs["From Max"].default_value = 1.15
    m_ty = nt.nodes.new("ShaderNodeMapRange")
    m_ty.inputs["From Min"].default_value = -2.35
    m_ty.inputs["From Max"].default_value = 2.35
    comb_top = nt.nodes.new("ShaderNodeCombineXYZ")
    img_top = nt.nodes.new("ShaderNodeTexImage")
    img_top.image = tex_body_top
    img_top.extension = "EXTEND"
    nt.links.new(sep_obj.outputs["X"], m_tx.inputs["Value"])
    nt.links.new(sep_obj.outputs["Y"], m_ty.inputs["Value"])
    nt.links.new(m_tx.outputs["Result"], comb_top.inputs["X"])
    nt.links.new(m_ty.outputs["Result"], comb_top.inputs["Y"])
    nt.links.new(comb_top.outputs["Vector"], img_top.inputs["Vector"])

    m_sy = nt.nodes.new("ShaderNodeMapRange")
    m_sy.inputs["From Min"].default_value = 2.35
    m_sy.inputs["From Max"].default_value = -2.35
    m_sz = nt.nodes.new("ShaderNodeMapRange")
    m_sz.inputs["From Min"].default_value = 0.0
    m_sz.inputs["From Max"].default_value = 1.35
    comb_side = nt.nodes.new("ShaderNodeCombineXYZ")
    img_side = nt.nodes.new("ShaderNodeTexImage")
    img_side.image = tex_body_side
    img_side.extension = "EXTEND"
    nt.links.new(sep_obj.outputs["Y"], m_sy.inputs["Value"])
    nt.links.new(sep_obj.outputs["Z"], m_sz.inputs["Value"])
    nt.links.new(m_sy.outputs["Result"], comb_side.inputs["X"])
    nt.links.new(m_sz.outputs["Result"], comb_side.inputs["Y"])
    nt.links.new(comb_side.outputs["Vector"], img_side.inputs["Vector"])

    geom = nt.nodes.new("ShaderNodeNewGeometry")
    sep_n = nt.nodes.new("ShaderNodeSeparateXYZ")
    abs_nx = nt.nodes.new("ShaderNodeMath")
    abs_nx.operation = "ABSOLUTE"
    blend_map = nt.nodes.new("ShaderNodeMapRange")
    blend_map.inputs["From Min"].default_value = 0.42
    blend_map.inputs["From Max"].default_value = 0.62
    blend_map.clamp = True

    mix_col = nt.nodes.new("ShaderNodeMix")
    mix_col.data_type = "RGBA"
    nt.links.new(geom.outputs["Normal"], sep_n.inputs["Vector"])
    nt.links.new(sep_n.outputs["X"], abs_nx.inputs[0])
    nt.links.new(abs_nx.outputs["Value"], blend_map.inputs["Value"])
    nt.links.new(blend_map.outputs["Result"], mix_col.inputs["Factor"])
    nt.links.new(img_top.outputs["Color"], mix_col.inputs["A"])
    nt.links.new(img_side.outputs["Color"], mix_col.inputs["B"])

    set_bsdf_input(bsdf, "Metallic", 0.08)
    set_bsdf_input(bsdf, "Roughness", 0.14)
    set_bsdf_input(bsdf, "Specular IOR Level", 0.48)
    set_bsdf_input(bsdf, "Coat Weight", 1.0)
    set_bsdf_input(bsdf, "Coat Roughness", 0.025)
    set_bsdf_input(bsdf, "Coat IOR", 1.54)

    nt.links.new(mix_col.outputs["Result"], bsdf.inputs["Base Color"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    mats["body_livery"] = m_body

    # 2. Pure Saturated Chartreuse-Yellow Paint (#B2BE0C)
    m_yel = bpy.data.materials.new("Mat_Lime_Yellow")
    if hasattr(m_yel, "use_nodes"):
        m_yel.use_nodes = True
    bsdf = m_yel.node_tree.nodes["Principled BSDF"]
    set_bsdf_input(bsdf, "Base Color", hex_to_linear_rgba("#B2BE0C"))
    set_bsdf_input(bsdf, "Metallic", 0.08)
    set_bsdf_input(bsdf, "Roughness", 0.14)
    set_bsdf_input(bsdf, "Coat Weight", 1.0)
    set_bsdf_input(bsdf, "Coat Roughness", 0.025)
    mats["lime_yellow"] = m_yel

    # 3. Satin/Matte Carbon Black (#111316)
    m_carbon = bpy.data.materials.new("Mat_Carbon_Fiber")
    if hasattr(m_carbon, "use_nodes"):
        m_carbon.use_nodes = True
    nt = m_carbon.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    tc_c = nt.nodes.new("ShaderNodeTexCoord")
    mp_c = nt.nodes.new("ShaderNodeMapping")
    mp_c.inputs["Scale"].default_value = (220.0, 220.0, 220.0)
    chk = nt.nodes.new("ShaderNodeTexChecker")
    chk.inputs["Scale"].default_value = 1.0
    chk.inputs["Color1"].default_value = hex_to_linear_rgba("#0F1114")
    chk.inputs["Color2"].default_value = hex_to_linear_rgba("#1B1D22")
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.06
    bump.inputs["Distance"].default_value = 0.0015
    set_bsdf_input(bsdf, "Metallic", 0.08)
    set_bsdf_input(bsdf, "Roughness", 0.34)
    set_bsdf_input(bsdf, "Specular IOR Level", 0.38)
    set_bsdf_input(bsdf, "Coat Weight", 0.25)
    set_bsdf_input(bsdf, "Coat Roughness", 0.18)
    nt.links.new(tc_c.outputs["Object"], mp_c.inputs["Vector"])
    nt.links.new(mp_c.outputs["Vector"], chk.inputs["Vector"])
    nt.links.new(chk.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(chk.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    mats["carbon"] = m_carbon

    # 4. Gloss Black Trim & Headlight Bezel (#0E1014)
    m_gblk = bpy.data.materials.new("Mat_Gloss_Black")
    if hasattr(m_gblk, "use_nodes"):
        m_gblk.use_nodes = True
    bsdf = m_gblk.node_tree.nodes["Principled BSDF"]
    set_bsdf_input(bsdf, "Base Color", hex_to_linear_rgba("#0E1014"))
    set_bsdf_input(bsdf, "Metallic", 0.04)
    set_bsdf_input(bsdf, "Roughness", 0.11)
    set_bsdf_input(bsdf, "Coat Weight", 0.90)
    set_bsdf_input(bsdf, "Coat Roughness", 0.03)
    mats["gloss_black"] = m_gblk

    # 5. Deep Matte Black (cavities, intake throats, roll cage)
    m_mblk = bpy.data.materials.new("Mat_Matte_Black")
    if hasattr(m_mblk, "use_nodes"):
        m_mblk.use_nodes = True
    bsdf = m_mblk.node_tree.nodes["Principled BSDF"]
    set_bsdf_input(bsdf, "Base Color", hex_to_linear_rgba("#0D0E11"))
    set_bsdf_input(bsdf, "Roughness", 0.82)
    set_bsdf_input(bsdf, "Specular IOR Level", 0.16)
    mats["matte_black"] = m_mblk

    # 6. Crystal-Clear Lightly Tinted Cockpit Glazing (reveals detailed cockpit!)
    m_glass = bpy.data.materials.new("Mat_Tinted_Glass")
    if hasattr(m_glass, "use_nodes"):
        m_glass.use_nodes = True
    bsdf = m_glass.node_tree.nodes["Principled BSDF"]
    set_bsdf_input(bsdf, "Base Color", (0.48, 0.52, 0.56, 1.0))
    set_bsdf_input(bsdf, "Roughness", 0.02)
    set_bsdf_input(bsdf, "IOR", 1.52)
    set_bsdf_input(bsdf, "Transmission Weight", 0.85)
    set_bsdf_input(bsdf, "Alpha", 0.28)
    set_bsdf_input(bsdf, "Coat Weight", 0.90)
    set_bsdf_input(bsdf, "Coat Roughness", 0.02)
    mats["tinted_glass"] = m_glass

    # 7. Clear Headlight Polycarbonate Lens
    m_hglass = bpy.data.materials.new("Mat_Headlight_Glass")
    if hasattr(m_hglass, "use_nodes"):
        m_hglass.use_nodes = True
    bsdf = m_hglass.node_tree.nodes["Principled BSDF"]
    set_bsdf_input(bsdf, "Base Color", (0.94, 0.97, 1.0, 1.0))
    set_bsdf_input(bsdf, "Roughness", 0.012)
    set_bsdf_input(bsdf, "IOR", 1.50)
    set_bsdf_input(bsdf, "Transmission Weight", 0.95)
    set_bsdf_input(bsdf, "Alpha", 0.15)
    set_bsdf_input(bsdf, "Coat Weight", 1.0)
    set_bsdf_input(bsdf, "Coat Roughness", 0.012)
    mats["headlight_glass"] = m_hglass

    # 8. Chrome Projector & Paddle Shifter Aluminum
    m_chrome = bpy.data.materials.new("Mat_Chrome")
    if hasattr(m_chrome, "use_nodes"):
        m_chrome.use_nodes = True
    bsdf = m_chrome.node_tree.nodes["Principled BSDF"]
    set_bsdf_input(bsdf, "Base Color", (0.88, 0.90, 0.94, 1.0))
    set_bsdf_input(bsdf, "Metallic", 1.0)
    set_bsdf_input(bsdf, "Roughness", 0.06)
    mats["chrome"] = m_chrome

    # 9. LED DRL White Emissive
    m_drl = bpy.data.materials.new("Mat_LED_DRL")
    if hasattr(m_drl, "use_nodes"):
        m_drl.use_nodes = True
    bsdf = m_drl.node_tree.nodes["Principled BSDF"]
    set_bsdf_input(bsdf, "Base Color", (0.96, 0.98, 1.0, 1.0))
    set_bsdf_input(bsdf, "Emission Color", (0.94, 0.98, 1.0, 1.0))
    set_bsdf_input(bsdf, "Emission Strength", 18.0)
    mats["led_drl"] = m_drl

    # 10. LED Rear Taillight Bar Red Emissive
    m_tail = bpy.data.materials.new("Mat_LED_Taillight")
    if hasattr(m_tail, "use_nodes"):
        m_tail.use_nodes = True
    bsdf = m_tail.node_tree.nodes["Principled BSDF"]
    set_bsdf_input(bsdf, "Base Color", (0.88, 0.02, 0.02, 1.0))
    set_bsdf_input(bsdf, "Roughness", 0.12)
    set_bsdf_input(bsdf, "Emission Color", (1.0, 0.025, 0.02, 1.0))
    set_bsdf_input(bsdf, "Emission Strength", 24.0)
    mats["led_taillight"] = m_tail

    # 11. Satin Matte-Black 10-Spoke Rim (#181A1F)
    m_rim = bpy.data.materials.new("Mat_Rim_Satin_Dark")
    if hasattr(m_rim, "use_nodes"):
        m_rim.use_nodes = True
    bsdf = m_rim.node_tree.nodes["Principled BSDF"]
    set_bsdf_input(bsdf, "Base Color", hex_to_linear_rgba("#181A1F"))
    set_bsdf_input(bsdf, "Metallic", 0.82)
    set_bsdf_input(bsdf, "Roughness", 0.28)
    set_bsdf_input(bsdf, "Coat Weight", 0.15)
    mats["rim_dark"] = m_rim

    # 12. Deep Anodized Crimson Center-Lock Nut (#A81828)
    m_cl_red = bpy.data.materials.new("Mat_CenterLock_Crimson")
    if hasattr(m_cl_red, "use_nodes"):
        m_cl_red.use_nodes = True
    bsdf = m_cl_red.node_tree.nodes["Principled BSDF"]
    set_bsdf_input(bsdf, "Base Color", hex_to_linear_rgba("#A81828"))
    set_bsdf_input(bsdf, "Metallic", 0.75)
    set_bsdf_input(bsdf, "Roughness", 0.22)
    mats["centerlock_red"] = m_cl_red

    # 13. Racing Red Caliper / Harness / Extinguisher (#C81420)
    m_caliper = bpy.data.materials.new("Mat_Brake_Caliper")
    if hasattr(m_caliper, "use_nodes"):
        m_caliper.use_nodes = True
    bsdf = m_caliper.node_tree.nodes["Principled BSDF"]
    set_bsdf_input(bsdf, "Base Color", hex_to_linear_rgba("#C81420"))
    set_bsdf_input(bsdf, "Metallic", 0.30)
    set_bsdf_input(bsdf, "Roughness", 0.26)
    set_bsdf_input(bsdf, "Coat Weight", 0.55)
    mats["caliper"] = m_caliper

    m_harness = bpy.data.materials.new("Mat_Racing_Harness_Red")
    if hasattr(m_harness, "use_nodes"):
        m_harness.use_nodes = True
    bsdf = m_harness.node_tree.nodes["Principled BSDF"]
    set_bsdf_input(bsdf, "Base Color", hex_to_linear_rgba("#CC1622"))
    set_bsdf_input(bsdf, "Roughness", 0.78)
    mats["harness_red"] = m_harness

    # 14. Cross-Drilled Steel Brake Rotor
    m_rotor = bpy.data.materials.new("Mat_Brake_Rotor")
    if hasattr(m_rotor, "use_nodes"):
        m_rotor.use_nodes = True
    nt = m_rotor.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    img_r = nt.nodes.new("ShaderNodeTexImage")
    img_r.image = tex_rotor
    set_bsdf_input(bsdf, "Metallic", 0.92)
    set_bsdf_input(bsdf, "Roughness", 0.26)
    nt.links.new(img_r.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    mats["brake_rotor"] = m_rotor

    # 15. Deep Vulcanized Black Tire Rubber (#141517)
    m_rubber = bpy.data.materials.new("Mat_Tire_Rubber")
    if hasattr(m_rubber, "use_nodes"):
        m_rubber.use_nodes = True
    bsdf = m_rubber.node_tree.nodes["Principled BSDF"]
    set_bsdf_input(bsdf, "Base Color", hex_to_linear_rgba("#141517"))
    set_bsdf_input(bsdf, "Metallic", 0.0)
    set_bsdf_input(bsdf, "Roughness", 0.78)
    set_bsdf_input(bsdf, "Specular IOR Level", 0.25)
    mats["tire_rubber"] = m_rubber

    # 16. Tire Sidewall (#141517 + crisp yellow DUNLOP arcs)
    m_sidewall = bpy.data.materials.new("Mat_Tire_Sidewall")
    if hasattr(m_sidewall, "use_nodes"):
        m_sidewall.use_nodes = True
    nt = m_sidewall.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    img_s = nt.nodes.new("ShaderNodeTexImage")
    img_s.image = tex_sidewall
    set_bsdf_input(bsdf, "Metallic", 0.0)
    set_bsdf_input(bsdf, "Roughness", 0.76)
    set_bsdf_input(bsdf, "Specular IOR Level", 0.25)
    nt.links.new(img_s.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    mats["tire_sidewall"] = m_sidewall

    # 17. Titanium Exhaust Tips
    m_ti = bpy.data.materials.new("Mat_Titanium_Exhaust")
    if hasattr(m_ti, "use_nodes"):
        m_ti.use_nodes = True
    bsdf = m_ti.node_tree.nodes["Principled BSDF"]
    set_bsdf_input(bsdf, "Base Color", (0.56, 0.52, 0.48, 1.0))
    set_bsdf_input(bsdf, "Metallic", 0.94)
    set_bsdf_input(bsdf, "Roughness", 0.24)
    mats["titanium"] = m_ti

    # 18. Interior Alcantara, Matte-Black Roll Cage & Glowing MoTeC Display
    m_alcantara = bpy.data.materials.new("Mat_Interior_Alcantara")
    if hasattr(m_alcantara, "use_nodes"):
        m_alcantara.use_nodes = True
    bsdf = m_alcantara.node_tree.nodes["Principled BSDF"]
    set_bsdf_input(bsdf, "Base Color", hex_to_linear_rgba("#181A1E"))
    set_bsdf_input(bsdf, "Roughness", 0.88)
    mats["alcantara"] = m_alcantara

    m_cage = bpy.data.materials.new("Mat_Roll_Cage")
    if hasattr(m_cage, "use_nodes"):
        m_cage.use_nodes = True
    bsdf = m_cage.node_tree.nodes["Principled BSDF"]
    set_bsdf_input(bsdf, "Base Color", hex_to_linear_rgba("#1A1C21"))
    set_bsdf_input(bsdf, "Metallic", 0.65)
    set_bsdf_input(bsdf, "Roughness", 0.36)
    mats["roll_cage"] = m_cage

    m_motec = bpy.data.materials.new("Mat_MoTeC_Screen")
    if hasattr(m_motec, "use_nodes"):
        m_motec.use_nodes = True
    nt = m_motec.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    im_m = nt.nodes.new("ShaderNodeTexImage")
    im_m.image = tex_motec
    set_bsdf_input(bsdf, "Roughness", 0.12)
    set_bsdf_input(bsdf, "Emission Strength", 4.5)
    nt.links.new(im_m.outputs["Color"], bsdf.inputs["Base Color"])
    if "Emission Color" in bsdf.inputs:
        nt.links.new(im_m.outputs["Color"], bsdf.inputs["Emission Color"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    mats["motec_screen"] = m_motec

    def make_opaque_image_mat(name, image, roughness=0.18, coat=0.5):
        m = bpy.data.materials.new(name)
        if hasattr(m, "use_nodes"):
            m.use_nodes = True
        nt = m.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        im = nt.nodes.new("ShaderNodeTexImage")
        im.image = image
        im.extension = "EXTEND"
        set_bsdf_input(bsdf, "Roughness", roughness)
        set_bsdf_input(bsdf, "Coat Weight", coat)
        nt.links.new(im.outputs["Color"], bsdf.inputs["Base Color"])
        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
        return m

    mats["decal_sunstrip"] = make_opaque_image_mat("Mat_Decal_Sunstrip", tex_sunstrip, roughness=0.06, coat=0.9)
    mats["decal_plate"] = make_opaque_image_mat("Mat_Decal_Plate", tex_plate, roughness=0.22, coat=0.35)

    # 19. Bright Seamless Studio Cyclorama Sweep (#ECECEC-#F2F2F2 uniform backdrop)
    m_studio = bpy.data.materials.new("Mat_Studio_Sweep")
    if hasattr(m_studio, "use_nodes"):
        m_studio.use_nodes = True
    nt = m_studio.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    geom_s = nt.nodes.new("ShaderNodeNewGeometry")
    sep_sn = nt.nodes.new("ShaderNodeSeparateXYZ")
    wall_emit = nt.nodes.new("ShaderNodeMapRange")
    wall_emit.inputs["From Min"].default_value = 0.0
    wall_emit.inputs["From Max"].default_value = 0.90
    wall_emit.inputs["To Min"].default_value = 2.25
    wall_emit.inputs["To Max"].default_value = 0.0
    wall_emit.clamp = True

    set_bsdf_input(bsdf, "Base Color", hex_to_linear_rgba("#F2F2F2"))
    set_bsdf_input(bsdf, "Roughness", 0.72)
    set_bsdf_input(bsdf, "Specular IOR Level", 0.22)
    set_bsdf_input(bsdf, "Emission Color", hex_to_linear_rgba("#EFEFEF"))
    nt.links.new(geom_s.outputs["Normal"], sep_sn.inputs["Vector"])
    nt.links.new(sep_sn.outputs["Z"], wall_emit.inputs["Value"])
    nt.links.new(wall_emit.outputs["Result"], bsdf.inputs["Emission Strength"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    mats["studio_sweep"] = m_studio

    return mats


# =============================================================================
# 5. SCULPTED 24-STATION BODYWORK WITH DEEP U-SHAPED HOOD EXTRACTOR BASIN
# =============================================================================


def smoothstep(edge0, edge1, val):
    t = max(0.0, min(1.0, (val - edge0) / (edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def arch_cutout_z(y, y_axle, r_tire):
    r_cut = r_tire + ARCH_CLEARANCE
    dy = abs(y - y_axle)
    if dy >= r_cut:
        return None
    return r_tire + math.sqrt(max(0.0, r_cut * r_cut - dy * dy))


def body_station_profile(y):
    nose_taper = 1.0 - 0.30 * (smoothstep(1.55, 2.24, y) ** 1.4)
    rear_taper = 1.0 - 0.14 * (smoothstep(-1.60, -2.22, y) ** 1.5)
    front_flare = 0.068 * math.exp(-((y - Y_FRONT_AXLE) / 0.50) ** 2)
    rear_flare = 0.108 * math.exp(-((y - Y_REAR_AXLE) / 0.62) ** 2)
    waist_pinch = -0.036 * math.exp(-((y - 0.12) / 0.62) ** 2)

    half_w = (0.935 + front_flare + rear_flare + waist_pinch) * nose_taper * rear_taper
    half_w = max(0.62, min(1.015, half_w))

    z_floor = 0.092
    if y > 1.85:
        z_floor = 0.092 + 0.045 * smoothstep(1.85, 2.24, y)
    elif y < -1.75:
        z_floor = 0.092 + 0.115 * smoothstep(-1.75, -2.22, y)

    # Raised bold frog-eye front fender arches flanking the deep hood extractor dip!
    if y >= 0.68:
        t = smoothstep(0.68, 2.24, y)
        z_fender_crest = 0.80 - 0.44 * (t ** 1.25)
        z_fender_crest += 0.082 * math.exp(-((y - 1.44) / 0.44) ** 2)
    elif y >= -0.60:
        t = (0.68 - y) / 1.28
        z_fender_crest = 0.80 + 0.075 * t
    else:
        t = smoothstep(-0.60, -2.22, y)
        z_fender_crest = 0.875 + 0.042 * math.sin(t * math.pi * 0.65) - 0.085 * (t ** 1.6)

    # Genuine 3D recessed U-shaped hood air-extractor basin (y = +0.78..+1.54, |x| <= 0.34)
    if y >= 0.68:
        t = smoothstep(0.68, 2.24, y)
        z_center_ext = 0.77 - 0.46 * (t ** 1.18)
        u_basin = smoothstep(0.72, 0.94, y) * smoothstep(1.62, 1.38, y)
        z_duct_dip = -0.110 * u_basin
    elif y >= -0.58:
        z_center_ext = 0.82
        z_duct_dip = 0.0
    else:
        t = smoothstep(-0.58, -2.22, y)
        z_center_ext = 0.895 - 0.11 * (t ** 1.3)
        z_duct_dip = 0.0

    cabin_t = smoothstep(0.74, 0.52, y) * smoothstep(-0.68, -0.44, y)

    z_fa = arch_cutout_z(y, Y_FRONT_AXLE, R_TIRE_FRONT)
    z_ra = arch_cutout_z(y, Y_REAR_AXLE, R_TIRE_REAR)
    z_arch = z_fa if z_fa is not None else z_ra

    x_tub = 0.54 if z_arch is not None else half_w * 0.82

    if z_arch is not None:
        z_lip = min(z_fender_crest - 0.045, max(z_floor + 0.04, z_arch))
        x_lip = half_w + 0.016
        z_mid_side = z_lip + (z_fender_crest - z_lip) * 0.48
        x_mid_side = half_w + 0.008
        z_low_side = z_lip
        x_low_side = x_lip - 0.035
    else:
        z_low_side = z_floor + 0.045
        x_low_side = half_w * 0.94
        z_lip = z_floor + 0.14
        x_lip = half_w * 0.99
        z_mid_side = z_floor + (z_fender_crest - z_floor) * 0.56
        x_mid_side = half_w

    x_shoulder = half_w * (0.88 if y > 0.68 else 0.86)
    z_shoulder = z_fender_crest
    x_fender_top = half_w * 0.72
    z_fender_top = z_fender_crest + (0.020 if y > 0.72 else 0.010)

    # Steep U-shaped hood duct walls inside |x| <= 0.34
    x_c1_ext, z_c1_ext = 0.36 if y > 0.72 else half_w * 0.46, z_center_ext + 0.025 + z_duct_dip * 0.25
    x_c2_ext, z_c2_ext = 0.24 if y > 0.72 else half_w * 0.22, z_center_ext + z_duct_dip
    z_c3_ext = z_center_ext + z_duct_dip * 1.05

    x_c1 = x_c1_ext * (1.0 - cabin_t) + (half_w * 0.68) * cabin_t
    z_c1 = z_c1_ext * (1.0 - cabin_t) + (z_fender_crest - 0.015) * cabin_t
    x_c2 = x_c2_ext * (1.0 - cabin_t) + (half_w * 0.58) * cabin_t
    z_c2 = z_c2_ext * (1.0 - cabin_t) + 0.32 * cabin_t
    z_c3 = z_c3_ext * (1.0 - cabin_t) + 0.26 * cabin_t

    return [
        (0.0, z_floor),
        (x_tub * 0.65, z_floor),
        (x_tub, z_floor + 0.015),
        (x_low_side, z_low_side),
        (x_lip, z_lip),
        (x_mid_side, z_mid_side),
        (x_shoulder, z_shoulder),
        (x_fender_top, z_fender_top),
        (x_c1, z_c1),
        (x_c2, z_c2),
        (0.0, z_c3),
    ]


def sample_outer_flank_x(y, z):
    prof = body_station_profile(y)
    pts = [prof[4], prof[5], prof[6]]
    if z <= pts[0][1]:
        return pts[0][0]
    if z >= pts[-1][1]:
        return pts[-1][0]
    for i in range(len(pts) - 1):
        z0, z1 = pts[i][1], pts[i + 1][1]
        if z0 <= z <= z1 and abs(z1 - z0) > 1e-5:
            t = (z - z0) / (z1 - z0)
            return pts[i][0] * (1.0 - t) + pts[i + 1][0] * t
    return pts[1][0]


def build_main_body_shell(col, mats):
    y_stations = [
        2.24, 2.15, 2.02, 1.86, 1.68,
        1.54, 1.40, 1.26, 1.12, 0.96, 0.80,
        0.64, 0.42, 0.12, -0.20, -0.48,
        -0.72, -0.96, -1.19, -1.42, -1.62,
        -1.84, -2.06, -2.22,
    ]
    bm = bmesh.new()
    rings = [[bm.verts.new((px, y, pz)) for (px, pz) in body_station_profile(y)] for y in y_stations]

    n_pts = len(rings[0])
    for i in range(len(rings) - 1):
        r0, r1 = rings[i], rings[i + 1]
        for j in range(n_pts - 1):
            bm.faces.new((r0[j], r0[j + 1], r1[j + 1], r1[j]))

    front_ring, rear_ring = rings[0], rings[-1]
    nose_c = bm.verts.new((0.0, 2.265, 0.24))
    for j in range(len(front_ring) - 1):
        bm.faces.new((front_ring[j], nose_c, front_ring[j + 1]))

    rear_c = bm.verts.new((0.0, -2.245, 0.50))
    for j in range(len(rear_ring) - 1):
        bm.faces.new((rear_ring[j + 1], rear_c, rear_ring[j]))

    return finalize_bmesh(
        bm, "GT3_Body_MainShell", col, mat=mats["body_livery"], smooth=True, mirror_x=True, subsurf=2
    )


def build_roof_and_greenhouse(col, mats):
    bm_roof = bmesh.new()
    roof_stations = [
        (0.36, 0.555, 1.190, 1.215, 0.032),
        (0.14, 0.580, 1.242, 1.272, 0.035),
        (-0.12, 0.585, 1.252, 1.280, 0.035),
        (-0.42, 0.575, 1.225, 1.256, 0.035),
        (-0.75, 0.555, 1.158, 1.190, 0.034),
        (-1.10, 0.545, 1.062, 1.095, 0.032),
        (-1.46, 0.555, 0.962, 0.990, 0.030),
        (-1.82, 0.575, 0.878, 0.900, 0.028),
    ]
    roof_rings = [
        [
            bm_roof.verts.new(p)
            for p in [
                (0.0, y, zc),
                (xo * 0.52, y, zc - (zc - zo) * 0.28),
                (xo, y, zo),
                (xo - 0.015, y, zo - th),
                (xo * 0.52, y, zc - (zc - zo) * 0.28 - th),
                (0.0, y, zc - th),
            ]
        ]
        for (y, xo, zo, zc, th) in roof_stations
    ]
    for i in range(len(roof_rings) - 1):
        r0, r1 = roof_rings[i], roof_rings[i + 1]
        for j in range(len(r0) - 1):
            bm_roof.faces.new((r0[j], r1[j], r1[j + 1], r0[j + 1]))
    bm_roof.faces.new((roof_rings[0][0], roof_rings[0][1], roof_rings[0][4], roof_rings[0][5]))
    bm_roof.faces.new((roof_rings[0][1], roof_rings[0][2], roof_rings[0][3], roof_rings[0][4]))
    bm_roof.faces.new((roof_rings[-1][5], roof_rings[-1][4], roof_rings[-1][1], roof_rings[-1][0]))
    bm_roof.faces.new((roof_rings[-1][4], roof_rings[-1][3], roof_rings[-1][2], roof_rings[-1][1]))
    finalize_bmesh(bm_roof, "GT3_Roof_Canopy", col, mat=mats["body_livery"], smooth=True, mirror_x=True, subsurf=2)

    def add_tube_path(bm, path_pts, rx=0.026, rz=0.022, segs=8):
        rings = []
        for idx, p in enumerate(path_pts):
            pv = Vector(p)
            if idx == 0:
                tang = (Vector(path_pts[1]) - pv).normalized()
            elif idx == len(path_pts) - 1:
                tang = (pv - Vector(path_pts[idx - 1])).normalized()
            else:
                tang = (Vector(path_pts[idx + 1]) - Vector(path_pts[idx - 1])).normalized()
            up_ref = Vector((0.0, 0.0, 1.0)) if abs(tang.z) < 0.92 else Vector((0.0, 1.0, 0.0))
            side = tang.cross(up_ref).normalized()
            up = side.cross(tang).normalized()
            rings.append([
                bm.verts.new(pv + side * (math.cos(2 * math.pi * k / segs) * rx) + up * (math.sin(2 * math.pi * k / segs) * rz))
                for k in range(segs)
            ])
        for i in range(len(rings) - 1):
            for k in range(segs):
                kn = (k + 1) % segs
                bm.faces.new((rings[i][k], rings[i][kn], rings[i + 1][kn], rings[i + 1][k]))

    bm_pil = bmesh.new()
    add_tube_path(bm_pil, [(0.735, 0.80, 0.785), (0.685, 0.65, 0.935), (0.625, 0.50, 1.075), (0.555, 0.34, 1.195)], rx=0.028, rz=0.022)
    add_tube_path(bm_pil, [(0.740, -0.30, 0.825), (0.665, -0.32, 1.040), (0.578, -0.34, 1.235)], rx=0.024, rz=0.018)
    add_tube_path(bm_pil, [(0.560, -0.78, 1.155), (0.640, -1.06, 1.045), (0.715, -1.38, 0.945), (0.745, -1.72, 0.870)], rx=0.042, rz=0.026)
    finalize_bmesh(bm_pil, "GT3_Pillars_Trim", col, mat=mats["gloss_black"], smooth=True, mirror_x=True, subsurf=1)

    bm_ws = bmesh.new()
    ws_rows, ws_cols = 6, 8
    grid = [
        [
            bm_ws.verts.new((
                (0.725 * (1.0 - r / 5.0) + 0.555 * (r / 5.0)) * (c / 7.0),
                (0.83 * (1.0 - r / 5.0) + 0.36 * (r / 5.0)) - 0.115 * ((c / 7.0) ** 2.1),
                (0.775 * (1.0 - r / 5.0) + 1.210 * (r / 5.0)) - 0.025 * ((c / 7.0) ** 2.0),
            ))
            for c in range(ws_cols)
        ]
        for r in range(ws_rows)
    ]
    for r in range(ws_rows - 1):
        for c in range(ws_cols - 1):
            bm_ws.faces.new((grid[r][c], grid[r][c + 1], grid[r + 1][c + 1], grid[r + 1][c]))
    finalize_bmesh(bm_ws, "GT3_Windshield_Glass", col, mat=mats["tinted_glass"], smooth=True, mirror_x=True, subsurf=1)

    bm_sw = bmesh.new()
    sw_stations = [
        (0.68, 0.725, 0.805, 0.695, 0.905),
        (0.36, 0.745, 0.815, 0.562, 1.185),
        (0.05, 0.755, 0.828, 0.585, 1.248),
        (-0.32, 0.755, 0.842, 0.578, 1.235),
        (-0.68, 0.755, 0.858, 0.562, 1.168),
        (-1.02, 0.750, 0.875, 0.625, 1.055),
        (-1.32, 0.735, 0.885, 0.690, 0.955),
    ]
    sw_cols = [
        [bm_sw.verts.new((xb, y, zb)), bm_sw.verts.new(((xb + xt) * 0.5 + 0.026, y, (zb + zt) * 0.5 + 0.012)), bm_sw.verts.new((xt, y, zt))]
        for (y, xb, zb, xt, zt) in sw_stations
    ]
    for i in range(len(sw_cols) - 1):
        for j in range(2):
            bm_sw.faces.new((sw_cols[i][j], sw_cols[i + 1][j], sw_cols[i + 1][j + 1], sw_cols[i][j + 1]))
    finalize_bmesh(bm_sw, "GT3_Side_Windows", col, mat=mats["tinted_glass"], smooth=True, mirror_x=True, subsurf=1)

    bm_rw = bmesh.new()
    rw_rows, rw_cols = 5, 6
    rgrid = [
        [
            bm_rw.verts.new((
                (0.545 * (1.0 - r / 4.0) + 0.565 * (r / 4.0)) * (c / 5.0),
                (-0.68 * (1.0 - r / 4.0) - 1.68 * (r / 4.0)) + 0.04 * ((c / 5.0) ** 2),
                (1.185 * (1.0 - r / 4.0) + 0.892 * (r / 4.0)) - 0.025 * ((c / 5.0) ** 2),
            ))
            for c in range(rw_cols)
        ]
        for r in range(rw_rows)
    ]
    for r in range(rw_rows - 1):
        for c in range(rw_cols - 1):
            bm_rw.faces.new((rgrid[r][c], rgrid[r + 1][c], rgrid[r + 1][c + 1], rgrid[r][c + 1]))
    finalize_bmesh(bm_rw, "GT3_Rear_Window", col, mat=mats["tinted_glass"], smooth=True, mirror_x=True, subsurf=1)


# =============================================================================
# 6. FRONT RADIATOR MOUTH, U-HOOD DUCT, RAYCAST-FLUSH HEADLIGHTS & SIDE SCOOPS
# =============================================================================


def build_front_aero_and_hood_ducts(col, mats):
    # 1. Wide Matte-Carbon Front Splitter (Z = 0.075 m)
    bm = bmesh.new()
    pts_outer = [(0.0, 2.305), (0.28, 2.295), (0.55, 2.250), (0.78, 2.140), (0.92, 1.945), (0.965, 1.700)]
    pts_inner = [(0.0, 1.680), (0.26, 1.680), (0.50, 1.680), (0.68, 1.680), (0.80, 1.680), (0.84, 1.680)]
    z_bot, z_top = 0.075, 0.100
    top_o = [bm.verts.new((x, y, z_top)) for (x, y) in pts_outer]
    bot_o = [bm.verts.new((x, y, z_bot)) for (x, y) in pts_outer]
    top_i = [bm.verts.new((x, y, z_top)) for (x, y) in pts_inner]
    bot_i = [bm.verts.new((x, y, z_bot)) for (x, y) in pts_inner]
    for i in range(len(pts_outer) - 1):
        bm.faces.new((top_o[i], top_o[i + 1], top_i[i + 1], top_i[i]))
        bm.faces.new((bot_i[i], bot_i[i + 1], bot_o[i + 1], bot_o[i]))
        bm.faces.new((bot_o[i], bot_o[i + 1], top_o[i + 1], top_o[i]))
    bm.faces.new((bot_o[-1], bot_i[-1], top_i[-1], top_o[-1]))
    finalize_bmesh(bm, "GT3_Front_Splitter", col, mat=mats["carbon"], smooth=False, mirror_x=True, subsurf=1)

    # 2. Deep, Wide Matte-Black Curved Front Radiator Bumper Mouth + 5 Splitter Vanes + Cheek Brake Ducts
    bm_mouth = bmesh.new()
    steps = 12
    m_rings = []
    for s in range(steps):
        t = s / float(steps - 1)
        x = 0.74 * t
        y = 2.255 - 0.195 * (t ** 2.0)
        z_b, z_t = 0.095, 0.305 - 0.045 * (t ** 1.8)
        m_rings.append([
            bm_mouth.verts.new((x, y, z_b)),
            bm_mouth.verts.new((x, y, z_t)),
            bm_mouth.verts.new((x, y - 0.14, z_t)),
            bm_mouth.verts.new((x, y - 0.14, z_b)),
        ])
    for s in range(steps - 1):
        for j in range(4):
            jn = (j + 1) % 4
            bm_mouth.faces.new((m_rings[s][j], m_rings[s + 1][j], m_rings[s + 1][jn], m_rings[s][jn]))
    bm_mouth.faces.new(m_rings[-1])
    finalize_bmesh(bm_mouth, "GT3_Front_Radiator_Mouth", col, mat=mats["matte_black"], smooth=True, mirror_x=True)

    # 5 thin vertical splitter intake vanes + angled matte-carbon cheek brake-duct shrouds
    bm_vanes = bmesh.new()
    for vx in (-0.50, -0.25, 0.0, 0.25, 0.50):
        vy = 2.240 - 0.18 * ((abs(vx) / 0.74) ** 2.0)
        bmesh.ops.create_cube(
            bm_vanes, size=1.0,
            matrix=Matrix.Translation((vx, vy, 0.185)) @ Matrix.Diagonal((0.014, 0.12, 0.185, 1.0)),
        )
    for vz in (0.145, 0.195, 0.245):
        bmesh.ops.create_cube(
            bm_vanes, size=1.0,
            matrix=Matrix.Translation((0.0, 2.20, vz)) @ Matrix.Diagonal((1.28, 0.03, 0.010, 1.0)),
        )
    # Angled carbon cheek brake-duct shrouds at both front bumper corners
    for sx in (-1.0, 1.0):
        bmesh.ops.create_cube(
            bm_vanes, size=1.0,
            matrix=(
                Matrix.Translation((sx * 0.72, 2.03, 0.185))
                @ Euler((0.0, 0.0, math.radians(sx * -28.0)), "XYZ").to_matrix().to_4x4()
                @ Matrix.Diagonal((0.18, 0.18, 0.175, 1.0))
            ),
        )
    finalize_bmesh(bm_vanes, "GT3_Front_Intake_Vanes_Cheeks", col, mat=mats["carbon"], smooth=False)

    # 3. Bold Curved Gloss-Black Dual Dive-Plane Canards hugging front bumper corners
    bm_can = bmesh.new()
    for z_start, z_end, y_fwd, y_aft, out_w in [(0.175, 0.275, 2.06, 1.68, 0.072), (0.295, 0.400, 1.98, 1.62, 0.062)]:
        c_steps = 6
        ring_top, ring_bot = [], []
        for s in range(c_steps):
            t = s / float(c_steps - 1)
            y = y_fwd * (1.0 - t) + y_aft * t
            z = z_start * (1.0 - t) + z_end * t + 0.016 * math.sin(t * math.pi)
            x_in = sample_outer_flank_x(y, z) - 0.016
            x_out = x_in + 0.016 + out_w * math.sin(max(0.16, t) * math.pi * 0.85)
            ring_top.append((bm_can.verts.new((x_in, y, z + 0.006)), bm_can.verts.new((x_out, y, z + 0.009))))
            ring_bot.append((bm_can.verts.new((x_in, y, z - 0.005)), bm_can.verts.new((x_out, y, z - 0.004))))
        for s in range(c_steps - 1):
            bm_can.faces.new((ring_top[s][0], ring_top[s][1], ring_top[s + 1][1], ring_top[s + 1][0]))
            bm_can.faces.new((ring_bot[s][1], ring_bot[s][0], ring_bot[s + 1][0], ring_bot[s + 1][1]))
            bm_can.faces.new((ring_bot[s][1], ring_top[s][1], ring_top[s + 1][1], ring_bot[s + 1][1]))
    finalize_bmesh(bm_can, "GT3_Front_Canards", col, mat=mats["gloss_black"], smooth=True, mirror_x=True, subsurf=1)

    # 4. Sculpted Matte-Carbon U-Shaped Hood Air-Extractor Basin Liner + Louver Bars
    bm_duct = bmesh.new()
    duct_y = [1.54, 1.38, 1.18, 0.98, 0.82]
    duct_z_rim = [0.545, 0.605, 0.665, 0.720, 0.755]
    duct_z_floor = [0.465, 0.475, 0.515, 0.575, 0.665]
    r_c, r_in, r_wall, r_lip = [], [], [], []
    for k, y in enumerate(duct_y):
        x_w = 0.25 + 0.020 * k
        x_l = 0.34 + 0.022 * k
        r_c.append(bm_duct.verts.new((0.0, y, duct_z_floor[k])))
        r_in.append(bm_duct.verts.new((x_w, y, duct_z_floor[k] + 0.008)))
        r_wall.append(bm_duct.verts.new((x_l, y, duct_z_rim[k] + 0.012)))
        r_lip.append(bm_duct.verts.new((x_l + 0.025, y, duct_z_rim[k] + 0.005)))
    for k in range(len(duct_y) - 1):
        bm_duct.faces.new((r_c[k], r_in[k], r_in[k + 1], r_c[k + 1]))
        bm_duct.faces.new((r_in[k], r_wall[k], r_wall[k + 1], r_in[k + 1]))
        bm_duct.faces.new((r_wall[k], r_lip[k], r_lip[k + 1], r_wall[k + 1]))
    # Internal carbon louver bars across the U-duct floor
    for ly, lz in ((1.42, 0.495), (1.28, 0.520), (1.14, 0.555), (1.00, 0.600)):
        bmesh.ops.create_cube(
            bm_duct, size=1.0,
            matrix=Matrix.Translation((0.14, ly, lz)) @ Euler((math.radians(18.0), 0.0, 0.0), "XYZ").to_matrix().to_4x4() @ Matrix.Diagonal((0.26, 0.024, 0.008, 1.0)),
        )
    finalize_bmesh(bm_duct, "GT3_Hood_U_Extractor_Basin", col, mat=mats["carbon"], smooth=True, mirror_x=True, subsurf=1)

    # 5. Recessed Front Fender Top Louver Vents
    bm_louv = bmesh.new()
    for k in range(6):
        ly = 1.38 - k * 0.048
        lz = 0.712 + k * 0.0075
        bmesh.ops.create_cube(
            bm_louv, size=1.0,
            matrix=(
                Matrix.Translation((0.755, ly, lz))
                @ Euler((math.radians(24.0), math.radians(15.0), 0.0), "XYZ").to_matrix().to_4x4()
                @ Matrix.Diagonal((0.145, 0.024, 0.005, 1.0))
            ),
        )
    finalize_bmesh(bm_louv, "GT3_Fender_Louvers", col, mat=mats["matte_black"], smooth=False, mirror_x=True)


def build_oval_frog_eye_headlights(col, mats, body_obj):
    """
    Raycast directly onto the evaluated Subsurf front fender mesh at (x=+0.65, y=+1.56)
    and mount the teardrop-oval Porsche frog-eye projector headlights +0.012 m proud
    along the exact local surface normal so they are 100% VISIBLE and FLUSH-TANGENT!
    """
    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    eval_body = body_obj.evaluated_get(depsgraph)

    hit, loc, normal, _ = eval_body.ray_cast(Vector((0.655, 1.56, 2.0)), Vector((0.0, 0.0, -1.0)))
    if not hit:
        loc = Vector((0.655, 1.56, 0.595))
        normal = Vector((0.28, 0.44, 0.85)).normalized()
    else:
        normal = normal.normalized()

    # Build orthonormal frame tangent to the exact fender surface:
    # local +Z = outward surface normal, local +Y = projected forward along fender slope
    fwd_proj = Vector((0.0, 1.0, 0.0)) - normal * normal.y
    if fwd_proj.length < 1e-4:
        fwd_proj = Vector((0.0, 1.0, -0.5)).normalized()
    else:
        fwd_proj.normalize()
    right_vec = fwd_proj.cross(normal).normalized()
    fwd_vec = normal.cross(right_vec).normalized()

    rot_mat = Matrix((
        (right_vec.x, fwd_vec.x, normal.x, 0.0),
        (right_vec.y, fwd_vec.y, normal.y, 0.0),
        (right_vec.z, fwd_vec.z, normal.z, 0.0),
        (0.0, 0.0, 0.0, 1.0),
    ))
    hl_pos = loc + normal * 0.012
    hl_mat = Matrix.Translation(hl_pos) @ rot_mat

    # 1. Gloss-Black Oval Outer Bezel Housing (#0E1014) sitting cleanly proud of yellow paint
    bm_h = bmesh.new()
    bmesh.ops.create_uvsphere(bm_h, u_segments=28, v_segments=16, radius=1.0)
    for v in bm_h.verts:
        v.co.x *= 0.122
        v.co.y *= 0.222
        v.co.z = v.co.z * 0.042 if v.co.z < 0 else v.co.z * 0.016
        v.co = hl_mat @ v.co
    finalize_bmesh(bm_h, "GT3_Headlight_Housing", col, mat=mats["gloss_black"], smooth=True, mirror_x=True)

    # 2. Central Chrome Projector Lens Barrel + Secondary Auxiliary Bulb
    bm_p = bmesh.new()
    for py, pr, pz in ((0.032, 0.044, 0.014), (-0.062, 0.032, 0.012)):
        m_local = hl_mat @ Matrix.Translation((0.0, py, pz)) @ Euler((math.radians(-60.0), 0.0, 0.0), "XYZ").to_matrix().to_4x4()
        bmesh.ops.create_cone(
            bm_p, cap_ends=True, cap_tris=False, segments=20, radius1=pr, radius2=pr * 0.72, depth=0.040, matrix=m_local
        )
    finalize_bmesh(bm_p, "GT3_Headlight_Projectors", col, mat=mats["chrome"], smooth=True, mirror_x=True)

    # 3. 4 Crisp White Porsche LED DRL Dots inside the bezel
    bm_drl = bmesh.new()
    for dx, dy in ((-0.052, 0.088), (0.052, 0.088), (-0.052, -0.022), (0.052, -0.022)):
        m_dot = hl_mat @ Matrix.Translation((dx, dy, 0.022)) @ Matrix.Diagonal((0.014, 0.022, 0.007, 1.0))
        bmesh.ops.create_uvsphere(bm_drl, u_segments=12, v_segments=8, radius=1.0, matrix=m_dot)
    finalize_bmesh(bm_drl, "GT3_Headlight_DRL", col, mat=mats["led_drl"], smooth=True, mirror_x=True)

    # 4. Clear Domed Protective Polycarbonate Glass Cover
    bm_gl = bmesh.new()
    bmesh.ops.create_uvsphere(bm_gl, u_segments=28, v_segments=16, radius=1.0)
    to_del = [v for v in bm_gl.verts if v.co.z < -0.05]
    bmesh.ops.delete(bm_gl, geom=to_del, context="VERTS")
    for v in bm_gl.verts:
        v.co.x *= 0.126
        v.co.y *= 0.228
        v.co.z *= 0.036
        v.co = hl_mat @ v.co
    finalize_bmesh(bm_gl, "GT3_Headlight_Lens", col, mat=mats["headlight_glass"], smooth=True, mirror_x=True)


def build_side_skirts_mirrors_and_intakes(col, mats):
    # 1. Wider Flared Matte-Carbon Aero Side Skirt curving up ahead of rear wheel
    bm_sk = bmesh.new()
    sk_y = [0.88, 0.40, 0.0, -0.45, -0.78]
    sk_x_in = [0.75, 0.75, 0.75, 0.75, 0.77]
    sk_x_out = [0.975, 0.968, 0.968, 0.985, 1.015]
    sk_z_top = [0.125, 0.125, 0.125, 0.135, 0.185]  # Rear bargeboard kick-up
    rings = [
        [
            bm_sk.verts.new((sk_x_in[k], sk_y[k], 0.082)),
            bm_sk.verts.new((sk_x_out[k], sk_y[k], 0.082)),
            bm_sk.verts.new((sk_x_out[k], sk_y[k], sk_z_top[k])),
            bm_sk.verts.new((sk_x_in[k], sk_y[k], sk_z_top[k])),
        ]
        for k in range(len(sk_y))
    ]
    for k in range(len(rings) - 1):
        for j in range(4):
            jn = (j + 1) % 4
            bm_sk.faces.new((rings[k][j], rings[k][jn], rings[k + 1][jn], rings[k + 1][j]))
    bm_sk.faces.new(rings[0][::-1])
    bm_sk.faces.new(rings[-1])
    finalize_bmesh(bm_sk, "GT3_Side_Skirts", col, mat=mats["carbon"], smooth=False, mirror_x=True, subsurf=1)

    # 2. Two-Tone GT3 Wing Mirrors (matte-black stalk + black lower housing + lime-yellow upper cap!)
    bm_stalk = bmesh.new()
    bmesh.ops.create_cube(
        bm_stalk, size=1.0,
        matrix=Matrix.Translation((0.835, 0.42, 0.855)) @ Euler((0.0, math.radians(-22.0), math.radians(-18.0)), "XYZ").to_matrix().to_4x4() @ Matrix.Diagonal((0.145, 0.052, 0.020, 1.0)),
    )
    # Black lower half of mirror housing
    bmesh.ops.create_uvsphere(
        bm_stalk, u_segments=20, v_segments=12, radius=1.0,
        matrix=Matrix.Translation((0.925, 0.39, 0.876)) @ Euler((0.0, 0.0, math.radians(-12.0)), "XYZ").to_matrix().to_4x4() @ Matrix.Diagonal((0.094, 0.066, 0.032, 1.0)),
    )
    finalize_bmesh(bm_stalk, "GT3_Mirror_Stalks_Lower", col, mat=mats["carbon"], smooth=True, mirror_x=True)

    # Lime-yellow upper aero cap
    bm_mcap = bmesh.new()
    bmesh.ops.create_uvsphere(bm_mcap, u_segments=20, v_segments=14, radius=1.0)
    to_del = [v for v in bm_mcap.verts if v.co.z < -0.05]
    bmesh.ops.delete(bm_mcap, geom=to_del, context="VERTS")
    m_cap = Matrix.Translation((0.925, 0.39, 0.888)) @ Euler((0.0, 0.0, math.radians(-12.0)), "XYZ").to_matrix().to_4x4()
    for v in bm_mcap.verts:
        v.co.x *= 0.098
        v.co.y *= 0.070
        v.co.z *= 0.044
        v.co = m_cap @ v.co
    finalize_bmesh(bm_mcap, "GT3_Mirror_UpperCaps", col, mat=mats["lime_yellow"], smooth=True, mirror_x=True)

    # 3. Signature Large D-Shaped Matte-Black Rear-Quarter Brake Intake Scoop + 3 Horizontal Vanes!
    bm_sc = bmesh.new()
    # Outer D-shaped carbon cowling hugging the wide rear haunch (Y=-0.56..-0.90, Z=0.38..0.76)
    sc_y = [-0.56, -0.68, -0.82, -0.92]
    sc_z_bot = [0.42, 0.39, 0.40, 0.46]
    sc_z_top = [0.70, 0.75, 0.74, 0.68]
    sc_out = [0.022, 0.052, 0.048, 0.012]
    sc_rings = []
    for k in range(len(sc_y)):
        y, zb, zt, xo = sc_y[k], sc_z_bot[k], sc_z_top[k], sc_out[k]
        zm = (zb + zt) * 0.5
        xb_in = sample_outer_flank_x(y, zb) - 0.020
        xm_in = sample_outer_flank_x(y, zm) - 0.020
        xt_in = sample_outer_flank_x(y, zt) - 0.020
        sc_rings.append([
            bm_sc.verts.new((xb_in, y, zb)),
            bm_sc.verts.new((xb_in + xo + 0.020, y, zb)),
            bm_sc.verts.new((xm_in + xo + 0.028, y, zm)),
            bm_sc.verts.new((xt_in + xo + 0.020, y, zt)),
            bm_sc.verts.new((xt_in, y, zt)),
        ])
    for k in range(len(sc_rings) - 1):
        for j in range(4):
            bm_sc.faces.new((sc_rings[k][j], sc_rings[k][j + 1], sc_rings[k + 1][j + 1], sc_rings[k + 1][j]))
    bm_sc.faces.new(sc_rings[0][::-1])
    bm_sc.faces.new(sc_rings[-1])
    finalize_bmesh(bm_sc, "GT3_SidePod_D_Intake_Scoop", col, mat=mats["matte_black"], smooth=True, mirror_x=True, subsurf=1)

    # 3 crisp horizontal carbon cooling vane slats inside the D-intake scoop
    bm_sv = bmesh.new()
    for vz in (0.48, 0.57, 0.66):
        vx = sample_outer_flank_x(-0.72, vz) + 0.030
        bmesh.ops.create_cube(
            bm_sv, size=1.0,
            matrix=(
                Matrix.Translation((vx, -0.72, vz))
                @ Euler((math.radians(-6.0), math.radians(10.0), math.radians(10.0)), "XYZ").to_matrix().to_4x4()
                @ Matrix.Diagonal((0.055, 0.28, 0.014, 1.0))
            ),
        )
    finalize_bmesh(bm_sv, "GT3_SidePod_Intake_Vanes", col, mat=mats["carbon"], smooth=False, mirror_x=True)


# =============================================================================
# 7. FULL-WIDTH CARBON REAR FASCIA, WIDE LED TAILLIGHT BAR & SWAN-NECK WING
# =============================================================================


def build_rear_aero_and_swan_neck_wing(col, mats):
    bm_rf = bmesh.new()
    steps = 14
    rf_rings = [
        [
            bm_rf.verts.new((0.85 * (s / 13.0), -2.212 + 0.145 * ((s / 13.0) ** 2.1), 0.555)),
            bm_rf.verts.new((0.85 * (s / 13.0), -2.212 + 0.145 * ((s / 13.0) ** 2.1), 0.775)),
            bm_rf.verts.new((0.85 * (s / 13.0), -2.147 + 0.145 * ((s / 13.0) ** 2.1), 0.775)),
            bm_rf.verts.new((0.85 * (s / 13.0), -2.147 + 0.145 * ((s / 13.0) ** 2.1), 0.555)),
        ]
        for s in range(steps)
    ]
    for s in range(steps - 1):
        for j in range(4):
            jn = (j + 1) % 4
            bm_rf.faces.new((rf_rings[s][j], rf_rings[s + 1][j], rf_rings[s + 1][jn], rf_rings[s][jn]))
    bm_rf.faces.new(rf_rings[-1])
    finalize_bmesh(bm_rf, "GT3_Rear_Fascia", col, mat=mats["carbon"], smooth=True, mirror_x=True)

    bm_tl = bmesh.new()
    tl_rings = []
    for s in range(steps):
        t = s / float(steps - 1)
        x, y, z = 0.835 * t, -2.242 + 0.145 * (t ** 2.1), 0.715 - 0.008 * (t ** 2.0)
        tl_rings.append([
            bm_tl.verts.new((x, y, z - 0.017)),
            bm_tl.verts.new((x, y, z + 0.017)),
            bm_tl.verts.new((x, y + 0.036, z + 0.017)),
            bm_tl.verts.new((x, y + 0.036, z - 0.017)),
        ])
    for s in range(steps - 1):
        for j in range(4):
            jn = (j + 1) % 4
            bm_tl.faces.new((tl_rings[s][j], tl_rings[s + 1][j], tl_rings[s + 1][jn], tl_rings[s][jn]))
    bm_tl.faces.new(tl_rings[-1])
    finalize_bmesh(bm_tl, "GT3_Rear_LED_Taillight", col, mat=mats["led_taillight"], smooth=True, mirror_x=True)

    bm_dif = bmesh.new()
    bmesh.ops.create_cube(
        bm_dif, size=1.0,
        matrix=Matrix.Translation((0.0, -2.14, 0.195)) @ Euler((math.radians(18.0), 0.0, 0.0), "XYZ").to_matrix().to_4x4() @ Matrix.Diagonal((1.44, 0.40, 0.028, 1.0)),
    )
    for sx in (-0.54, -0.23, 0.23, 0.54):
        bmesh.ops.create_cube(bm_dif, size=1.0, matrix=Matrix.Translation((sx, -2.16, 0.185)) @ Matrix.Diagonal((0.018, 0.35, 0.17, 1.0)))
    finalize_bmesh(bm_dif, "GT3_Rear_Diffuser", col, mat=mats["carbon"], smooth=False)

    bm_ex = bmesh.new()
    for ex_x in (-0.115, 0.115):
        m_ex = Matrix.Translation((ex_x, -2.235, 0.275)) @ Euler((math.radians(90.0), 0.0, 0.0), "XYZ").to_matrix().to_4x4()
        bmesh.ops.create_cone(bm_ex, cap_ends=False, segments=24, radius1=0.048, radius2=0.048, depth=0.14, matrix=m_ex)
    finalize_bmesh(bm_ex, "GT3_Dual_Exhaust_Tips", col, mat=mats["titanium"], smooth=True, solidify=0.006)

    # Swan-neck rear wing blade, pylons & endplates
    bm_wing = bmesh.new()
    chord, n_af = 0.32, 14
    airfoil_yz = []
    for k in range(n_af):
        ang = 2.0 * math.pi * k / n_af
        u = 0.5 * (1.0 + math.cos(ang))
        camber = -0.024 * math.sin(u * math.pi)
        thick = 0.026 * (1.0 - (2.0 * u - 1.0) ** 2) ** 0.65
        z_off = camber + (thick if math.sin(ang) >= 0 else -thick)
        y_loc, aoa = (0.5 - u) * chord, math.radians(-11.0)
        airfoil_yz.append((y_loc * math.cos(aoa) - z_off * math.sin(aoa), y_loc * math.sin(aoa) + z_off * math.cos(aoa)))

    span_xs = [0.0, 0.25, 0.52, 0.78, 0.97]
    w_rings = [
        [bm_wing.verts.new((sx, -2.145 - 0.045 * (sx / 0.97) ** 2 + ry, 1.155 + 0.018 * (sx / 0.97) ** 2 + rz)) for (ry, rz) in airfoil_yz]
        for sx in span_xs
    ]
    for i in range(len(w_rings) - 1):
        for k in range(n_af):
            kn = (k + 1) % n_af
            bm_wing.faces.new((w_rings[i][k], w_rings[i + 1][k], w_rings[i + 1][kn], w_rings[i][kn]))
    bm_wing.faces.new(w_rings[-1])
    finalize_bmesh(bm_wing, "GT3_Rear_Wing_Blade", col, mat=mats["carbon"], smooth=True, mirror_x=True, subsurf=1)

    bm_pyl = bmesh.new()
    pylon_x = 0.34
    pylon_path = [(pylon_x, -1.76, 0.76), (pylon_x, -1.84, 0.96), (pylon_x, -1.93, 1.12), (pylon_x, -1.97, 1.220), (pylon_x, -2.06, 1.222), (pylon_x, -2.14, 1.150)]
    p_rings = [
        [
            bm_pyl.verts.new((px - 0.012, py + 0.032, pz - 0.012)),
            bm_pyl.verts.new((px + 0.012, py + 0.032, pz - 0.012)),
            bm_pyl.verts.new((px + 0.012, py - 0.032, pz + 0.012)),
            bm_pyl.verts.new((px - 0.012, py - 0.032, pz + 0.012)),
        ]
        for (px, py, pz) in pylon_path
    ]
    for i in range(len(p_rings) - 1):
        for j in range(4):
            jn = (j + 1) % 4
            bm_pyl.faces.new((p_rings[i][j], p_rings[i][jn], p_rings[i + 1][jn], p_rings[i + 1][j]))
    bm_pyl.faces.new(p_rings[0][::-1])
    bm_pyl.faces.new(p_rings[-1])
    finalize_bmesh(bm_pyl, "GT3_SwanNeck_Pylons", col, mat=mats["carbon"], smooth=True, mirror_x=True, subsurf=1)

    bm_ep = bmesh.new()
    ep_profile_yz = [(-1.95, 1.245), (-2.33, 1.275), (-2.36, 1.140), (-2.31, 0.995), (-2.14, 0.990), (-1.99, 1.075)]
    vi = [bm_ep.verts.new((0.968, y, z)) for (y, z) in ep_profile_yz]
    vo = [bm_ep.verts.new((0.986, y, z)) for (y, z) in ep_profile_yz]
    bm_ep.faces.new(vi[::-1])
    bm_ep.faces.new(vo)
    for k in range(len(vi)):
        kn = (k + 1) % len(vi)
        bm_ep.faces.new((vi[k], vo[k], vo[kn], vi[kn]))
    finalize_bmesh(bm_ep, "GT3_Wing_Endplates", col, mat=mats["carbon"], smooth=False, mirror_x=True)

    bm_eps = bmesh.new()
    bmesh.ops.create_cube(
        bm_eps, size=1.0,
        matrix=Matrix.Translation((0.989, -2.16, 1.225)) @ Euler((math.radians(-6.0), 0.0, 0.0), "XYZ").to_matrix().to_4x4() @ Matrix.Diagonal((0.005, 0.32, 0.028, 1.0)),
    )
    finalize_bmesh(bm_eps, "GT3_Wing_Endplate_Stripe", col, mat=mats["lime_yellow"], smooth=False, mirror_x=True)


# =============================================================================
# 8. HIGH-DETAIL GT3 RACING COCKPIT INTERIOR & WINDSHIELD WIPER
# =============================================================================


def build_cockpit_and_wiper(col, mats):
    """
    Detailed visible GT3 racing cockpit:
      - Multi-point matte-black roll cage with door X-bars & harness cross-bar
      - FIA winged carbon bucket seat + vivid red 6-point racing harness straps
      - Passenger floor rails & red fire-extinguisher bottle
      - Alcantara dashboard cowl + glowing MoTeC lap-timer display
      - Carbon center console with toggle switches, red kill button, sequential shifter & handbrake
      - Butterfly/flat-bottom GT3 steering wheel with yellow 12-o'clock stripe & aluminum paddles
      - Interior rearview mirror + subtle dark mesh driver window safety net
      - Single central diagonal windshield wiper
    """
    # 1. Multi-Point Tubular Roll Cage (with Door X-Bars & Harness Cross-Bar)
    bm_cage = bmesh.new()

    def add_bar(bm_target, p0, p1, radius=0.021):
        v0, v1 = Vector(p0), Vector(p1)
        vec = v1 - v0
        if vec.length < 1e-4:
            return
        rot = vec.to_track_quat("Z", "Y").to_matrix().to_4x4()
        bmesh.ops.create_cone(
            bm_target, cap_ends=True, segments=12, radius1=radius, radius2=radius,
            depth=vec.length, matrix=Matrix.Translation((v0 + v1) * 0.5) @ rot,
        )

    # B-pillar main hoop & harness cross-bar
    add_bar(bm_cage, (-0.52, -0.45, 0.30), (-0.50, -0.42, 1.18))
    add_bar(bm_cage, (0.52, -0.45, 0.30), (0.50, -0.42, 1.18))
    add_bar(bm_cage, (-0.50, -0.42, 1.18), (0.50, -0.42, 1.18))
    add_bar(bm_cage, (-0.51, -0.44, 0.72), (0.51, -0.44, 0.72))  # Harness cross-bar
    add_bar(bm_cage, (-0.50, -0.42, 1.16), (0.50, -0.45, 0.36))  # Diagonal brace
    for s in (-1.0, 1.0):
        # Roof halo & A-pillar legs
        add_bar(bm_cage, (s * 0.50, -0.42, 1.18), (s * 0.49, 0.30, 1.14))
        add_bar(bm_cage, (s * 0.49, 0.30, 1.14), (s * 0.62, 0.68, 0.76))
        add_bar(bm_cage, (s * 0.62, 0.68, 0.76), (s * 0.62, 0.68, 0.32))
        # Door X-bars (both diagonals!)
        add_bar(bm_cage, (s * 0.58, -0.42, 0.36), (s * 0.61, 0.58, 0.64), radius=0.017)
        add_bar(bm_cage, (s * 0.58, -0.42, 0.64), (s * 0.61, 0.58, 0.36), radius=0.017)
        # Rear stay braces down to parcel shelf
        add_bar(bm_cage, (s * 0.48, -0.42, 1.12), (s * 0.48, -1.10, 0.74))
    add_bar(bm_cage, (-0.49, 0.30, 1.14), (0.49, 0.30, 1.14))
    finalize_bmesh(bm_cage, "GT3_Interior_RollCage", col, mat=mats["roll_cage"], smooth=True)

    # 2. Alcantara Dashboard Cowl + Center Carbon Console + Shifter/Handbrake
    bm_dash = bmesh.new()
    bmesh.ops.create_cube(bm_dash, size=1.0, matrix=Matrix.Translation((0.0, 0.58, 0.70)) @ Matrix.Diagonal((1.24, 0.42, 0.20, 1.0)))
    bmesh.ops.create_cube(bm_dash, size=1.0, matrix=Matrix.Translation((-0.34, 0.52, 0.82)) @ Matrix.Diagonal((0.36, 0.26, 0.11, 1.0)))
    finalize_bmesh(bm_dash, "GT3_Interior_Dashboard", col, mat=mats["alcantara"], smooth=True, subsurf=1)

    # Glowing MoTeC Digital Telemetry Display recessed into driver binnacle
    bm_mo = bmesh.new()
    uv_m = bm_mo.loops.layers.uv.new("UVMap")
    v0 = bm_mo.verts.new((-0.44, 0.405, 0.765))
    v1 = bm_mo.verts.new((-0.24, 0.405, 0.765))
    v2 = bm_mo.verts.new((-0.24, 0.435, 0.855))
    v3 = bm_mo.verts.new((-0.44, 0.435, 0.855))
    f = bm_mo.faces.new((v0, v1, v2, v3))
    for loop, uv in zip(f.loops, [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]):
        loop[uv_m].uv = uv
    finalize_bmesh(bm_mo, "GT3_Interior_MoTeC_Display", col, mat=mats["motec_screen"], smooth=False)

    # Center Carbon Console + Sequential Shifter + Handbrake + Toggle Switches
    bm_con = bmesh.new()
    bmesh.ops.create_cube(bm_con, size=1.0, matrix=Matrix.Translation((0.0, 0.18, 0.46)) @ Matrix.Diagonal((0.20, 0.72, 0.26, 1.0)))
    # Slanted switch panel facing driver
    bmesh.ops.create_cube(
        bm_con, size=1.0,
        matrix=Matrix.Translation((0.0, 0.46, 0.62)) @ Euler((math.radians(-32.0), 0.0, 0.0), "XYZ").to_matrix().to_4x4() @ Matrix.Diagonal((0.18, 0.24, 0.06, 1.0)),
    )
    # Sequential shifter lever & handbrake lever
    add_bar(bm_con, (-0.04, 0.22, 0.56), (-0.05, 0.19, 0.78), radius=0.011)
    add_bar(bm_con, (0.05, 0.08, 0.56), (0.05, 0.14, 0.74), radius=0.010)
    # Passenger floor rails
    for rx in (0.18, 0.48):
        bmesh.ops.create_cube(bm_con, size=1.0, matrix=Matrix.Translation((rx, 0.02, 0.30)) @ Matrix.Diagonal((0.03, 0.54, 0.025, 1.0)))
    finalize_bmesh(bm_con, "GT3_Interior_Console_Shifter", col, mat=mats["carbon"], smooth=True)

    # 3. FIA Winged Carbon Bucket Seat + Vivid Red 6-Point Harness + Passenger Fire Extinguisher + Kill Switch
    bm_seat = bmesh.new()
    bmesh.ops.create_cube(bm_seat, size=1.0, matrix=Matrix.Translation((-0.34, -0.04, 0.38)) @ Matrix.Diagonal((0.46, 0.48, 0.11, 1.0)))
    bmesh.ops.create_cube(
        bm_seat, size=1.0,
        matrix=Matrix.Translation((-0.34, -0.26, 0.74)) @ Euler((math.radians(-18.0), 0.0, 0.0), "XYZ").to_matrix().to_4x4() @ Matrix.Diagonal((0.44, 0.10, 0.70, 1.0)),
    )
    # Pronounced FIA winged head & side bolsters
    for bx in (-0.54, -0.14):
        bmesh.ops.create_cube(
            bm_seat, size=1.0,
            matrix=Matrix.Translation((bx, -0.19, 0.90)) @ Euler((math.radians(-16.0), 0.0, 0.0), "XYZ").to_matrix().to_4x4() @ Matrix.Diagonal((0.065, 0.26, 0.38, 1.0)),
        )
        bmesh.ops.create_cube(
            bm_seat, size=1.0,
            matrix=Matrix.Translation((bx, -0.06, 0.48)) @ Matrix.Diagonal((0.065, 0.42, 0.18, 1.0)),
        )
    finalize_bmesh(bm_seat, "GT3_Interior_FIA_Seat", col, mat=mats["alcantara"], smooth=True, subsurf=1)

    # Vivid Red 6-Point Racing Harness Straps + Passenger Fire Extinguisher + Red Kill Button
    bm_red = bmesh.new()
    for sx in (-0.43, -0.25):
        bmesh.ops.create_cube(
            bm_red, size=1.0,
            matrix=Matrix.Translation((sx, -0.19, 0.74)) @ Euler((math.radians(-18.0), 0.0, 0.0), "XYZ").to_matrix().to_4x4() @ Matrix.Diagonal((0.055, 0.018, 0.56, 1.0)),
        )
    # Lap belt across cushion
    bmesh.ops.create_cube(bm_red, size=1.0, matrix=Matrix.Translation((-0.34, -0.02, 0.45)) @ Matrix.Diagonal((0.40, 0.06, 0.02, 1.0)))
    # Passenger fire-extinguisher bottle
    bmesh.ops.create_cone(
        bm_red, cap_ends=True, segments=16, radius1=0.055, radius2=0.055, depth=0.34,
        matrix=Matrix.Translation((0.33, 0.06, 0.36)) @ Euler((0.0, math.radians(90.0), 0.0), "XYZ").to_matrix().to_4x4(),
    )
    # Red master kill button on center console
    bmesh.ops.create_uvsphere(bm_red, u_segments=10, v_segments=8, radius=0.016, matrix=Matrix.Translation((0.04, 0.44, 0.66)))
    finalize_bmesh(bm_red, "GT3_Interior_Harness_Extinguisher", col, mat=mats["harness_red"], smooth=True)

    # 4. Flat-Bottom GT3 Steering Wheel + Yellow 12-o'Clock Marker + Aluminum Paddle Shifters
    bm_sw = bmesh.new()
    sw_m = Matrix.Translation((-0.34, 0.28, 0.79)) @ Euler((math.radians(74.0), 0.0, 0.0), "XYZ").to_matrix().to_4x4()
    bmesh.ops.create_cone(
        bm_sw, cap_ends=True, segments=14, radius1=0.028, radius2=0.028, depth=0.28,
        matrix=Matrix.Translation((-0.34, 0.42, 0.77)) @ Euler((math.radians(82.0), 0.0, 0.0), "XYZ").to_matrix().to_4x4(),
    )
    segs_maj, segs_min, r_maj, r_min = 24, 10, 0.148, 0.018
    t_rings = []
    for i in range(segs_maj):
        a = 2.0 * math.pi * i / segs_maj
        cx, cy = r_maj * math.cos(a), max(-0.105, r_maj * math.sin(a))
        radial = Vector((cx, cy, 0.0)).normalized()
        t_rings.append([
            bm_sw.verts.new(sw_m @ (Vector((cx, cy, 0.0)) + radial * (r_min * math.cos(2 * math.pi * j / segs_min)) + Vector((0.0, 0.0, r_min * math.sin(2 * math.pi * j / segs_min)))))
            for j in range(segs_min)
        ])
    for i in range(segs_maj):
        inext = (i + 1) % segs_maj
        for j in range(segs_min):
            jnext = (j + 1) % segs_min
            bm_sw.faces.new((t_rings[i][j], t_rings[inext][j], t_rings[inext][jnext], t_rings[i][jnext]))
    bmesh.ops.create_cube(bm_sw, size=1.0, matrix=sw_m @ Matrix.Diagonal((0.26, 0.055, 0.020, 1.0)))
    finalize_bmesh(bm_sw, "GT3_Interior_SteeringWheel", col, mat=mats["carbon"], smooth=True)

    # Yellow 12-o'clock top center marker on steering wheel
    bm_swm = bmesh.new()
    bmesh.ops.create_cube(bm_swm, size=1.0, matrix=sw_m @ Matrix.Translation((0.0, r_maj, 0.0)) @ Matrix.Diagonal((0.022, 0.042, 0.042, 1.0)))
    finalize_bmesh(bm_swm, "GT3_SteeringWheel_TopMarker", col, mat=mats["lime_yellow"], smooth=False)

    # Aluminum Paddle Shifters behind wheel + Console Toggle Switches
    bm_pad = bmesh.new()
    for px in (-0.11, 0.11):
        bmesh.ops.create_cube(bm_pad, size=1.0, matrix=sw_m @ Matrix.Translation((px, 0.02, -0.032)) @ Matrix.Diagonal((0.045, 0.095, 0.008, 1.0)))
    for tx in (-0.05, -0.02, 0.01):
        bmesh.ops.create_cone(
            bm_pad, cap_ends=True, segments=8, radius1=0.005, radius2=0.004, depth=0.025,
            matrix=Matrix.Translation((tx, 0.44, 0.65)) @ Euler((math.radians(-32.0), 0.0, 0.0), "XYZ").to_matrix().to_4x4(),
        )
    finalize_bmesh(bm_pad, "GT3_Interior_Paddles_Switches", col, mat=mats["chrome"], smooth=False)

    # 5. Interior Rearview Mirror + Subtle Driver-Side Window Safety Net
    bm_mir = bmesh.new()
    bmesh.ops.create_cube(bm_mir, size=1.0, matrix=Matrix.Translation((0.0, 0.44, 1.11)) @ Matrix.Diagonal((0.18, 0.032, 0.052, 1.0)))
    add_bar(bm_mir, (0.0, 0.44, 1.13), (0.0, 0.42, 1.19), radius=0.008)
    # Driver-side window safety net straps (vertical + horizontal thin webbing inside left window)
    for ny in (0.16, 0.02, -0.12, -0.24):
        add_bar(bm_mir, (-0.70, ny, 0.85), (-0.59, ny, 1.16), radius=0.0045)
    for nz in (0.93, 1.02, 1.10):
        t = (nz - 0.85) / 0.31
        nx = -0.70 * (1.0 - t) - 0.59 * t
        add_bar(bm_mir, (nx, 0.20, nz), (nx, -0.26, nz), radius=0.0045)
    finalize_bmesh(bm_mir, "GT3_Interior_Mirror_WindowNet", col, mat=mats["matte_black"], smooth=False)

    # 6. Single Central Diagonal Windshield Wiper
    bm_wip = bmesh.new()
    wip_pts = [(0.02, 0.835, 0.785), (-0.08, 0.755, 0.862), (-0.19, 0.660, 0.945), (-0.30, 0.562, 1.028), (-0.40, 0.475, 1.098)]
    w_rings = [
        [
            bm_wip.verts.new((wx - 0.008, wy + 0.012, wz + 0.012)),
            bm_wip.verts.new((wx + 0.008, wy + 0.012, wz + 0.012)),
            bm_wip.verts.new((wx + 0.008, wy - 0.004, wz - 0.004)),
            bm_wip.verts.new((wx - 0.008, wy - 0.004, wz - 0.004)),
        ]
        for (wx, wy, wz) in wip_pts
    ]
    for i in range(len(w_rings) - 1):
        for j in range(4):
            jn = (j + 1) % 4
            bm_wip.faces.new((w_rings[i][j], w_rings[i][jn], w_rings[i + 1][jn], w_rings[i + 1][j]))
    finalize_bmesh(bm_wip, "GT3_Windshield_Wiper", col, mat=mats["gloss_black"], smooth=False)


# =============================================================================
# 9. CENTER-LOCK 10-SPOKE GT3 WHEELS + UPRIGHT DUNLOP SIDEWALL + ROTOR/CALIPER
# =============================================================================


def build_single_wheel_assembly(name_prefix, col, mats, center_pos, r_tire, w_tire, is_left, is_front):
    out_sign = -1.0 if is_left else 1.0
    cx, cy, cz = center_pos
    half_w = w_tire * 0.5
    n_seg = 48

    bm_tire = bmesh.new()
    r_bead = R_RIM - 0.004
    r_sw_mid = (R_RIM + r_tire) * 0.52
    r_shoulder = r_tire - 0.014
    r_groove = r_tire - 0.0045
    profile = [
        (-half_w * 0.88, r_bead),
        (-half_w * 1.01, r_sw_mid),
        (-half_w * 0.96, r_shoulder),
        (-half_w * 0.78, r_tire),
        (-half_w * 0.44, r_tire),
        (-half_w * 0.40, r_groove),
        (-half_w * 0.36, r_tire),
        (-half_w * 0.04, r_tire),
        (0.0, r_groove),
        (half_w * 0.04, r_tire),
        (half_w * 0.36, r_tire),
        (half_w * 0.40, r_groove),
        (half_w * 0.44, r_tire),
        (half_w * 0.78, r_tire),
        (half_w * 0.96, r_shoulder),
        (half_w * 1.01, r_sw_mid),
        (half_w * 0.88, r_bead),
    ]
    rings = [
        [bm_tire.verts.new((cx + out_sign * px, cy + pr * math.cos(2 * math.pi * s / n_seg), cz + pr * math.sin(2 * math.pi * s / n_seg))) for (px, pr) in profile]
        for s in range(n_seg)
    ]
    for s in range(n_seg):
        sn = (s + 1) % n_seg
        for j in range(len(profile) - 1):
            bm_tire.faces.new((rings[s][j], rings[sn][j], rings[sn][j + 1], rings[s][j + 1]))
    finalize_bmesh(bm_tire, f"{name_prefix}_Tire", col, mat=mats["tire_rubber"], smooth=True)

    bm_sw = bmesh.new()
    uv_layer = bm_sw.loops.layers.uv.new("UVMap")
    r_in, r_out = R_RIM + 0.005, r_shoulder + 0.003
    x_sw = cx + out_sign * (half_w * 1.018)
    ring_in, ring_out = [], []
    for s in range(n_seg):
        ang = 2.0 * math.pi * s / n_seg
        ca, sa = math.cos(ang), math.sin(ang)
        ring_in.append(bm_sw.verts.new((x_sw - out_sign * 0.008, cy + r_in * ca, cz + r_in * sa)))
        ring_out.append(bm_sw.verts.new((x_sw, cy + r_out * ca, cz + r_out * sa)))
    for s in range(n_seg):
        sn = (s + 1) % n_seg
        f = bm_sw.faces.new((ring_in[s], ring_out[s], ring_out[sn], ring_in[sn]))
        for loop in f.loops:
            v = loop.vert.co
            u = 0.5 + ((v.y - cy) / r_tire) * 0.49 * out_sign
            vv = 0.5 + ((v.z - cz) / r_tire) * 0.49
            loop[uv_layer].uv = (u, vv)
    finalize_bmesh(bm_sw, f"{name_prefix}_Sidewall", col, mat=mats["tire_sidewall"], smooth=True)

    bm_rim = bmesh.new()
    barrel_prof = [
        (half_w * 0.90, R_RIM + 0.006),
        (half_w * 0.94, R_RIM),
        (half_w * 0.86, R_RIM - 0.015),
        (half_w * 0.35, R_RIM - 0.018),
        (-half_w * 0.82, R_RIM - 0.018),
        (-half_w * 0.88, R_RIM + 0.005),
        (-half_w * 0.82, R_RIM - 0.002),
        (half_w * 0.86, R_RIM - 0.002),
    ]
    b_rings = [
        [bm_rim.verts.new((cx + out_sign * px, cy + pr * math.cos(2 * math.pi * s / n_seg), cz + pr * math.sin(2 * math.pi * s / n_seg))) for (px, pr) in barrel_prof]
        for s in range(n_seg)
    ]
    for s in range(n_seg):
        sn = (s + 1) % n_seg
        for j in range(len(barrel_prof)):
            jn = (j + 1) % len(barrel_prof)
            bm_rim.faces.new((b_rings[s][j], b_rings[sn][j], b_rings[sn][jn], b_rings[s][jn]))

    rot_y90 = Euler((0.0, math.radians(90.0), 0.0), "XYZ").to_matrix().to_4x4()
    bmesh.ops.create_cone(
        bm_rim, cap_ends=True, segments=24, radius1=0.068, radius2=0.062, depth=0.055,
        matrix=Matrix.Translation((cx + out_sign * (half_w * 0.44), cy, cz)) @ rot_y90,
    )

    for pair_idx in range(5):
        base_ang = pair_idx * (2.0 * math.pi / 5.0) + math.radians(12.0)
        for side_deg in (-13.5, 13.5):
            a_hub = base_ang + math.radians(side_deg * 0.55)
            a_lip = base_ang + math.radians(side_deg * 1.15)
            sp_rings = []
            for t in (0.0, 0.35, 0.72, 1.0):
                rad = 0.056 * (1.0 - t) + (R_RIM - 0.012) * t
                ang = a_hub * (1.0 - t) + a_lip * t
                x_loc = half_w * (0.50 + 0.37 * (t ** 0.85))
                w_sp, d_sp = 0.014 * (1.0 - 0.25 * t), 0.016 * (1.0 - 0.20 * t)
                ca, sa = math.cos(ang), math.sin(ang)
                ty, tz = -sa, ca
                py_c, pz_c, px_c = cy + rad * ca, cz + rad * sa, cx + out_sign * x_loc
                sp_rings.append([
                    bm_rim.verts.new((px_c + out_sign * d_sp, py_c - ty * w_sp, pz_c - tz * w_sp)),
                    bm_rim.verts.new((px_c + out_sign * d_sp, py_c + ty * w_sp, pz_c + tz * w_sp)),
                    bm_rim.verts.new((px_c - out_sign * d_sp, py_c + ty * w_sp, pz_c + tz * w_sp)),
                    bm_rim.verts.new((px_c - out_sign * d_sp, py_c - ty * w_sp, pz_c - tz * w_sp)),
                ])
            for k in range(len(sp_rings) - 1):
                for j in range(4):
                    jn = (j + 1) % 4
                    bm_rim.faces.new((sp_rings[k][j], sp_rings[k][jn], sp_rings[k + 1][jn], sp_rings[k + 1][j]))
    finalize_bmesh(bm_rim, f"{name_prefix}_Rim_10Spoke", col, mat=mats["rim_dark"], smooth=True)

    bm_cl = bmesh.new()
    bmesh.ops.create_cone(
        bm_cl, cap_ends=True, segments=24, radius1=0.044, radius2=0.038, depth=0.018,
        matrix=Matrix.Translation((cx + out_sign * (half_w * 0.56), cy, cz)) @ rot_y90,
    )
    bmesh.ops.create_cone(
        bm_cl, cap_ends=True, segments=6, radius1=0.034, radius2=0.029, depth=0.024,
        matrix=Matrix.Translation((cx + out_sign * (half_w * 0.65), cy, cz)) @ rot_y90,
    )
    bmesh.ops.create_cone(
        bm_cl, cap_ends=True, segments=12, radius1=0.014, radius2=0.012, depth=0.014,
        matrix=Matrix.Translation((cx + out_sign * (half_w * 0.72), cy, cz)) @ rot_y90,
    )
    finalize_bmesh(bm_cl, f"{name_prefix}_CenterLock", col, mat=mats["centerlock_red"], smooth=False)

    bm_rot = bmesh.new()
    uv_r = bm_rot.loops.layers.uv.new("UVMap")
    r_rotor = 0.196 if is_front else 0.184
    rot_x = cx + out_sign * (half_w * 0.22)
    bmesh.ops.create_cone(
        bm_rot, cap_ends=True, segments=36, radius1=r_rotor, radius2=r_rotor, depth=0.028,
        matrix=Matrix.Translation((rot_x, cy, cz)) @ rot_y90,
    )
    for f in bm_rot.faces:
        for loop in f.loops:
            v = loop.vert.co
            loop[uv_r].uv = (0.5 + ((v.y - cy) / r_rotor) * 0.48, 0.5 + ((v.z - cz) / r_rotor) * 0.48)
    finalize_bmesh(bm_rot, f"{name_prefix}_BrakeRotor", col, mat=mats["brake_rotor"], smooth=True)

    bm_cal = bmesh.new()
    cal_y_dir = -1.0 if is_front else 1.0
    bmesh.ops.create_cube(
        bm_cal, size=1.0,
        matrix=(
            Matrix.Translation((rot_x + out_sign * 0.016, cy + cal_y_dir * (r_rotor * 0.72), cz + 0.025))
            @ Euler((math.radians(cal_y_dir * -12.0), 0.0, 0.0), "XYZ").to_matrix().to_4x4()
            @ Matrix.Diagonal((0.068, 0.105, 0.198, 1.0))
        ),
    )
    finalize_bmesh(bm_cal, f"{name_prefix}_BrakeCaliper", col, mat=mats["caliper"], smooth=True, subsurf=1)


def build_all_wheels(col, mats):
    specs = [
        ("Wheel_FL", (-X_WHEEL_FRONT, Y_FRONT_AXLE, R_TIRE_FRONT), R_TIRE_FRONT, W_TIRE_FRONT, True, True),
        ("Wheel_FR", (X_WHEEL_FRONT, Y_FRONT_AXLE, R_TIRE_FRONT), R_TIRE_FRONT, W_TIRE_FRONT, False, True),
        ("Wheel_RL", (-X_WHEEL_REAR, Y_REAR_AXLE, R_TIRE_REAR), R_TIRE_REAR, W_TIRE_REAR, True, False),
        ("Wheel_RR", (X_WHEEL_REAR, Y_REAR_AXLE, R_TIRE_REAR), R_TIRE_REAR, W_TIRE_REAR, False, False),
    ]
    for name, pos, rt, wt, is_l, is_f in specs:
        build_single_wheel_assembly(name, col, mats, pos, rt, wt, is_l, is_f)


# =============================================================================
# 10. FRONT LICENSE PLATE & WINDSHIELD SUNSTRIP
# =============================================================================


def build_plate_and_sunstrip(col, mats):
    bm_ss = bmesh.new()
    uv_ss = bm_ss.loops.layers.uv.new("UVMap")
    v0 = bm_ss.verts.new((-0.552, 0.448, 1.120))
    v1 = bm_ss.verts.new((0.552, 0.448, 1.120))
    v2 = bm_ss.verts.new((0.532, 0.368, 1.202))
    v3 = bm_ss.verts.new((-0.532, 0.368, 1.202))
    f = bm_ss.faces.new((v0, v1, v2, v3))
    for loop, uv in zip(f.loops, [(1.0, 0.0), (0.0, 0.0), (0.0, 1.0), (1.0, 1.0)]):
        loop[uv_ss].uv = uv
    finalize_bmesh(bm_ss, "GT3_Windshield_Sunstrip", col, mat=mats["decal_sunstrip"], smooth=False)

    bm_pl = bmesh.new()
    uv_p = bm_pl.loops.layers.uv.new("UVMap")
    pw, ph, pd = 0.255, 0.058, 0.010
    py, pz = 2.270, 0.278
    bmesh.ops.create_cube(
        bm_pl, size=1.0,
        matrix=Matrix.Translation((0.0, py, pz)) @ Euler((math.radians(8.0), 0.0, 0.0), "XYZ").to_matrix().to_4x4() @ Matrix.Diagonal((pw * 2.0, pd, ph * 2.0, 1.0)),
    )
    for f in bm_pl.faces:
        for loop in f.loops:
            v = loop.vert.co
            u = 1.0 - (v.x + pw) / (2.0 * pw)
            vv = (v.z - (pz - ph)) / (2.0 * ph)
            loop[uv_p].uv = (max(0.0, min(1.0, u)), max(0.0, min(1.0, vv)))
    finalize_bmesh(bm_pl, "GT3_Front_LicensePlate", col, mat=mats["decal_plate"], smooth=False)


# =============================================================================
# 11. 360-DEGREE SEAMLESS STUDIO CYCLORAMA BOWL, SOFTBOXES & CAMERAS
# =============================================================================


def build_studio_sweep_and_lights(studio_col, mats):
    bm = bmesh.new()
    n_az = 64
    prof_rz = [(0.5, 0.0), (5.0, 0.0), (14.0, 0.0), (22.0, 0.0)]
    r_cove = 8.0
    for k in range(1, 13):
        ang = (math.pi * 0.5) * (k / 12.0)
        prof_rz.append((22.0 + r_cove * math.sin(ang), r_cove * (1.0 - math.cos(ang))))
    prof_rz.append((22.0 + r_cove, 24.0))

    center_v = bm.verts.new((0.0, 0.0, 0.0))
    rings = [
        [bm.verts.new((rad * math.cos(2 * math.pi * i / n_az), rad * math.sin(2 * math.pi * i / n_az), pz)) for i in range(n_az)]
        for (rad, pz) in prof_rz
    ]
    for i in range(n_az):
        inext = (i + 1) % n_az
        bm.faces.new((center_v, rings[0][i], rings[0][inext]))
    for r in range(len(rings) - 1):
        for i in range(n_az):
            inext = (i + 1) % n_az
            bm.faces.new((rings[r][i], rings[r + 1][i], rings[r + 1][inext], rings[r][inext]))
    finalize_bmesh(bm, "Studio_Cyclorama_Sweep", studio_col, mat=mats["studio_sweep"], smooth=True)

    world = bpy.data.worlds.new("Studio_World")
    bpy.context.scene.world = world
    if hasattr(world, "use_nodes"):
        world.use_nodes = True
    nt = world.node_tree
    if nt is not None:
        nt.nodes.clear()
        w_out = nt.nodes.new("ShaderNodeOutputWorld")
        bg = nt.nodes.new("ShaderNodeBackground")
        bg.inputs["Color"].default_value = hex_to_linear_rgba("#EFEFEF")
        bg.inputs["Strength"].default_value = 0.68
        nt.links.new(bg.outputs["Background"], w_out.inputs["Surface"])

    def add_softbox(name, loc, target, size_x, size_y, energy, color=(1.0, 1.0, 1.0)):
        ldata = bpy.data.lights.new(name=name, type="AREA")
        ldata.shape = "RECTANGLE"
        ldata.size = size_x
        ldata.size_y = size_y
        ldata.energy = energy
        ldata.color = color
        if hasattr(ldata, "spread"):
            ldata.spread = math.radians(105.0)
        lobj = bpy.data.objects.new(name=name, object_data=ldata)
        link_to_collection(lobj, studio_col)
        lobj.location = Vector(loc)
        lobj.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
        return lobj

    add_softbox("Light_Overhead_Softbox", (0.0, 0.1, 4.9), (0.0, 0.0, 0.55), 6.0, 8.5, 1750.0, (1.0, 0.995, 0.98))
    add_softbox("Light_Key_FrontLeft", (-5.2, 4.6, 2.35), (0.0, 0.25, 0.52), 4.2, 2.2, 950.0, (1.0, 0.98, 0.95))
    add_softbox("Light_Rim_BackRight", (5.4, -4.4, 2.55), (0.0, -0.35, 0.65), 4.6, 1.4, 760.0, (0.92, 0.96, 1.0))
    add_softbox("Light_Fill_WheelSide", (-4.6, 0.8, 0.85), (-0.8, 0.4, 0.38), 3.2, 1.1, 230.0, (0.98, 0.99, 1.0))


def create_aimed_camera(name, studio_col, loc, target, lens=42.0):
    cdata = bpy.data.cameras.new(name)
    cdata.lens = lens
    cdata.sensor_width = 36.0
    cdata.clip_start = 0.05
    cdata.clip_end = 150.0
    cobj = bpy.data.objects.new(name, cdata)
    link_to_collection(cobj, studio_col)
    cobj.location = Vector(loc)
    cobj.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    return cobj


def setup_cameras(studio_col):
    return {
        "1": ("shot_01_front_3quarter.png", create_aimed_camera("Cam_Shot01_Front3Q", studio_col, (-3.95, 4.15, 1.02), (0.0, -0.05, 0.56), 42.0)),
        "2": ("shot_02_side_profile.png", create_aimed_camera("Cam_Shot02_SideProfile", studio_col, (-8.60, 0.0, 0.72), (0.0, 0.0, 0.62), 68.0)),
        "3": ("shot_03_rear_3quarter.png", create_aimed_camera("Cam_Shot03_Rear3Q", studio_col, (-3.95, -4.25, 1.08), (0.0, 0.05, 0.58), 42.0)),
        "4": ("shot_04_detail_wheel_headlight.png", create_aimed_camera("Cam_Shot04_Detail", studio_col, (-2.08, 2.24, 0.62), (-0.64, 1.38, 0.46), 58.0)),
    }


# =============================================================================
# 12. RENDER CONFIGURATION, METRICS & GLB EXPORT
# =============================================================================


def configure_render(samples, res_x, res_y):
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.02
    scene.cycles.use_denoising = True
    try:
        scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    except Exception:
        pass
    scene.cycles.max_bounces = 8
    scene.cycles.diffuse_bounces = 4
    scene.cycles.glossy_bounces = 4
    scene.cycles.transmission_bounces = 6
    scene.cycles.transparent_max_bounces = 8

    scene.render.resolution_x = res_x
    scene.render.resolution_y = res_y
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"

    try:
        scene.view_settings.view_transform = "AgX"
        scene.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        scene.view_settings.view_transform = "Standard"
    scene.view_settings.exposure = -1.80
    scene.view_settings.gamma = 1.0


def compute_car_metrics(car_col):
    depsgraph = bpy.context.evaluated_depsgraph_get()
    total_tris = 0
    total_objs = 0
    min_co = Vector((1e9, 1e9, 1e9))
    max_co = Vector((-1e9, -1e9, -1e9))

    for obj in car_col.objects:
        if obj.type != "MESH":
            continue
        total_objs += 1
        eval_obj = obj.evaluated_get(depsgraph)
        mesh = eval_obj.to_mesh()
        mesh.calc_loop_triangles()
        total_tris += len(mesh.loop_triangles)
        mat_w = eval_obj.matrix_world
        for v in mesh.vertices:
            wco = mat_w @ v.co
            min_co.x, min_co.y, min_co.z = min(min_co.x, wco.x), min(min_co.y, wco.y), min(min_co.z, wco.z)
            max_co.x, max_co.y, max_co.z = max(max_co.x, wco.x), max(max_co.y, wco.y), max(max_co.z, wco.z)
        eval_obj.to_mesh_clear()

    return {
        "total_car_tris": int(total_tris),
        "total_objects": int(total_objs),
        "blender_version": bpy.app.version_string,
        "dimensions_xyz_m": [
            round(max_co.x - min_co.x, 4),
            round(max_co.y - min_co.y, 4),
            round(max_co.z - min_co.z, 4),
        ],
        "min_z_m": round(min_co.z, 5),
    }


def export_car_glb(car_col, out_dir):
    bpy.ops.object.select_all(action="DESELECT")
    for obj in car_col.objects:
        if obj.type == "MESH":
            obj.select_set(True)
    glb_path = os.path.join(out_dir, "gt3_racecar.glb")
    bpy.ops.export_scene.gltf(
        filepath=glb_path, export_format="GLB", use_selection=True, export_apply=True, export_yup=True
    )
    return glb_path


# =============================================================================
# 13. CLI ENTRY POINT
# =============================================================================


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description="Build & render GT3 race car in Blender 5.0.1")
    parser.add_argument("--out", required=True, help="Output directory")
    parser.add_argument("--samples", type=int, default=48, help="Cycles CPU sample count")
    parser.add_argument("--res-x", type=int, default=1280, help="Render width")
    parser.add_argument("--res-y", type=int, default=720, help="Render height")
    parser.add_argument("--shot", choices=["all", "1", "2", "3", "4", "export"], default="all")
    return parser.parse_args(argv)


def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    tex_dir = tempfile.mkdtemp(prefix="gt3_tex_")
    t_start = time.time()

    try:
        clear_scene()
        car_col = get_or_create_collection(CAR_COLLECTION_NAME)
        studio_col = get_or_create_collection(STUDIO_COLLECTION_NAME)

        mats = build_materials(tex_dir)

        body_obj = build_main_body_shell(car_col, mats)
        build_roof_and_greenhouse(car_col, mats)
        build_front_aero_and_hood_ducts(car_col, mats)
        build_oval_frog_eye_headlights(car_col, mats, body_obj)
        build_side_skirts_mirrors_and_intakes(car_col, mats)
        build_rear_aero_and_swan_neck_wing(car_col, mats)
        build_cockpit_and_wiper(car_col, mats)
        build_all_wheels(car_col, mats)
        build_plate_and_sunstrip(car_col, mats)

        build_studio_sweep_and_lights(studio_col, mats)
        cameras = setup_cameras(studio_col)
        configure_render(args.samples, args.res_x, args.res_y)

        metrics = compute_car_metrics(car_col)

        if args.shot == "export":
            t0 = time.time()
            glb_path = export_car_glb(car_col, args.out)
            render_s = round(time.time() - t0, 3)
            metrics["render_s"] = render_s
            metrics["glb_path"] = os.path.basename(glb_path)
            with open(os.path.join(args.out, "gt3_export_metrics.json"), "w", encoding="utf-8") as f:
                json.dump(metrics, f, indent=2)
            with open(os.path.join(args.out, f"gt3_metrics_shot_{args.shot}.json"), "w", encoding="utf-8") as f:
                json.dump(metrics, f, indent=2)
            print(f"[GT3] Exported {glb_path} in {render_s}s | tris={metrics['total_car_tris']}")
            return

        shots_to_run = ["1", "2", "3", "4"] if args.shot == "all" else [args.shot]
        t_render_start = time.time()
        for s_key in shots_to_run:
            filename, cam_obj = cameras[s_key]
            bpy.context.scene.camera = cam_obj
            bpy.context.scene.render.filepath = os.path.join(args.out, filename)
            t_s = time.time()
            bpy.ops.render.render(write_still=True)
            print(f"[GT3] Rendered {filename} in {round(time.time() - t_s, 2)}s")

        metrics["render_s"] = round(time.time() - t_render_start, 3)
        metrics["total_s"] = round(time.time() - t_start, 3)
        metrics_path = os.path.join(args.out, f"gt3_metrics_shot_{args.shot}.json")
        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)
        print(f"[GT3] Done. Metrics saved to {metrics_path} | {metrics}")
    finally:
        shutil.rmtree(tex_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
