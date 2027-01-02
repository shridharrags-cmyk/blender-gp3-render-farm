#!/usr/bin/env python3
"""
Production-grade Blender 5.0.1 procedural studio GT3 race car generator.
Model: Porsche 911 GT3 R (992-style) #17 Acid Lime-Yellow & Carbon Black Livery.

Coordinate System:
    +Y = Forward (front splitter tip at Y = +2.31 m, rear tail at Y = -2.28 m)
    +X = Right (passenger side), -X = Left (driver side, faces hero 3/4 camera)
    +Z = Up, Z = 0.00 m = Studio floor plane (all 4 tires rest exactly at Z = 0.0)

Usage:
    blender -b --python build_gt3_car.py -- --out ./out --samples 48 --res-x 1280 --res-y 720 --shot all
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
# 1. GLOBAL DIMENSIONS & CONSTANTS (METRIC)
# =============================================================================

CAR_LENGTH = 4.57
Y_FRONT_AXLE = 1.260
Y_REAR_AXLE = -1.190  # Wheelbase = 2.450 m

R_TIRE_FRONT = 0.340
W_TIRE_FRONT = 0.310
X_WHEEL_FRONT = 0.835  # Outer tire face at 0.990 m

R_TIRE_REAR = 0.355
W_TIRE_REAR = 0.345
X_WHEEL_REAR = 0.835  # Outer tire face at 1.0075 m

R_RIM = 0.242  # 18-inch forged GT3 racing rim lip radius
ARCH_CLEARANCE = 0.048  # Clean clearance between tire and arch lip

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


def create_bpy_image_from_numpy(name, rgba_array, colorspace="sRGB"):
    """
    Create a packed Blender Image datablock directly from a float32 (H, W, 4)
    NumPy array in [0, 1] range (row 0 = bottom for Blender UV space).
    """
    arr = np.clip(np.ascontiguousarray(rgba_array, dtype=np.float32), 0.0, 1.0)
    h, w, _ = arr.shape
    img = bpy.data.images.new(
        name=name, width=w, height=h, alpha=True, float_buffer=False
    )
    img.pixels.foreach_set(arr.ravel())
    try:
        img.colorspace_settings.name = colorspace
    except Exception:
        pass
    img.pack()
    return img


# =============================================================================
# 3. PURE NUMPY BITMAP FONT & PROCEDURAL LIVERY / DECAL GENERATORS
# =============================================================================

FONT_5X7 = {
    "A": ["01110", "10001", "10001", "11111", "10001", "10001", "10001"],
    "B": ["11110", "10001", "10001", "11110", "10001", "10001", "11110"],
    "C": ["01111", "10000", "10000", "10000", "10000", "10000", "01111"],
    "D": ["11110", "10001", "10001", "10001", "10001", "10001", "11110"],
    "E": ["11111", "10000", "10000", "11110", "10000", "10000", "11111"],
    "F": ["11111", "10000", "10000", "11110", "10000", "10000", "10000"],
    "G": ["01111", "10000", "10000", "10111", "10001", "10001", "01110"],
    "H": ["10001", "10001", "10001", "11111", "10001", "10001", "10001"],
    "I": ["11111", "00100", "00100", "00100", "00100", "00100", "11111"],
    "J": ["00111", "00010", "00010", "00010", "10010", "10010", "01100"],
    "K": ["10001", "10010", "10100", "11000", "10100", "10010", "10001"],
    "L": ["10000", "10000", "10000", "10000", "10000", "10000", "11111"],
    "M": ["10001", "11011", "10101", "10101", "10001", "10001", "10001"],
    "N": ["10001", "11001", "10101", "10011", "10001", "10001", "10001"],
    "O": ["01110", "10001", "10001", "10001", "10001", "10001", "01110"],
    "P": ["11110", "10001", "10001", "11110", "10000", "10000", "10000"],
    "Q": ["01110", "10001", "10001", "10001", "10101", "10010", "01101"],
    "R": ["11110", "10001", "10001", "11110", "10100", "10010", "10001"],
    "S": ["01111", "10000", "10000", "01110", "00001", "00001", "11110"],
    "T": ["11111", "00100", "00100", "00100", "00100", "00100", "00100"],
    "U": ["10001", "10001", "10001", "10001", "10001", "10001", "01110"],
    "V": ["10001", "10001", "10001", "10001", "10001", "01010", "00100"],
    "W": ["10001", "10001", "10001", "10101", "10101", "11011", "10001"],
    "X": ["10001", "10001", "01010", "00100", "01010", "10001", "10001"],
    "Y": ["10001", "10001", "01010", "00100", "00100", "00100", "00100"],
    "Z": ["11111", "00001", "00010", "00100", "01000", "10000", "11111"],
    "0": ["01110", "10011", "10101", "10101", "11001", "10001", "01110"],
    "1": ["00100", "01100", "00100", "00100", "00100", "00100", "01110"],
    "2": ["01110", "10001", "00001", "00110", "01000", "10000", "11111"],
    "3": ["11110", "00001", "00001", "01110", "00001", "00001", "11110"],
    "4": ["00010", "00110", "01010", "10010", "11111", "00010", "00010"],
    "5": ["11111", "10000", "11110", "00001", "00001", "10001", "01110"],
    "6": ["01110", "10000", "11110", "10001", "10001", "10001", "01110"],
    "7": ["11111", "00001", "00010", "00100", "01000", "01000", "01000"],
    "8": ["01110", "10001", "10001", "01110", "10001", "10001", "01110"],
    "9": ["01110", "10001", "10001", "01111", "00001", "00001", "01110"],
    "#": ["01010", "11111", "01010", "01010", "11111", "01010", "00000"],
    "-": ["00000", "00000", "00000", "11111", "00000", "00000", "00000"],
    ".": ["00000", "00000", "00000", "00000", "00000", "01100", "01100"],
    " ": ["00000", "00000", "00000", "00000", "00000", "00000", "00000"],
}


def draw_text_np(
    canvas, text, x0, y0, scale_x, scale_y, color, italic=0.22, bold=True, spacing=1.0
):
    """
    Draw crisp block/italic motorsport lettering onto a (H, W, 4) float32 array.
    Uses top-down coordinates; call np.flipud before uploading to Blender.
    """
    h, w, _ = canvas.shape
    cx = float(x0)
    col = np.array(color, dtype=np.float32)
    for ch in text.upper():
        glyph = FONT_5X7.get(ch, FONT_5X7[" "])
        for row_idx, row_str in enumerate(glyph):
            for col_idx, bit in enumerate(row_str):
                if bit != "1":
                    continue
                shear = (6 - row_idx) * scale_y * italic
                px0 = int(round(cx + col_idx * scale_x + shear))
                py0 = int(round(y0 + row_idx * scale_y))
                pw = max(1, int(round(scale_x * (1.28 if bold else 1.0))))
                ph = max(1, int(round(scale_y * (1.12 if bold else 1.0))))
                x1 = max(0, px0)
                x2 = min(w, px0 + pw)
                y1 = max(0, py0)
                y2 = min(h, py0 + ph)
                if x2 > x1 and y2 > y1:
                    canvas[y1:y2, x1:x2] = col
        cx += (5.0 + spacing) * scale_x


def draw_rect_np(canvas, x1, y1, x2, y2, color):
    h, w, _ = canvas.shape
    ix1, iy1 = max(0, int(x1)), max(0, int(y1))
    ix2, iy2 = min(w, int(x2)), min(h, int(y2))
    if ix2 > ix1 and iy2 > iy1:
        canvas[iy1:iy2, ix1:ix2] = np.array(color, dtype=np.float32)


def generate_door_decal_image():
    """
    1024x1024 RGBA decal for the #17 door number panel + DUNLOP + D-arrow graphic.
    Matches the reference image door livery.
    """
    size = 1024
    img = np.zeros((size, size, 4), dtype=np.float32)
    blk = (0.035, 0.035, 0.038, 1.0)
    yel = (0.784, 0.784, 0.157, 1.0)  # #C8C828

    # Number plate black frame on left half of door decal
    draw_rect_np(img, 85, 220, 495, 745, blk)
    # Inner lime-yellow number field
    draw_rect_np(img, 114, 330, 466, 650, yel)
    # Top header text inside black banner
    draw_text_np(
        img, "GRAN TURISMO", 118, 250, 4.6, 7.0, yel, italic=0.14, bold=True, spacing=1.0
    )
    # Big bold italic "17"
    draw_text_np(
        img, "17", 150, 376, 23.0, 34.0, blk, italic=0.25, bold=True, spacing=1.2
    )
    # Bottom banner "DUNLOP"
    draw_text_np(
        img, "DUNLOP", 142, 674, 8.2, 7.2, yel, italic=0.18, bold=True, spacing=1.0
    )

    # Sweeping Dunlop D-arrow emblem to the right of the number block
    yy, xx = np.mgrid[0:size, 0:size]
    cx, cy = 615.0, 470.0
    dx = xx - cx
    dy = yy - cy
    dist = np.sqrt(dx * dx + dy * dy)
    arc_mask = (dist >= 165.0) & (dist <= 188.0) & (dx > -45.0)
    img[arc_mask] = blk

    # Arrowhead diamond pointing right
    diamond = (
        (xx >= 575)
        & (xx <= 810)
        & (np.abs(yy - 470) <= (810 - xx) * 0.56)
        & ((xx - 575) >= np.abs(yy - 470) * 0.12)
    )
    img[diamond] = blk
    draw_text_np(img, "D", 614, 420, 15.0, 14.5, yel, italic=0.15, bold=True)

    # Diagonal racing slash stripe below the D logo sweeping up toward rear scoop
    slash = (
        ((xx - 505) * 0.85 + (yy - 825) * 0.62 >= -38)
        & ((xx - 505) * 0.85 + (yy - 825) * 0.62 <= 38)
        & (xx >= 495)
        & (xx <= 945)
        & (yy >= 440)
        & (yy <= 885)
    )
    img[slash] = blk

    return create_bpy_image_from_numpy("Decal_Door_17", np.flipud(img), colorspace="sRGB")


def generate_text_decal_image(
    name,
    text,
    fg_rgba,
    bg_rgba=(0.0, 0.0, 0.0, 0.0),
    width=1024,
    height=256,
    italic=0.22,
    border_rgba=None,
):
    img = np.zeros((height, width, 4), dtype=np.float32)
    img[:, :] = np.array(bg_rgba, dtype=np.float32)
    if border_rgba is not None:
        b = 14
        draw_rect_np(img, 0, 0, width, b, border_rgba)
        draw_rect_np(img, 0, height - b, width, height, border_rgba)
        draw_rect_np(img, 0, 0, b, height, border_rgba)
        draw_rect_np(img, width - b, 0, width, height, border_rgba)

    n_chars = max(1, len(text))
    total_units = n_chars * 6.0 - 1.0
    scale_x = (width * 0.82) / total_units
    scale_y = (height * 0.62) / 7.0
    x0 = (width - total_units * scale_x) * 0.5 - scale_y * italic * 2.5
    y0 = (height - 7.0 * scale_y) * 0.5
    draw_text_np(
        img, text, x0, y0, scale_x, scale_y, fg_rgba, italic=italic, bold=True, spacing=1.0
    )
    return create_bpy_image_from_numpy(name, np.flipud(img), colorspace="sRGB")


def generate_license_plate_image():
    """Crisp white EU-style front racing plate matching reference aesthetic."""
    w, h = 1024, 256
    img = np.ones((h, w, 4), dtype=np.float32)
    img[:, :, 0:3] = 0.94
    blk = (0.04, 0.04, 0.04, 1.0)
    blue = (0.08, 0.22, 0.62, 1.0)
    yel = (0.95, 0.82, 0.15, 1.0)

    draw_rect_np(img, 0, 0, w, 12, blk)
    draw_rect_np(img, 0, h - 12, w, h, blk)
    draw_rect_np(img, 0, 0, 12, h, blk)
    draw_rect_np(img, w - 12, 0, w, h, blk)
    draw_rect_np(img, 12, 12, 118, h - 12, blue)
    draw_text_np(
        img, "D", 44, 148, 7.5, 9.5, (0.96, 0.96, 0.96, 1.0), italic=0.0, bold=True
    )
    for k in range(8):
        ang = k * math.pi * 0.25
        sx = int(65 + 24 * math.cos(ang))
        sy = int(78 + 24 * math.sin(ang))
        draw_rect_np(img, sx - 3, sy - 3, sx + 3, sy + 3, yel)
    draw_text_np(
        img, "GT3-R #17", 155, 56, 15.2, 20.5, blk, italic=0.05, bold=True, spacing=1.0
    )
    return create_bpy_image_from_numpy(
        "Decal_Front_Plate", np.flipud(img), colorspace="sRGB"
    )


def generate_tire_sidewall_image():
    """
    1024x1024 RGBA tire sidewall texture with crisp curved yellow DUNLOP
    arc lettering at top and bottom plus racing accent arcs.
    """
    size = 1024
    img = np.zeros((size, size, 4), dtype=np.float32)
    img[:, :, 0:3] = 0.032
    img[:, :, 3] = 1.0

    strip_w, strip_h = 512, 96
    strip = np.zeros((strip_h, strip_w, 4), dtype=np.float32)
    draw_text_np(
        strip,
        "DUNLOP",
        38,
        12,
        11.8,
        10.2,
        (1.0, 1.0, 1.0, 1.0),
        italic=0.14,
        bold=True,
        spacing=1.1,
    )
    text_mask = strip[:, :, 0] > 0.5

    yy, xx = np.mgrid[0:size, 0:size]
    cx, cy = size * 0.5, size * 0.5
    dx = (xx - cx) / (size * 0.5)
    dy = (yy - cy) / (size * 0.5)
    r = np.sqrt(dx * dx + dy * dy)
    theta = np.arctan2(dy, dx)

    # Subtle sidewall molded concentric ribs
    rib = 0.005 * np.sin(r * 190.0)
    img[:, :, 0] += rib
    img[:, :, 1] += rib
    img[:, :, 2] += rib

    yel = np.array([0.84, 0.82, 0.12, 1.0], dtype=np.float32)
    r_inner, r_outer = 0.745, 0.905
    radial_band = (r >= r_inner) & (r <= r_outer)
    half_span = 0.68

    # Top arc (-pi/2) & bottom arc (+pi/2)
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
        hit = text_mask[iy, ix]
        ys, xs = np.where(in_arc)
        img[ys[hit], xs[hit]] = yel

    # Thin yellow racing accent arcs on left & right sides
    for side_ang in (0.0, math.pi):
        ang_diff = np.arctan2(np.sin(theta - side_ang), np.cos(theta - side_ang))
        stripe = (r >= 0.815) & (r <= 0.845) & (np.abs(ang_diff) <= 0.42)
        img[stripe] = yel

    return create_bpy_image_from_numpy(
        "Tire_Sidewall_Dunlop", np.flipud(img), colorspace="sRGB"
    )


def generate_brake_rotor_image():
    """
    1024x1024 cross-drilled and radially brushed steel brake rotor texture.
    """
    size = 1024
    yy, xx = np.mgrid[0:size, 0:size]
    cx, cy = size * 0.5, size * 0.5
    dx = (xx - cx) / (size * 0.5)
    dy = (yy - cy) / (size * 0.5)
    r = np.sqrt(dx * dx + dy * dy)

    img = np.zeros((size, size, 4), dtype=np.float32)
    grooves = 0.52 + 0.08 * np.sin(r * 420.0) + 0.04 * np.sin(r * 980.0 + 0.7)
    grooves = np.clip(grooves, 0.35, 0.72)
    img[:, :, 0] = grooves
    img[:, :, 1] = grooves * 0.99
    img[:, :, 2] = grooves * 0.97
    img[:, :, 3] = 1.0

    # Inner rotor hat dark anodized aluminum
    hat = r < 0.46
    img[hat, 0:3] = 0.10

    # Cross-drilled ventilation holes arranged in 16 curved sweeps of 4 holes
    for i in range(16):
        base_a = i * (2.0 * math.pi / 16.0)
        for j, hr in enumerate((0.55, 0.66, 0.77, 0.88)):
            a = base_a + j * 0.075
            hx = hr * math.cos(a)
            hy = hr * math.sin(a)
            d2 = (dx - hx) ** 2 + (dy - hy) ** 2
            hole = d2 < (0.017 ** 2)
            img[hole, 0:3] = 0.02

    return create_bpy_image_from_numpy(
        "Brake_Rotor_Drilled", np.flipud(img), colorspace="sRGB"
    )


def generate_body_livery_top_image():
    """
    2048x2048 sRGB livery map for the Porsche 911 GT3 R:
    Acid lime-yellow (#C8C828) with bold twin gloss-black hood & roof racing stripes,
    black carbon roof cap, and sweeping black rear haunch graphics.
    Object-space UV mapping: U = (X + 1.15) / 2.30, V = (Y + 2.35) / 4.70.
    """
    res = 2048
    img = np.zeros((res, res, 4), dtype=np.float32)
    yel = np.array([200.0 / 255.0, 200.0 / 255.0, 40.0 / 255.0, 1.0], dtype=np.float32)
    blk = np.array([0.032, 0.034, 0.036, 1.0], dtype=np.float32)
    img[:, :] = yel

    vv, uu = np.mgrid[0:res, 0:res]
    x = (uu / float(res - 1)) * 2.30 - 1.15
    y = (vv / float(res - 1)) * 4.70 - 2.35
    ax = np.abs(x)

    # 1. Twin bold gloss-black racing stripes from nose over hood & roof
    t_nose = np.clip((2.25 - y) / 1.85, 0.0, 1.0)
    inner_edge = 0.095 + 0.055 * t_nose
    outer_edge = 0.285 + 0.145 * t_nose
    twin_stripes = (ax >= inner_edge) & (ax <= outer_edge) & (y >= -2.10) & (y <= 2.15)
    img[twin_stripes] = blk

    # Thin accent pinstripe flanking the twin hood stripes
    pinstripe = (
        (ax >= outer_edge + 0.025)
        & (ax <= outer_edge + 0.048)
        & (y >= 0.45)
        & (y <= 2.08)
    )
    img[pinstripe] = blk

    # 2. Dark gloss-black roof cap
    roof_cap = (y >= -1.05) & (y <= 0.48) & (ax <= 0.62)
    img[roof_cap] = blk

    # 3. Sweeping black rear haunch & flank graphic
    rear_sweep_y = -0.62 - 0.55 * np.clip((0.95 - ax) / 0.50, 0.0, 1.0)
    rear_haunch_blk = (y <= rear_sweep_y) & (ax >= 0.44)
    img[rear_haunch_blk] = blk

    # 4. Black front chin & rear fascia transitions
    img[y >= 2.16] = blk
    img[y <= -2.06] = blk

    return create_bpy_image_from_numpy("Livery_Body_Top_2048", img, colorspace="sRGB")


# =============================================================================
# 4. MATERIALS LIBRARY (CYCLES + PRINCIPLED BSDF)
# =============================================================================


def build_materials():
    mats = {}

    tex_body_top = generate_body_livery_top_image()
    tex_door_17 = generate_door_decal_image()
    tex_dunlop_blk = generate_text_decal_image(
        "Decal_Dunlop_Black", "DUNLOP", (0.03, 0.03, 0.03, 1.0), italic=0.20
    )
    tex_gt_blk = generate_text_decal_image(
        "Decal_GT_Black", "GRAN TURISMO", (0.04, 0.04, 0.04, 1.0), italic=0.18
    )
    tex_sunstrip = generate_text_decal_image(
        "Decal_Sunstrip",
        "GRAN TURISMO",
        (0.784, 0.784, 0.157, 1.0),
        bg_rgba=(0.03, 0.03, 0.03, 1.0),
        italic=0.18,
    )
    tex_plate = generate_license_plate_image()
    tex_sidewall = generate_tire_sidewall_image()
    tex_rotor = generate_brake_rotor_image()

    # 1. Main Body Livery Paint (Acid Lime-Yellow #C8C828 + Gloss Black Stripes + Clearcoat)
    m_body = bpy.data.materials.new("Mat_Body_Livery")
    if hasattr(m_body, "use_nodes"):
        m_body.use_nodes = True
    nt = m_body.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    sep_xyz = nt.nodes.new("ShaderNodeSeparateXYZ")
    map_u = nt.nodes.new("ShaderNodeMapRange")
    map_u.inputs["From Min"].default_value = -1.15
    map_u.inputs["From Max"].default_value = 1.15
    map_u.inputs["To Min"].default_value = 0.0
    map_u.inputs["To Max"].default_value = 1.0
    map_v = nt.nodes.new("ShaderNodeMapRange")
    map_v.inputs["From Min"].default_value = -2.35
    map_v.inputs["From Max"].default_value = 2.35
    map_v.inputs["To Min"].default_value = 0.0
    map_v.inputs["To Max"].default_value = 1.0
    comb = nt.nodes.new("ShaderNodeCombineXYZ")
    img_node = nt.nodes.new("ShaderNodeTexImage")
    img_node.image = tex_body_top
    img_node.extension = "EXTEND"

    set_bsdf_input(bsdf, "Metallic", 0.28)
    set_bsdf_input(bsdf, "Roughness", 0.16)
    set_bsdf_input(bsdf, "Specular IOR Level", 0.62)
    set_bsdf_input(bsdf, "Coat Weight", 1.0)
    set_bsdf_input(bsdf, "Coat Roughness", 0.035)
    set_bsdf_input(bsdf, "Coat IOR", 1.56)

    nt.links.new(tex_coord.outputs["Object"], sep_xyz.inputs["Vector"])
    nt.links.new(sep_xyz.outputs["X"], map_u.inputs["Value"])
    nt.links.new(sep_xyz.outputs["Y"], map_v.inputs["Value"])
    nt.links.new(map_u.outputs["Result"], comb.inputs["X"])
    nt.links.new(map_v.outputs["Result"], comb.inputs["Y"])
    nt.links.new(comb.outputs["Vector"], img_node.inputs["Vector"])
    nt.links.new(img_node.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    mats["body_livery"] = m_body

    # 2. Pure Acid Lime-Yellow Metallic Clearcoat (mirrors, wing mainplane)
    m_yel = bpy.data.materials.new("Mat_Lime_Yellow")
    if hasattr(m_yel, "use_nodes"):
        m_yel.use_nodes = True
    bsdf = m_yel.node_tree.nodes["Principled BSDF"]
    set_bsdf_input(bsdf, "Base Color", hex_to_linear_rgba("#C8C828"))
    set_bsdf_input(bsdf, "Metallic", 0.28)
    set_bsdf_input(bsdf, "Roughness", 0.16)
    set_bsdf_input(bsdf, "Coat Weight", 1.0)
    set_bsdf_input(bsdf, "Coat Roughness", 0.035)
    mats["lime_yellow"] = m_yel

    # 3. Procedural Satin/Matte Woven Carbon Fiber
    m_carbon = bpy.data.materials.new("Mat_Carbon_Fiber")
    if hasattr(m_carbon, "use_nodes"):
        m_carbon.use_nodes = True
    nt = m_carbon.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (180.0, 180.0, 180.0)
    chk = nt.nodes.new("ShaderNodeTexChecker")
    chk.inputs["Scale"].default_value = 1.0
    chk.inputs["Color1"].default_value = (0.016, 0.017, 0.019, 1.0)
    chk.inputs["Color2"].default_value = (0.036, 0.038, 0.042, 1.0)
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.08
    bump.inputs["Distance"].default_value = 0.002

    set_bsdf_input(bsdf, "Metallic", 0.15)
    set_bsdf_input(bsdf, "Roughness", 0.28)
    set_bsdf_input(bsdf, "Coat Weight", 0.35)
    set_bsdf_input(bsdf, "Coat Roughness", 0.16)

    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
    nt.links.new(mp.outputs["Vector"], chk.inputs["Vector"])
    nt.links.new(chk.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(chk.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    mats["carbon"] = m_carbon

    # 4. Gloss Piano Black Trim
    m_gblk = bpy.data.materials.new("Mat_Gloss_Black")
    if hasattr(m_gblk, "use_nodes"):
        m_gblk.use_nodes = True
    bsdf = m_gblk.node_tree.nodes["Principled BSDF"]
    set_bsdf_input(bsdf, "Base Color", (0.015, 0.016, 0.018, 1.0))
    set_bsdf_input(bsdf, "Roughness", 0.12)
    set_bsdf_input(bsdf, "Coat Weight", 0.85)
    set_bsdf_input(bsdf, "Coat Roughness", 0.04)
    mats["gloss_black"] = m_gblk

    # 5. Deep Matte Black (cavities, radiator mesh, intakes)
    m_mblk = bpy.data.materials.new("Mat_Matte_Black")
    if hasattr(m_mblk, "use_nodes"):
        m_mblk.use_nodes = True
    bsdf = m_mblk.node_tree.nodes["Principled BSDF"]
    set_bsdf_input(bsdf, "Base Color", (0.012, 0.012, 0.014, 1.0))
    set_bsdf_input(bsdf, "Roughness", 0.78)
    set_bsdf_input(bsdf, "Specular IOR Level", 0.20)
    mats["matte_black"] = m_mblk

    # 6. Tinted Cockpit Glazing (clear enough to reveal roll cage, seat & steering wheel)
    m_glass = bpy.data.materials.new("Mat_Tinted_Glass")
    if hasattr(m_glass, "use_nodes"):
        m_glass.use_nodes = True
    bsdf = m_glass.node_tree.nodes["Principled BSDF"]
    set_bsdf_input(bsdf, "Base Color", (0.28, 0.31, 0.34, 1.0))
    set_bsdf_input(bsdf, "Roughness", 0.025)
    set_bsdf_input(bsdf, "IOR", 1.52)
    set_bsdf_input(bsdf, "Transmission Weight", 0.76)
    set_bsdf_input(bsdf, "Alpha", 0.45)
    set_bsdf_input(bsdf, "Coat Weight", 0.85)
    set_bsdf_input(bsdf, "Coat Roughness", 0.02)
    mats["tinted_glass"] = m_glass

    # 7. Clear Headlight Protective Polycarbonate Lens
    m_hglass = bpy.data.materials.new("Mat_Headlight_Glass")
    if hasattr(m_hglass, "use_nodes"):
        m_hglass.use_nodes = True
    bsdf = m_hglass.node_tree.nodes["Principled BSDF"]
    set_bsdf_input(bsdf, "Base Color", (0.94, 0.96, 1.0, 1.0))
    set_bsdf_input(bsdf, "Roughness", 0.015)
    set_bsdf_input(bsdf, "IOR", 1.50)
    set_bsdf_input(bsdf, "Transmission Weight", 0.94)
    set_bsdf_input(bsdf, "Alpha", 0.20)
    set_bsdf_input(bsdf, "Coat Weight", 1.0)
    set_bsdf_input(bsdf, "Coat Roughness", 0.015)
    mats["headlight_glass"] = m_hglass

    # 8. Chrome Projector Metal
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
    set_bsdf_input(bsdf, "Base Color", (0.95, 0.98, 1.0, 1.0))
    set_bsdf_input(bsdf, "Emission Color", (0.92, 0.97, 1.0, 1.0))
    set_bsdf_input(bsdf, "Emission Strength", 8.5)
    mats["led_drl"] = m_drl

    # 10. LED Rear Taillight Bar Red Emissive
    m_tail = bpy.data.materials.new("Mat_LED_Taillight")
    if hasattr(m_tail, "use_nodes"):
        m_tail.use_nodes = True
    bsdf = m_tail.node_tree.nodes["Principled BSDF"]
    set_bsdf_input(bsdf, "Base Color", (0.85, 0.02, 0.02, 1.0))
    set_bsdf_input(bsdf, "Roughness", 0.12)
    set_bsdf_input(bsdf, "Emission Color", (1.0, 0.03, 0.02, 1.0))
    set_bsdf_input(bsdf, "Emission Strength", 11.0)
    mats["led_taillight"] = m_tail

    # 11. Satin Dark Gunmetal Alloy Rim
    m_rim = bpy.data.materials.new("Mat_Rim_Satin_Dark")
    if hasattr(m_rim, "use_nodes"):
        m_rim.use_nodes = True
    bsdf = m_rim.node_tree.nodes["Principled BSDF"]
    set_bsdf_input(bsdf, "Base Color", (0.048, 0.050, 0.056, 1.0))
    set_bsdf_input(bsdf, "Metallic", 0.85)
    set_bsdf_input(bsdf, "Roughness", 0.24)
    set_bsdf_input(bsdf, "Coat Weight", 0.25)
    mats["rim_dark"] = m_rim

    # 12. Anodized Red Center-Lock Nut
    m_cl_red = bpy.data.materials.new("Mat_CenterLock_Red")
    if hasattr(m_cl_red, "use_nodes"):
        m_cl_red.use_nodes = True
    bsdf = m_cl_red.node_tree.nodes["Principled BSDF"]
    set_bsdf_input(bsdf, "Base Color", (0.62, 0.04, 0.04, 1.0))
    set_bsdf_input(bsdf, "Metallic", 0.92)
    set_bsdf_input(bsdf, "Roughness", 0.22)
    mats["centerlock_red"] = m_cl_red

    # 13. Brake Caliper Dark Anthracite
    m_caliper = bpy.data.materials.new("Mat_Brake_Caliper")
    if hasattr(m_caliper, "use_nodes"):
        m_caliper.use_nodes = True
    bsdf = m_caliper.node_tree.nodes["Principled BSDF"]
    set_bsdf_input(bsdf, "Base Color", (0.14, 0.15, 0.17, 1.0))
    set_bsdf_input(bsdf, "Metallic", 0.72)
    set_bsdf_input(bsdf, "Roughness", 0.28)
    mats["caliper"] = m_caliper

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
    set_bsdf_input(bsdf, "Metallic", 0.94)
    set_bsdf_input(bsdf, "Roughness", 0.28)
    nt.links.new(img_r.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    mats["brake_rotor"] = m_rotor

    # 15. Tire Rubber Tread
    m_rubber = bpy.data.materials.new("Mat_Tire_Rubber")
    if hasattr(m_rubber, "use_nodes"):
        m_rubber.use_nodes = True
    bsdf = m_rubber.node_tree.nodes["Principled BSDF"]
    set_bsdf_input(bsdf, "Base Color", (0.025, 0.026, 0.028, 1.0))
    set_bsdf_input(bsdf, "Roughness", 0.62)
    set_bsdf_input(bsdf, "Specular IOR Level", 0.35)
    mats["tire_rubber"] = m_rubber

    # 16. Tire Sidewall with Yellow DUNLOP Arc Lettering
    m_sidewall = bpy.data.materials.new("Mat_Tire_Sidewall")
    if hasattr(m_sidewall, "use_nodes"):
        m_sidewall.use_nodes = True
    nt = m_sidewall.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    img_s = nt.nodes.new("ShaderNodeTexImage")
    img_s.image = tex_sidewall
    set_bsdf_input(bsdf, "Roughness", 0.56)
    set_bsdf_input(bsdf, "Specular IOR Level", 0.35)
    nt.links.new(img_s.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    mats["tire_sidewall"] = m_sidewall

    # 17. Titanium Exhaust Tips
    m_ti = bpy.data.materials.new("Mat_Titanium_Exhaust")
    if hasattr(m_ti, "use_nodes"):
        m_ti.use_nodes = True
    bsdf = m_ti.node_tree.nodes["Principled BSDF"]
    set_bsdf_input(bsdf, "Base Color", (0.58, 0.54, 0.50, 1.0))
    set_bsdf_input(bsdf, "Metallic", 0.96)
    set_bsdf_input(bsdf, "Roughness", 0.22)
    mats["titanium"] = m_ti

    # 18. Interior Alcantara & Tubular Roll Cage Steel
    m_alcantara = bpy.data.materials.new("Mat_Interior_Alcantara")
    if hasattr(m_alcantara, "use_nodes"):
        m_alcantara.use_nodes = True
    bsdf = m_alcantara.node_tree.nodes["Principled BSDF"]
    set_bsdf_input(bsdf, "Base Color", (0.045, 0.048, 0.052, 1.0))
    set_bsdf_input(bsdf, "Roughness", 0.88)
    mats["alcantara"] = m_alcantara

    m_cage = bpy.data.materials.new("Mat_Roll_Cage")
    if hasattr(m_cage, "use_nodes"):
        m_cage.use_nodes = True
    bsdf = m_cage.node_tree.nodes["Principled BSDF"]
    set_bsdf_input(bsdf, "Base Color", (0.14, 0.15, 0.16, 1.0))
    set_bsdf_input(bsdf, "Metallic", 0.78)
    set_bsdf_input(bsdf, "Roughness", 0.32)
    mats["roll_cage"] = m_cage

    def make_decal_mat(name, image, roughness=0.14, coat=0.85):
        m = bpy.data.materials.new(name)
        if hasattr(m, "use_nodes"):
            m.use_nodes = True
        nt = m.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        im = nt.nodes.new("ShaderNodeTexImage")
        im.image = image
        im.extension = "CLIP"
        set_bsdf_input(bsdf, "Roughness", roughness)
        set_bsdf_input(bsdf, "Coat Weight", coat)
        set_bsdf_input(bsdf, "Coat Roughness", 0.04)
        nt.links.new(im.outputs["Color"], bsdf.inputs["Base Color"])
        nt.links.new(im.outputs["Alpha"], bsdf.inputs["Alpha"])
        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
        return m

    mats["decal_door"] = make_decal_mat("Mat_Decal_Door_17", tex_door_17)
    mats["decal_dunlop"] = make_decal_mat("Mat_Decal_Dunlop", tex_dunlop_blk)
    mats["decal_gt"] = make_decal_mat("Mat_Decal_GT", tex_gt_blk)
    mats["decal_sunstrip"] = make_decal_mat(
        "Mat_Decal_Sunstrip", tex_sunstrip, roughness=0.06, coat=1.0
    )
    mats["decal_plate"] = make_decal_mat(
        "Mat_Decal_Plate", tex_plate, roughness=0.22, coat=0.4
    )

    # 19. Seamless Neutral Studio Cyclorama Sweep (#F2F2F2)
    m_studio = bpy.data.materials.new("Mat_Studio_Sweep")
    if hasattr(m_studio, "use_nodes"):
        m_studio.use_nodes = True
    bsdf = m_studio.node_tree.nodes["Principled BSDF"]
    set_bsdf_input(bsdf, "Base Color", hex_to_linear_rgba("#F2F2F2"))
    set_bsdf_input(bsdf, "Roughness", 0.68)
    set_bsdf_input(bsdf, "Specular IOR Level", 0.28)
    mats["studio_sweep"] = m_studio

    return mats


# =============================================================================
# 5. PARAMETRIC SCULPTED LOFTED BODYWORK (24 STATIONS, 911 GT3 R SILHOUETTE)
# =============================================================================


def arch_cutout_z(y, y_axle, r_tire):
    """Return exact wheel-arch circular lip height at station y, or None if outside arch."""
    r_cut = r_tire + ARCH_CLEARANCE
    dy = abs(y - y_axle)
    if dy >= r_cut:
        return None
    return r_tire + math.sqrt(max(0.0, r_cut * r_cut - dy * dy))


def body_station_profile(y):
    """
    Compute 11 right-side (+X) cross-section points (x, z) from bottom centerline
    up around the rocker/wheel-arch/fender/haunch to the top centerline at station y.
    """

    def smoothstep(edge0, edge1, val):
        t = max(0.0, min(1.0, (val - edge0) / (edge1 - edge0)))
        return t * t * (3.0 - 2.0 * t)

    # Half-width along length (front widebody flare, door waist pinch, wide rear haunches)
    nose_taper = 1.0 - 0.30 * (smoothstep(1.55, 2.24, y) ** 1.4)
    rear_taper = 1.0 - 0.14 * (smoothstep(-1.60, -2.22, y) ** 1.5)
    front_flare = 0.065 * math.exp(-((y - Y_FRONT_AXLE) / 0.50) ** 2)
    rear_flare = 0.105 * math.exp(-((y - Y_REAR_AXLE) / 0.62) ** 2)
    waist_pinch = -0.040 * math.exp(-((y - 0.15) / 0.58) ** 2)

    half_w = (0.935 + front_flare + rear_flare + waist_pinch) * nose_taper * rear_taper
    half_w = max(0.62, min(1.015, half_w))

    # Floor / rocker bottom height
    z_floor = 0.092
    if y > 1.85:
        z_floor = 0.092 + 0.045 * smoothstep(1.85, 2.24, y)
    elif y < -1.75:
        z_floor = 0.092 + 0.115 * smoothstep(-1.75, -2.22, y)

    # Beltline / Fender crest height
    if y >= 0.68:
        t = smoothstep(0.68, 2.24, y)
        z_fender_crest = 0.80 - 0.44 * (t ** 1.25)
        z_fender_crest += 0.055 * math.exp(-((y - 1.42) / 0.42) ** 2)
    elif y >= -0.60:
        t = (0.68 - y) / 1.28
        z_fender_crest = 0.80 + 0.075 * t
    else:
        t = smoothstep(-0.60, -2.22, y)
        z_fender_crest = (
            0.875 + 0.045 * math.sin(t * math.pi * 0.65) - 0.085 * (t ** 1.6)
        )

    # Centerline top height (dipped hood valley between raised frog-eye fenders)
    if y >= 0.68:
        t = smoothstep(0.68, 2.24, y)
        z_center_top = 0.77 - 0.46 * (t ** 1.18)
        duct_w = math.exp(-((y - 1.18) / 0.24) ** 2)
        z_duct_dip = -0.055 * duct_w
    elif y >= -0.58:
        z_center_top = 0.78
        z_duct_dip = 0.0
    else:
        t = smoothstep(-0.58, -2.22, y)
        z_center_top = 0.90 - 0.11 * (t ** 1.3)
        z_duct_dip = 0.0

    # Wheel arch cutouts with guaranteed clearance
    z_fa = arch_cutout_z(y, Y_FRONT_AXLE, R_TIRE_FRONT)
    z_ra = arch_cutout_z(y, Y_REAR_AXLE, R_TIRE_REAR)
    z_arch = z_fa if z_fa is not None else z_ra

    # Inner wheel-well tub stays strictly inside inner tire face (X = 0.6625 m)
    x_tub = 0.54 if z_arch is not None else half_w * 0.82

    if z_arch is not None:
        z_lip = min(z_fender_crest - 0.045, max(z_floor + 0.04, z_arch))
        x_lip = half_w + 0.018
        z_mid_side = z_lip + (z_fender_crest - z_lip) * 0.48
        x_mid_side = half_w + 0.010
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
    z_fender_top = z_fender_crest + (0.018 if y > 0.72 else 0.012)

    x_inner_hood = half_w * 0.44
    if y >= 0.68:
        z_inner_hood = z_center_top + 0.020 + z_duct_dip
    elif y >= -0.58:
        x_inner_hood = half_w * 0.74
        z_inner_hood = z_fender_crest + 0.015
    else:
        z_inner_hood = z_center_top + 0.025

    x_mid_hood = half_w * 0.22
    if y >= 0.68:
        z_mid_hood = z_center_top + 0.012 + z_duct_dip * 0.85
    elif y >= -0.58:
        x_mid_hood = half_w * 0.68
        z_mid_hood = z_fender_crest - 0.045
    else:
        z_mid_hood = z_center_top + 0.012

    if -0.52 < y < 0.58:
        x_c1, z_c1 = half_w * 0.66, z_fender_crest - 0.02
        x_c2, z_c2 = half_w * 0.58, 0.32
        x_c3, z_c3 = 0.0, 0.26
    else:
        x_c1, z_c1 = x_inner_hood, z_inner_hood
        x_c2, z_c2 = x_mid_hood, z_mid_hood
        x_c3, z_c3 = 0.0, z_center_top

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
        (x_c3, z_c3),
    ]


def sample_outer_flank_x(y, z):
    """Interpolate the outer +X body flank coordinate at any (y, z) for tight decal conformation."""
    prof = body_station_profile(y)
    # Outer flank runs along profile indices 4 (lip), 5 (mid_side), 6 (shoulder)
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
    """Build the sculpted 24-station lofted GT3 body monocoque."""
    y_stations = [
        2.24, 2.15, 2.02, 1.86, 1.68,
        1.54, 1.40, 1.26, 1.12, 0.96, 0.82,
        0.66, 0.42, 0.12, -0.20, -0.52,
        -0.76, -0.96, -1.19, -1.42, -1.62,
        -1.84, -2.06, -2.22,
    ]

    bm = bmesh.new()
    rings = []
    for y in y_stations:
        prof = body_station_profile(y)
        ring = [bm.verts.new((px, y, pz)) for (px, pz) in prof]
        rings.append(ring)

    n_pts = len(rings[0])
    for i in range(len(rings) - 1):
        r0, r1 = rings[i], rings[i + 1]
        for j in range(n_pts - 1):
            bm.faces.new((r0[j], r0[j + 1], r1[j + 1], r1[j]))

    # Cap front nose & rear tail cleanly
    front_ring = rings[0]
    rear_ring = rings[-1]
    nose_c = bm.verts.new((0.0, 2.265, 0.23))
    for j in range(len(front_ring) - 1):
        bm.faces.new((front_ring[j], nose_c, front_ring[j + 1]))

    rear_c = bm.verts.new((0.0, -2.245, 0.52))
    for j in range(len(rear_ring) - 1):
        bm.faces.new((rear_ring[j + 1], rear_c, rear_ring[j]))

    return finalize_bmesh(
        bm,
        "GT3_Body_MainShell",
        col,
        mat=mats["body_livery"],
        smooth=True,
        mirror_x=True,
        subsurf=2,
    )


def build_roof_and_greenhouse(col, mats):
    """
    Build the iconic 911 teardrop fastback roofline, curved A/B/C pillars,
    and semi-transparent tinted curved glazing (windshield, side windows, rear glass).
    """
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

    roof_rings = []
    for (y, xo, zo, zc, th) in roof_stations:
        pts = [
            (0.0, y, zc),
            (xo * 0.52, y, zc - (zc - zo) * 0.28),
            (xo, y, zo),
            (xo - 0.015, y, zo - th),
            (xo * 0.52, y, zc - (zc - zo) * 0.28 - th),
            (0.0, y, zc - th),
        ]
        roof_rings.append([bm_roof.verts.new(p) for p in pts])

    for i in range(len(roof_rings) - 1):
        r0, r1 = roof_rings[i], roof_rings[i + 1]
        for j in range(len(r0) - 1):
            bm_roof.faces.new((r0[j], r1[j], r1[j + 1], r0[j + 1]))

    bm_roof.faces.new((roof_rings[0][0], roof_rings[0][1], roof_rings[0][4], roof_rings[0][5]))
    bm_roof.faces.new((roof_rings[0][1], roof_rings[0][2], roof_rings[0][3], roof_rings[0][4]))
    bm_roof.faces.new((roof_rings[-1][5], roof_rings[-1][4], roof_rings[-1][1], roof_rings[-1][0]))
    bm_roof.faces.new((roof_rings[-1][4], roof_rings[-1][3], roof_rings[-1][2], roof_rings[-1][1]))

    finalize_bmesh(
        bm_roof,
        "GT3_Roof_Canopy",
        col,
        mat=mats["body_livery"],
        smooth=True,
        mirror_x=True,
        subsurf=2,
    )

    def add_tube_path(bm, path_pts, rx=0.026, rz=0.024, segs=8):
        rings = []
        for idx, p in enumerate(path_pts):
            pv = Vector(p)
            if idx == 0:
                tang = (Vector(path_pts[1]) - pv).normalized()
            elif idx == len(path_pts) - 1:
                tang = (pv - Vector(path_pts[idx - 1])).normalized()
            else:
                tang = (Vector(path_pts[idx + 1]) - Vector(path_pts[idx - 1])).normalized()
            up_ref = Vector((0.0, 0.0, 1.0))
            if abs(tang.dot(up_ref)) > 0.92:
                up_ref = Vector((0.0, 1.0, 0.0))
            side = tang.cross(up_ref).normalized()
            up = side.cross(tang).normalized()
            ring = []
            for k in range(segs):
                a = 2.0 * math.pi * k / segs
                v = pv + side * (math.cos(a) * rx) + up * (math.sin(a) * rz)
                ring.append(bm.verts.new(v))
            rings.append(ring)
        for i in range(len(rings) - 1):
            for k in range(segs):
                kn = (k + 1) % segs
                bm.faces.new((rings[i][k], rings[i][kn], rings[i + 1][kn], rings[i + 1][k]))

    bm_pil = bmesh.new()
    add_tube_path(
        bm_pil,
        [
            (0.735, 0.80, 0.785),
            (0.685, 0.65, 0.935),
            (0.625, 0.50, 1.075),
            (0.555, 0.34, 1.195),
        ],
        rx=0.028,
        rz=0.022,
    )
    add_tube_path(
        bm_pil,
        [
            (0.740, -0.30, 0.825),
            (0.665, -0.32, 1.040),
            (0.578, -0.34, 1.235),
        ],
        rx=0.024,
        rz=0.018,
    )
    add_tube_path(
        bm_pil,
        [
            (0.560, -0.78, 1.155),
            (0.640, -1.06, 1.045),
            (0.715, -1.38, 0.945),
            (0.745, -1.72, 0.870),
        ],
        rx=0.042,
        rz=0.026,
    )
    finalize_bmesh(
        bm_pil,
        "GT3_Pillars_Trim",
        col,
        mat=mats["gloss_black"],
        smooth=True,
        mirror_x=True,
        subsurf=1,
    )

    # Wrap-around curved windshield glass
    bm_ws = bmesh.new()
    ws_rows, ws_cols = 6, 8
    grid = []
    for r in range(ws_rows):
        tv = r / float(ws_rows - 1)
        y_base = 0.83 * (1.0 - tv) + 0.36 * tv
        z_base = 0.775 * (1.0 - tv) + 1.210 * tv
        x_max = 0.725 * (1.0 - tv) + 0.555 * tv
        row = []
        for c in range(ws_cols):
            tu = c / float(ws_cols - 1)
            x = x_max * tu
            y = y_base - 0.115 * (tu ** 2.1)
            z = z_base - 0.025 * (tu ** 2.0)
            row.append(bm_ws.verts.new((x, y, z)))
        grid.append(row)
    for r in range(ws_rows - 1):
        for c in range(ws_cols - 1):
            bm_ws.faces.new((grid[r][c], grid[r][c + 1], grid[r + 1][c + 1], grid[r + 1][c]))
    finalize_bmesh(
        bm_ws,
        "GT3_Windshield_Glass",
        col,
        mat=mats["tinted_glass"],
        smooth=True,
        mirror_x=True,
        subsurf=1,
    )

    # Side door & rear quarter windows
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
    sw_cols = []
    for (y, xb, zb, xt, zt) in sw_stations:
        xm = (xb + xt) * 0.5 + 0.028
        zm = (zb + zt) * 0.5 + 0.012
        sw_cols.append([
            bm_sw.verts.new((xb, y, zb)),
            bm_sw.verts.new((xm, y, zm)),
            bm_sw.verts.new((xt, y, zt)),
        ])
    for i in range(len(sw_cols) - 1):
        for j in range(2):
            bm_sw.faces.new((sw_cols[i][j], sw_cols[i + 1][j], sw_cols[i + 1][j + 1], sw_cols[i][j + 1]))
    finalize_bmesh(
        bm_sw,
        "GT3_Side_Windows",
        col,
        mat=mats["tinted_glass"],
        smooth=True,
        mirror_x=True,
        subsurf=1,
    )

    # Fastback rear window glass
    bm_rw = bmesh.new()
    rw_rows, rw_cols = 5, 6
    rgrid = []
    for r in range(rw_rows):
        tv = r / float(rw_rows - 1)
        y_base = -0.68 * (1.0 - tv) + (-1.68) * tv
        z_base = 1.185 * (1.0 - tv) + 0.892 * tv
        x_max = 0.545 * (1.0 - tv) + 0.565 * tv
        row = []
        for c in range(rw_cols):
            tu = c / float(rw_cols - 1)
            x = x_max * tu
            y = y_base + 0.04 * (tu ** 2)
            z = z_base - 0.025 * (tu ** 2)
            row.append(bm_rw.verts.new((x, y, z)))
        rgrid.append(row)
    for r in range(rw_rows - 1):
        for c in range(rw_cols - 1):
            bm_rw.faces.new((rgrid[r][c], rgrid[r + 1][c], rgrid[r + 1][c + 1], rgrid[r][c + 1]))
    finalize_bmesh(
        bm_rw,
        "GT3_Rear_Window",
        col,
        mat=mats["tinted_glass"],
        smooth=True,
        mirror_x=True,
        subsurf=1,
    )


# =============================================================================
# 6. FRONT AERO, HOOD EXTRACTOR DUCTS, HEADLIGHTS, LOUVERS, CANARDS, SIDE PODS
# =============================================================================


def build_front_aero_and_hood_ducts(col, mats):
    """
    Front matte-carbon splitter (Z = 0.075 m), 3 vertical intake vanes, recessed dark
    radiator cavity, twin recessed hood air-extractor ducts, dual dive-plane canards,
    and front fender louvers.
    """
    # 1. Wide Matte-Carbon Front Splitter
    bm = bmesh.new()
    pts_outer = [
        (0.0, 2.310),
        (0.30, 2.300),
        (0.58, 2.260),
        (0.80, 2.165),
        (0.935, 1.985),
        (0.965, 1.720),
    ]
    pts_inner = [
        (0.0, 1.680),
        (0.28, 1.680),
        (0.52, 1.680),
        (0.72, 1.680),
        (0.82, 1.680),
        (0.85, 1.680),
    ]
    z_bot, z_top = 0.075, 0.112
    top_o = [bm.verts.new((x, y, z_top)) for (x, y) in pts_outer]
    bot_o = [bm.verts.new((x, y, z_bot)) for (x, y) in pts_outer]
    top_i = [bm.verts.new((x, y, z_top)) for (x, y) in pts_inner]
    bot_i = [bm.verts.new((x, y, z_bot)) for (x, y) in pts_inner]

    for i in range(len(pts_outer) - 1):
        bm.faces.new((top_o[i], top_o[i + 1], top_i[i + 1], top_i[i]))
        bm.faces.new((bot_i[i], bot_i[i + 1], bot_o[i + 1], bot_o[i]))
        bm.faces.new((bot_o[i], bot_o[i + 1], top_o[i + 1], top_o[i]))
    bm.faces.new((bot_o[-1], bot_i[-1], top_i[-1], top_o[-1]))
    finalize_bmesh(
        bm,
        "GT3_Front_Splitter",
        col,
        mat=mats["carbon"],
        smooth=False,
        mirror_x=True,
        subsurf=1,
    )

    # 2. Recessed Dark Radiator Intake Cavity & 3 Vertical Splitter Vanes
    bm_rad = bmesh.new()
    bmesh.ops.create_cube(
        bm_rad,
        size=1.0,
        matrix=Matrix.Translation((0.0, 2.09, 0.215))
        @ Matrix.Diagonal((1.42, 0.28, 0.19, 1.0)),
    )
    finalize_bmesh(
        bm_rad, "GT3_Front_Radiator_Cavity", col, mat=mats["matte_black"], smooth=False
    )

    bm_vanes = bmesh.new()
    for vx in (-0.36, 0.0, 0.36):
        bmesh.ops.create_cube(
            bm_vanes,
            size=1.0,
            matrix=Matrix.Translation((vx, 2.21, 0.195))
            @ Matrix.Diagonal((0.024, 0.19, 0.185, 1.0)),
        )
    for vz in (0.155, 0.205, 0.255):
        bmesh.ops.create_cube(
            bm_vanes,
            size=1.0,
            matrix=Matrix.Translation((0.0, 2.19, vz))
            @ Matrix.Diagonal((1.38, 0.04, 0.012, 1.0)),
        )
    finalize_bmesh(
        bm_vanes, "GT3_Front_Intake_Vanes", col, mat=mats["carbon"], smooth=False
    )

    # 3. Two Pairs of Curved Front Dive-Plane Canards
    bm_can = bmesh.new()
    for z_start, z_end, y_fwd, y_aft, out_w in [
        (0.195, 0.305, 2.15, 1.72, 0.078),
        (0.320, 0.445, 2.08, 1.66, 0.068),
    ]:
        steps = 6
        ring_top, ring_bot = [], []
        for s in range(steps):
            t = s / float(steps - 1)
            y = y_fwd * (1.0 - t) + y_aft * t
            z = z_start * (1.0 - t) + z_end * t + 0.018 * math.sin(t * math.pi)
            x_in = 0.77 + 0.185 * (t ** 0.72)
            x_out = x_in + out_w * math.sin(max(0.12, t) * math.pi * 0.85)
            ring_top.append((
                bm_can.verts.new((x_in, y, z + 0.008)),
                bm_can.verts.new((x_out, y, z + 0.012)),
            ))
            ring_bot.append((
                bm_can.verts.new((x_in, y, z - 0.006)),
                bm_can.verts.new((x_out, y, z - 0.004)),
            ))
        for s in range(steps - 1):
            bm_can.faces.new((ring_top[s][0], ring_top[s][1], ring_top[s + 1][1], ring_top[s + 1][0]))
            bm_can.faces.new((ring_bot[s][1], ring_bot[s][0], ring_bot[s + 1][0], ring_bot[s + 1][1]))
            bm_can.faces.new((ring_bot[s][1], ring_top[s][1], ring_top[s + 1][1], ring_bot[s + 1][1]))
    finalize_bmesh(
        bm_can,
        "GT3_Front_Canards",
        col,
        mat=mats["carbon"],
        smooth=True,
        mirror_x=True,
        subsurf=1,
    )

    # 4. Twin Sculpted Recessed Hood Air-Extractor Ducts
    bm_duct = bmesh.new()
    duct_y = [1.56, 1.38, 1.18, 0.96]
    duct_z_rim = [0.575, 0.635, 0.695, 0.745]
    duct_z_floor = [0.545, 0.565, 0.605, 0.695]
    r_in_top, r_in_bot, r_out_bot, r_out_top = [], [], [], []
    for k, y in enumerate(duct_y):
        x_in = 0.095 + 0.02 * k
        x_out = 0.345 + 0.03 * k
        r_in_top.append(bm_duct.verts.new((x_in, y, duct_z_rim[k])))
        r_in_bot.append(bm_duct.verts.new((x_in + 0.025, y, duct_z_floor[k])))
        r_out_bot.append(bm_duct.verts.new((x_out - 0.025, y, duct_z_floor[k])))
        r_out_top.append(bm_duct.verts.new((x_out, y, duct_z_rim[k] + 0.012)))
    for k in range(len(duct_y) - 1):
        bm_duct.faces.new((r_in_top[k], r_in_bot[k], r_in_bot[k + 1], r_in_top[k + 1]))
        bm_duct.faces.new((r_in_bot[k], r_out_bot[k], r_out_bot[k + 1], r_in_bot[k + 1]))
        bm_duct.faces.new((r_out_bot[k], r_out_top[k], r_out_top[k + 1], r_out_bot[k + 1]))
    bm_duct.faces.new((r_in_top[-1], r_out_top[-1], r_out_bot[-1], r_in_bot[-1]))
    finalize_bmesh(
        bm_duct,
        "GT3_Hood_Extractor_Ducts",
        col,
        mat=mats["carbon"],
        smooth=True,
        mirror_x=True,
        subsurf=1,
    )

    # 5. Front Fender Top Louver Vents (6 angled slats per side)
    bm_louv = bmesh.new()
    bmesh.ops.create_cube(
        bm_louv,
        size=1.0,
        matrix=(
            Matrix.Translation((0.775, 1.24, 0.722))
            @ Euler((math.radians(-11.0), math.radians(16.0), 0.0), "XYZ").to_matrix().to_4x4()
            @ Matrix.Diagonal((0.165, 0.34, 0.016, 1.0))
        ),
    )
    for k in range(6):
        ly = 1.37 - k * 0.052
        lz = 0.708 + k * 0.0085
        bmesh.ops.create_cube(
            bm_louv,
            size=1.0,
            matrix=(
                Matrix.Translation((0.780, ly, lz))
                @ Euler((math.radians(22.0), math.radians(16.0), 0.0), "XYZ").to_matrix().to_4x4()
                @ Matrix.Diagonal((0.155, 0.026, 0.008, 1.0))
            ),
        )
    finalize_bmesh(
        bm_louv,
        "GT3_Fender_Louvers",
        col,
        mat=mats["carbon"],
        smooth=False,
        mirror_x=True,
    )


def build_oval_frog_eye_headlights(col, mats):
    """
    Signature Porsche 911 oval frog-eye headlights nestled on the raised front fenders:
    dark housing, dual chrome projector barrels, 4-point LED DRLs, and clear glass cover.
    """
    hl_pos = Vector((0.715, 1.665, 0.565))
    hl_rot = (
        Euler((math.radians(31.0), math.radians(24.0), math.radians(-11.0)), "XYZ")
        .to_matrix()
        .to_4x4()
    )
    hl_mat = Matrix.Translation(hl_pos) @ hl_rot

    # 1. Dark recessed oval housing
    bm_h = bmesh.new()
    bmesh.ops.create_uvsphere(bm_h, u_segments=28, v_segments=16, radius=1.0)
    for v in bm_h.verts:
        v.co.x *= 0.115
        v.co.y *= 0.210
        v.co.z = v.co.z * 0.065 if v.co.z < 0 else v.co.z * 0.015
        v.co = hl_mat @ v.co
    finalize_bmesh(
        bm_h,
        "GT3_Headlight_Housing",
        col,
        mat=mats["gloss_black"],
        smooth=True,
        mirror_x=True,
    )

    # 2. Inner chrome projector barrels
    bm_p = bmesh.new()
    for py, pr in ((0.055, 0.042), (-0.055, 0.036)):
        m_local = (
            hl_mat
            @ Matrix.Translation((0.0, py, 0.012))
            @ Euler((math.radians(-62.0), 0.0, 0.0), "XYZ").to_matrix().to_4x4()
        )
        bmesh.ops.create_cone(
            bm_p,
            cap_ends=True,
            cap_tris=False,
            segments=20,
            radius1=pr,
            radius2=pr * 0.72,
            depth=0.055,
            matrix=m_local,
        )
    finalize_bmesh(
        bm_p,
        "GT3_Headlight_Projectors",
        col,
        mat=mats["chrome"],
        smooth=True,
        mirror_x=True,
    )

    # 3. 4-Point LED DRLs
    bm_drl = bmesh.new()
    for dx, dy in ((-0.048, 0.088), (0.048, 0.088), (-0.048, -0.025), (0.048, -0.025)):
        m_dot = (
            hl_mat
            @ Matrix.Translation((dx, dy, 0.028))
            @ Matrix.Diagonal((0.016, 0.024, 0.008, 1.0))
        )
        bmesh.ops.create_uvsphere(
            bm_drl, u_segments=12, v_segments=8, radius=1.0, matrix=m_dot
        )
    finalize_bmesh(
        bm_drl,
        "GT3_Headlight_DRL",
        col,
        mat=mats["led_drl"],
        smooth=True,
        mirror_x=True,
    )

    # 4. Clear curved polycarbonate dome cover
    bm_gl = bmesh.new()
    bmesh.ops.create_uvsphere(bm_gl, u_segments=28, v_segments=16, radius=1.0)
    to_del = [v for v in bm_gl.verts if v.co.z < -0.08]
    bmesh.ops.delete(bm_gl, geom=to_del, context="VERTS")
    for v in bm_gl.verts:
        v.co.x *= 0.118
        v.co.y *= 0.214
        v.co.z *= 0.058
        v.co = hl_mat @ v.co
    finalize_bmesh(
        bm_gl,
        "GT3_Headlight_Lens",
        col,
        mat=mats["headlight_glass"],
        smooth=True,
        mirror_x=True,
    )


def build_side_skirts_mirrors_and_intakes(col, mats):
    """
    Matte-carbon side skirts, aerodynamic GT3 wing mirrors on sculpted stalks,
    and recessed black side-pod brake intake scoops ahead of the rear haunches.
    """
    # 1. Matte-Carbon Side Skirts
    bm_sk = bmesh.new()
    sk_y = [0.86, 0.40, 0.0, -0.45, -0.78]
    sk_x_in = [0.76, 0.76, 0.76, 0.76, 0.78]
    sk_x_out = [0.955, 0.945, 0.945, 0.960, 0.985]
    rings = []
    for k in range(len(sk_y)):
        y = sk_y[k]
        xi, xo = sk_x_in[k], sk_x_out[k]
        z_b, z_t = 0.085, 0.132
        rings.append([
            bm_sk.verts.new((xi, y, z_b)),
            bm_sk.verts.new((xo, y, z_b)),
            bm_sk.verts.new((xo, y, z_t)),
            bm_sk.verts.new((xi, y, z_t)),
        ])
    for k in range(len(rings) - 1):
        for j in range(4):
            jn = (j + 1) % 4
            bm_sk.faces.new((rings[k][j], rings[k][jn], rings[k + 1][jn], rings[k + 1][j]))
    bm_sk.faces.new(rings[0][::-1])
    bm_sk.faces.new(rings[-1])
    finalize_bmesh(
        bm_sk,
        "GT3_Side_Skirts",
        col,
        mat=mats["carbon"],
        smooth=False,
        mirror_x=True,
        subsurf=1,
    )

    # 2. Aerodynamic GT3 Wing Mirrors
    bm_stalk = bmesh.new()
    bmesh.ops.create_cube(
        bm_stalk,
        size=1.0,
        matrix=(
            Matrix.Translation((0.835, 0.42, 0.855))
            @ Euler((0.0, math.radians(-22.0), math.radians(-18.0)), "XYZ").to_matrix().to_4x4()
            @ Matrix.Diagonal((0.14, 0.055, 0.022, 1.0))
        ),
    )
    finalize_bmesh(
        bm_stalk,
        "GT3_Mirror_Stalks",
        col,
        mat=mats["gloss_black"],
        smooth=True,
        mirror_x=True,
        subsurf=1,
    )

    bm_mcap = bmesh.new()
    bmesh.ops.create_uvsphere(
        bm_mcap,
        u_segments=20,
        v_segments=14,
        radius=1.0,
        matrix=(
            Matrix.Translation((0.925, 0.39, 0.885))
            @ Euler((0.0, 0.0, math.radians(-12.0)), "XYZ").to_matrix().to_4x4()
            @ Matrix.Diagonal((0.095, 0.068, 0.044, 1.0))
        ),
    )
    finalize_bmesh(
        bm_mcap,
        "GT3_Mirror_Housings",
        col,
        mat=mats["lime_yellow"],
        smooth=True,
        mirror_x=True,
    )

    # 3. Recessed Black Side-Pod Brake Intake Scoops
    bm_sc = bmesh.new()
    bmesh.ops.create_cube(
        bm_sc,
        size=1.0,
        matrix=(
            Matrix.Translation((0.935, -0.71, 0.565))
            @ Euler((math.radians(-8.0), math.radians(10.0), math.radians(10.0)), "XYZ").to_matrix().to_4x4()
            @ Matrix.Diagonal((0.085, 0.28, 0.23, 1.0))
        ),
    )
    finalize_bmesh(
        bm_sc,
        "GT3_SidePod_Intakes",
        col,
        mat=mats["matte_black"],
        smooth=True,
        mirror_x=True,
        subsurf=1,
    )

    bm_sclip = bmesh.new()
    bmesh.ops.create_cube(
        bm_sclip,
        size=1.0,
        matrix=(
            Matrix.Translation((0.962, -0.72, 0.565))
            @ Euler((math.radians(-8.0), math.radians(10.0), math.radians(10.0)), "XYZ").to_matrix().to_4x4()
            @ Matrix.Diagonal((0.055, 0.25, 0.016, 1.0))
        ),
    )
    finalize_bmesh(
        bm_sclip,
        "GT3_SidePod_Intake_Blades",
        col,
        mat=mats["carbon"],
        smooth=False,
        mirror_x=True,
    )


# =============================================================================
# 7. REAR FASCIA, LED TAILLIGHT BAR, DIFFUSER, EXHAUSTS & SWAN-NECK WING
# =============================================================================


def build_rear_aero_and_swan_neck_wing(col, mats):
    """
    Continuous recessed black rear fascia, glowing LED taillight bar,
    matte-carbon rear diffuser with 4 vertical aero strakes, dual titanium exhausts,
    and top-mounted swan-neck GT3 rear wing with sculpted carbon endplates.
    """
    # 1. Recessed Rear Black Fascia
    bm_rf = bmesh.new()
    bmesh.ops.create_cube(
        bm_rf,
        size=1.0,
        matrix=Matrix.Translation((0.0, -2.215, 0.615))
        @ Matrix.Diagonal((1.62, 0.075, 0.26, 1.0)),
    )
    finalize_bmesh(
        bm_rf, "GT3_Rear_Fascia", col, mat=mats["matte_black"], smooth=False
    )

    # 2. Continuous Glowing Red LED Taillight Bar (closed curved prism)
    bm_tl = bmesh.new()
    steps = 12
    tl_rings = []
    for s in range(steps):
        t = s / float(steps - 1)
        x = 0.80 * t
        y = -2.248 + 0.085 * (t ** 2.2)
        z = 0.728 - 0.012 * (t ** 2.0)
        tl_rings.append([
            bm_tl.verts.new((x, y, z - 0.016)),
            bm_tl.verts.new((x, y, z + 0.016)),
            bm_tl.verts.new((x, y + 0.028, z + 0.016)),
            bm_tl.verts.new((x, y + 0.028, z - 0.016)),
        ])
    for s in range(steps - 1):
        for j in range(4):
            jn = (j + 1) % 4
            bm_tl.faces.new((tl_rings[s][j], tl_rings[s + 1][j], tl_rings[s + 1][jn], tl_rings[s][jn]))
    bm_tl.faces.new(tl_rings[-1])
    finalize_bmesh(
        bm_tl,
        "GT3_Rear_LED_Taillight",
        col,
        mat=mats["led_taillight"],
        smooth=True,
        mirror_x=True,
    )

    # 3. Aggressive Rear Carbon Diffuser + 4 Vertical Aero Strakes
    bm_dif = bmesh.new()
    bmesh.ops.create_cube(
        bm_dif,
        size=1.0,
        matrix=(
            Matrix.Translation((0.0, -2.14, 0.195))
            @ Euler((math.radians(18.0), 0.0, 0.0), "XYZ").to_matrix().to_4x4()
            @ Matrix.Diagonal((1.48, 0.42, 0.032, 1.0))
        ),
    )
    for sx in (-0.56, -0.24, 0.24, 0.56):
        bmesh.ops.create_cube(
            bm_dif,
            size=1.0,
            matrix=Matrix.Translation((sx, -2.16, 0.185))
            @ Matrix.Diagonal((0.020, 0.36, 0.175, 1.0)),
        )
    finalize_bmesh(
        bm_dif, "GT3_Rear_Diffuser", col, mat=mats["carbon"], smooth=False
    )

    # 4. Dual Central Titanium Exhaust Tips (open hollow tubes via Solidify modifier)
    bm_ex = bmesh.new()
    for ex_x in (-0.115, 0.115):
        m_ex = (
            Matrix.Translation((ex_x, -2.235, 0.275))
            @ Euler((math.radians(90.0), 0.0, 0.0), "XYZ").to_matrix().to_4x4()
        )
        bmesh.ops.create_cone(
            bm_ex,
            cap_ends=False,
            segments=24,
            radius1=0.048,
            radius2=0.048,
            depth=0.14,
            matrix=m_ex,
        )
    finalize_bmesh(
        bm_ex,
        "GT3_Dual_Exhaust_Tips",
        col,
        mat=mats["titanium"],
        smooth=True,
        solidify=0.006,
    )

    # 5a. Cambered Airfoil Mainplane (1.94 m span)
    bm_wing = bmesh.new()
    chord = 0.32
    airfoil_yz = []
    n_af = 14
    for k in range(n_af):
        ang = 2.0 * math.pi * k / n_af
        u = 0.5 * (1.0 + math.cos(ang))
        camber = -0.024 * math.sin(u * math.pi)
        thick = 0.026 * (1.0 - (2.0 * u - 1.0) ** 2) ** 0.65
        z_off = camber + (thick if math.sin(ang) >= 0 else -thick)
        y_loc = (0.5 - u) * chord
        z_loc = z_off
        aoa = math.radians(-11.0)
        ry = y_loc * math.cos(aoa) - z_loc * math.sin(aoa)
        rz = y_loc * math.sin(aoa) + z_loc * math.cos(aoa)
        airfoil_yz.append((ry, rz))

    span_xs = [0.0, 0.25, 0.52, 0.78, 0.97]
    w_rings = []
    for sx in span_xs:
        y_sweep = -2.145 - 0.045 * (sx / 0.97) ** 2
        z_arch = 1.155 + 0.018 * (sx / 0.97) ** 2
        w_rings.append([
            bm_wing.verts.new((sx, y_sweep + ry, z_arch + rz))
            for (ry, rz) in airfoil_yz
        ])
    for i in range(len(w_rings) - 1):
        for k in range(n_af):
            kn = (k + 1) % n_af
            bm_wing.faces.new((w_rings[i][k], w_rings[i + 1][k], w_rings[i + 1][kn], w_rings[i][kn]))
    bm_wing.faces.new(w_rings[-1])
    finalize_bmesh(
        bm_wing,
        "GT3_Rear_Wing_Blade",
        col,
        mat=mats["lime_yellow"],
        smooth=True,
        mirror_x=True,
        subsurf=1,
    )

    # 5b. True Swan-Neck Top-Mounted Curved Carbon Pylons (gripping wing from ABOVE)
    bm_pyl = bmesh.new()
    pylon_x = 0.34
    pylon_path = [
        (pylon_x, -1.78, 0.84),
        (pylon_x, -1.86, 0.98),
        (pylon_x, -1.94, 1.12),
        (pylon_x, -1.97, 1.215),
        (pylon_x, -2.05, 1.220),
        (pylon_x, -2.12, 1.175),
    ]
    p_rings = []
    for (px, py, pz) in pylon_path:
        p_rings.append([
            bm_pyl.verts.new((px - 0.011, py + 0.032, pz - 0.012)),
            bm_pyl.verts.new((px + 0.011, py + 0.032, pz - 0.012)),
            bm_pyl.verts.new((px + 0.011, py - 0.032, pz + 0.012)),
            bm_pyl.verts.new((px - 0.011, py - 0.032, pz + 0.012)),
        ])
    for i in range(len(p_rings) - 1):
        for j in range(4):
            jn = (j + 1) % 4
            bm_pyl.faces.new((p_rings[i][j], p_rings[i][jn], p_rings[i + 1][jn], p_rings[i + 1][j]))
    bm_pyl.faces.new(p_rings[0][::-1])
    bm_pyl.faces.new(p_rings[-1])
    finalize_bmesh(
        bm_pyl,
        "GT3_SwanNeck_Pylons",
        col,
        mat=mats["carbon"],
        smooth=True,
        mirror_x=True,
        subsurf=1,
    )

    # 5c. Sculpted Carbon Wing Endplates
    bm_ep = bmesh.new()
    ep_profile_yz = [
        (-1.95, 1.245),
        (-2.33, 1.275),
        (-2.36, 1.140),
        (-2.31, 0.995),
        (-2.14, 0.990),
        (-1.99, 1.075),
    ]
    x_in, x_out = 0.968, 0.986
    vi = [bm_ep.verts.new((x_in, y, z)) for (y, z) in ep_profile_yz]
    vo = [bm_ep.verts.new((x_out, y, z)) for (y, z) in ep_profile_yz]
    bm_ep.faces.new(vi[::-1])
    bm_ep.faces.new(vo)
    for k in range(len(vi)):
        kn = (k + 1) % len(vi)
        bm_ep.faces.new((vi[k], vo[k], vo[kn], vi[kn]))
    finalize_bmesh(
        bm_ep,
        "GT3_Wing_Endplates",
        col,
        mat=mats["carbon"],
        smooth=False,
        mirror_x=True,
    )


# =============================================================================
# 8. COCKPIT INTERIOR (ROLL CAGE, BUCKET SEAT, DASH, STEERING WHEEL) & WIPER
# =============================================================================


def build_cockpit_and_wiper(col, mats):
    """
    Visible racing interior behind the tinted glazing + single central diagonal
    windshield wiper blade matching the reference image.
    """
    # 1. Tubular Steel Roll Cage
    bm_cage = bmesh.new()

    def add_bar(p0, p1, radius=0.022):
        v0, v1 = Vector(p0), Vector(p1)
        vec = v1 - v0
        length = vec.length
        if length < 1e-4:
            return
        mid = (v0 + v1) * 0.5
        rot = vec.to_track_quat("Z", "Y").to_matrix().to_4x4()
        bmesh.ops.create_cone(
            bm_cage,
            cap_ends=True,
            segments=12,
            radius1=radius,
            radius2=radius,
            depth=length,
            matrix=Matrix.Translation(mid) @ rot,
        )

    add_bar((-0.52, -0.45, 0.30), (-0.50, -0.42, 1.18))
    add_bar((0.52, -0.45, 0.30), (0.50, -0.42, 1.18))
    add_bar((-0.50, -0.42, 1.18), (0.50, -0.42, 1.18))
    add_bar((-0.50, -0.42, 1.16), (0.50, -0.45, 0.36))
    for s in (-1.0, 1.0):
        add_bar((s * 0.50, -0.42, 1.18), (s * 0.49, 0.30, 1.14))
        add_bar((s * 0.49, 0.30, 1.14), (s * 0.62, 0.68, 0.76))
        add_bar((s * 0.62, 0.68, 0.76), (s * 0.62, 0.68, 0.32))
        add_bar((s * 0.58, -0.42, 0.38), (s * 0.61, 0.58, 0.62))
        add_bar((s * 0.48, -0.42, 1.12), (s * 0.48, -1.10, 0.74))
    add_bar((-0.49, 0.30, 1.14), (0.49, 0.30, 1.14))
    finalize_bmesh(
        bm_cage, "GT3_Interior_RollCage", col, mat=mats["roll_cage"], smooth=True
    )

    # 2. Dashboard Cowl & Instrument Binnacle
    bm_dash = bmesh.new()
    bmesh.ops.create_cube(
        bm_dash,
        size=1.0,
        matrix=Matrix.Translation((0.0, 0.58, 0.70))
        @ Matrix.Diagonal((1.24, 0.42, 0.20, 1.0)),
    )
    bmesh.ops.create_cube(
        bm_dash,
        size=1.0,
        matrix=Matrix.Translation((-0.34, 0.52, 0.82))
        @ Matrix.Diagonal((0.34, 0.24, 0.10, 1.0)),
    )
    finalize_bmesh(
        bm_dash,
        "GT3_Interior_Dashboard",
        col,
        mat=mats["alcantara"],
        smooth=True,
        subsurf=1,
    )

    # 3. Sculpted Racing Bucket Seat (Driver Side X = -0.34)
    bm_seat = bmesh.new()
    bmesh.ops.create_cube(
        bm_seat,
        size=1.0,
        matrix=Matrix.Translation((-0.34, -0.05, 0.38))
        @ Matrix.Diagonal((0.46, 0.48, 0.11, 1.0)),
    )
    bmesh.ops.create_cube(
        bm_seat,
        size=1.0,
        matrix=(
            Matrix.Translation((-0.34, -0.28, 0.74))
            @ Euler((math.radians(-18.0), 0.0, 0.0), "XYZ").to_matrix().to_4x4()
            @ Matrix.Diagonal((0.44, 0.10, 0.68, 1.0))
        ),
    )
    for bx in (-0.54, -0.14):
        bmesh.ops.create_cube(
            bm_seat,
            size=1.0,
            matrix=(
                Matrix.Translation((bx, -0.22, 0.86))
                @ Euler((math.radians(-16.0), 0.0, 0.0), "XYZ").to_matrix().to_4x4()
                @ Matrix.Diagonal((0.07, 0.22, 0.36, 1.0))
            ),
        )
    finalize_bmesh(
        bm_seat,
        "GT3_Interior_BucketSeat",
        col,
        mat=mats["alcantara"],
        smooth=True,
        subsurf=1,
    )

    # 4. Flat-Bottom Racing Steering Wheel
    bm_sw = bmesh.new()
    sw_center = Vector((-0.34, 0.28, 0.79))
    sw_rot = Euler((math.radians(74.0), 0.0, 0.0), "XYZ").to_matrix().to_4x4()
    sw_m = Matrix.Translation(sw_center) @ sw_rot
    bmesh.ops.create_cone(
        bm_sw,
        cap_ends=True,
        segments=14,
        radius1=0.028,
        radius2=0.028,
        depth=0.28,
        matrix=Matrix.Translation((-0.34, 0.42, 0.77))
        @ Euler((math.radians(82.0), 0.0, 0.0), "XYZ").to_matrix().to_4x4(),
    )
    segs_maj, segs_min = 24, 10
    r_maj, r_min = 0.145, 0.018
    t_rings = []
    for i in range(segs_maj):
        a = 2.0 * math.pi * i / segs_maj
        cx = r_maj * math.cos(a)
        cy = r_maj * math.sin(a)
        if cy < -0.105:
            cy = -0.105
        radial = Vector((cx, cy, 0.0)).normalized()
        ring = []
        for j in range(segs_min):
            b = 2.0 * math.pi * j / segs_min
            p = (
                Vector((cx, cy, 0.0))
                + radial * (r_min * math.cos(b))
                + Vector((0.0, 0.0, r_min * math.sin(b)))
            )
            ring.append(bm_sw.verts.new(sw_m @ p))
        t_rings.append(ring)
    for i in range(segs_maj):
        inext = (i + 1) % segs_maj
        for j in range(segs_min):
            jnext = (j + 1) % segs_min
            bm_sw.faces.new(
                (t_rings[i][j], t_rings[inext][j], t_rings[inext][jnext], t_rings[i][jnext])
            )
    bmesh.ops.create_cube(
        bm_sw, size=1.0, matrix=sw_m @ Matrix.Diagonal((0.26, 0.045, 0.016, 1.0))
    )
    finalize_bmesh(
        bm_sw, "GT3_Interior_SteeringWheel", col, mat=mats["carbon"], smooth=True
    )

    # 5. Single Central Windshield Wiper Blade
    bm_wip = bmesh.new()
    wip_pts = [
        (0.02, 0.835, 0.785),
        (-0.08, 0.755, 0.862),
        (-0.19, 0.660, 0.945),
        (-0.30, 0.562, 1.028),
        (-0.40, 0.475, 1.098),
    ]
    w_rings = []
    for (wx, wy, wz) in wip_pts:
        w_rings.append([
            bm_wip.verts.new((wx - 0.008, wy + 0.012, wz + 0.012)),
            bm_wip.verts.new((wx + 0.008, wy + 0.012, wz + 0.012)),
            bm_wip.verts.new((wx + 0.008, wy - 0.004, wz - 0.004)),
            bm_wip.verts.new((wx - 0.008, wy - 0.004, wz - 0.004)),
        ])
    for i in range(len(w_rings) - 1):
        for j in range(4):
            jn = (j + 1) % 4
            bm_wip.faces.new((w_rings[i][j], w_rings[i][jn], w_rings[i + 1][jn], w_rings[i + 1][j]))
    finalize_bmesh(
        bm_wip, "GT3_Windshield_Wiper", col, mat=mats["gloss_black"], smooth=False
    )


# =============================================================================
# 9. CENTER-LOCK 10-SPOKE GT3 RACING WHEELS (×4) + ROTORS + CALIPERS
# =============================================================================


def build_single_wheel_assembly(
    name_prefix, col, mats, center_pos, r_tire, w_tire, is_left, is_front
):
    """
    Build one complete GT3 wheel assembly resting EXACTLY at Z = 0.0:
      - Lathe-revolved profiled rubber tire with circumferential tread grooves
      - Flush UV-mapped outer sidewall ring with yellow DUNLOP arc lettering
      - Deep concave 10-spoke (5 twin-spoke pairs) satin-black rim pushed outward
        past a shortened inner barrel so spokes, rotor & caliper are 100% visible
      - Anodized red center-lock nut
      - Cross-drilled steel brake rotor + sculpted 6-piston monoblock brake caliper
    """
    out_sign = -1.0 if is_left else 1.0
    cx, cy, cz = center_pos
    half_w = w_tire * 0.5
    n_seg = 48

    # 1. Lathe-Revolved Profiled Rubber Tire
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
    rings = []
    for s in range(n_seg):
        ang = 2.0 * math.pi * s / n_seg
        ca, sa = math.cos(ang), math.sin(ang)
        rings.append([
            bm_tire.verts.new((cx + out_sign * px, cy + pr * ca, cz + pr * sa))
            for (px, pr) in profile
        ])
    for s in range(n_seg):
        sn = (s + 1) % n_seg
        for j in range(len(profile) - 1):
            bm_tire.faces.new((rings[s][j], rings[sn][j], rings[sn][j + 1], rings[s][j + 1]))
    finalize_bmesh(bm_tire, f"{name_prefix}_Tire", col, mat=mats["tire_rubber"], smooth=True)

    # 2. Outer Sidewall UV-Mapped DUNLOP Lettering Ring
    bm_sw = bmesh.new()
    uv_layer = bm_sw.loops.layers.uv.new("UVMap")
    r_in = R_RIM + 0.006
    r_out = r_shoulder + 0.002
    x_sw = cx + out_sign * (half_w * 1.016)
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
            u = 0.5 + ((v.y - cy) / r_tire) * 0.49 * (-out_sign)
            vv = 0.5 + ((v.z - cz) / r_tire) * 0.49
            loop[uv_layer].uv = (u, vv)
    finalize_bmesh(
        bm_sw, f"{name_prefix}_Sidewall", col, mat=mats["tire_sidewall"], smooth=True
    )

    # 3. Deep Concave 10-Spoke Satin-Black Racing Rim (Open Barrel!)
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
    b_rings = []
    for s in range(n_seg):
        ang = 2.0 * math.pi * s / n_seg
        ca, sa = math.cos(ang), math.sin(ang)
        b_rings.append([
            bm_rim.verts.new((cx + out_sign * px, cy + pr * ca, cz + pr * sa))
            for (px, pr) in barrel_prof
        ])
    for s in range(n_seg):
        sn = (s + 1) % n_seg
        for j in range(len(barrel_prof)):
            jn = (j + 1) % len(barrel_prof)
            bm_rim.faces.new((b_rings[s][j], b_rings[sn][j], b_rings[sn][jn], b_rings[s][jn]))

    hub_x = cx + out_sign * (half_w * 0.44)
    bmesh.ops.create_cone(
        bm_rim,
        cap_ends=True,
        segments=24,
        radius1=0.068,
        radius2=0.062,
        depth=0.055,
        matrix=Matrix.Translation((hub_x, cy, cz))
        @ Euler((0.0, math.radians(90.0), 0.0), "XYZ").to_matrix().to_4x4(),
    )

    # 10 Sculpted Concave Spokes (5 Y-paired twin spokes pushed OUTWARD past rotor)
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
                w_sp = 0.014 * (1.0 - 0.25 * t)
                d_sp = 0.016 * (1.0 - 0.20 * t)
                ca, sa = math.cos(ang), math.sin(ang)
                ty, tz = -sa, ca
                py_c, pz_c = cy + rad * ca, cz + rad * sa
                px_c = cx + out_sign * x_loc
                sp_rings.append([
                    bm_rim.verts.new((px_c + out_sign * d_sp, py_c - ty * w_sp, pz_c - tz * w_sp)),
                    bm_rim.verts.new((px_c + out_sign * d_sp, py_c + ty * w_sp, pz_c + tz * w_sp)),
                    bm_rim.verts.new((px_c - out_sign * d_sp, py_c + ty * w_sp, pz_c + tz * w_sp)),
                    bm_rim.verts.new((px_c - out_sign * d_sp, py_c - ty * w_sp, pz_c - tz * w_sp)),
                ])
            for k in range(len(sp_rings) - 1):
                for j in range(4):
                    jn = (j + 1) % 4
                    bm_rim.faces.new(
                        (sp_rings[k][j], sp_rings[k][jn], sp_rings[k + 1][jn], sp_rings[k + 1][j])
                    )

    finalize_bmesh(
        bm_rim, f"{name_prefix}_Rim_10Spoke", col, mat=mats["rim_dark"], smooth=True
    )

    # 4. Anodized Red Center-Lock Nut
    bm_cl = bmesh.new()
    cl_x = cx + out_sign * (half_w * 0.58)
    bmesh.ops.create_cone(
        bm_cl,
        cap_ends=True,
        segments=12,
        radius1=0.036,
        radius2=0.028,
        depth=0.038,
        matrix=Matrix.Translation((cl_x, cy, cz))
        @ Euler((0.0, math.radians(90.0), 0.0), "XYZ").to_matrix().to_4x4(),
    )
    finalize_bmesh(
        bm_cl, f"{name_prefix}_CenterLock", col, mat=mats["centerlock_red"], smooth=False
    )

    # 5. Cross-Drilled Steel Brake Rotor
    bm_rot = bmesh.new()
    uv_r = bm_rot.loops.layers.uv.new("UVMap")
    r_rotor = 0.196 if is_front else 0.184
    rot_x = cx + out_sign * (half_w * 0.22)
    bmesh.ops.create_cone(
        bm_rot,
        cap_ends=True,
        segments=36,
        radius1=r_rotor,
        radius2=r_rotor,
        depth=0.028,
        matrix=Matrix.Translation((rot_x, cy, cz))
        @ Euler((0.0, math.radians(90.0), 0.0), "XYZ").to_matrix().to_4x4(),
    )
    for f in bm_rot.faces:
        for loop in f.loops:
            v = loop.vert.co
            u = 0.5 + ((v.y - cy) / r_rotor) * 0.48
            vv = 0.5 + ((v.z - cz) / r_rotor) * 0.48
            loop[uv_r].uv = (u, vv)
    finalize_bmesh(
        bm_rot, f"{name_prefix}_BrakeRotor", col, mat=mats["brake_rotor"], smooth=True
    )

    # 6. Sculpted 6-Piston Monoblock Brake Caliper
    bm_cal = bmesh.new()
    cal_y_dir = -1.0 if is_front else 1.0
    cal_y = cy + cal_y_dir * (r_rotor * 0.72)
    cal_z = cz + 0.025
    cal_x = rot_x + out_sign * 0.015
    bmesh.ops.create_cube(
        bm_cal,
        size=1.0,
        matrix=(
            Matrix.Translation((cal_x, cal_y, cal_z))
            @ Euler((math.radians(cal_y_dir * -12.0), 0.0, 0.0), "XYZ").to_matrix().to_4x4()
            @ Matrix.Diagonal((0.068, 0.105, 0.195, 1.0))
        ),
    )
    finalize_bmesh(
        bm_cal,
        f"{name_prefix}_BrakeCaliper",
        col,
        mat=mats["caliper"],
        smooth=True,
        subsurf=1,
    )


def build_all_wheels(col, mats):
    """Place all 4 wheels resting EXACTLY at Z = 0.0."""
    specs = [
        ("Wheel_FL", (-X_WHEEL_FRONT, Y_FRONT_AXLE, R_TIRE_FRONT), R_TIRE_FRONT, W_TIRE_FRONT, True, True),
        ("Wheel_FR", (X_WHEEL_FRONT, Y_FRONT_AXLE, R_TIRE_FRONT), R_TIRE_FRONT, W_TIRE_FRONT, False, True),
        ("Wheel_RL", (-X_WHEEL_REAR, Y_REAR_AXLE, R_TIRE_REAR), R_TIRE_REAR, W_TIRE_REAR, True, False),
        ("Wheel_RR", (X_WHEEL_REAR, Y_REAR_AXLE, R_TIRE_REAR), R_TIRE_REAR, W_TIRE_REAR, False, False),
    ]
    for name, pos, rt, wt, is_l, is_f in specs:
        build_single_wheel_assembly(name, col, mats, pos, rt, wt, is_l, is_f)


# =============================================================================
# 10. CONFORMED CRISP DECAL CARDS (UNSTRETCHED, NON-MIRRORED TYPOGRAPHY)
# =============================================================================


def create_conformed_side_decal(
    name, col, mat, y_start, y_end, z_bot, z_top, is_left, offset=0.014, nu=6, nv=4
):
    """
    Build a curved UV decal patch conformed tightly to the parametric body flank
    so text reads left-to-right cleanly on both sides with zero stretching or clipping.
    """
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    sign = -1.0 if is_left else 1.0
    grid = []
    for iv in range(nv + 1):
        tv = iv / float(nv)
        z = z_bot * (1.0 - tv) + z_top * tv
        row = []
        for iu in range(nu + 1):
            tu = iu / float(nu)
            y = y_start * (1.0 - tu) + y_end * tu
            x_surf = sample_outer_flank_x(y, z) + offset
            row.append(bm.verts.new((sign * x_surf, y, z)))
        grid.append(row)

    for iv in range(nv):
        for iu in range(nu):
            v00 = grid[iv][iu]
            v10 = grid[iv][iu + 1]
            v11 = grid[iv + 1][iu + 1]
            v01 = grid[iv + 1][iu]
            f = bm.faces.new((v00, v10, v11, v01))
            u0, u1 = iu / float(nu), (iu + 1) / float(nu)
            v0, v1 = iv / float(nv), (iv + 1) / float(nv)
            for loop, uv in zip(f.loops, [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]):
                loop[uv_layer].uv = uv
    return finalize_bmesh(bm, name, col, mat=mat, smooth=True)


def create_uv_quad(name, col, mat, p_bl, p_br, p_tr, p_tl):
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    v0 = bm.verts.new(p_bl)
    v1 = bm.verts.new(p_br)
    v2 = bm.verts.new(p_tr)
    v3 = bm.verts.new(p_tl)
    f = bm.faces.new((v0, v1, v2, v3))
    for loop, uv in zip(f.loops, [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]):
        loop[uv_layer].uv = uv
    return finalize_bmesh(bm, name, col, mat=mat, smooth=False)


def build_decals(col, mats):
    """
    Place crisp non-mirrored NumPy decals tightly conformed to bodywork:
      - #17 Door number + DUNLOP + D-arrow on both left & right doors
      - DUNLOP nose banner & front fender arch accents
      - GRAN TURISMO front bumper cheek & windshield sunstrip
      - Front license plate (GT3-R #17)
    """
    # 1. Left (-X) & Right (+X) Conformed Door #17 Livery Decals
    create_conformed_side_decal(
        "Decal_Door_Left", col, mats["decal_door"], 0.56, -0.52, 0.24, 0.77, is_left=True, offset=0.015
    )
    create_conformed_side_decal(
        "Decal_Door_Right", col, mats["decal_door"], -0.52, 0.56, 0.24, 0.77, is_left=False, offset=0.015
    )

    # 2. Nose "DUNLOP" Hood Banner
    create_uv_quad(
        "Decal_Nose_Dunlop",
        col,
        mats["decal_dunlop"],
        (-0.44, 2.06, 0.405),
        (0.44, 2.06, 0.405),
        (0.44, 1.84, 0.485),
        (-0.44, 1.84, 0.485),
    )

    # 3. Front Fender "DUNLOP" Arch Decals
    create_conformed_side_decal(
        "Decal_Fender_Dunlop_L", col, mats["decal_dunlop"], 1.50, 1.04, 0.65, 0.76, is_left=True, offset=0.022
    )
    create_conformed_side_decal(
        "Decal_Fender_Dunlop_R", col, mats["decal_dunlop"], 1.04, 1.50, 0.65, 0.76, is_left=False, offset=0.022
    )

    # 4. Front Bumper "GRAN TURISMO" Cheek Decals
    create_conformed_side_decal(
        "Decal_Bumper_GT_L", col, mats["decal_gt"], 1.98, 1.66, 0.33, 0.42, is_left=True, offset=0.018
    )
    create_conformed_side_decal(
        "Decal_Bumper_GT_R", col, mats["decal_gt"], 1.66, 1.98, 0.33, 0.42, is_left=False, offset=0.018
    )

    # 5. Windshield Top Sunstrip ("GRAN TURISMO")
    create_uv_quad(
        "Decal_Windshield_Sunstrip",
        col,
        mats["decal_sunstrip"],
        (-0.555, 0.448, 1.118),
        (0.555, 0.448, 1.118),
        (0.535, 0.368, 1.200),
        (-0.535, 0.368, 1.200),
    )

    # 6. Front License Plate (GT3-R #17)
    bm_pl = bmesh.new()
    uv_p = bm_pl.loops.layers.uv.new("UVMap")
    pw, ph, pd = 0.255, 0.058, 0.008
    py, pz = 2.268, 0.295
    bmesh.ops.create_cube(
        bm_pl,
        size=1.0,
        matrix=(
            Matrix.Translation((0.0, py, pz))
            @ Euler((math.radians(8.0), 0.0, 0.0), "XYZ").to_matrix().to_4x4()
            @ Matrix.Diagonal((pw * 2.0, pd, ph * 2.0, 1.0))
        ),
    )
    for f in bm_pl.faces:
        for loop in f.loops:
            v = loop.vert.co
            u = (v.x + pw) / (2.0 * pw)
            vv = (v.z - (pz - ph)) / (2.0 * ph)
            loop[uv_p].uv = (max(0.0, min(1.0, u)), max(0.0, min(1.0, vv)))
    finalize_bmesh(
        bm_pl, "GT3_Front_LicensePlate", col, mat=mats["decal_plate"], smooth=False
    )


# =============================================================================
# 11. STUDIO CYCLORAMA SWEEP, SOFTBOX LIGHTING RIG & CAMERAS
# =============================================================================


def build_studio_sweep_and_lights(studio_col, mats):
    """
    Build a large seamless neutral #F2F2F2 studio cyclorama sweep resting at Z = 0.0
    and a 3-point + overhead studio softbox rig for crisp automotive clearcoat highlights.
    """
    bm = bmesh.new()
    half_w = 18.0
    prof_yz = [
        (16.0, 0.0),
        (6.0, 0.0),
        (0.0, 0.0),
        (-5.5, 0.0),
    ]
    r_cove = 4.5
    for k in range(1, 13):
        ang = (math.pi * 0.5) * (k / 12.0)
        py = -5.5 - r_cove * math.sin(ang)
        pz = r_cove * (1.0 - math.cos(ang))
        prof_yz.append((py, pz))
    prof_yz.append((-5.5 - r_cove, 12.0))

    left_v = [bm.verts.new((-half_w, y, z)) for (y, z) in prof_yz]
    right_v = [bm.verts.new((half_w, y, z)) for (y, z) in prof_yz]
    for i in range(len(prof_yz) - 1):
        bm.faces.new((left_v[i], right_v[i], right_v[i + 1], left_v[i + 1]))
    finalize_bmesh(
        bm, "Studio_Cyclorama_Sweep", studio_col, mat=mats["studio_sweep"], smooth=True
    )

    world = bpy.data.worlds.new("Studio_World")
    bpy.context.scene.world = world
    if hasattr(world, "use_nodes"):
        world.use_nodes = True
    nt = world.node_tree
    if nt is not None:
        nt.nodes.clear()
        w_out = nt.nodes.new("ShaderNodeOutputWorld")
        bg = nt.nodes.new("ShaderNodeBackground")
        bg.inputs["Color"].default_value = (0.86, 0.87, 0.88, 1.0)
        bg.inputs["Strength"].default_value = 0.42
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
        direction = Vector(target) - Vector(loc)
        lobj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        return lobj

    add_softbox(
        "Light_Overhead_Softbox",
        loc=(0.0, 0.1, 4.85),
        target=(0.0, 0.0, 0.55),
        size_x=5.8,
        size_y=8.2,
        energy=2200.0,
        color=(1.0, 0.995, 0.98),
    )
    add_softbox(
        "Light_Key_FrontLeft",
        loc=(-5.2, 4.6, 2.35),
        target=(0.0, 0.25, 0.52),
        size_x=4.2,
        size_y=2.2,
        energy=1150.0,
        color=(1.0, 0.98, 0.95),
    )
    add_softbox(
        "Light_Rim_BackRight",
        loc=(5.4, -4.4, 2.55),
        target=(0.0, -0.35, 0.65),
        size_x=4.6,
        size_y=1.4,
        energy=980.0,
        color=(0.91, 0.96, 1.0),
    )
    add_softbox(
        "Light_Fill_WheelSide",
        loc=(-4.6, 0.8, 0.85),
        target=(-0.8, 0.4, 0.38),
        size_x=3.2,
        size_y=1.1,
        energy=240.0,
        color=(0.98, 0.99, 1.0),
    )


def create_aimed_camera(name, studio_col, loc, target, lens=42.0):
    cdata = bpy.data.cameras.new(name)
    cdata.lens = lens
    cdata.sensor_width = 36.0
    cdata.clip_start = 0.05
    cdata.clip_end = 100.0
    cobj = bpy.data.objects.new(name, cdata)
    link_to_collection(cobj, studio_col)
    cobj.location = Vector(loc)
    direction = Vector(target) - Vector(loc)
    cobj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    return cobj


def setup_cameras(studio_col):
    return {
        "1": (
            "shot_01_front_3quarter.png",
            create_aimed_camera(
                "Cam_Shot01_Front3Q",
                studio_col,
                loc=(-3.95, 4.15, 1.02),
                target=(0.0, -0.05, 0.56),
                lens=42.0,
            ),
        ),
        "2": (
            "shot_02_side_profile.png",
            create_aimed_camera(
                "Cam_Shot02_SideProfile",
                studio_col,
                loc=(-8.60, 0.0, 0.72),
                target=(0.0, 0.0, 0.62),
                lens=68.0,
            ),
        ),
        "3": (
            "shot_03_rear_3quarter.png",
            create_aimed_camera(
                "Cam_Shot03_Rear3Q",
                studio_col,
                loc=(-3.95, -4.25, 1.08),
                target=(0.0, 0.05, 0.58),
                lens=42.0,
            ),
        ),
        "4": (
            "shot_04_detail_wheel_headlight.png",
            create_aimed_camera(
                "Cam_Shot04_Detail",
                studio_col,
                loc=(-2.08, 2.24, 0.62),
                target=(-0.64, 1.38, 0.44),
                lens=58.0,
            ),
        ),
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
    scene.view_settings.exposure = -0.15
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
            min_co.x = min(min_co.x, wco.x)
            min_co.y = min(min_co.y, wco.y)
            min_co.z = min(min_co.z, wco.z)
            max_co.x = max(max_co.x, wco.x)
            max_co.y = max(max_co.y, wco.y)
            max_co.z = max(max_co.z, wco.z)
        eval_obj.to_mesh_clear()

    dims = [
        round(max_co.x - min_co.x, 4),
        round(max_co.y - min_co.y, 4),
        round(max_co.z - min_co.z, 4),
    ]
    return {
        "total_car_tris": int(total_tris),
        "total_objects": int(total_objs),
        "blender_version": bpy.app.version_string,
        "dimensions_xyz_m": dims,
        "min_z_m": round(min_co.z, 5),
    }


def export_car_glb(car_col, out_dir):
    bpy.ops.object.select_all(action="DESELECT")
    for obj in car_col.objects:
        if obj.type == "MESH":
            obj.select_set(True)
    glb_path = os.path.join(out_dir, "gt3_racecar.glb")
    bpy.ops.export_scene.gltf(
        filepath=glb_path,
        export_format="GLB",
        use_selection=True,
        export_apply=True,
        export_yup=True,
    )
    return glb_path


# =============================================================================
# 13. CLI ENTRY POINT
# =============================================================================


def parse_args():
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    parser = argparse.ArgumentParser(
        description="Build & render GT3 race car in Blender 5.0.1"
    )
    parser.add_argument(
        "--out", required=True, help="Output directory for renders, GLB & metrics"
    )
    parser.add_argument(
        "--samples", type=int, default=48, help="Cycles CPU sample count"
    )
    parser.add_argument(
        "--res-x", type=int, default=1280, help="Render width in pixels"
    )
    parser.add_argument(
        "--res-y", type=int, default=720, help="Render height in pixels"
    )
    parser.add_argument(
        "--shot",
        choices=["all", "1", "2", "3", "4", "export"],
        default="all",
        help="Shot to render or 'export' for GLB",
    )
    return parser.parse_args(argv)


def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    t_start = time.time()

    clear_scene()
    car_col = get_or_create_collection(CAR_COLLECTION_NAME)
    studio_col = get_or_create_collection(STUDIO_COLLECTION_NAME)

    mats = build_materials()

    # Build complete GT3 race car sub-assemblies
    build_main_body_shell(car_col, mats)
    build_roof_and_greenhouse(car_col, mats)
    build_front_aero_and_hood_ducts(car_col, mats)
    build_oval_frog_eye_headlights(car_col, mats)
    build_side_skirts_mirrors_and_intakes(car_col, mats)
    build_rear_aero_and_swan_neck_wing(car_col, mats)
    build_cockpit_and_wiper(car_col, mats)
    build_all_wheels(car_col, mats)
    build_decals(car_col, mats)

    # Studio sweep, lights & cameras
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
        export_metrics_path = os.path.join(args.out, "gt3_export_metrics.json")
        with open(export_metrics_path, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)
        shot_metrics_path = os.path.join(args.out, f"gt3_metrics_shot_{args.shot}.json")
        with open(shot_metrics_path, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)
        print(
            f"[GT3] Exported {glb_path} in {render_s}s | tris={metrics['total_car_tris']}"
        )
        return

    shots_to_run = ["1", "2", "3", "4"] if args.shot == "all" else [args.shot]
    t_render_start = time.time()
    for s_key in shots_to_run:
        filename, cam_obj = cameras[s_key]
        bpy.context.scene.camera = cam_obj
        out_path = os.path.join(args.out, filename)
        bpy.context.scene.render.filepath = out_path
        t_s = time.time()
        bpy.ops.render.render(write_still=True)
        print(f"[GT3] Rendered {filename} in {round(time.time() - t_s, 2)}s")

    metrics["render_s"] = round(time.time() - t_render_start, 3)
    metrics["total_s"] = round(time.time() - t_start, 3)
    metrics_path = os.path.join(args.out, f"gt3_metrics_shot_{args.shot}.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"[GT3] Done. Metrics saved to {metrics_path} | {metrics}")


if __name__ == "__main__":
    main()
