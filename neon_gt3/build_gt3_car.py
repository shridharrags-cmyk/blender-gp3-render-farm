#!/usr/bin/env python3
"""
build_gt3_car.py — Headless Blender 5.0.1 Production Script
Porsche 911 GT3 R (#17) Lime-Yellow & Matte-Carbon Race Car

Compatible with GitHub Actions (blender-5.0.1-linux-x64) and Google Colab.
Dependencies: Python stdlib + bpy + bmesh + mathutils + numpy only (no PIL/Pillow).

Usage:
    blender --background --python build_gt3_car.py -- \
        --out ./output --samples 48 --res-x 1280 --res-y 720 --shot all
"""

import argparse
import json
import math
import os
import struct
import sys
import time
import zlib

import bpy
import bmesh
import numpy as np
from mathutils import Euler, Matrix, Vector


# =============================================================================
# 1. CLI PARSING & ENVIRONMENT UTILITIES
# =============================================================================

def parse_args():
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    else:
        argv = []
    parser = argparse.ArgumentParser(description="Build & render Porsche 911 GT3 R (#17)")
    parser.add_argument("--out", type=str, default="./output", help="Output directory")
    parser.add_argument("--samples", type=int, default=48, help="Cycles render samples")
    parser.add_argument("--res-x", type=int, default=1280, help="Render width")
    parser.add_argument("--res-y", type=int, default=720, help="Render height")
    parser.add_argument(
        "--shot",
        type=str,
        default="all",
        choices=["all", "1", "2", "3", "4", "export"],
        help="Shot selector or export",
    )
    return parser.parse_args(argv)


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def set_bsdf_input(bsdf, name, value):
    if name in bsdf.inputs:
        bsdf.inputs[name].default_value = value


def srgb_to_linear_channel(c):
    if c <= 0.04045:
        return c / 12.92
    return ((c + 0.055) / 1.055) ** 2.4


def hex_to_linear_rgba(hex_str, alpha=1.0):
    h = hex_str.lstrip("#")
    r = int(h[0:2], 16) / 255.0
    g = int(h[2:4], 16) / 255.0
    b = int(h[4:6], 16) / 255.0
    return (
        srgb_to_linear_channel(r),
        srgb_to_linear_channel(g),
        srgb_to_linear_channel(b),
        alpha,
    )


def ensure_smooth_mesh(obj, smooth=True):
    mesh = obj.data
    if not mesh.polygons:
        return
    vals = [smooth] * len(mesh.polygons)
    mesh.polygons.foreach_set("use_smooth", vals)
    mesh.update()


def create_mesh_object(name, bm, mat=None, parent=None, smooth=True, collection=None):
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    if collection is not None:
        collection.objects.link(obj)
    else:
        bpy.context.scene.collection.objects.link(obj)
    if mat is not None:
        if isinstance(mat, list):
            for m in mat:
                obj.data.materials.append(m)
        else:
            obj.data.materials.append(mat)
    if parent is not None:
        obj.parent = parent
    ensure_smooth_mesh(obj, smooth=smooth)
    return obj


# =============================================================================
# 2. PURE-PYTHON + NUMPY PNG WRITER & VECTOR SDF TYPOGRAPHY ENGINE
# =============================================================================

def write_png_rgba(filepath, img_rgba):
    """Write an (H, W, 4) uint8 NumPy RGBA array to disk as a valid PNG."""
    h, w, c = img_rgba.shape
    assert c == 4 and img_rgba.dtype == np.uint8
    raw_rows = b"".join(b"\x00" + img_rgba[y].tobytes() for y in range(h))
    compressed = zlib.compress(raw_rows, level=6)

    def png_chunk(chunk_type, data):
        chunk = chunk_type + data
        crc = zlib.crc32(chunk) & 0xFFFFFFFF
        return struct.pack("!I", len(data)) + chunk + struct.pack("!I", crc)

    ihdr = struct.pack("!IIBBBBB", w, h, 8, 6, 0, 0, 0)
    png_bytes = (
        b"\x89PNG\r\n\x1a\n"
        + png_chunk(b"IHDR", ihdr)
        + png_chunk(b"IDAT", compressed)
        + png_chunk(b"IEND", b"")
    )
    os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
    with open(filepath, "wb") as f:
        f.write(png_bytes)


def load_and_pack_image(filepath, colorspace="sRGB"):
    """Load PNG from disk and pack into blend file (Blender 5.0.1 guardrail)."""
    img = bpy.data.images.load(filepath, check_existing=False)
    try:
        img.colorspace_settings.name = colorspace
    except Exception:
        pass
    img.pack()
    return img


# Clean vector glyph definitions in normalized [0..1] x [0..1] glyph space
# Each glyph is a list of polylines [(x0, y0), (x1, y1), ...] with y=0 bottom, y=1 top.
VECTOR_GLYPHS = {
    "A": [[(0.05, 0.0), (0.50, 1.0), (0.95, 0.0)], [(0.22, 0.34), (0.78, 0.34)]],
    "B": [
        [(0.10, 0.0), (0.10, 1.0), (0.68, 1.0), (0.86, 0.88), (0.86, 0.64), (0.68, 0.52), (0.10, 0.52)],
        [(0.68, 0.52), (0.90, 0.40), (0.90, 0.14), (0.70, 0.0), (0.10, 0.0)],
    ],
    "C": [[(0.90, 0.82), (0.72, 1.0), (0.28, 1.0), (0.10, 0.80), (0.10, 0.20), (0.28, 0.0), (0.72, 0.0), (0.90, 0.18)]],
    "D": [[(0.10, 0.0), (0.10, 1.0), (0.60, 1.0), (0.88, 0.78), (0.88, 0.22), (0.60, 0.0), (0.10, 0.0)]],
    "E": [[(0.88, 1.0), (0.12, 1.0), (0.12, 0.0), (0.88, 0.0)], [(0.12, 0.52), (0.74, 0.52)]],
    "F": [[(0.88, 1.0), (0.12, 1.0), (0.12, 0.0)], [(0.12, 0.52), (0.72, 0.52)]],
    "G": [
        [(0.90, 0.82), (0.72, 1.0), (0.28, 1.0), (0.10, 0.80), (0.10, 0.20), (0.28, 0.0), (0.76, 0.0), (0.90, 0.16), (0.90, 0.48), (0.52, 0.48)]
    ],
    "H": [[(0.12, 0.0), (0.12, 1.0)], [(0.88, 0.0), (0.88, 1.0)], [(0.12, 0.52), (0.88, 0.52)]],
    "I": [[(0.24, 1.0), (0.76, 1.0)], [(0.50, 1.0), (0.50, 0.0)], [(0.24, 0.0), (0.76, 0.0)]],
    "J": [[(0.82, 1.0), (0.82, 0.22), (0.64, 0.0), (0.26, 0.0), (0.10, 0.18)]],
    "K": [[(0.12, 0.0), (0.12, 1.0)], [(0.88, 1.0), (0.15, 0.46), (0.88, 0.0)]],
    "L": [[(0.14, 1.0), (0.14, 0.0), (0.88, 0.0)]],
    "M": [[(0.08, 0.0), (0.08, 1.0), (0.50, 0.36), (0.92, 1.0), (0.92, 0.0)]],
    "N": [[(0.12, 0.0), (0.12, 1.0), (0.88, 0.0), (0.88, 1.0)]],
    "O": [[(0.28, 1.0), (0.72, 1.0), (0.90, 0.80), (0.90, 0.20), (0.72, 0.0), (0.28, 0.0), (0.10, 0.20), (0.10, 0.80), (0.28, 1.0)]],
    "P": [[(0.12, 0.0), (0.12, 1.0), (0.68, 1.0), (0.88, 0.86), (0.88, 0.58), (0.68, 0.44), (0.12, 0.44)]],
    "R": [
        [(0.12, 0.0), (0.12, 1.0), (0.68, 1.0), (0.88, 0.86), (0.88, 0.58), (0.68, 0.46), (0.12, 0.46)],
        [(0.52, 0.46), (0.90, 0.0)],
    ],
    "S": [[(0.88, 0.84), (0.72, 1.0), (0.28, 1.0), (0.12, 0.84), (0.12, 0.64), (0.28, 0.52), (0.72, 0.46), (0.88, 0.34), (0.88, 0.16), (0.72, 0.0), (0.26, 0.0), (0.10, 0.16)]],
    "T": [[(0.06, 1.0), (0.94, 1.0)], [(0.50, 1.0), (0.50, 0.0)]],
    "U": [[(0.12, 1.0), (0.12, 0.22), (0.30, 0.0), (0.70, 0.0), (0.88, 0.22), (0.88, 1.0)]],
    "V": [[(0.08, 1.0), (0.50, 0.0), (0.92, 1.0)]],
    "W": [[(0.05, 1.0), (0.26, 0.0), (0.50, 0.58), (0.74, 0.0), (0.95, 1.0)]],
    "X": [[(0.10, 1.0), (0.90, 0.0)], [(0.90, 1.0), (0.10, 0.0)]],
    "Y": [[(0.08, 1.0), (0.50, 0.48), (0.92, 1.0)], [(0.50, 0.48), (0.50, 0.0)]],
    "Z": [[(0.10, 1.0), (0.90, 1.0), (0.10, 0.0), (0.90, 0.0)]],
    "0": [[(0.28, 1.0), (0.72, 1.0), (0.88, 0.80), (0.88, 0.20), (0.72, 0.0), (0.28, 0.0), (0.12, 0.20), (0.12, 0.80), (0.28, 1.0)]],
    "1": [[(0.26, 0.78), (0.54, 1.0), (0.54, 0.0)], [(0.24, 0.0), (0.82, 0.0)]],
    "2": [[(0.12, 0.80), (0.30, 1.0), (0.72, 1.0), (0.88, 0.82), (0.88, 0.62), (0.12, 0.0), (0.90, 0.0)]],
    "3": [[(0.12, 0.84), (0.30, 1.0), (0.72, 1.0), (0.88, 0.84), (0.88, 0.64), (0.66, 0.52), (0.42, 0.52)], [(0.66, 0.52), (0.90, 0.38), (0.90, 0.16), (0.72, 0.0), (0.28, 0.0), (0.10, 0.16)]],
    "4": [[(0.72, 0.0), (0.72, 1.0), (0.10, 0.32), (0.92, 0.32)]],
    "5": [[(0.86, 1.0), (0.14, 1.0), (0.14, 0.54), (0.68, 0.54), (0.88, 0.40), (0.88, 0.16), (0.70, 0.0), (0.26, 0.0), (0.10, 0.16)]],
    "6": [[(0.82, 0.88), (0.64, 1.0), (0.30, 1.0), (0.12, 0.78), (0.12, 0.18), (0.30, 0.0), (0.72, 0.0), (0.88, 0.18), (0.88, 0.44), (0.70, 0.56), (0.12, 0.56)]],
    "7": [[(0.10, 1.0), (0.92, 1.0), (0.36, 0.0)]],
    "8": [
        [(0.28, 1.0), (0.72, 1.0), (0.86, 0.86), (0.86, 0.64), (0.70, 0.52), (0.30, 0.52), (0.14, 0.64), (0.14, 0.86), (0.28, 1.0)],
        [(0.30, 0.52), (0.10, 0.38), (0.10, 0.16), (0.28, 0.0), (0.72, 0.0), (0.90, 0.16), (0.90, 0.38), (0.70, 0.52)],
    ],
    "9": [[(0.88, 0.46), (0.30, 0.46), (0.12, 0.60), (0.12, 0.84), (0.30, 1.0), (0.72, 1.0), (0.88, 0.82), (0.88, 0.20), (0.70, 0.0), (0.26, 0.0)]],
    "-": [[(0.18, 0.50), (0.82, 0.50)]],
    "#": [[(0.28, 0.05), (0.40, 0.95)], [(0.62, 0.05), (0.74, 0.95)], [(0.12, 0.66), (0.90, 0.66)], [(0.08, 0.34), (0.86, 0.34)]],
    ".": [[(0.45, 0.04), (0.55, 0.04)]],
    " ": [],
}


def sdf_segment(px, py, x0, y0, x1, y1):
    vx = x1 - x0
    vy = y1 - y0
    wx = px - x0
    wy = py - y0
    len2 = vx * vx + vy * vy + 1e-12
    t = np.clip((wx * vx + wy * vy) / len2, 0.0, 1.0)
    dx = wx - t * vx
    dy = wy - t * vy
    return np.sqrt(dx * dx + dy * dy)


def blend_rgba(canvas, mask_alpha, color_rgba):
    """Alpha-blend solid color_rgba (0..255) onto float32 canvas (H, W, 4) in [0..1]."""
    a = np.clip(mask_alpha, 0.0, 1.0) * (color_rgba[3] / 255.0)
    for ch in range(3):
        c = color_rgba[ch] / 255.0
        canvas[..., ch] = canvas[..., ch] * (1.0 - a) + c * a
    canvas[..., 3] = np.clip(canvas[..., 3] + a * (1.0 - canvas[..., 3]), 0.0, 1.0)


def draw_sdf_text(
    canvas,
    text,
    x_center,
    y_center,
    char_w,
    char_h,
    spacing,
    stroke_px,
    color_rgba,
    italic_shear=0.0,
):
    """Draw anti-aliased SDF vector text onto canvas (H, W, 4) float32.
    Coordinate system: x in [0, W), y=0 at TOP of PNG (so we invert glyph y).
    """
    h, w, _ = canvas.shape
    text = text.upper()
    n = len(text)
    if n == 0:
        return
    total_w = n * char_w + (n - 1) * spacing
    x_start = x_center - total_w * 0.5
    y_bottom = y_center + char_h * 0.5

    pad = int(stroke_px * 2.5 + abs(italic_shear) * char_h + 6)
    x0_bb = max(0, int(x_start - pad))
    x1_bb = min(w, int(x_start + total_w + pad))
    y0_bb = max(0, int(y_center - char_h * 0.5 - pad))
    y1_bb = min(h, int(y_center + char_h * 0.5 + pad))
    if x1_bb <= x0_bb or y1_bb <= y0_bb:
        return

    yy, xx = np.mgrid[y0_bb:y1_bb, x0_bb:x1_bb].astype(np.float32)
    min_d = np.full(xx.shape, 1e6, dtype=np.float32)

    for idx, ch in enumerate(text):
        strokes = VECTOR_GLYPHS.get(ch, [])
        gx0 = x_start + idx * (char_w + spacing)
        for poly in strokes:
            for k in range(len(poly) - 1):
                u0, v0 = poly[k]
                u1, v1 = poly[k + 1]
                sx0 = gx0 + u0 * char_w + (v0 - 0.5) * italic_shear * char_h
                sy0 = y_bottom - v0 * char_h
                sx1 = gx0 + u1 * char_w + (v1 - 0.5) * italic_shear * char_h
                sy1 = y_bottom - v1 * char_h
                d = sdf_segment(xx, yy, sx0, sy0, sx1, sy1)
                np.minimum(min_d, d, out=min_d)

    aa = np.clip((stroke_px * 0.5 + 0.75 - min_d) / 1.5, 0.0, 1.0)
    sub = canvas[y0_bb:y1_bb, x0_bb:x1_bb]
    blend_rgba(sub, aa, color_rgba)


def draw_filled_polygon(canvas, pts_xy, color_rgba):
    """Fill a convex/concave polygon onto float32 canvas using scanline even-odd test."""
    h, w, _ = canvas.shape
    xs = [p[0] for p in pts_xy]
    ys = [p[1] for p in pts_xy]
    x0 = max(0, int(math.floor(min(xs))) - 1)
    x1 = min(w, int(math.ceil(max(xs))) + 2)
    y0 = max(0, int(math.floor(min(ys))) - 1)
    y1 = min(h, int(math.ceil(max(ys))) + 2)
    if x1 <= x0 or y1 <= y0:
        return

    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    inside = np.zeros(xx.shape, dtype=bool)
    n = len(pts_xy)
    for i in range(n):
        ax, ay = pts_xy[i]
        bx, by = pts_xy[(i + 1) % n]
        cond = ((ay > yy) != (by > yy)) & (
            xx < (bx - ax) * (yy - ay) / ((by - ay) + 1e-12) + ax
        )
        inside ^= cond

    sub = canvas[y0:y1, x0:x1]
    blend_rgba(sub, inside.astype(np.float32), color_rgba)


def draw_sdf_arc_text(
    canvas,
    text,
    cx,
    cy,
    radius,
    angle_center_rad,
    angular_span_rad,
    char_h,
    stroke_px,
    color_rgba,
    top_side=True,
):
    """Draw curved upright text along a circular arc (for tire sidewalls)."""
    h, w, _ = canvas.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dx = xx - cx
    dy = cy - yy  # y-up for standard polar math
    r = np.sqrt(dx * dx + dy * dy)
    theta = np.arctan2(dy, dx)

    # Unwrap angular difference relative to angle_center_rad
    dtheta = (theta - angle_center_rad + math.pi) % (2.0 * math.pi) - math.pi

    if top_side:
        # Reading left-to-right across the top: theta decreases left-to-right
        u_arc = (-dtheta / angular_span_rad) + 0.5
        v_rad = (r - (radius - char_h * 0.5)) / char_h
    else:
        # Reading left-to-right across the bottom: theta increases left-to-right
        u_arc = (dtheta / angular_span_rad) + 0.5
        v_rad = ((radius + char_h * 0.5) - r) / char_h

    # Map (u_arc, v_rad) into pixel-like coordinates for uniform stroke thickness
    arc_len = radius * angular_span_rad
    px = u_arc * arc_len
    py = v_rad * char_h

    text = text.upper()
    n = len(text)
    char_w = (arc_len * 0.78) / max(n, 1)
    spacing = (arc_len * 0.22) / max(n - 1, 1)
    x_start = 0.0

    # Restrict work to radial band
    band = (r >= radius - char_h * 0.85) & (r <= radius + char_h * 0.85) & (np.abs(dtheta) <= angular_span_rad * 0.65)
    if not np.any(band):
        return

    px_b = px[band]
    py_b = py[band]
    min_d = np.full(px_b.shape, 1e6, dtype=np.float32)

    for idx, ch in enumerate(text):
        strokes = VECTOR_GLYPHS.get(ch, [])
        gx0 = x_start + idx * (char_w + spacing)
        for poly in strokes:
            for k in range(len(poly) - 1):
                u0, v0 = poly[k]
                u1, v1 = poly[k + 1]
                d = sdf_segment(
                    px_b,
                    py_b,
                    gx0 + u0 * char_w,
                    v0 * char_h,
                    gx0 + u1 * char_w,
                    v1 * char_h,
                )
                np.minimum(min_d, d, out=min_d)

    mask = np.zeros((h, w), dtype=np.float32)
    mask[band] = np.clip((stroke_px * 0.5 + 0.75 - min_d) / 1.5, 0.0, 1.0)
    blend_rgba(canvas, mask, color_rgba)


# =============================================================================
# 3. PROCEDURAL LIVERY & TECHNICAL TEXTURE GENERATORS
# =============================================================================

def generate_all_textures(tex_dir):
    """Generate all PNG textures with NumPy, save to disk, load, and pack."""
    os.makedirs(tex_dir, exist_ok=True)
    textures = {}

    # 3.1 License Plate: "GT3-R #17" (EU style white plate with blue left bar)
    w, h = 1024, 256
    c = np.zeros((h, w, 4), dtype=np.float32)
    c[..., 0:3] = 0.94
    c[..., 3] = 1.0
    # Dark outer border
    border = 10
    c[:border, :, 0:3] = 0.08
    c[-border:, :, 0:3] = 0.08
    c[:, :border, 0:3] = 0.08
    c[:, -border:, 0:3] = 0.08
    # Blue EU strip on left
    c[border:-border, border:115, 0] = 0.06
    c[border:-border, border:115, 1] = 0.19
    c[border:-border, border:115, 2] = 0.62
    # Yellow EU star ring + "D" on blue strip
    draw_sdf_text(c, "D", 62, 185, 36, 52, 6, 8.0, (255, 255, 255, 255))
    yy, xx = np.mgrid[0:h, 0:w]
    for s in range(12):
        ang = 2.0 * math.pi * s / 12.0
        sx = 62 + 24 * math.cos(ang)
        sy = 78 + 24 * math.sin(ang)
        star = ((xx - sx) ** 2 + (yy - sy) ** 2) < 12.0
        c[star, 0:3] = (0.98, 0.85, 0.12)
    # Main plate text: GT3-R #17
    draw_sdf_text(
        c,
        "GT3-R #17",
        560,
        128,
        74,
        142,
        16,
        18.0,
        (16, 18, 22, 255),
        italic_shear=0.04,
    )
    plate_path = os.path.join(tex_dir, "license_plate.png")
    write_png_rgba(plate_path, (np.clip(c, 0, 1) * 255).astype(np.uint8))
    textures["plate"] = load_and_pack_image(plate_path, "sRGB")

    # 3.2 Door Livery Panel (#17 + GRAN TURISMO + DUNLOP + Angled D Arrow)
    w, h = 1536, 768
    c = np.zeros((h, w, 4), dtype=np.float32)  # transparent background
    # Number plate box on left/center of door
    draw_filled_polygon(c, [(130, 130), (540, 130), (500, 610), (90, 610)], (14, 16, 20, 255))
    # Yellow inner frame for #17
    draw_filled_polygon(c, [(145, 260), (500, 260), (475, 515), (120, 515)], (206, 226, 36, 255))
    # Top white/yellow banner inside box: GRAN TURISMO
    draw_sdf_text(c, "GRAN TURISMO", 332, 195, 22, 34, 6, 5.5, (238, 242, 246, 255), italic_shear=0.10)
    # Big bold #17
    draw_sdf_text(c, "17", 308, 390, 128, 188, 26, 30.0, (14, 16, 20, 255), italic_shear=0.12)
    # Bottom DUNLOP inside box
    draw_sdf_text(c, "DUNLOP", 295, 560, 38, 42, 10, 8.0, (226, 238, 42, 255), italic_shear=0.10)

    # Sweeping angled black D-arrow graphic to the right of #17
    # Outer black boomerang/arrow
    draw_filled_polygon(
        c,
        [(590, 110), (1030, 325), (1030, 385), (560, 650), (505, 650), (925, 355), (555, 110)],
        (14, 16, 20, 255),
    )
    # Inner filled arrow head with bold D
    draw_filled_polygon(
        c,
        [(625, 210), (885, 355), (625, 500)],
        (14, 16, 20, 255),
    )
    draw_filled_polygon(
        c,
        [(650, 250), (825, 355), (650, 460)],
        (206, 226, 36, 255),
    )
    draw_sdf_text(c, "D", 718, 355, 86, 112, 10, 20.0, (14, 16, 20, 255), italic_shear=0.08)

    # Rear diagonal dark accent bar leading into rear quarter
    draw_filled_polygon(
        c,
        [(1090, 180), (1440, 120), (1490, 650), (960, 650)],
        (14, 16, 20, 235),
    )
    draw_sdf_text(c, "GRAN TURISMO", 1240, 490, 22, 30, 5, 5.0, (226, 238, 42, 255), italic_shear=0.08)

    door_path = os.path.join(tex_dir, "door_livery.png")
    write_png_rgba(door_path, (np.clip(c, 0, 1) * 255).astype(np.uint8))
    textures["door_livery"] = load_and_pack_image(door_path, "sRGB")

    # 3.3 Windshield Sunstrip ("GRAN TURISMO")
    w, h = 1536, 256
    c = np.zeros((h, w, 4), dtype=np.float32)
    c[..., 0:3] = (0.04, 0.045, 0.055)
    c[..., 3] = 0.98
    # Thin lime-yellow bottom pinstripe
    c[-14:, :, 0:3] = (0.80, 0.89, 0.14)
    draw_sdf_text(c, "GRAN TURISMO", w * 0.5, h * 0.48, 66, 98, 22, 15.0, (242, 245, 248, 255), italic_shear=0.12)
    sunstrip_path = os.path.join(tex_dir, "sunstrip.png")
    write_png_rgba(sunstrip_path, (np.clip(c, 0, 1) * 255).astype(np.uint8))
    textures["sunstrip"] = load_and_pack_image(sunstrip_path, "sRGB")

    # 3.4 Nose "DUNLOP" Decal (transparent background, crisp bold black)
    w, h = 1024, 256
    c = np.zeros((h, w, 4), dtype=np.float32)
    # Small yellow-black Dunlop flying-D icon on left
    draw_filled_polygon(c, [(40, 75), (145, 128), (40, 181)], (14, 16, 20, 255))
    draw_filled_polygon(c, [(58, 96), (118, 128), (58, 160)], (220, 236, 40, 255))
    draw_sdf_text(c, "DUNLOP", 565, 128, 108, 134, 20, 26.0, (14, 16, 20, 255), italic_shear=0.14)
    nose_dunlop_path = os.path.join(tex_dir, "nose_dunlop.png")
    write_png_rgba(nose_dunlop_path, (np.clip(c, 0, 1) * 255).astype(np.uint8))
    textures["nose_dunlop"] = load_and_pack_image(nose_dunlop_path, "sRGB")

    # 3.5 Bumper "GRAN TURISMO" Decal (unclipped, crisp black on transparent)
    w, h = 1024, 256
    c = np.zeros((h, w, 4), dtype=np.float32)
    # Racing emblem bar above text
    draw_filled_polygon(c, [(170, 56), (340, 56), (325, 84), (155, 84)], (14, 16, 20, 255))
    draw_filled_polygon(c, [(360, 56), (510, 56), (495, 84), (345, 84)], (14, 16, 20, 255))
    draw_sdf_text(c, "GRAN TURISMO", 512, 152, 62, 82, 14, 14.0, (14, 16, 20, 255), italic_shear=0.10)
    bumper_gt_path = os.path.join(tex_dir, "bumper_gt.png")
    write_png_rgba(bumper_gt_path, (np.clip(c, 0, 1) * 255).astype(np.uint8))
    textures["bumper_gt"] = load_and_pack_image(bumper_gt_path, "sRGB")

    # 3.6 Tire Sidewall Texture (upright yellow "DUNLOP" arcs on dark rubber)
    w, h = 1024, 1024
    c = np.zeros((h, w, 4), dtype=np.float32)
    c[..., 0:3] = (0.045, 0.048, 0.052)
    c[..., 3] = 1.0
    # Subtle concentric molding rings
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    rr = np.sqrt((xx - 512.0) ** 2 + (yy - 512.0) ** 2)
    ring = ((np.abs(rr - 465.0) < 3.0) | (np.abs(rr - 340.0) < 2.5)).astype(np.float32)
    c[..., 0:3] += ring[..., None] * 0.015
    # Two upright yellow DUNLOP arcs (top and bottom)
    draw_sdf_arc_text(
        c,
        "DUNLOP",
        512.0,
        512.0,
        406.0,
        math.pi * 0.5,
        1.12,
        66.0,
        14.0,
        (238, 224, 24, 255),
        top_side=True,
    )
    draw_sdf_arc_text(
        c,
        "DUNLOP",
        512.0,
        512.0,
        406.0,
        -math.pi * 0.5,
        1.12,
        66.0,
        14.0,
        (238, 224, 24, 255),
        top_side=False,
    )
    # Yellow side accent dashes at left and right
    for ang_deg in [0, 180]:
        a0 = math.radians(ang_deg - 10)
        a1 = math.radians(ang_deg + 10)
        ang = np.arctan2(512.0 - yy, xx - 512.0)
        da = np.abs((ang - math.radians(ang_deg) + math.pi) % (2 * math.pi) - math.pi)
        dash = (np.abs(rr - 406.0) < 12.0) & (da < math.radians(9))
        c[dash, 0:3] = (0.93, 0.88, 0.10)
    tire_path = os.path.join(tex_dir, "tire_sidewall.png")
    write_png_rgba(tire_path, (np.clip(c, 0, 1) * 255).astype(np.uint8))
    textures["tire_sidewall"] = load_and_pack_image(tire_path, "sRGB")

    # 3.7 Cross-Drilled Brushed-Steel Brake Rotor Texture
    w, h = 1024, 1024
    c = np.zeros((h, w, 4), dtype=np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dx = xx - 512.0
    dy = yy - 512.0
    rr = np.sqrt(dx * dx + dy * dy)
    ang = np.arctan2(dy, dx)
    # Concentric brushed grooves
    grooves = 0.62 + 0.08 * np.sin(rr * 0.75) + 0.04 * np.sin(rr * 2.1 + 0.5)
    c[..., 0] = grooves * 0.96
    c[..., 1] = grooves * 0.97
    c[..., 2] = grooves * 1.00
    c[..., 3] = 1.0
    # Dark inner hat
    c[rr < 235.0, 0:3] = 0.12
    # Curved cross-drilled ventilation hole spirals
    for arm in range(18):
        base_a = 2.0 * math.pi * arm / 18.0
        for step in range(4):
            hr = 285.0 + step * 52.0
            ha = base_a + step * 0.075
            hx = 512.0 + hr * math.cos(ha)
            hy = 512.0 + hr * math.sin(ha)
            hole = ((xx - hx) ** 2 + (yy - hy) ** 2) < (10.5 ** 2)
            c[hole, 0:3] = 0.03
    rotor_path = os.path.join(tex_dir, "brake_rotor.png")
    write_png_rgba(rotor_path, (np.clip(c, 0, 1) * 255).astype(np.uint8))
    textures["brake_rotor"] = load_and_pack_image(rotor_path, "sRGB")

    # 3.8 Carbon Fiber 2x2 Twill Weave Tile
    w, h = 256, 256
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cell = 16.0
    ix = np.floor(xx / cell).astype(np.int32)
    iy = np.floor(yy / cell).astype(np.int32)
    fx = (xx % cell) / cell
    fy = (yy % cell) / cell
    phase = (ix + iy) % 4
    is_warp = phase < 2
    shade = np.where(
        is_warp,
        0.045 + 0.038 * np.sin(fx * math.pi),
        0.032 + 0.028 * np.sin(fy * math.pi),
    )
    c = np.zeros((h, w, 4), dtype=np.float32)
    c[..., 0] = shade * 0.92
    c[..., 1] = shade * 0.96
    c[..., 2] = shade * 1.08
    c[..., 3] = 1.0
    carbon_path = os.path.join(tex_dir, "carbon_twill.png")
    write_png_rgba(carbon_path, (np.clip(c, 0, 1) * 255).astype(np.uint8))
    textures["carbon_twill"] = load_and_pack_image(carbon_path, "sRGB")

    # 3.9 Glowing Digital Dash Telemetry Screen
    w, h = 512, 256
    c = np.zeros((h, w, 4), dtype=np.float32)
    c[..., 0:3] = (0.02, 0.03, 0.04)
    c[..., 3] = 1.0
    # Shift light LEDs across top
    for i in range(10):
        lx0 = 56 + i * 40
        col = (0.15, 0.95, 0.25) if i < 5 else ((0.98, 0.85, 0.12) if i < 8 else (0.98, 0.15, 0.12))
        c[18:40, lx0:lx0 + 28, 0:3] = col
    # Gear indicator & speed
    draw_sdf_text(c, "4", 256, 138, 86, 118, 10, 16.0, (240, 248, 255, 255))
    draw_sdf_text(c, "248", 108, 160, 34, 48, 8, 7.0, (90, 235, 130, 255))
    draw_sdf_text(c, "1.34", 408, 160, 30, 44, 6, 6.0, (250, 210, 60, 255))
    dash_path = os.path.join(tex_dir, "dash_screen.png")
    write_png_rgba(dash_path, (np.clip(c, 0, 1) * 255).astype(np.uint8))
    textures["dash_screen"] = load_and_pack_image(dash_path, "sRGB")

    return textures


# =============================================================================
# 4. PBR CYCLES MATERIALS (BLENDER 5.0.1 GUARDRAILS)
# =============================================================================

def build_materials(textures):
    mats = {}

    # 4.1 Metallic Acid Lime-Yellow Car Paint
    m = bpy.data.materials.new("Paint_LimeYellow")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 420.0
    noise.inputs["Detail"].default_value = 6.0
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    # Blender 5.0.1 guardrail: set elements[0]/[1] before any .new()
    ramp.color_ramp.elements[0].position = 0.25
    ramp.color_ramp.elements[0].color = hex_to_linear_rgba("#AEB816")
    ramp.color_ramp.elements[1].position = 0.85
    ramp.color_ramp.elements[1].color = hex_to_linear_rgba("#D6E324")
    layer_w = nt.nodes.new("ShaderNodeLayerWeight")
    layer_w.inputs["Blend"].default_value = 0.35
    mix_col = nt.nodes.new("ShaderNodeMix")
    mix_col.data_type = "RGBA"
    mix_col.inputs["B"].default_value = hex_to_linear_rgba("#8F9E10")
    nt.links.new(tex_coord.outputs["Object"], noise.inputs["Vector"])
    nt.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(layer_w.outputs["Facing"], mix_col.inputs["Factor"])
    nt.links.new(ramp.outputs["Color"], mix_col.inputs["A"])
    nt.links.new(mix_col.outputs["Result"], bsdf.inputs["Base Color"])
    set_bsdf_input(bsdf, "Metallic", 0.58)
    set_bsdf_input(bsdf, "Roughness", 0.19)
    set_bsdf_input(bsdf, "Coat Weight", 1.0)
    set_bsdf_input(bsdf, "Coat Roughness", 0.035)
    set_bsdf_input(bsdf, "Specular IOR Level", 0.58)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    mats["paint_yellow"] = m

    # 4.2 Deep Jet Matte-Carbon (#0D0F12) with 2x2 Twill Weave
    m = bpy.data.materials.new("Carbon_MatteJet")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (28.0, 28.0, 28.0)
    tex_img = nt.nodes.new("ShaderNodeTexImage")
    tex_img.image = textures["carbon_twill"]
    tex_img.projection = "BOX"
    tex_img.projection_blend = 0.2
    mix_dark = nt.nodes.new("ShaderNodeMix")
    mix_dark.data_type = "RGBA"
    mix_dark.inputs["Factor"].default_value = 0.55
    mix_dark.inputs["B"].default_value = hex_to_linear_rgba("#0D0F12")
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.08
    bump.inputs["Distance"].default_value = 0.002
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
    nt.links.new(mp.outputs["Vector"], tex_img.inputs["Vector"])
    nt.links.new(tex_img.outputs["Color"], mix_dark.inputs["A"])
    nt.links.new(mix_dark.outputs["Result"], bsdf.inputs["Base Color"])
    nt.links.new(tex_img.outputs["Color"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    set_bsdf_input(bsdf, "Metallic", 0.12)
    set_bsdf_input(bsdf, "Roughness", 0.34)
    set_bsdf_input(bsdf, "Coat Weight", 0.22)
    set_bsdf_input(bsdf, "Coat Roughness", 0.25)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    mats["carbon_matte"] = m

    # 4.3 Gloss Black Trim / Pillars / Headlight Bucket
    m = bpy.data.materials.new("Trim_GlossBlack")
    m.use_nodes = True
    bsdf = m.node_tree.nodes["Principled BSDF"]
    set_bsdf_input(bsdf, "Base Color", hex_to_linear_rgba("#0A0C0F"))
    set_bsdf_input(bsdf, "Metallic", 0.08)
    set_bsdf_input(bsdf, "Roughness", 0.14)
    set_bsdf_input(bsdf, "Coat Weight", 0.8)
    set_bsdf_input(bsdf, "Coat Roughness", 0.05)
    mats["gloss_black"] = m

    # 4.4 Matte Black Interior / Grille / Roll Cage
    m = bpy.data.materials.new("Interior_DarkMatte")
    m.use_nodes = True
    bsdf = m.node_tree.nodes["Principled BSDF"]
    set_bsdf_input(bsdf, "Base Color", hex_to_linear_rgba("#101216"))
    set_bsdf_input(bsdf, "Metallic", 0.05)
    set_bsdf_input(bsdf, "Roughness", 0.72)
    mats["interior_dark"] = m

    # 4.5 Satin-Black Forged Wheel Rim
    m = bpy.data.materials.new("Wheel_SatinBlack")
    m.use_nodes = True
    bsdf = m.node_tree.nodes["Principled BSDF"]
    set_bsdf_input(bsdf, "Base Color", hex_to_linear_rgba("#121418"))
    set_bsdf_input(bsdf, "Metallic", 0.82)
    set_bsdf_input(bsdf, "Roughness", 0.26)
    set_bsdf_input(bsdf, "Coat Weight", 0.30)
    set_bsdf_input(bsdf, "Coat Roughness", 0.18)
    mats["wheel_black"] = m

    # 4.6 Red Anodized Caliper / Harness / Center-Lock
    m = bpy.data.materials.new("Accent_RaceRed")
    m.use_nodes = True
    bsdf = m.node_tree.nodes["Principled BSDF"]
    set_bsdf_input(bsdf, "Base Color", hex_to_linear_rgba("#C8141A"))
    set_bsdf_input(bsdf, "Metallic", 0.35)
    set_bsdf_input(bsdf, "Roughness", 0.22)
    set_bsdf_input(bsdf, "Coat Weight", 0.85)
    set_bsdf_input(bsdf, "Coat Roughness", 0.08)
    mats["race_red"] = m

    # 4.7 Racing Harness Fabric Red
    m = bpy.data.materials.new("Harness_RedFabric")
    m.use_nodes = True
    bsdf = m.node_tree.nodes["Principled BSDF"]
    set_bsdf_input(bsdf, "Base Color", hex_to_linear_rgba("#B6181E"))
    set_bsdf_input(bsdf, "Metallic", 0.0)
    set_bsdf_input(bsdf, "Roughness", 0.85)
    mats["harness_red"] = m

    # 4.8 Tire Tread Rubber
    m = bpy.data.materials.new("Tire_Rubber")
    m.use_nodes = True
    bsdf = m.node_tree.nodes["Principled BSDF"]
    set_bsdf_input(bsdf, "Base Color", hex_to_linear_rgba("#15171A"))
    set_bsdf_input(bsdf, "Metallic", 0.0)
    set_bsdf_input(bsdf, "Roughness", 0.68)
    mats["tire_rubber"] = m

    # 4.9 Tire Sidewall with Upright Yellow DUNLOP Arcs
    m = bpy.data.materials.new("Tire_Sidewall_Dunlop")
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = textures["tire_sidewall"]
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    set_bsdf_input(bsdf, "Metallic", 0.0)
    set_bsdf_input(bsdf, "Roughness", 0.58)
    mats["tire_sidewall"] = m

    # 4.10 Cross-Drilled Brushed-Steel Brake Rotor
    m = bpy.data.materials.new("Brake_Rotor_Steel")
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = textures["brake_rotor"]
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    set_bsdf_input(bsdf, "Metallic", 0.92)
    set_bsdf_input(bsdf, "Roughness", 0.24)
    mats["brake_rotor"] = m

    # 4.11 Clear Automotive Glass with Light Path -> Is Shadow Ray Transparent Bypass
    def make_clear_glass(name, tint_hex, transmission=0.92, roughness=0.025):
        mg = bpy.data.materials.new(name)
        mg.use_nodes = True
        nt = mg.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        set_bsdf_input(bsdf, "Base Color", hex_to_linear_rgba(tint_hex))
        set_bsdf_input(bsdf, "Metallic", 0.0)
        set_bsdf_input(bsdf, "Roughness", roughness)
        set_bsdf_input(bsdf, "IOR", 1.50)
        set_bsdf_input(bsdf, "Transmission Weight", transmission)
        set_bsdf_input(bsdf, "Coat Weight", 1.0)
        set_bsdf_input(bsdf, "Coat Roughness", 0.01)

        transp = nt.nodes.new("ShaderNodeBsdfTransparent")
        transp.inputs["Color"].default_value = (0.96, 0.98, 1.0, 1.0)
        lp = nt.nodes.new("ShaderNodeLightPath")
        mix_sh = nt.nodes.new("ShaderNodeMixShader")
        nt.links.new(lp.outputs["Is Shadow Ray"], mix_sh.inputs["Fac"])
        nt.links.new(bsdf.outputs["BSDF"], mix_sh.inputs[1])
        nt.links.new(transp.outputs["BSDF"], mix_sh.inputs[2])
        nt.links.new(mix_sh.outputs["Shader"], out.inputs["Surface"])
        return mg

    mats["glass_cabin"] = make_clear_glass("Glass_Cabin", "#DCE4EA", transmission=0.88, roughness=0.02)
    mats["glass_headlight"] = make_clear_glass("Glass_HeadlightLens", "#FAFCFF", transmission=0.96, roughness=0.012)
    mats["glass_taillight"] = make_clear_glass("Glass_TaillightLens", "#4A0A0C", transmission=0.85, roughness=0.02)

    # 4.12 Emissive LED Matrix Headlight & Red Taillight
    m = bpy.data.materials.new("LED_HeadlightWhite")
    m.use_nodes = True
    bsdf = m.node_tree.nodes["Principled BSDF"]
    set_bsdf_input(bsdf, "Base Color", (0.95, 0.98, 1.0, 1.0))
    set_bsdf_input(bsdf, "Emission Color", (0.92, 0.96, 1.0, 1.0))
    set_bsdf_input(bsdf, "Emission Strength", 16.0)
    mats["led_white"] = m

    m = bpy.data.materials.new("LED_TaillightRed")
    m.use_nodes = True
    bsdf = m.node_tree.nodes["Principled BSDF"]
    set_bsdf_input(bsdf, "Base Color", (0.9, 0.04, 0.04, 1.0))
    set_bsdf_input(bsdf, "Emission Color", (1.0, 0.04, 0.03, 1.0))
    set_bsdf_input(bsdf, "Emission Strength", 14.0)
    mats["led_red"] = m

    # 4.13 Chrome / Titanium Exhaust / Machined Aluminum
    m = bpy.data.materials.new("Metal_Chrome")
    m.use_nodes = True
    bsdf = m.node_tree.nodes["Principled BSDF"]
    set_bsdf_input(bsdf, "Base Color", (0.86, 0.88, 0.92, 1.0))
    set_bsdf_input(bsdf, "Metallic", 1.0)
    set_bsdf_input(bsdf, "Roughness", 0.08)
    mats["chrome"] = m

    m = bpy.data.materials.new("Metal_TitaniumExhaust")
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    cr = nt.nodes.new("ShaderNodeValToRGB")
    cr.color_ramp.elements[0].position = 0.0
    cr.color_ramp.elements[0].color = hex_to_linear_rgba("#3858A8")  # heat-tinted blue tip
    cr.color_ramp.elements[1].position = 1.0
    cr.color_ramp.elements[1].color = hex_to_linear_rgba("#B8A488")  # warm titanium
    e_mid = cr.color_ramp.elements.new(0.42)
    e_mid.color = hex_to_linear_rgba("#8A6278")
    nt.links.new(tc.outputs["Generated"], sep.inputs["Vector"])
    nt.links.new(sep.outputs["Y"], cr.inputs["Fac"])
    nt.links.new(cr.outputs["Color"], bsdf.inputs["Base Color"])
    set_bsdf_input(bsdf, "Metallic", 0.95)
    set_bsdf_input(bsdf, "Roughness", 0.22)
    mats["titanium"] = m

    # 4.14 Textured Decal Materials (Alpha-cutout or Opaque)
    def make_decal_mat(name, image, alpha_blend=True, roughness=0.20, metallic=0.10, emissive=0.0):
        md = bpy.data.materials.new(name)
        md.use_nodes = True
        nt = md.node_tree
        bsdf = nt.nodes["Principled BSDF"]
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = image
        tex.extension = "CLIP"
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
        if alpha_blend:
            nt.links.new(tex.outputs["Alpha"], bsdf.inputs["Alpha"])
        set_bsdf_input(bsdf, "Roughness", roughness)
        set_bsdf_input(bsdf, "Metallic", metallic)
        set_bsdf_input(bsdf, "Coat Weight", 0.65 if emissive == 0.0 else 0.1)
        set_bsdf_input(bsdf, "Coat Roughness", 0.06)
        if emissive > 0.0:
            nt.links.new(tex.outputs["Color"], bsdf.inputs["Emission Color"])
            set_bsdf_input(bsdf, "Emission Strength", emissive)
        return md

    mats["decal_plate"] = make_decal_mat("Decal_LicensePlate", textures["plate"], alpha_blend=False, roughness=0.22)
    mats["decal_door"] = make_decal_mat("Decal_Door17", textures["door_livery"], alpha_blend=True, roughness=0.22)
    mats["decal_sunstrip"] = make_decal_mat("Decal_Sunstrip", textures["sunstrip"], alpha_blend=True, roughness=0.18)
    mats["decal_nose_dunlop"] = make_decal_mat("Decal_NoseDunlop", textures["nose_dunlop"], alpha_blend=True, roughness=0.22)
    mats["decal_bumper_gt"] = make_decal_mat("Decal_BumperGT", textures["bumper_gt"], alpha_blend=True, roughness=0.22)
    mats["dash_screen"] = make_decal_mat("Dash_TelemetryScreen", textures["dash_screen"], alpha_blend=False, roughness=0.10, emissive=5.5)

    return mats


# =============================================================================
# 5. GEOMETRY HELPERS (LOFTING, ORIENTED DECAL PANELS, TUBES)
# =============================================================================

def add_tube_path(bm, points, radius, segments=10, closed=False):
    """Add a smooth cylindrical tube along a 3D polyline into bmesh."""
    rings = []
    n = len(points)
    for i, p in enumerate(points):
        p_vec = Vector(p)
        if i == 0:
            tangent = (Vector(points[1]) - p_vec).normalized()
        elif i == n - 1:
            tangent = (p_vec - Vector(points[-2])).normalized()
        else:
            tangent = (Vector(points[i + 1]) - Vector(points[i - 1])).normalized()
        up = Vector((0, 0, 1)) if abs(tangent.z) < 0.92 else Vector((1, 0, 0))
        side = tangent.cross(up).normalized()
        binorm = side.cross(tangent).normalized()
        ring = []
        for s in range(segments):
            a = 2.0 * math.pi * s / segments
            v = bm.verts.new(p_vec + (side * math.cos(a) + binorm * math.sin(a)) * radius)
            ring.append(v)
        rings.append(ring)

    count = n if closed else n - 1
    for i in range(count):
        r0 = rings[i]
        r1 = rings[(i + 1) % n]
        for s in range(segments):
            s_next = (s + 1) % segments
            bm.faces.new((r0[s], r0[s_next], r1[s_next], r1[s]))


def build_curved_decal_panel(
    name,
    eval_point_fn,
    u_steps,
    v_steps,
    mat,
    parent,
    collection,
):
    """Create a curved UV-mapped decal quad grid from eval_point_fn(u, v) -> Vector.
    u in [0, 1] reads LEFT -> RIGHT as viewed from outside.
    v in [0, 1] reads BOTTOM -> TOP as viewed from outside.
    This guarantees upright, readable, un-mirrored text on both sides of the car.
    """
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    grid = []
    for j in range(v_steps + 1):
        v = j / v_steps
        row = []
        for i in range(u_steps + 1):
            u = i / u_steps
            pt = eval_point_fn(u, v)
            row.append(bm.verts.new(pt))
        grid.append(row)

    for j in range(v_steps):
        for i in range(u_steps):
            v00 = grid[j][i]
            v10 = grid[j][i + 1]
            v11 = grid[j + 1][i + 1]
            v01 = grid[j + 1][i]
            f = bm.faces.new((v00, v10, v11, v01))
            uvs = [
                (i / u_steps, j / v_steps),
                ((i + 1) / u_steps, j / v_steps),
                ((i + 1) / u_steps, (j + 1) / v_steps),
                (i / u_steps, (j + 1) / v_steps),
            ]
            for loop, uv in zip(f.loops, uvs):
                loop[uv_layer].uv = uv

    return create_mesh_object(name, bm, mat=mat, parent=parent, smooth=True, collection=collection)


# =============================================================================
# 6. PORSCHE 911 GT3 R BODY PROFILE FUNCTIONS
# =============================================================================

# Car dimensional anchors (meters):
# +Y = Front, -Y = Rear, +X = Right, -X = Left, +Z = Up
FRONT_AXLE_Y = 1.34
REAR_AXLE_Y = -1.16
FRONT_TIRE_R = 0.335
REAR_TIRE_R = 0.350
FRONT_TRACK_X = 0.855
REAR_TRACK_X = 0.875


def smoothstep(edge0, edge1, x):
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0 + 1e-12)))
    return t * t * (3.0 - 2.0 * t)


def body_half_width(y):
    """Widebody Porsche 911 GT3 R half-width along Y."""
    w = 0.90
    # Nose taper
    if y > 1.72:
        t = smoothstep(1.72, 2.26, y)
        w = 0.99 * (1.0 - 0.14 * t * t)
    # Front widebody fender flare around Y = +1.34
    elif y > 0.72:
        flare = math.exp(-((y - 1.34) / 0.42) ** 2)
        w = 0.905 + 0.105 * flare
    # Sculpted door waist
    elif y > -0.58:
        w = 0.905 + 0.025 * smoothstep(0.10, -0.58, y)
    # Iconic wide Porsche 911 rear haunches around Y = -1.16
    elif y > -1.85:
        flare = math.exp(-((y + 1.15) / 0.46) ** 2)
        w = 0.925 + 0.115 * flare
    # Rear bumper taper
    else:
        t = smoothstep(-1.85, -2.24, y)
        w = 0.945 * (1.0 - 0.10 * t * t)
    return w


def body_belt_z(y):
    """Beltline / fender shoulder height Z(y)."""
    if y >= 0.86:
        # Front fender crown peaking at Y=1.42, sloping smoothly to nose at Y=2.24
        t = smoothstep(0.86, 2.24, y)
        crown = 0.065 * math.exp(-((y - 1.42) / 0.38) ** 2)
        return 0.805 * (1.0 - 0.50 * (t ** 1.65)) + crown
    elif y >= -0.55:
        # Rising subtly along door into rear haunch
        t = smoothstep(0.86, -0.55, y)
        return 0.805 + 0.055 * t
    else:
        # Rear haunch crest & gentle slope to rear tail
        t = smoothstep(-0.55, -2.24, y)
        haunch = 0.045 * math.exp(-((y + 1.05) / 0.45) ** 2)
        return 0.860 + haunch - 0.065 * (t ** 1.5)


def body_centerline_z(y):
    """Centerline height Z(y) along hood, cowl, and rear deck (excluding cabin roof)."""
    if y >= 0.86:
        # Classic 911 low center hood between higher fenders
        t = smoothstep(0.86, 2.24, y)
        return 0.775 * (1.0 - 0.52 * (t ** 1.55))
    elif y >= -1.58:
        # Under-cabin cowl / engine cover baseline
        return 0.80
    else:
        # Rear deck & subtle ducktail
        t = smoothstep(-1.58, -2.22, y)
        duck = 0.025 * math.exp(-((y + 2.12) / 0.14) ** 2)
        return 0.895 - 0.085 * t + duck


def roof_profile_z(y):
    """Iconic curved Porsche 911 teardrop roofline Z(y) for y in [-1.72, +0.86]."""
    if y > 0.20:
        # Windshield rake from cowl (0.86, 0.80) to header (0.20, 1.242)
        t = (0.86 - y) / (0.86 - 0.20)
        return 0.800 + 0.442 * (t ** 0.90)
    elif y > -0.15:
        # Smooth roof crown arching gently to 1.276
        t = (0.20 - y) / 0.35
        return 1.242 + 0.034 * math.sin(t * math.pi * 0.75)
    else:
        # Continuous 911 teardrop fastback sweep from (-0.15, 1.272) to (-1.72, 0.885)
        t = max(0.0, min(1.0, (-0.15 - y) / (-0.15 - (-1.72))))
        return 1.272 - 0.387 * (t ** 1.38)


def roof_half_width(y):
    """Greenhouse roof rail half-width along Y (tapers smoothly toward rear teardrop)."""
    if y > 0.20:
        t = (0.86 - y) / 0.66
        return 0.71 - 0.145 * t
    elif y > -0.35:
        return 0.565 - 0.015 * smoothstep(0.20, -0.35, y)
    else:
        t = smoothstep(-0.35, -1.72, y)
        return 0.550 - 0.045 * t + 0.095 * (t ** 2.2)


def wheel_arch_cutout_z(y):
    """Returns minimum rocker Z at y, lifting cleanly over front & rear wheel arches."""
    z_base = 0.115
    # Front wheel arch
    dy_f = abs(y - FRONT_AXLE_Y)
    r_f = 0.380
    if dy_f < r_f:
        z_arch = FRONT_TIRE_R + math.sqrt(max(0.0, r_f * r_f - dy_f * dy_f))
        z_base = max(z_base, min(z_arch, 0.695))
    # Rear wheel arch
    dy_r = abs(y - REAR_AXLE_Y)
    r_r = 0.395
    if dy_r < r_r:
        z_arch = REAR_TIRE_R + math.sqrt(max(0.0, r_r * r_r - dy_r * dy_r))
        z_base = max(z_base, min(z_arch, 0.735))
    return z_base


# =============================================================================
# 7. MAIN CAR ASSEMBLY BUILDERS
# =============================================================================

def build_main_body_shell(mats, parent, collection):
    """Build the sculpted Porsche 911 GT3 R lower body, widebody fenders,
    deep U-shaped hood air extractor, recessed headlight buckets, and rear fascia.
    """
    bm = bmesh.new()

    # Longitudinal Y stations (dense around nose, headlights, arches, and rear)
    y_stations = [
        2.24, 2.20, 2.12, 2.02, 1.90, 1.78, 1.66, 1.54, 1.42, 1.30,
        1.18, 1.06, 0.94, 0.84, 0.68, 0.48, 0.25, 0.00, -0.25, -0.48,
        -0.66, -0.82, -0.98, -1.14, -1.30, -1.46, -1.62, -1.78, -1.94,
        -2.08, -2.18, -2.23,
    ]
    # Transverse profile parameter u in [0..1] for right half (+X):
    # u=0: centerline top -> u=0.45: fender shoulder -> u=0.75: mid side -> u=1.0: rocker/arch bottom
    u_vals = [0.0, 0.12, 0.24, 0.36, 0.46, 0.56, 0.66, 0.76, 0.88, 1.0]

    # Build both sides (+1 right, -1 left) seamlessly across centerline
    ring_verts = []
    for y in y_stations:
        hw = body_half_width(y)
        zb = body_belt_z(y)
        zc = body_centerline_z(y)
        z_low = wheel_arch_cutout_z(y)
        if y > 1.76:
            z_low = max(z_low, 0.11 + 0.04 * smoothstep(1.76, 2.24, y))
        elif y < -1.75:
            z_low = max(z_low, 0.14 + 0.16 * smoothstep(-1.75, -2.23, y))

        # Full cross section from left bottom -> left shoulder -> center -> right shoulder -> right bottom
        row = []
        # Left side: u from 1.0 down to 0.12
        # Center: u = 0.0
        # Right side: u from 0.12 up to 1.0
        signed_us = [(-1.0, u) for u in reversed(u_vals[1:])] + [(0.0, 0.0)] + [(1.0, u) for u in u_vals[1:]]

        for side, u in signed_us:
            if u <= 0.46:
                # Top deck / hood / fender crown
                t = u / 0.46
                x = side * hw * (0.86 * t)
                # Classic 911 frog-eye front fender valley between center hood and outer fender
                fender_bump = 0.0
                if y > 0.86:
                    fender_bump = 0.055 * math.sin(t * math.pi) * math.exp(-((y - 1.48) / 0.48) ** 2)
                z = zc * (1.0 - t) + zb * t + fender_bump

                # Deep curved U-shaped hood air extractor (Y in [1.04, 1.68], |X| < 0.34)
                if 1.00 <= y <= 1.72 and abs(x) < 0.38:
                    uy = math.sin(smoothstep(1.00, 1.72, y) * math.pi)
                    ux = 1.0 - smoothstep(0.24, 0.37, abs(x))
                    # U-shape curve: deeper toward rear of vent, curved forward lip
                    z -= 0.115 * uy * ux

                # Cabin cockpit cutout: push interior deck floor down cleanly between windshield & rear deck
                if -1.52 < y < 0.80 and abs(x) < hw * 0.72:
                    z = min(z, 0.78)
            else:
                # Sculpted tumblehome / side body down to rocker/wheel arch
                t = (u - 0.46) / 0.54
                bulge = math.sin(t * math.pi) * 0.065
                x = side * hw * (0.86 + 0.14 * math.sin(t * math.pi * 0.75) + bulge - 0.07 * (t ** 2))
                z = zb * (1.0 - t) + z_low * t

                # Smooth recessed D-shaped rear brake scoop ahead of rear wheel arch
                if -0.84 <= y <= -0.56 and 0.42 <= z <= 0.74:
                    sy = math.sin(smoothstep(-0.84, -0.56, y) * math.pi)
                    sz = math.sin(smoothstep(0.42, 0.74, z) * math.pi)
                    x -= side * 0.085 * sy * sz

                # Front nose radiator mouth recess
                if y > 2.12 and z < 0.38 and abs(x) < 0.66:
                    y_recess = smoothstep(2.12, 2.24, y) * (1.0 - smoothstep(0.56, 0.67, abs(x)))
                    y_pt = y - 0.11 * y_recess
                    row.append(bm.verts.new((x, y_pt, z)))
                    continue

            # Recessed oval headlight bucket on front fenders (NEVER covered by yellow paint!)
            y_out = y
            z_out = z
            x_out = x
            if side != 0.0 and 1.48 <= y <= 1.92 and abs(x) >= 0.48:
                hl_cx = side * 0.67
                hl_cy = 1.69
                hl_cz = 0.64
                du = (x - hl_cx) / 0.145
                dv = (y - hl_cy) / 0.185
                dist2 = du * du + dv * dv
                if dist2 < 1.0 and z > 0.48:
                    depth = (1.0 - dist2) ** 0.75
                    z_out -= 0.085 * depth
                    y_out -= 0.045 * depth

            row.append(bm.verts.new((x_out, y_out, z_out)))
        ring_verts.append(row)

    # Material slots on main body:
    # 0 = paint_yellow, 1 = carbon_matte, 2 = gloss_black
    mat_list = [mats["paint_yellow"], mats["carbon_matte"], mats["gloss_black"]]

    n_rings = len(ring_verts)
    n_cols = len(ring_verts[0])
    for r in range(n_rings - 1):
        for c in range(n_cols - 1):
            v00 = ring_verts[r][c]
            v10 = ring_verts[r + 1][c]
            v11 = ring_verts[r + 1][c + 1]
            v01 = ring_verts[r][c + 1]
            f = bm.faces.new((v00, v10, v11, v01))
            center = f.calc_center_median()
            cx, cy, cz = center.x, center.y, center.z

            # Assign materials to match reference livery precisely!
            mat_idx = 0  # default lime-yellow

            # 1) Recessed headlight buckets -> gloss black
            if 1.50 <= cy <= 1.90 and abs(cx) > 0.51 and cz > 0.48:
                du = (abs(cx) - 0.67) / 0.145
                dv = (cy - 1.69) / 0.185
                if du * du + dv * dv < 0.96:
                    mat_idx = 2

            # 2) Hood U-shaped air extractor + twin matte-carbon racing stripes
            elif 0.88 <= cy <= 2.08 and cz > 0.40:
                if 1.02 <= cy <= 1.70 and abs(cx) < 0.34:
                    mat_idx = 1  # carbon hood extractor
                elif 0.14 <= abs(cx) <= 0.33 and cy <= 1.96:
                    mat_idx = 1  # twin matte-carbon hood stripes

            # 3) Front radiator mouth & lower bumper intake -> matte carbon
            elif cy > 2.05 and cz < 0.38 and abs(cx) < 0.72:
                mat_idx = 1

            # 4) Rear quarter matte-carbon diagonal swoosh (matching reference photo!)
            elif cy < -0.58:
                # Diagonal boundary sweeping from rear fender arch forward-down to rocker
                diag_y = -0.68 - (cz - 0.35) * 0.85
                if cy < diag_y and (abs(cx) > 0.62 or cz < 0.44):
                    mat_idx = 1
                # D-shaped scoop interior -> matte carbon
                if -0.84 <= cy <= -0.56 and 0.42 <= cz <= 0.74 and abs(cx) > 0.78:
                    mat_idx = 1
                # Rear tail recessed taillight zone -> gloss black
                if cy < -2.14 and 0.58 <= cz <= 0.78:
                    mat_idx = 2

            # 5) Under-cabin cockpit opening -> dark matte
            if -1.52 < cy < 0.80 and abs(cx) < 0.62:
                mat_idx = 1

            f.material_index = mat_idx

    # Close rear transom cleanly
    rear_row = ring_verts[-1]
    mid_rear = bm.verts.new((0.0, -2.23, 0.52))
    for c in range(n_cols - 1):
        f = bm.faces.new((rear_row[c], mid_rear, rear_row[c + 1]))
        f.material_index = 1

    # Close front nose under-lip
    front_row = ring_verts[0]
    mid_front = bm.verts.new((0.0, 2.15, 0.24))
    for c in range(n_cols - 1):
        f = bm.faces.new((front_row[c + 1], mid_front, front_row[c]))
        f.material_index = 1

    body_obj = create_mesh_object("Body_MainShell", bm, mat=mat_list, parent=parent, smooth=True, collection=collection)
    sub = body_obj.modifiers.new("Subsurf", type="SUBSURF")
    sub.levels = 2
    sub.render_levels = 2
    return body_obj


def build_greenhouse_and_glass(mats, parent, collection):
    """Build the iconic Porsche 911 teardrop roofline, matte-carbon roof,
    A/B/C pillars, rounded teardrop quarter-glass, and clear windshield/windows.
    """
    objs = []

    # 1) Matte-Carbon Teardrop Roof Panel + Rear Fastback Pillars
    bm = bmesh.new()
    y_roof = [0.22, 0.08, -0.08, -0.26, -0.46, -0.68, -0.92, -1.16, -1.40, -1.62]
    rings = []
    for y in y_roof:
        rw = roof_half_width(y)
        rz = roof_profile_z(y)
        row = []
        for s in np.linspace(-1.0, 1.0, 9):
            x = s * rw
            crown = 0.022 * (1.0 - s * s)
            row.append(bm.verts.new((x, y, rz + crown)))
        rings.append(row)
    for r in range(len(rings) - 1):
        for c in range(len(rings[0]) - 1):
            f = bm.faces.new((rings[r][c], rings[r + 1][c], rings[r + 1][c + 1], rings[r][c + 1]))
            # Roof center is matte carbon (0), rear glass window section is glass (1)
            cy = f.calc_center_median().y
            cx = abs(f.calc_center_median().x)
            if -1.56 < cy < -0.58 and cx < roof_half_width(cy) * 0.78:
                f.material_index = 1
            else:
                f.material_index = 0

    roof_obj = create_mesh_object(
        "Roof_TeardropPanel",
        bm,
        mat=[mats["carbon_matte"], mats["glass_cabin"]],
        parent=parent,
        smooth=True,
        collection=collection,
    )
    sub = roof_obj.modifiers.new("Subsurf", type="SUBSURF")
    sub.levels = 2
    sub.render_levels = 2
    objs.append(roof_obj)

    # 2) Curved Windshield Glass (Cowl Y=+0.86 to Roof Header Y=+0.22)
    bm = bmesh.new()
    y_ws = np.linspace(0.86, 0.22, 8)
    ws_rings = []
    for y in y_ws:
        rw = roof_half_width(y)
        rz = roof_profile_z(y)
        row = []
        for s in np.linspace(-1.0, 1.0, 11):
            x = s * rw
            # Realistic windshield wrap curvature
            y_wrap = y - 0.055 * (s * s)
            z_wrap = rz + 0.015 * (1.0 - s * s)
            row.append(bm.verts.new((x, y_wrap, z_wrap)))
        ws_rings.append(row)
    for r in range(len(ws_rings) - 1):
        for c in range(len(ws_rings[0]) - 1):
            bm.faces.new((ws_rings[r][c], ws_rings[r + 1][c], ws_rings[r + 1][c + 1], ws_rings[r][c + 1]))
    ws_obj = create_mesh_object("Glass_Windshield", bm, mat=mats["glass_cabin"], parent=parent, smooth=True, collection=collection)
    objs.append(ws_obj)

    # 3) Windshield "GRAN TURISMO" Sunstrip (conformal decal at top of windshield)
    def sunstrip_pt(u, v):
        # u: 0 (left) -> 1 (right) when viewed from front (+Y looking -Y, left is +X? Wait!)
        # Viewed from FRONT looking at the windshield (camera at +Y looking -Y):
        # Screen LEFT is +X (passenger side), Screen RIGHT is -X (driver side)!
        # Let's verify: Camera at (0, +4, 1) looking at (0, 0, 1), up = +Z.
        # Forward = (0, -1, 0). Right = Forward x Up = (0,-1,0) x (0,0,1) = (-1, 0, 0) = -X!
        # So from the front, u=0 -> +X, u=1 -> -X!
        s = 1.0 - 2.0 * u  # +1 on screen-left (+X) to -1 on screen-right (-X)
        y = 0.36 - v * 0.14
        rw = roof_half_width(y) * 0.96
        rz = roof_profile_z(y)
        x = s * rw
        y_wrap = y - 0.055 * (s * s) + 0.004
        z_wrap = rz + 0.015 * (1.0 - s * s) + 0.004
        return Vector((x, y_wrap, z_wrap))

    objs.append(build_curved_decal_panel("Decal_Sunstrip", sunstrip_pt, 16, 4, mats["decal_sunstrip"], parent, collection))

    # 4) Smooth Side Windows + Rounded Teardrop Quarter-Glass & A/B/C Pillars (Both Sides)
    for side, tag in [(-1.0, "L"), (1.0, "R")]:
        # Side glass surface following exact curved 911 teardrop DLO
        bm = bmesh.new()
        y_sw = np.linspace(0.76, -1.26, 16)
        sw_rings = []
        for y in y_sw:
            rw = roof_half_width(y)
            rz = roof_profile_z(y)
            zb = body_belt_z(y)
            hw = body_half_width(y) * 0.87
            # Taper window height cleanly at front cowl and rear teardrop tip
            top_z = rz - 0.025
            bot_z = zb + 0.015
            if top_z < bot_z + 0.02:
                top_z = bot_z + 0.02
            row = []
            for t in np.linspace(0.0, 1.0, 5):
                # Smooth tumblehome curve from beltline up to roof rail
                z = bot_z * (1.0 - t) + top_z * t
                x = side * (hw * (1.0 - t) + rw * t + 0.022 * math.sin(t * math.pi))
                row.append(bm.verts.new((x, y, z)))
            sw_rings.append(row)
        for r in range(len(sw_rings) - 1):
            for c in range(len(sw_rings[0]) - 1):
                bm.faces.new((sw_rings[r][c], sw_rings[r + 1][c], sw_rings[r + 1][c + 1], sw_rings[r][c + 1]))
        objs.append(create_mesh_object(f"Glass_SideWindow_{tag}", bm, mat=mats["glass_cabin"], parent=parent, smooth=True, collection=collection))

        # Sculpted A-Pillar, Roof Arch Trim, C-Pillar & B-Pillar Divider
        bm_p = bmesh.new()
        # Continuous curved teardrop upper DLO frame
        arch_pts = []
        for y in np.linspace(0.84, -1.36, 18):
            rw = roof_half_width(y) + 0.012
            rz = roof_profile_z(y) - 0.008
            arch_pts.append((side * rw, y - 0.03 * (1.0 if y > 0.3 else 0.0), rz))
        add_tube_path(bm_p, arch_pts, radius=0.028, segments=10)

        # Rounded rear teardrop lower return (C-pillar corner -> beltline)
        c_pts = [
            (side * (roof_half_width(-1.34) + 0.01), -1.34, roof_profile_z(-1.34) - 0.01),
            (side * (body_half_width(-1.44) * 0.80), -1.44, body_belt_z(-1.44) + 0.08),
            (side * (body_half_width(-1.26) * 0.86), -1.26, body_belt_z(-1.26) + 0.02),
            (side * (body_half_width(-0.85) * 0.87), -0.85, body_belt_z(-0.85) + 0.015),
        ]
        add_tube_path(bm_p, c_pts, radius=0.030, segments=10)

        # B-pillar vertical divider bar between door glass and rounded quarter-glass
        y_b = -0.34
        b_pts = [
            (side * (body_half_width(y_b) * 0.875), y_b, body_belt_z(y_b) + 0.01),
            (side * (roof_half_width(y_b) + 0.015), y_b - 0.04, roof_profile_z(y_b) - 0.02),
        ]
        add_tube_path(bm_p, b_pts, radius=0.024, segments=8)

        # Windshield wiper resting cleanly on glass
        if side < 0:
            wiper_pts = [
                (0.02, 0.84, 0.82),
                (-0.18, 0.64, 0.96),
                (-0.36, 0.44, 1.09),
            ]
            add_tube_path(bm_p, wiper_pts, radius=0.008, segments=6)

        objs.append(create_mesh_object(f"Trim_Pillars_{tag}", bm_p, mat=mats["gloss_black"], parent=parent, smooth=True, collection=collection))

    return objs


def build_headlights_and_taillight(mats, parent, collection):
    """Build unobstructed recessed multi-element LED Matrix headlights (clearly
    visible through crystal-clear lens glass) and full-width curved LED taillight bar.
    """
    objs = []

    for side, tag in [(-1.0, "L"), (1.0, "R")]:
        cx = side * 0.67
        cy = 1.69
        cz = 0.645
        # Local headlight frame tilted rearward (~34 deg) and slightly outward (~12 deg)
        rot = Euler((math.radians(-34.0), math.radians(side * 12.0), math.radians(-side * 8.0)), "XYZ").to_matrix()
        origin = Vector((cx, cy, cz))

        # 1) Dark-chrome internal bezel & reflector housing
        bm_h = bmesh.new()
        bmesh.ops.create_uvsphere(bm_h, u_segments=24, v_segments=14, radius=1.0)
        for v in bm_h.verts:
            # Flatten into shallow oval dish inside bucket
            v.co.x *= 0.115
            v.co.y *= 0.155
            v.co.z = min(v.co.z * 0.045, 0.0) - 0.032
            v.co = origin + rot @ v.co
        objs.append(create_mesh_object(f"Headlight_Housing_{tag}", bm_h, mat=mats["gloss_black"], parent=parent, smooth=True, collection=collection))

        # 2) Central Matrix Projector Lens + Chrome Bezel Ring
        bm_p = bmesh.new()
        bmesh.ops.create_uvsphere(bm_p, u_segments=18, v_segments=10, radius=0.034)
        for v in bm_p.verts:
            v.co.z = v.co.z * 0.65 - 0.015
            v.co = origin + rot @ v.co
        objs.append(create_mesh_object(f"Headlight_Projector_{tag}", bm_p, mat=mats["led_white"], parent=parent, smooth=True, collection=collection))

        # 3) 4 Signature Porsche Quad-LED DRL Modules arranged around the projector
        bm_led = bmesh.new()
        drl_offsets = [
            (-0.052, 0.058),
            (0.052, 0.058),
            (-0.055, -0.058),
            (0.055, -0.058),
        ]
        for ox, oy in drl_offsets:
            m_loc = Matrix.Translation(Vector((ox, oy, -0.010))) @ Matrix.Diagonal((0.022, 0.012, 0.010, 1.0))
            bmesh.ops.create_cube(bm_led, size=1.0, matrix=m_loc)
        for v in bm_led.verts:
            v.co = origin + rot @ v.co
        objs.append(create_mesh_object(f"Headlight_QuadLED_{tag}", bm_led, mat=mats["led_white"], parent=parent, smooth=True, collection=collection))

        # 4) Flush Curved Crystal-Clear Outer Headlight Lens (with Shadow Ray bypass)
        bm_l = bmesh.new()
        rings = []
        for r_idx, rad in enumerate([0.0, 0.35, 0.70, 0.96, 1.04]):
            row = []
            for s in range(28):
                a = 2.0 * math.pi * s / 28
                lx = math.cos(a) * 0.132 * rad
                ly = math.sin(a) * 0.172 * rad
                lz = 0.026 * (1.0 - rad * rad) + 0.008
                pt = origin + rot @ Vector((lx, ly, lz))
                row.append(bm_l.verts.new(pt))
            rings.append(row)
        for r_idx in range(len(rings) - 1):
            for s in range(28):
                sn = (s + 1) % 28
                bm_l.faces.new((rings[r_idx][s], rings[r_idx + 1][s], rings[r_idx + 1][sn], rings[r_idx][sn]))
        objs.append(create_mesh_object(f"Headlight_ClearLens_{tag}", bm_l, mat=mats["glass_headlight"], parent=parent, smooth=True, collection=collection))

    # 5) Full-Width Curved Recessed Rear LED Taillight Bar
    bm_tl = bmesh.new()
    tl_pts = []
    for s in np.linspace(-1.0, 1.0, 25):
        x = s * 0.78
        y = -2.225 + 0.065 * (s * s)
        z = 0.695 - 0.015 * (s * s)
        tl_pts.append((x, y, z))
    add_tube_path(bm_tl, tl_pts, radius=0.014, segments=10)
    objs.append(create_mesh_object("Rear_LEDTaillightBar", bm_tl, mat=mats["led_red"], parent=parent, smooth=True, collection=collection))

    # Smoked clear lens strip over the taillight bar
    bm_tlg = bmesh.new()
    tlg_pts = [(p[0], p[1] - 0.010, p[2]) for p in tl_pts]
    add_tube_path(bm_tlg, tlg_pts, radius=0.022, segments=10)
    objs.append(create_mesh_object("Rear_TaillightLens", bm_tlg, mat=mats["glass_taillight"], parent=parent, smooth=True, collection=collection))

    return objs


def build_aero_package(mats, parent, collection):
    """Build front splitter, radiator grille/louvers, twin curved dive-plane canards,
    side skirts, side mirrors, door handles, hood extractor louvers, swan-neck rear wing
    (cambered airfoil + Gurney flap + bolted clevis brackets + chamfered endplates),
    5-strake rear diffuser, and dual titanium exhausts.
    """
    objs = []

    # 1) Front Carbon Splitter (Z = 0.065..0.095)
    bm = bmesh.new()
    xs = np.linspace(-0.96, 0.96, 25)
    top_front, top_back, bot_front, bot_back = [], [], [], []
    for x in xs:
        s = abs(x) / 0.96
        y_f = 2.285 - 0.24 * (s ** 2.1)
        y_b = 1.72
        top_front.append(bm.verts.new((x, y_f, 0.092)))
        top_back.append(bm.verts.new((x, y_b, 0.095)))
        bot_front.append(bm.verts.new((x, y_f - 0.01, 0.068)))
        bot_back.append(bm.verts.new((x, y_b, 0.068)))
    for i in range(len(xs) - 1):
        bm.faces.new((top_back[i], top_front[i], top_front[i + 1], top_back[i + 1]))
        bm.faces.new((bot_front[i], bot_back[i], bot_back[i + 1], bot_front[i + 1]))
        bm.faces.new((bot_front[i], top_front[i], top_front[i + 1], bot_front[i + 1]))
    objs.append(create_mesh_object("Aero_FrontSplitter", bm, mat=mats["carbon_matte"], parent=parent, smooth=True, collection=collection))

    # 2) Front Radiator Grille Core & Vertical Struts + Hood Extractor Louvers
    bm = bmesh.new()
    # Recessed dark radiator grille
    bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((0.0, 2.09, 0.24)) @ Matrix.Diagonal((1.30, 0.04, 0.26, 1.0)))
    # Vertical radiator vanes
    for vx in [-0.46, -0.22, 0.0, 0.22, 0.46]:
        bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((vx, 2.15, 0.23)) @ Matrix.Diagonal((0.022, 0.14, 0.24, 1.0)))
    # Hood U-extractor angled slats
    for ly in [1.14, 1.24, 1.34, 1.44, 1.54]:
        m_slat = Matrix.Translation((0.0, ly, 0.62 - (ly - 1.14) * 0.12)) @ Euler((math.radians(32), 0, 0)).to_matrix().to_4x4() @ Matrix.Diagonal((0.56, 0.05, 0.012, 1.0))
        bmesh.ops.create_cube(bm, size=1.0, matrix=m_slat)
    objs.append(create_mesh_object("Aero_RadiatorAndLouvers", bm, mat=mats["interior_dark"], parent=parent, smooth=False, collection=collection))

    # 3) Twin Curved Dive-Plane Canards (both sides, stacked lower & upper)
    for side, tag in [(-1.0, "L"), (1.0, "R")]:
        bm = bmesh.new()
        for z_base, y_shift, width_out in [(0.21, 0.0, 0.072), (0.31, -0.05, 0.062)]:
            rows_t, rows_b = [], []
            for t in np.linspace(0.0, 1.0, 10):
                y = 2.06 + y_shift - t * 0.34
                hw = body_half_width(y) * 0.94
                z = z_base + (t ** 1.35) * 0.11
                out_w = width_out * math.sin(t * math.pi * 0.85 + 0.15)
                p_in = Vector((side * (hw - 0.02), y, z))
                p_out = Vector((side * (hw + out_w), y - 0.02, z + 0.012))
                rows_t.append((bm.verts.new(p_in + Vector((0, 0, 0.006))), bm.verts.new(p_out + Vector((0, 0, 0.004)))))
                rows_b.append((bm.verts.new(p_in - Vector((0, 0, 0.006))), bm.verts.new(p_out - Vector((0, 0, 0.004)))))
            for i in range(len(rows_t) - 1):
                bm.faces.new((rows_t[i][0], rows_t[i][1], rows_t[i + 1][1], rows_t[i + 1][0]))
                bm.faces.new((rows_b[i][1], rows_b[i][0], rows_b[i + 1][0], rows_b[i + 1][1]))
                bm.faces.new((rows_b[i][1], rows_t[i][1], rows_t[i + 1][1], rows_b[i + 1][1]))
        objs.append(create_mesh_object(f"Aero_DivePlaneCanards_{tag}", bm, mat=mats["carbon_matte"], parent=parent, smooth=True, collection=collection))

    # 4) Sculpted Matte-Carbon Side Skirts, Door Pull Handles & GT3 Side Mirrors
    for side, tag in [(-1.0, "L"), (1.0, "R")]:
        # Side skirt blade
        bm_sk = bmesh.new()
        m_sk = Matrix.Translation((side * 0.905, 0.08, 0.105)) @ Matrix.Diagonal((0.14, 1.72, 0.042, 1.0))
        bmesh.ops.create_cube(bm_sk, size=1.0, matrix=m_sk)
        # Rear endplate fin ahead of rear wheel
        m_fin = Matrix.Translation((side * 0.965, -0.72, 0.175)) @ Matrix.Diagonal((0.018, 0.16, 0.14, 1.0))
        bmesh.ops.create_cube(bm_sk, size=1.0, matrix=m_fin)
        objs.append(create_mesh_object(f"Aero_SideSkirt_{tag}", bm_sk, mat=mats["carbon_matte"], parent=parent, smooth=False, collection=collection))

        # Flush door pull handle + door shutline groove accent
        bm_dh = bmesh.new()
        m_dh = Matrix.Translation((side * 0.902, -0.22, 0.725)) @ Matrix.Diagonal((0.022, 0.145, 0.028, 1.0))
        bmesh.ops.create_cube(bm_dh, size=1.0, matrix=m_dh)
        objs.append(create_mesh_object(f"Body_DoorHandle_{tag}", bm_dh, mat=mats["gloss_black"], parent=parent, smooth=True, collection=collection))

        # GT3 Aerodynamic Side Mirror (carbon stalk + lime-yellow sculpted cap)
        bm_ms = bmesh.new()
        stalk_pts = [
            (side * 0.84, 0.42, 0.80),
            (side * 0.95, 0.39, 0.85),
            (side * 1.04, 0.36, 0.89),
        ]
        add_tube_path(bm_ms, stalk_pts, radius=0.018, segments=8)
        objs.append(create_mesh_object(f"Mirror_Stalk_{tag}", bm_ms, mat=mats["carbon_matte"], parent=parent, smooth=True, collection=collection))

        bm_mc = bmesh.new()
        bmesh.ops.create_uvsphere(bm_mc, u_segments=16, v_segments=10, radius=1.0)
        for v in bm_mc.verts:
            v.co.x = v.co.x * 0.095 + side * 1.06
            v.co.y = v.co.y * 0.068 + 0.36
            v.co.z = v.co.z * 0.048 + 0.90
        objs.append(create_mesh_object(f"Mirror_Cap_{tag}", bm_mc, mat=mats["paint_yellow"], parent=parent, smooth=True, collection=collection))

    # 5) Swan-Neck Rear Wing (Cambered Airfoil, Gurney Flap, Bolted Top-Mount Clevis Brackets, Chamfered Endplates)
    bm_w = bmesh.new()
    # Inverted cambered NACA airfoil profile along chord (0=leading edge, 1=trailing edge)
    chord = 0.34
    y_le = -1.98
    z_wing = 1.245
    prof_pts = []
    # Upper surface (slight camber) from LE to TE, then lower surface (high suction camber) from TE to LE
    u_ch = np.linspace(0.0, 1.0, 11)
    for t in u_ch:
        yt = y_le - t * chord
        zt = z_wing + 0.010 * math.sin(t * math.pi) + 0.032 * t  # nose-down AoA
        prof_pts.append((yt, zt, 0))  # 0 = yellow top
    for t in reversed(u_ch[1:-1]):
        yt = y_le - t * chord
        zt = z_wing - 0.038 * math.sin(t * math.pi) + 0.032 * t
        prof_pts.append((yt, zt, 1))  # 1 = carbon bottom

    x_span = np.linspace(-0.94, 0.94, 17)
    w_rings = []
    for x in x_span:
        # Subtle GT3 dihedral / center sweep
        dz_s = 0.014 * ((abs(x) / 0.94) ** 2)
        ring = [bm_w.verts.new((x, py, pz + dz_s)) for (py, pz, _) in prof_pts]
        w_rings.append(ring)
    n_p = len(prof_pts)
    for i in range(len(w_rings) - 1):
        for j in range(n_p):
            jn = (j + 1) % n_p
            f = bm_w.faces.new((w_rings[i][j], w_rings[i + 1][j], w_rings[i + 1][jn], w_rings[i][jn]))
            f.material_index = 0 if j < len(u_ch) - 1 else 1
    # Trailing-edge Gurney flap (18mm crisp carbon lip)
    m_gf = Matrix.Translation((0.0, y_le - chord + 0.005, z_wing + 0.044)) @ Matrix.Diagonal((1.88, 0.010, 0.020, 1.0))
    res = bmesh.ops.create_cube(bm_w, size=1.0, matrix=m_gf)
    for v in res["verts"]:
        for f in v.link_faces:
            f.material_index = 1
    objs.append(
        create_mesh_object(
            "Wing_Mainplane",
            bm_w,
            mat=[mats["paint_yellow"], mats["carbon_matte"]],
            parent=parent,
            smooth=True,
            collection=collection,
        )
    )

    # Swan-Neck Pylons + Bolted Top-Mount Clevis Brackets + Tapered Chamfered Endplates
    bm_sp = bmesh.new()
    bm_bolts = bmesh.new()
    for side in [-1.0, 1.0]:
        px = side * 0.34
        # Curved swan-neck pylon rising from rear deck and arching OVER the top of the airfoil
        pylon_pts = [
            (px, -1.86, 0.85),
            (px, -1.94, 1.03),
            (px, -1.99, 1.19),
            (px, -2.01, 1.31),
            (px, -2.09, 1.315),
            (px, -2.12, 1.265),
        ]
        # Flatten tube into aero blade profile
        rings_p = []
        for k, p in enumerate(pylon_pts):
            pv = Vector(p)
            tang = (Vector(pylon_pts[min(k + 1, len(pylon_pts) - 1)]) - Vector(pylon_pts[max(k - 1, 0)])).normalized()
            side_v = Vector((1, 0, 0))
            norm_v = side_v.cross(tang).normalized()
            ring = []
            for s in range(8):
                a = 2.0 * math.pi * s / 8
                ring.append(bm_sp.verts.new(pv + side_v * (math.cos(a) * 0.011) + norm_v * (math.sin(a) * 0.036)))
            rings_p.append(ring)
        for k in range(len(rings_p) - 1):
            for s in range(8):
                sn = (s + 1) % 8
                bm_sp.faces.new((rings_p[k][s], rings_p[k][sn], rings_p[k + 1][sn], rings_p[k + 1][s]))

        # Bolted Top-Mount Clevis Bracket clamping onto upper wing skin
        m_cl = Matrix.Translation((px, -2.12, 1.266)) @ Matrix.Diagonal((0.038, 0.11, 0.034, 1.0))
        bmesh.ops.create_cube(bm_sp, size=1.0, matrix=m_cl)
        for by in [-2.09, -2.15]:
            bmesh.ops.create_icosphere(
                bm_bolts,
                subdivisions=1,
                radius=0.008,
                matrix=Matrix.Translation((px + side * 0.020, by, 1.268)),
            )

        # Tapered Chamfered Carbon Endplate
        ex = side * 0.948
        ep_poly = [
            (-1.93, 1.28),
            (-2.01, 1.32),
            (-2.34, 1.31),
            (-2.36, 1.14),
            (-2.22, 1.06),
            (-1.98, 1.10),
        ]
        v_in = [bm_sp.verts.new((ex - side * 0.007, py, pz)) for (py, pz) in ep_poly]
        v_out = [bm_sp.verts.new((ex + side * 0.007, py, pz)) for (py, pz) in ep_poly]
        bm_sp.faces.new(v_in)
        bm_sp.faces.new(list(reversed(v_out)))
        for k in range(len(ep_poly)):
            kn = (k + 1) % len(ep_poly)
            bm_sp.faces.new((v_in[k], v_in[kn], v_out[kn], v_out[k]))

    objs.append(create_mesh_object("Wing_SwanNeckAndEndplates", bm_sp, mat=mats["carbon_matte"], parent=parent, smooth=False, collection=collection))
    objs.append(create_mesh_object("Wing_ClevisBolts", bm_bolts, mat=mats["chrome"], parent=parent, smooth=True, collection=collection))

    # 6) Tucked 5-Strake Rear Carbon Diffuser
    bm_d = bmesh.new()
    # Angled diffuser floor tray
    m_tray = Matrix.Translation((0.0, -2.02, 0.16)) @ Euler((math.radians(-16), 0, 0)).to_matrix().to_4x4() @ Matrix.Diagonal((1.38, 0.44, 0.025, 1.0))
    bmesh.ops.create_cube(bm_d, size=1.0, matrix=m_tray)
    # 5 vertical diffuser strakes
    for sx in [-0.56, -0.32, 0.0, 0.32, 0.56]:
        m_st = Matrix.Translation((sx, -2.06, 0.18)) @ Matrix.Diagonal((0.018, 0.38, 0.19, 1.0))
        bmesh.ops.create_cube(bm_d, size=1.0, matrix=m_st)
    objs.append(create_mesh_object("Aero_RearDiffuser5Strake", bm_d, mat=mats["carbon_matte"], parent=parent, smooth=False, collection=collection))

    # 7) Dual Center-Exit Titanium Exhausts (flanking center diffuser strake)
    for side, tag in [(-1.0, "L"), (1.0, "R")]:
        bm_ex = bmesh.new()
        r_out = 0.052
        r_in = 0.044
        y0, y1 = -2.02, -2.25
        z_ex = 0.21
        x_ex = side * 0.155
        segs = 24
        ro0, ro1, ri0, ri1 = [], [], [], []
        for s in range(segs):
            a = 2.0 * math.pi * s / segs
            ca, sa = math.cos(a), math.sin(a)
            ro0.append(bm_ex.verts.new((x_ex + ca * r_out, y0, z_ex + sa * r_out)))
            ro1.append(bm_ex.verts.new((x_ex + ca * r_out, y1 - sa * 0.012, z_ex + sa * r_out)))
            ri0.append(bm_ex.verts.new((x_ex + ca * r_in, y0, z_ex + sa * r_in)))
            ri1.append(bm_ex.verts.new((x_ex + ca * r_in, y1 - sa * 0.012, z_ex + sa * r_in)))
        for s in range(segs):
            sn = (s + 1) % segs
            bm_ex.faces.new((ro0[s], ro1[s], ro1[sn], ro0[sn]))
            bm_ex.faces.new((ro1[s], ri1[s], ri1[sn], ro1[sn]))
            bm_ex.faces.new((ri1[s], ri0[s], ri0[sn], ri1[sn]))
        objs.append(create_mesh_object(f"Exhaust_Titanium_{tag}", bm_ex, mat=mats["titanium"], parent=parent, smooth=True, collection=collection))

    return objs


def build_dark_interior_cockpit(mats, parent, collection):
    """Build complete dark cockpit visible through clear glass: sealed dark tub,
    FIA tubular roll cage, driver bucket seat, red 6-point harness, window safety net,
    butterfly GT3 steering wheel, and glowing digital telemetry dash. Zero yellow interior!
    """
    objs = []

    # 1) Sealed Dark Interior Tub, Dashboard Cowl & Rear Firewall
    bm = bmesh.new()
    # Floorpan & lower tub
    bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((0.0, -0.15, 0.24)) @ Matrix.Diagonal((1.42, 2.05, 0.10, 1.0)))
    # Side interior door cards (dark matte blocking any exterior color)
    for side in [-1.0, 1.0]:
        bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((side * 0.72, -0.05, 0.54)) @ Matrix.Diagonal((0.08, 1.75, 0.56, 1.0)))
    # Dashboard cowl
    bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((0.0, 0.54, 0.73)) @ Matrix.Diagonal((1.36, 0.44, 0.24, 1.0)))
    # Center console tunnel
    bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((0.0, 0.08, 0.46)) @ Matrix.Diagonal((0.24, 1.15, 0.34, 1.0)))
    # Rear bulkhead / firewall behind seats
    bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((0.0, -0.78, 0.62)) @ Matrix.Diagonal((1.34, 0.16, 0.66, 1.0)))
    # Dark rear parcel/engine shelf under rear glass
    bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((0.0, -1.16, 0.74)) @ Matrix.Diagonal((1.16, 0.76, 0.14, 1.0)))
    objs.append(create_mesh_object("Interior_DarkTub", bm, mat=mats["interior_dark"], parent=parent, smooth=False, collection=collection))

    # 2) Full FIA Tubular Roll Cage
    bm_rc = bmesh.new()
    # Main B-pillar hoop
    add_tube_path(
        bm_rc,
        [
            (-0.56, -0.44, 0.28),
            (-0.54, -0.44, 0.92),
            (-0.46, -0.42, 1.18),
            (0.46, -0.42, 1.18),
            (0.54, -0.44, 0.92),
            (0.56, -0.44, 0.28),
        ],
        radius=0.022,
        segments=10,
    )
    # Left & Right A-pillar & roof longitudinal bars
    for side in [-1.0, 1.0]:
        add_tube_path(
            bm_rc,
            [
                (side * 0.56, 0.62, 0.30),
                (side * 0.58, 0.58, 0.78),
                (side * 0.48, 0.16, 1.17),
                (side * 0.46, -0.42, 1.18),
                (side * 0.44, -1.14, 0.86),
            ],
            radius=0.020,
            segments=10,
        )
    # Windshield top header bar + rear X-brace
    add_tube_path(bm_rc, [(-0.48, 0.16, 1.17), (0.48, 0.16, 1.17)], radius=0.019, segments=8)
    add_tube_path(bm_rc, [(-0.46, -0.42, 1.15), (0.44, -1.10, 0.84)], radius=0.018, segments=8)
    add_tube_path(bm_rc, [(0.46, -0.42, 1.15), (-0.44, -1.10, 0.84)], radius=0.018, segments=8)
    objs.append(create_mesh_object("Interior_RollCage", bm_rc, mat=mats["gloss_black"], parent=parent, smooth=True, collection=collection))

    # 3) Driver Carbon Bucket Seat (Left side X = -0.34)
    bm_st = bmesh.new()
    # Seat cushion
    bmesh.ops.create_cube(bm_st, size=1.0, matrix=Matrix.Translation((-0.34, -0.02, 0.36)) @ Matrix.Diagonal((0.46, 0.48, 0.12, 1.0)))
    # Reclined backrest
    bmesh.ops.create_cube(
        bm_st,
        size=1.0,
        matrix=Matrix.Translation((-0.34, -0.28, 0.70)) @ Euler((math.radians(-18), 0, 0)).to_matrix().to_4x4() @ Matrix.Diagonal((0.46, 0.11, 0.68, 1.0)),
    )
    # Headrest wing bolsters
    for s in [-1.0, 1.0]:
        bmesh.ops.create_cube(
            bm_st,
            size=1.0,
            matrix=Matrix.Translation((-0.34 + s * 0.22, -0.26, 0.90)) @ Matrix.Diagonal((0.06, 0.20, 0.22, 1.0)),
        )
    objs.append(create_mesh_object("Interior_BucketSeat", bm_st, mat=mats["interior_dark"], parent=parent, smooth=True, collection=collection))

    # 4) Red 6-Point Racing Harness Straps
    bm_hr = bmesh.new()
    for sx in [-0.43, -0.25]:
        add_tube_path(
            bm_hr,
            [
                (sx, -0.40, 0.84),
                (sx, -0.23, 0.85),
                (sx, -0.14, 0.62),
                (-0.34 + (sx + 0.34) * 0.3, -0.04, 0.46),
            ],
            radius=0.018,
            segments=6,
        )
    objs.append(create_mesh_object("Interior_RedHarness", bm_hr, mat=mats["harness_red"], parent=parent, smooth=True, collection=collection))

    # 5) Driver Window Safety Net (crisscross matte-black straps inside left window)
    bm_net = bmesh.new()
    for z_line in [0.88, 0.96, 1.04]:
        add_tube_path(bm_net, [(-0.62, 0.18, z_line), (-0.61, -0.34, z_line + 0.03)], radius=0.006, segments=6)
    for y_line in [0.10, -0.02, -0.14, -0.26]:
        add_tube_path(bm_net, [(-0.63, y_line, 0.84), (-0.56, y_line, 1.12)], radius=0.006, segments=6)
    objs.append(create_mesh_object("Interior_SafetyNet", bm_net, mat=mats["interior_dark"], parent=parent, smooth=False, collection=collection))

    # 6) GT3 Butterfly Steering Wheel & Column
    bm_sw = bmesh.new()
    add_tube_path(bm_sw, [(-0.34, 0.56, 0.72), (-0.34, 0.28, 0.79)], radius=0.022, segments=10)
    # Compact oval GT3 rim
    sw_pts = []
    for s in range(21):
        a = 2.0 * math.pi * s / 20
        sw_pts.append((-0.34 + math.cos(a) * 0.145, 0.27, 0.79 + math.sin(a) * 0.115))
    add_tube_path(bm_sw, sw_pts, radius=0.016, segments=8, closed=True)
    bmesh.ops.create_cube(bm_sw, size=1.0, matrix=Matrix.Translation((-0.34, 0.275, 0.79)) @ Matrix.Diagonal((0.24, 0.025, 0.09, 1.0)))
    objs.append(create_mesh_object("Interior_SteeringWheel", bm_sw, mat=mats["carbon_matte"], parent=parent, smooth=True, collection=collection))

    # 7) Glowing Digital Telemetry Dash Display
    def dash_pt(u, v):
        x = -0.44 + u * 0.20
        y = 0.42 - v * 0.02
        z = 0.78 + v * 0.11
        return Vector((x, y, z))

    objs.append(build_curved_decal_panel("Interior_DigitalDash", dash_pt, 2, 2, mats["dash_screen"], parent, collection))

    return objs


def build_wheel_assembly(name_prefix, x_center, y_center, radius, width, is_left, mats, parent, collection):
    """Build one complete center-lock 10-spoke satin-black wheel, grounded at Z=0,
    with upright yellow DUNLOP tire arcs, cross-drilled brushed-steel rotor, and
    red multi-piston caliper positioned strictly inboard of spokes (zero clipping).
    """
    objs = []
    side = -1.0 if is_left else 1.0
    z_center = radius  # guarantees exact ground contact at Z = 0.0

    wheel_root = bpy.data.objects.new(f"{name_prefix}_Root", None)
    wheel_root.location = (x_center, y_center, z_center)
    wheel_root.parent = parent
    collection.objects.link(wheel_root)

    rim_r = radius * 0.65
    half_w = width * 0.5

    # 1) Tire Carcass & Tread (Revolved smooth profile around X axis)
    bm_t = bmesh.new()
    # Profile in (x_local, r_local)
    prof = [
        (-half_w * 0.92, rim_r),
        (-half_w * 1.02, rim_r + (radius - rim_r) * 0.45),
        (-half_w * 0.96, radius * 0.975),
        (-half_w * 0.78, radius),
        (0.0, radius),
        (half_w * 0.78, radius),
        (half_w * 0.96, radius * 0.975),
        (half_w * 1.02, rim_r + (radius - rim_r) * 0.45),
        (half_w * 0.92, rim_r),
    ]
    segs = 48
    rings = []
    for s in range(segs):
        a = 2.0 * math.pi * s / segs
        ca, sa = math.cos(a), math.sin(a)
        ring = [bm_t.verts.new((px, ca * pr, sa * pr)) for (px, pr) in prof]
        rings.append(ring)
    for s in range(segs):
        sn = (s + 1) % segs
        for k in range(len(prof) - 1):
            bm_t.faces.new((rings[s][k], rings[sn][k], rings[sn][k + 1], rings[s][k + 1]))
    objs.append(create_mesh_object(f"{name_prefix}_Tire", bm_t, mat=mats["tire_rubber"], parent=wheel_root, smooth=True, collection=collection))

    # 2) Outer Sidewall Annulus with Upright Yellow "DUNLOP" Arcs
    bm_sw = bmesh.new()
    uv_layer = bm_sw.loops.layers.uv.new("UVMap")
    r_in_sw = rim_r * 1.01
    r_out_sw = radius * 0.965
    x_sw = side * (half_w * 1.024)
    in_verts, out_verts = [], []
    for s in range(segs):
        a = 2.0 * math.pi * s / segs
        ca, sa = math.cos(a), math.sin(a)
        in_verts.append(bm_sw.verts.new((x_sw, ca * r_in_sw, sa * r_in_sw)))
        out_verts.append(bm_sw.verts.new((x_sw, ca * r_out_sw, sa * r_out_sw)))

    # Map UV so that looking at the outer face of the wheel from outside:
    # For Left wheel (looking from -X toward +X): screen-right is +Y, screen-up is +Z.
    # For Right wheel (looking from +X toward -X): screen-right is -Y, screen-up is +Z.
    for s in range(segs):
        sn = (s + 1) % segs
        if is_left:
            f = bm_sw.faces.new((in_verts[s], out_verts[s], out_verts[sn], in_verts[sn]))
        else:
            f = bm_sw.faces.new((in_verts[sn], out_verts[sn], out_verts[s], in_verts[s]))
        for loop in f.loops:
            co = loop.vert.co
            u_dir = co.y if is_left else -co.y
            v_dir = co.z
            u = 0.5 + (u_dir / (radius * 2.0))
            v = 0.5 + (v_dir / (radius * 2.0))
            loop[uv_layer].uv = (u, v)
    objs.append(create_mesh_object(f"{name_prefix}_SidewallDunlop", bm_sw, mat=mats["tire_sidewall"], parent=wheel_root, smooth=True, collection=collection))

    # 3) Satin-Black Forged 10-Spoke (5x Y-Spoke) Center-Lock Rim
    bm_rim = bmesh.new()
    # Outer & inner rim barrel
    barrel_prof = [
        (-half_w * 0.90, rim_r * 0.92),
        (-half_w * 0.90, rim_r * 1.01),
        (half_w * 0.90, rim_r * 1.01),
        (half_w * 0.90, rim_r * 0.92),
    ]
    b_rings = []
    for s in range(segs):
        a = 2.0 * math.pi * s / segs
        ca, sa = math.cos(a), math.sin(a)
        b_rings.append([bm_rim.verts.new((px, ca * pr, sa * pr)) for (px, pr) in barrel_prof])
    for s in range(segs):
        sn = (s + 1) % segs
        for k in range(len(barrel_prof)):
            kn = (k + 1) % len(barrel_prof)
            bm_rim.faces.new((b_rings[s][k], b_rings[sn][k], b_rings[sn][kn], b_rings[s][kn]))

    # 10 sculpted concave spokes (5 Y-pairs) sitting outboard at x = side * (half_w * 0.62 -> 0.85)
    x_hub = side * (half_w * 0.44)
    x_lip = side * (half_w * 0.84)
    for pair in range(5):
        base_a = 2.0 * math.pi * pair / 5.0
        for sub_s in [-1.0, 1.0]:
            a_hub = base_a + sub_s * 0.14
            a_rim = base_a + sub_s * 0.34
            p0 = Vector((x_hub, math.cos(a_hub) * 0.055, math.sin(a_hub) * 0.055))
            p1 = Vector((x_hub * 0.4 + x_lip * 0.6, math.cos((a_hub + a_rim) * 0.5) * (rim_r * 0.55), math.sin((a_hub + a_rim) * 0.5) * (rim_r * 0.55)))
            p2 = Vector((x_lip, math.cos(a_rim) * (rim_r * 0.94), math.sin(a_rim) * (rim_r * 0.94)))
            add_tube_path(bm_rim, [p0, p1, p2], radius=0.014, segments=8)

    # Central hub boss
    bmesh.ops.create_cone(
        bm_rim,
        cap_ends=True,
        cap_tris=False,
        segments=24,
        radius1=0.068,
        radius2=0.058,
        depth=0.055,
        matrix=Matrix.Translation((x_hub, 0, 0)) @ Euler((0, math.pi * 0.5, 0)).to_matrix().to_4x4(),
    )
    objs.append(create_mesh_object(f"{name_prefix}_Rim10Spoke", bm_rim, mat=mats["wheel_black"], parent=wheel_root, smooth=True, collection=collection))

    # 4) Red Anodized Center-Lock Nut
    bm_cl = bmesh.new()
    bmesh.ops.create_cone(
        bm_cl,
        cap_ends=True,
        cap_tris=False,
        segments=6,
        radius1=0.036,
        radius2=0.032,
        depth=0.028,
        matrix=Matrix.Translation((x_hub + side * 0.028, 0, 0)) @ Euler((0, math.pi * 0.5, 0)).to_matrix().to_4x4(),
    )
    objs.append(create_mesh_object(f"{name_prefix}_CenterLock", bm_cl, mat=mats["race_red"], parent=wheel_root, smooth=False, collection=collection))

    # 5) Cross-Drilled Brushed-Steel Brake Rotor (positioned strictly inboard of spokes)
    rotor_r = rim_r * 0.80
    x_rotor = side * (half_w * 0.14)  # well inboard of x_hub (0.44) -> zero spoke clipping!
    bm_rot = bmesh.new()
    uv_r = bm_rot.loops.layers.uv.new("UVMap")
    bmesh.ops.create_cone(
        bm_rot,
        cap_ends=True,
        cap_tris=False,
        segments=36,
        radius1=rotor_r,
        radius2=rotor_r,
        depth=0.026,
        matrix=Matrix.Translation((x_rotor, 0, 0)) @ Euler((0, math.pi * 0.5, 0)).to_matrix().to_4x4(),
    )
    for f in bm_rot.faces:
        for loop in f.loops:
            co = loop.vert.co
            loop[uv_r].uv = (0.5 + co.y / (rotor_r * 2.0), 0.5 + co.z / (rotor_r * 2.0))
    objs.append(create_mesh_object(f"{name_prefix}_BrakeRotor", bm_rot, mat=mats["brake_rotor"], parent=wheel_root, smooth=True, collection=collection))

    # 6) Red Multi-Piston Brake Caliper (cleanly straddling rotor, zero spoke clipping)
    bm_cal = bmesh.new()
    # Front caliper mounted toward rear of rotor; rear caliper mounted toward front of rotor
    cal_y_sign = -1.0 if y_center > 0 else 1.0
    cal_angle_start = math.radians(-26) if cal_y_sign > 0 else math.radians(154)
    cal_angle_end = math.radians(26) if cal_y_sign > 0 else math.radians(206)
    c_rings = []
    for a in np.linspace(cal_angle_start, cal_angle_end, 7):
        ca, sa = math.cos(a), math.sin(a)
        r0, r1 = rotor_r * 0.68, rotor_r * 1.04
        x_in = x_rotor - side * 0.032
        x_out = x_rotor + side * 0.034  # stays strictly inboard of spokes (x_hub=0.44*half_w)
        c_rings.append([
            bm_cal.verts.new((x_in, ca * r0, sa * r0)),
            bm_cal.verts.new((x_out, ca * r0, sa * r0)),
            bm_cal.verts.new((x_out, ca * r1, sa * r1)),
            bm_cal.verts.new((x_in, ca * r1, sa * r1)),
        ])
    for i in range(len(c_rings) - 1):
        for k in range(4):
            kn = (k + 1) % 4
            bm_cal.faces.new((c_rings[i][k], c_rings[i + 1][k], c_rings[i + 1][kn], c_rings[i][kn]))
    bm_cal.faces.new(c_rings[0])
    bm_cal.faces.new(list(reversed(c_rings[-1])))
    objs.append(create_mesh_object(f"{name_prefix}_BrakeCaliper", bm_cal, mat=mats["race_red"], parent=wheel_root, smooth=True, collection=collection))

    # 7) Dark Wheel-Well Liner Arch (blocks seeing through wheel wells)
    bm_wl = bmesh.new()
    wl_r = radius + 0.042
    wl_segs = 18
    wl_rings = []
    for s in range(wl_segs + 1):
        a = math.pi * s / wl_segs  # 0 to pi (upper half arch)
        ca, sa = math.cos(a), math.sin(a)
        wl_rings.append([
            bm_wl.verts.new((-side * half_w * 0.95, ca * wl_r, sa * wl_r)),
            bm_wl.verts.new((side * half_w * 0.85, ca * wl_r, sa * wl_r)),
        ])
    for s in range(wl_segs):
        bm_wl.faces.new((wl_rings[s][0], wl_rings[s + 1][0], wl_rings[s + 1][1], wl_rings[s][1]))
    objs.append(create_mesh_object(f"{name_prefix}_WheelWellLiner", bm_wl, mat=mats["interior_dark"], parent=wheel_root, smooth=True, collection=collection))

    return objs


def build_livery_decals_and_plate(mats, parent, collection):
    """Build crisp, upright, un-mirrored livery decals & unobstructed front license plate."""
    objs = []

    # 1) Unobstructed Front License Plate ("GT3-R #17")
    bm_pl = bmesh.new()
    uv_pl = bm_pl.loops.layers.uv.new("UVMap")
    pw, ph, pd = 0.52, 0.118, 0.012
    # Backing box
    bmesh.ops.create_cube(
        bm_pl,
        size=1.0,
        matrix=Matrix.Translation((0.0, 2.238, 0.365))
        @ Euler((math.radians(-8.0), 0, 0)).to_matrix().to_4x4()
        @ Matrix.Diagonal((pw, pd, ph, 1.0)),
    )
    objs.append(create_mesh_object("Front_PlateBacking", bm_pl, mat=mats["gloss_black"], parent=parent, smooth=False, collection=collection))

    # Front readable face of license plate (viewed from +Y looking -Y: screen-left is +X, screen-right is -X)
    def plate_pt(u, v):
        x = (0.5 - u) * pw  # u=0 -> +pw/2 (screen-left), u=1 -> -pw/2 (screen-right)
        y_local = 0.008
        z_local = (v - 0.5) * ph
        rot = Euler((math.radians(-8.0), 0, 0)).to_matrix()
        return Vector((0.0, 2.240, 0.365)) + rot @ Vector((x, y_local, z_local))

    objs.append(build_curved_decal_panel("Front_LicensePlate", plate_pt, 2, 2, mats["decal_plate"], parent, collection))

    # 2) Nose "DUNLOP" Decal (above license plate on curved front nose)
    def nose_dunlop_pt(u, v):
        x = (0.5 - u) * 0.72
        y = 2.155 - v * 0.175 - 0.035 * ((2.0 * u - 1.0) ** 2)
        z = body_centerline_z(y) + 0.022 + 0.010 * ((2.0 * u - 1.0) ** 2)
        return Vector((x, y, z))

    objs.append(build_curved_decal_panel("Decal_NoseDunlop", nose_dunlop_pt, 12, 4, mats["decal_nose_dunlop"], parent, collection))

    # 3) Door #17 + Angled "D" Arrow + GRAN TURISMO Panels (Both Sides, Upright & Un-Mirrored!)
    for side, tag in [(-1.0, "L"), (1.0, "R")]:
        def make_door_eval(s_sign):
            def door_pt(u, v):
                # Left side (-X, viewed from -X looking +X): screen-left is +Y (front), screen-right is -Y (rear)!
                # Right side (+X, viewed from +X looking -X): screen-left is -Y (rear), screen-right is +Y (front)!
                if s_sign < 0:
                    y = 0.66 - u * 1.18
                else:
                    y = -0.52 + u * 1.18
                zb = body_belt_z(y)
                z_low = 0.19
                z = z_low + v * (zb - 0.06 - z_low)
                t_side = 1.0 - (z - 0.115) / max(zb - 0.115, 0.2)
                t_side = max(0.0, min(1.0, t_side))
                hw = body_half_width(y)
                bulge = math.sin(t_side * math.pi) * 0.065
                x = s_sign * (hw * (0.86 + 0.14 * math.sin(t_side * math.pi * 0.75) + bulge - 0.07 * (t_side ** 2)) + 0.014)
                return Vector((x, y, z))
            return door_pt

        objs.append(build_curved_decal_panel(f"Decal_Door17_{tag}", make_door_eval(side), 14, 8, mats["decal_door"], parent, collection))

        # 4) Unclipped Front Bumper "GRAN TURISMO" Decal (both sides)
        def make_bumper_gt_eval(s_sign):
            def bgt_pt(u, v):
                if s_sign < 0:
                    y = 2.02 - u * 0.30
                else:
                    y = 1.72 + u * 0.30
                z = 0.39 + v * 0.085
                hw = body_half_width(y)
                x = s_sign * (hw * 0.945 + 0.014)
                return Vector((x, y, z))
            return bgt_pt

        objs.append(build_curved_decal_panel(f"Decal_BumperGT_{tag}", make_bumper_gt_eval(side), 8, 3, mats["decal_bumper_gt"], parent, collection))

        # 5) Front Fender Arch "DUNLOP" Decal (above front wheel)
        def make_fender_dunlop_eval(s_sign):
            def fd_pt(u, v):
                if s_sign < 0:
                    y = 1.56 - u * 0.42
                else:
                    y = 1.14 + u * 0.42
                z = 0.715 + v * 0.075 - 0.025 * ((2.0 * u - 1.0) ** 2)
                hw = body_half_width(y)
                x = s_sign * (hw * 0.91 + 0.016)
                return Vector((x, y, z))
            return fd_pt

        objs.append(build_curved_decal_panel(f"Decal_FenderDunlop_{tag}", make_fender_dunlop_eval(side), 8, 3, mats["decal_nose_dunlop"], parent, collection))

    return objs


def build_complete_car(mats, car_collection):
    """Assemble the complete Porsche 911 GT3 R (#17) under a single root empty,
    then ground strictly to min_z_m == 0.0.
    """
    car_root = bpy.data.objects.new("Porsche_911_GT3_R_17", None)
    car_collection.objects.link(car_root)

    build_main_body_shell(mats, car_root, car_collection)
    build_greenhouse_and_glass(mats, car_root, car_collection)
    build_headlights_and_taillight(mats, car_root, car_collection)
    build_aero_package(mats, car_root, car_collection)
    build_dark_interior_cockpit(mats, car_root, car_collection)
    build_livery_decals_and_plate(mats, car_root, car_collection)

    # 4 Grounded Center-Lock Wheels
    build_wheel_assembly("Wheel_FL", -FRONT_TRACK_X, FRONT_AXLE_Y, FRONT_TIRE_R, 0.30, True, mats, car_root, car_collection)
    build_wheel_assembly("Wheel_FR", FRONT_TRACK_X, FRONT_AXLE_Y, FRONT_TIRE_R, 0.30, False, mats, car_root, car_collection)
    build_wheel_assembly("Wheel_RL", -REAR_TRACK_X, REAR_AXLE_Y, REAR_TIRE_R, 0.33, True, mats, car_root, car_collection)
    build_wheel_assembly("Wheel_RR", REAR_TRACK_X, REAR_AXLE_Y, REAR_TIRE_R, 0.33, False, mats, car_root, car_collection)

    # Strictly ground the car to Z = 0.0 using evaluated depsgraph bounds
    bpy.context.view_layer.update()
    _, _, min_z, _ = compute_car_bounds_and_tris(car_collection)
    if abs(min_z) > 1e-7:
        car_root.location.z -= min_z
        bpy.context.view_layer.update()

    return car_root


# =============================================================================
# 8. STUDIO CYCLORAMA, LIGHTING & AUTO-FRAMED CAMERAS
# =============================================================================

def build_studio_environment(studio_collection):
    """Build bright light-grey seamless studio cyclorama & softbox lighting."""
    # Seamless light-grey studio sweep floor + curved backdrop
    bm = bmesh.new()
    w_half = 18.0
    pts_yz = [
        (16.0, 0.0),
        (-6.0, 0.0),
        (-8.5, 0.35),
        (-10.5, 1.45),
        (-12.0, 3.60),
        (-12.5, 8.50),
        (-12.5, 14.0),
    ]
    rows = []
    for (y, z) in pts_yz:
        rows.append([bm.verts.new((-w_half, y, z)), bm.verts.new((w_half, y, z))])
    for i in range(len(rows) - 1):
        bm.faces.new((rows[i][0], rows[i][1], rows[i + 1][1], rows[i + 1][0]))

    mat_floor = bpy.data.materials.new("Studio_LightGreySweep")
    mat_floor.use_nodes = True
    bsdf = mat_floor.node_tree.nodes["Principled BSDF"]
    set_bsdf_input(bsdf, "Base Color", hex_to_linear_rgba("#EAECEF"))
    set_bsdf_input(bsdf, "Roughness", 0.78)
    set_bsdf_input(bsdf, "Specular IOR Level", 0.25)

    floor_obj = create_mesh_object("Studio_Cyclorama", bm, mat=mat_floor, smooth=True, collection=studio_collection)

    # World: clean bright light-grey studio dome
    world = bpy.data.worlds.new("Studio_World")
    bpy.context.scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = hex_to_linear_rgba("#ECEFF2")
    bg.inputs["Strength"].default_value = 0.85

    def add_area_light(name, loc, target, energy, size_x, size_y, color=(1.0, 1.0, 1.0)):
        ld = bpy.data.lights.new(name, type="AREA")
        ld.shape = "RECTANGLE"
        ld.size = size_x
        ld.size_y = size_y
        ld.energy = energy
        ld.color = color
        lo = bpy.data.objects.new(name, ld)
        lo.location = loc
        direction = Vector(target) - Vector(loc)
        lo.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        studio_collection.objects.link(lo)
        return lo

    # Overhead automotive strip softbox (creates classic long highlight along 911 roofline)
    add_area_light("Light_OverheadStrip", (0.0, 0.2, 4.4), (0.0, 0.0, 0.6), energy=1450.0, size_x=2.6, size_y=7.5, color=(1.0, 0.995, 0.985))
    # Front-left key softbox
    add_area_light("Light_KeyFrontLeft", (-4.8, 4.2, 2.6), (0.0, 0.3, 0.65), energy=900.0, size_x=4.5, size_y=2.8, color=(1.0, 0.99, 0.97))
    # Right fill softbox
    add_area_light("Light_FillRight", (5.2, 1.5, 2.2), (0.0, 0.0, 0.6), energy=520.0, size_x=4.5, size_y=2.5, color=(0.95, 0.97, 1.0))
    # Rear rim kicker to separate matte-carbon wing & rear fenders
    add_area_light("Light_RimRear", (2.8, -5.2, 2.8), (0.0, -0.8, 0.8), energy=650.0, size_x=4.0, size_y=2.0, color=(0.96, 0.98, 1.0))

    return floor_obj


def get_car_world_corners(car_collection):
    depsgraph = bpy.context.evaluated_depsgraph_get()
    pts = []
    for obj in car_collection.objects:
        if obj.type != "MESH":
            continue
        eval_obj = obj.evaluated_get(depsgraph)
        mw = eval_obj.matrix_world
        for corner in eval_obj.bound_box:
            pts.append(mw @ Vector(corner))
    return pts


def create_auto_framed_camera(name, direction_vec, target, focal_mm, margin_frac, car_collection, studio_collection, custom_points=None):
    """Create a camera aimed at target along direction_vec, automatically positioned
    so the bounding points have ~margin_frac (e.g. 0.12 = 12%) margin on every side.
    """
    cam_data = bpy.data.cameras.new(name)
    cam_data.lens = focal_mm
    cam_data.sensor_width = 36.0
    cam_data.clip_start = 0.05
    cam_data.clip_end = 100.0
    cam_obj = bpy.data.objects.new(name, cam_data)
    studio_collection.objects.link(cam_obj)

    dir_n = Vector(direction_vec).normalized()
    tgt = Vector(target)

    # Orient camera looking from +dir_n toward target
    rot_quat = (-dir_n).to_track_quat("-Z", "Y")
    cam_obj.rotation_euler = rot_quat.to_euler()

    pts = custom_points if custom_points is not None else get_car_world_corners(car_collection)
    scene = bpy.context.scene
    aspect = scene.render.resolution_x / max(scene.render.resolution_y, 1)
    fov_x = 2.0 * math.atan((cam_data.sensor_width * 0.5) / focal_mm)
    fov_y = 2.0 * math.atan(math.tan(fov_x * 0.5) / aspect)
    tan_x = math.tan(fov_x * 0.5) * (1.0 - 2.0 * margin_frac)
    tan_y = math.tan(fov_y * 0.5) * (1.0 - 2.0 * margin_frac)

    cam_mat = rot_quat.to_matrix()
    right_v = cam_mat @ Vector((1, 0, 0))
    up_v = cam_mat @ Vector((0, 1, 0))

    req_dist = 1.5
    for p in pts:
        rel = p - tgt
        cx = abs(rel.dot(right_v))
        cy = abs(rel.dot(up_v))
        cz = rel.dot(dir_n)  # positive = closer to camera
        d_needed = max(cx / max(tan_x, 1e-4), cy / max(tan_y, 1e-4)) + cz
        if d_needed > req_dist:
            req_dist = d_needed

    cam_obj.location = tgt + dir_n * req_dist
    return cam_obj


# =============================================================================
# 9. RENDER CONFIGURATION, METRICS & GLB EXPORT
# =============================================================================

def configure_cycles(samples, res_x, res_y):
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.02
    scene.cycles.max_bounces = 8
    scene.cycles.diffuse_bounces = 4
    scene.cycles.glossy_bounces = 4
    scene.cycles.transmission_bounces = 6
    scene.cycles.transparent_max_bounces = 8

    # Denoising (OIDN)
    scene.cycles.use_denoising = True
    try:
        scene.cycles.denoiser = "OPENIMAGEDENOISE"
        scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    except Exception:
        pass

    # Auto-detect GPU (Colab CUDA/OPTIX) with clean CPU fallback (GitHub Actions)
    device_set = False
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        for dev_type in ("OPTIX", "CUDA"):
            try:
                prefs.compute_device_type = dev_type
                prefs.get_devices()
                gpu_devs = [d for d in prefs.devices if d.type == dev_type]
                if gpu_devs:
                    for d in prefs.devices:
                        d.use = d.type == dev_type
                    scene.cycles.device = "GPU"
                    device_set = True
                    break
            except Exception:
                continue
    except Exception:
        pass
    if not device_set:
        scene.cycles.device = "CPU"

    # Color management: AgX
    try:
        scene.view_settings.view_transform = "AgX"
        try:
            scene.view_settings.look = "AgX - Medium High Contrast"
        except Exception:
            scene.view_settings.look = "None"
    except Exception:
        scene.view_settings.view_transform = "Filmic"
    scene.view_settings.exposure = 0.05

    scene.render.resolution_x = res_x
    scene.render.resolution_y = res_y
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"


def compute_car_bounds_and_tris(car_collection):
    depsgraph = bpy.context.evaluated_depsgraph_get()
    total_tris = 0
    total_objects = 0
    min_v = Vector((1e9, 1e9, 1e9))
    max_v = Vector((-1e9, -1e9, -1e9))

    for obj in car_collection.objects:
        total_objects += 1
        if obj.type != "MESH":
            continue
        eval_obj = obj.evaluated_get(depsgraph)
        me = eval_obj.to_mesh()
        try:
            me.calc_loop_triangles()
            total_tris += len(me.loop_triangles)
            mw = eval_obj.matrix_world
            for v in me.vertices:
                wco = mw @ v.co
                min_v.x = min(min_v.x, wco.x)
                min_v.y = min(min_v.y, wco.y)
                min_v.z = min(min_v.z, wco.z)
                max_v.x = max(max_v.x, wco.x)
                max_v.y = max(max_v.y, wco.y)
                max_v.z = max(max_v.z, wco.z)
        finally:
            eval_obj.to_mesh_clear()

    dims = [
        round(max_v.x - min_v.x, 4),
        round(max_v.y - min_v.y, 4),
        round(max_v.z - min_v.z, 4),
    ]
    min_z = round(min_v.z, 5)
    if abs(min_z) < 1e-4:
        min_z = 0.0
    return total_tris, total_objects, min_z, dims


def write_metrics_json(filepath, car_collection, render_s):
    total_tris, total_objects, min_z, dims = compute_car_bounds_and_tris(car_collection)
    payload = {
        "total_car_tris": int(total_tris),
        "total_objects": int(total_objects),
        "blender_version": bpy.app.version_string,
        "dimensions_xyz_m": dims,
        "min_z_m": float(min_z),
        "render_s": round(float(render_s), 2),
    }
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return payload


def export_car_glb(out_dir, car_collection):
    t0 = time.time()
    bpy.ops.object.select_all(action="DESELECT")
    for obj in car_collection.objects:
        obj.select_set(True)
    glb_path = os.path.join(out_dir, "gt3_racecar.glb")
    bpy.ops.export_scene.gltf(
        filepath=glb_path,
        export_format="GLB",
        use_selection=True,
        export_apply=True,
        export_yup=True,
        export_texcoords=True,
        export_normals=True,
        export_materials="EXPORT",
    )
    elapsed = time.time() - t0
    metrics = write_metrics_json(os.path.join(out_dir, "gt3_export_metrics.json"), car_collection, elapsed)
    write_metrics_json(os.path.join(out_dir, "gt3_metrics_shot_export.json"), car_collection, elapsed)
    print(f"[EXPORT] Saved {glb_path} in {elapsed:.2f}s | metrics={metrics}")


# =============================================================================
# 10. MAIN ORCHESTRATOR
# =============================================================================

def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    tex_dir = os.path.join(args.out, "_textures")

    clear_scene()
    configure_cycles(args.samples, args.res_x, args.res_y)

    car_col = bpy.data.collections.new("GT3_RaceCar")
    studio_col = bpy.data.collections.new("Studio_Env")
    bpy.context.scene.collection.children.link(car_col)
    bpy.context.scene.collection.children.link(studio_col)

    textures = generate_all_textures(tex_dir)
    mats = build_materials(textures)
    build_complete_car(mats, car_col)
    build_studio_environment(studio_col)

    if args.shot == "export":
        export_car_glb(args.out, car_col)
        return

    # Define the 4 studio shots with automatic ~12% margin framing
    detail_pts = [
        Vector((-1.05, 1.00, 0.00)),
        Vector((-0.35, 2.24, 0.88)),
        Vector((-1.05, 2.24, 0.00)),
        Vector((-0.35, 1.00, 0.88)),
    ]

    shots = {
        "1": (
            "shot_01_front_3quarter.png",
            create_auto_framed_camera(
                "Cam_01_Front3Q",
                direction_vec=(-0.74, 0.82, 0.21),
                target=(0.0, 0.05, 0.62),
                focal_mm=55.0,
                margin_frac=0.12,
                car_collection=car_col,
                studio_collection=studio_col,
            ),
        ),
        "2": (
            "shot_02_side_profile.png",
            create_auto_framed_camera(
                "Cam_02_SideProfile",
                direction_vec=(-1.0, 0.0, 0.03),
                target=(0.0, -0.02, 0.64),
                focal_mm=85.0,
                margin_frac=0.11,
                car_collection=car_col,
                studio_collection=studio_col,
            ),
        ),
        "3": (
            "shot_03_rear_3quarter.png",
            create_auto_framed_camera(
                "Cam_03_Rear3Q",
                direction_vec=(-0.72, -0.84, 0.26),
                target=(0.0, -0.15, 0.66),
                focal_mm=55.0,
                margin_frac=0.12,
                car_collection=car_col,
                studio_collection=studio_col,
            ),
        ),
        "4": (
            "shot_04_detail_wheel_headlight.png",
            create_auto_framed_camera(
                "Cam_04_DetailWheelHeadlight",
                direction_vec=(-0.82, 0.65, 0.16),
                target=(-0.78, 1.54, 0.44),
                focal_mm=65.0,
                margin_frac=0.10,
                car_collection=car_col,
                studio_collection=studio_col,
                custom_points=detail_pts,
            ),
        ),
    }

    shot_keys = ["1", "2", "3", "4"] if args.shot == "all" else [args.shot]
    total_start = time.time()

    for key in shot_keys:
        filename, cam_obj = shots[key]
        bpy.context.scene.camera = cam_obj
        out_png = os.path.join(args.out, filename)
        bpy.context.scene.render.filepath = out_png
        t0 = time.time()
        bpy.ops.render.render(write_still=True)
        dt = time.time() - t0
        metrics = write_metrics_json(
            os.path.join(args.out, f"gt3_metrics_shot_{key}.json"),
            car_col,
            dt,
        )
        print(f"[SHOT {key}] Rendered {out_png} in {dt:.2f}s | tris={metrics['total_car_tris']} min_z={metrics['min_z_m']}")

    if args.shot == "all":
        write_metrics_json(
            os.path.join(args.out, "gt3_metrics_shot_all.json"),
            car_col,
            time.time() - total_start,
        )


if __name__ == "__main__":
    main()
