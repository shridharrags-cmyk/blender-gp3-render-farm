#!/usr/bin/env python3
"""
build_gt3_car.py (b3) — Headless Blender 5.0.1 Production Script
Porsche 911 GT3 R (#17) Chartreuse-Lime & Deep Jet Matte-Carbon Race Car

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
# 1. CLI PARSING & SCENE UTILITIES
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
# 2. C1 CATMULL-ROM SPLINE EVALUATOR & PURE-PYTHON NUMPY PNG/SDF ENGINE
# =============================================================================

def eval_catmull_rom_1d(knots, x):
    """Evaluate a C1-continuous Catmull-Rom spline through sorted [(x0, y0), ...]."""
    if x <= knots[0][0]:
        return knots[0][1]
    if x >= knots[-1][0]:
        return knots[-1][1]
    n = len(knots)
    lo, hi = 0, n - 2
    while lo <= hi:
        mid = (lo + hi) // 2
        if knots[mid][0] <= x <= knots[mid + 1][0]:
            i = mid
            break
        elif x < knots[mid][0]:
            hi = mid - 1
        else:
            lo = mid + 1
    else:
        i = max(0, min(n - 2, lo))

    x0, y0 = knots[max(0, i - 1)]
    x1, y1 = knots[i]
    x2, y2 = knots[i + 1]
    x3, y3 = knots[min(n - 1, i + 2)]

    dx = x2 - x1
    t = (x - x1) / (dx if abs(dx) > 1e-9 else 1.0)
    t2 = t * t
    t3 = t2 * t

    m1 = ((y2 - y0) / (x2 - x0 + 1e-9)) * dx if i > 0 else (y2 - y1)
    m2 = ((y3 - y1) / (x3 - x1 + 1e-9)) * dx if i + 1 < n - 1 else (y2 - y1)

    h00 = 2.0 * t3 - 3.0 * t2 + 1.0
    h10 = t3 - 2.0 * t2 + t
    h01 = -2.0 * t3 + 3.0 * t2
    h11 = t3 - t2
    return h00 * y1 + h10 * m1 + h01 * y2 + h11 * m2


def smoothstep(edge0, edge1, x):
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0 + 1e-12)))
    return t * t * (3.0 - 2.0 * t)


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


def save_load_pack_texture(filepath, arr_f32, colorspace="sRGB"):
    """Save float32 [0..1] RGBA array to disk PNG, reload, pack, and print RGB/A stats."""
    u8 = (np.clip(arr_f32, 0.0, 1.0) * 255.0).astype(np.uint8)
    write_png_rgba(filepath, u8)
    img = bpy.data.images.load(filepath, check_existing=False)
    try:
        img.colorspace_settings.name = colorspace
    except Exception:
        pass
    img.pack()
    rgb = u8[..., :3].astype(np.float32) / 255.0
    alp = u8[..., 3].astype(np.float32) / 255.0
    print(
        f"[TEX] {os.path.basename(filepath)} ({u8.shape[1]}x{u8.shape[0]}, {colorspace}) | "
        f"RGB min/mean/max={rgb.min():.3f}/{rgb.mean():.3f}/{rgb.max():.3f} | "
        f"A min/mean/max={alp.min():.3f}/{alp.mean():.3f}/{alp.max():.3f}"
    )
    return img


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
    h, w, _ = canvas.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dx = xx - cx
    dy = cy - yy
    r = np.sqrt(dx * dx + dy * dy)
    theta = np.arctan2(dy, dx)

    dtheta = (theta - angle_center_rad + math.pi) % (2.0 * math.pi) - math.pi

    if top_side:
        u_arc = (-dtheta / angular_span_rad) + 0.5
        v_rad = (r - (radius - char_h * 0.5)) / char_h
    else:
        u_arc = (dtheta / angular_span_rad) + 0.5
        v_rad = ((radius + char_h * 0.5) - r) / char_h

    arc_len = radius * angular_span_rad
    px = u_arc * arc_len
    py = v_rad * char_h

    text = text.upper()
    n = len(text)
    char_w = (arc_len * 0.78) / max(n, 1)
    spacing = (arc_len * 0.22) / max(n - 1, 1)

    band = (r >= radius - char_h * 0.85) & (r <= radius + char_h * 0.85) & (np.abs(dtheta) <= angular_span_rad * 0.65)
    if not np.any(band):
        return

    px_b = px[band]
    py_b = py[band]
    min_d = np.full(px_b.shape, 1e6, dtype=np.float32)

    for idx, ch in enumerate(text):
        strokes = VECTOR_GLYPHS.get(ch, [])
        gx0 = idx * (char_w + spacing)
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
# 3. HIGH-RES LIVERY, MASK & TECHNICAL TEXTURE GENERATORS
# =============================================================================

def gen_body_livery_tex(tex_dir):
    """Generate crisp Object-projected Top & Side body livery masks + carbon twill."""
    out = {}

    # 3A. Deep Jet 2x2 Carbon Twill Weave Tile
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
        0.042 + 0.024 * np.sin(fx * math.pi),
        0.026 + 0.016 * np.sin(fy * math.pi),
    )
    c = np.zeros((h, w, 4), dtype=np.float32)
    c[..., 0] = shade * 0.92
    c[..., 1] = shade * 0.96
    c[..., 2] = shade * 1.06
    c[..., 3] = 1.0
    out["carbon_twill"] = save_load_pack_texture(os.path.join(tex_dir, "carbon_twill.png"), c, "Non-Color")

    # 3B. Top Body Livery Mask (TWO symmetric bold jet-black hood stripes + U-duct + headlight wells)
    # Maps X in [-1.15, +1.15] -> u in [0, 1], Y in [-2.35, +2.35] -> v in [0, 1]
    w, h = 1024, 2048
    c = np.zeros((h, w, 4), dtype=np.float32)
    c[..., 3] = 1.0
    yy_px, xx_px = np.mgrid[0:h, 0:w].astype(np.float32)
    wx = (xx_px / (w - 1.0) - 0.5) * 2.30
    wy = (0.5 - yy_px / (h - 1.0)) * 4.70

    # Deep U-shaped hood air extractor recess (y in [0.90, 1.48], |x| <= 0.30)
    # Center lime-yellow spine splits cleanly forward from the U-duct down to the DUNLOP nose banner!
    u_duct = (wy >= 0.90) & (wy <= 1.34) & (np.abs(wx) <= 0.28)
    u_front_arc = (wy > 1.34) & (((wx / 0.28) ** 2 + ((wy - 1.34) / 0.16) ** 2) <= 1.0)
    # Keep a crisp center lime-yellow spine across the nose forward of y=1.34 so there's ZERO "7/hook" blob!
    u_mask = u_duct | u_front_arc

    # TWO bold symmetric jet-black racing stripes flanking the U-duct & running cleanly forward to y=2.00!
    t_nose = np.clip((wy - 0.84) / (2.00 - 0.84), 0.0, 1.0)
    in_edge = 0.115 - 0.025 * t_nose
    out_edge = 0.305 - 0.055 * t_nose
    stripes = (wy >= 0.84) & (wy <= 2.00) & (np.abs(wx) >= in_edge) & (np.abs(wx) <= out_edge)

    # Crisp thin outer accent pinstripe beside each main stripe
    pin_in = out_edge + 0.018
    pin_out = out_edge + 0.032
    pinstripes = (wy >= 0.86) & (wy <= 1.94) & (np.abs(wx) >= pin_in) & (np.abs(wx) <= pin_out)

    # Pitch-black recessed headlight oval cavities
    hl_mask = np.zeros_like(wx, dtype=bool)
    for sgn in (-1.0, 1.0):
        du = (wx - sgn * 0.675) / 0.148
        dv = (wy - 1.655) / 0.188
        hl_mask |= (du * du + dv * dv) <= 1.0

    # Rear horizontal taillight fascia band
    rear_band = wy <= -2.13

    top_carbon = (u_mask | stripes | pinstripes | hl_mask | rear_band).astype(np.float32)
    c[..., 0] = top_carbon
    c[..., 1] = top_carbon
    c[..., 2] = top_carbon
    out["mask_top"] = save_load_pack_texture(os.path.join(tex_dir, "livery_mask_top.png"), c, "Non-Color")

    # 3C. Side Body Livery Mask (Diagonal Rear-Quarter Jet-Black Swoosh + D-Scoop + Door Shutline + Front Mouth)
    # Maps Y in [-2.35, +2.35] -> u in [0, 1], Z in [0.0, 1.40] -> v in [0, 1]
    w, h = 2048, 1024
    c = np.zeros((h, w, 4), dtype=np.float32)
    c[..., 3] = 1.0
    yy_px, xx_px = np.mgrid[0:h, 0:w].astype(np.float32)
    wy = (xx_px / (w - 1.0) - 0.5) * 4.70
    wz = (1.0 - yy_px / (h - 1.0)) * 1.40

    diag_y_boundary = -0.08 - (wz - 0.12) * 1.08
    rear_swoosh = (wy <= diag_y_boundary) & (wz <= 0.94)
    rear_swoosh &= ~((wz > 0.80) & (wy < -1.10) & (wy > -2.13))

    d_scoop = (wy >= -0.84) & (wy <= -0.58) & (wz >= 0.43) & (wz <= 0.72)
    sill_strip = (wz <= 0.145) & (wy >= -1.85) & (wy <= 1.85)
    front_mouth = (wy >= 2.04) & (wz <= 0.345)
    rear_taillight_band = (wy <= -2.10) & (wz >= 0.61) & (wz <= 0.75)
    rear_diffuser_cut = (wy <= -1.94) & (wz <= 0.35)

    door_front = (np.abs(wy - 0.68) < 0.0045) & (wz >= 0.16) & (wz <= 0.81)
    door_rear = (np.abs(wy - (-0.42)) < 0.0045) & (wz >= 0.16) & (wz <= 0.84)
    door_bot = (np.abs(wz - 0.165) < 0.004) & (wy >= -0.42) & (wy <= 0.68)

    side_carbon = (
        rear_swoosh
        | d_scoop
        | sill_strip
        | front_mouth
        | rear_taillight_band
        | rear_diffuser_cut
        | door_front
        | door_rear
        | door_bot
    ).astype(np.float32)
    c[..., 0] = side_carbon
    c[..., 1] = side_carbon
    c[..., 2] = side_carbon
    out["mask_side"] = save_load_pack_texture(os.path.join(tex_dir, "livery_mask_side.png"), c, "Non-Color")

    return out


def generate_all_textures(tex_dir):
    """Generate every PNG texture via NumPy, save to disk, reload, pack, and log stats."""
    os.makedirs(tex_dir, exist_ok=True)
    textures = gen_body_livery_tex(tex_dir)

    jet_blk = (10, 12, 15, 255)
    lime_yel = (176, 198, 18, 255)

    # 3.1 License Plate: "GT3-R #17" (EU style white plate with blue left bar)
    w, h = 1024, 256
    c = np.zeros((h, w, 4), dtype=np.float32)
    c[..., 0:3] = 0.94
    c[..., 3] = 1.0
    border = 10
    c[:border, :, 0:3] = 0.04
    c[-border:, :, 0:3] = 0.04
    c[:, :border, 0:3] = 0.04
    c[:, -border:, 0:3] = 0.04
    c[border:-border, border:115, 0] = 0.05
    c[border:-border, border:115, 1] = 0.18
    c[border:-border, border:115, 2] = 0.62
    draw_sdf_text(c, "D", 62, 185, 36, 52, 6, 8.0, (255, 255, 255, 255))
    yy, xx = np.mgrid[0:h, 0:w]
    for s in range(12):
        ang = 2.0 * math.pi * s / 12.0
        sx = 62 + 24 * math.cos(ang)
        sy = 78 + 24 * math.sin(ang)
        star = ((xx - sx) ** 2 + (yy - sy) ** 2) < 12.0
        c[star, 0:3] = (0.98, 0.85, 0.12)
    draw_sdf_text(c, "GT3-R #17", 560, 128, 74, 142, 16, 18.0, (10, 12, 15, 255), italic_shear=0.04)
    textures["plate"] = save_load_pack_texture(os.path.join(tex_dir, "license_plate.png"), c, "sRGB")

    # 3.2 Clean Door Livery (#17 + GRAN TURISMO + DUNLOP + Angled D Arrow)
    w, h = 1536, 768
    c = np.zeros((h, w, 4), dtype=np.float32)
    draw_filled_polygon(c, [(170, 130), (610, 130), (565, 625), (125, 625)], jet_blk)
    draw_filled_polygon(c, [(188, 265), (565, 265), (538, 525), (160, 525)], lime_yel)
    draw_sdf_text(c, "GRAN TURISMO", 385, 198, 24, 36, 6, 6.0, (242, 245, 248, 255), italic_shear=0.10)
    draw_sdf_text(c, "17", 362, 395, 132, 196, 26, 32.0, jet_blk, italic_shear=0.12)
    draw_sdf_text(c, "DUNLOP", 352, 572, 42, 44, 10, 8.5, lime_yel, italic_shear=0.10)
    draw_filled_polygon(
        c,
        [(690, 96), (1185, 330), (1185, 395), (655, 665), (595, 665), (1065, 362), (650, 96)],
        jet_blk,
    )
    draw_filled_polygon(c, [(720, 198), (1015, 362), (720, 525)], jet_blk)
    draw_filled_polygon(c, [(752, 242), (945, 362), (752, 482)], lime_yel)
    draw_sdf_text(c, "D", 825, 362, 92, 118, 10, 22.0, jet_blk, italic_shear=0.08)
    textures["door_livery"] = save_load_pack_texture(os.path.join(tex_dir, "door_livery.png"), c, "sRGB")

    # 3.3 Windshield Sunstrip ("GRAN TURISMO")
    w, h = 1536, 256
    c = np.zeros((h, w, 4), dtype=np.float32)
    c[..., 0:3] = (0.014, 0.016, 0.020)
    c[..., 3] = 0.99
    c[-14:, :, 0:3] = (0.62, 0.72, 0.04)
    draw_sdf_text(c, "GRAN TURISMO", w * 0.5, h * 0.48, 66, 98, 22, 15.0, (242, 245, 248, 255), italic_shear=0.12)
    textures["sunstrip"] = save_load_pack_texture(os.path.join(tex_dir, "sunstrip.png"), c, "sRGB")

    # 3.4 Nose & Fender "DUNLOP" Decal (crisp jet-black with flying-D arrow)
    w, h = 1024, 256
    c = np.zeros((h, w, 4), dtype=np.float32)
    draw_filled_polygon(c, [(36, 72), (148, 128), (36, 184)], jet_blk)
    draw_filled_polygon(c, [(56, 95), (120, 128), (56, 161)], lime_yel)
    draw_sdf_text(c, "DUNLOP", 568, 128, 108, 138, 20, 28.0, jet_blk, italic_shear=0.14)
    textures["nose_dunlop"] = save_load_pack_texture(os.path.join(tex_dir, "nose_dunlop.png"), c, "sRGB")

    # 3.5 Lower Front Bumper "GRAN TURISMO" Decal (compact & unclipped)
    w, h = 1024, 256
    c = np.zeros((h, w, 4), dtype=np.float32)
    draw_filled_polygon(c, [(170, 52), (340, 52), (324, 82), (154, 82)], jet_blk)
    draw_filled_polygon(c, [(360, 52), (512, 52), (496, 82), (344, 82)], jet_blk)
    draw_sdf_text(c, "GRAN TURISMO", 512, 152, 60, 82, 12, 15.0, jet_blk, italic_shear=0.10)
    textures["bumper_gt"] = save_load_pack_texture(os.path.join(tex_dir, "bumper_gt.png"), c, "sRGB")

    # 3.6 Tire Sidewall Texture (upright yellow "DUNLOP" arcs on deep matte rubber)
    w, h = 1024, 1024
    c = np.zeros((h, w, 4), dtype=np.float32)
    c[..., 0:3] = (0.018, 0.020, 0.024)
    c[..., 3] = 1.0
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    rr = np.sqrt((xx - 512.0) ** 2 + (yy - 512.0) ** 2)
    ring = ((np.abs(rr - 465.0) < 3.0) | (np.abs(rr - 340.0) < 2.5)).astype(np.float32)
    c[..., 0:3] += ring[..., None] * 0.010
    draw_sdf_arc_text(
        c, "DUNLOP", 512.0, 512.0, 406.0, math.pi * 0.5, 1.12, 66.0, 14.5, (238, 224, 24, 255), top_side=True
    )
    draw_sdf_arc_text(
        c, "DUNLOP", 512.0, 512.0, 406.0, -math.pi * 0.5, 1.12, 66.0, 14.5, (238, 224, 24, 255), top_side=False
    )
    ang = np.arctan2(512.0 - yy, xx - 512.0)
    for ang_deg in (0, 180):
        da = np.abs((ang - math.radians(ang_deg) + math.pi) % (2 * math.pi) - math.pi)
        dash = (np.abs(rr - 406.0) < 12.0) & (da < math.radians(9))
        c[dash, 0:3] = (0.93, 0.88, 0.10)
    textures["tire_sidewall"] = save_load_pack_texture(os.path.join(tex_dir, "tire_sidewall.png"), c, "sRGB")

    # 3.7 Cross-Drilled Brushed-Steel Brake Rotor Texture
    w, h = 1024, 1024
    c = np.zeros((h, w, 4), dtype=np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    rr = np.sqrt((xx - 512.0) ** 2 + (yy - 512.0) ** 2)
    grooves = 0.62 + 0.08 * np.sin(rr * 0.75) + 0.04 * np.sin(rr * 2.1 + 0.5)
    c[..., 0] = grooves * 0.96
    c[..., 1] = grooves * 0.97
    c[..., 2] = grooves * 1.00
    c[..., 3] = 1.0
    c[rr < 235.0, 0:3] = 0.09
    for arm in range(18):
        base_a = 2.0 * math.pi * arm / 18.0
        for step in range(4):
            hr = 285.0 + step * 52.0
            ha = base_a + step * 0.075
            hx = 512.0 + hr * math.cos(ha)
            hy = 512.0 + hr * math.sin(ha)
            hole = ((xx - hx) ** 2 + (yy - hy) ** 2) < (10.5 ** 2)
            c[hole, 0:3] = 0.02
    textures["brake_rotor"] = save_load_pack_texture(os.path.join(tex_dir, "brake_rotor.png"), c, "sRGB")

    # 3.8 Glowing MoTeC Digital Telemetry Dash Screen
    w, h = 512, 256
    c = np.zeros((h, w, 4), dtype=np.float32)
    c[..., 0:3] = (0.015, 0.02, 0.03)
    c[..., 3] = 1.0
    for i in range(10):
        lx0 = 56 + i * 40
        col = (0.12, 0.96, 0.25) if i < 5 else ((0.98, 0.85, 0.10) if i < 8 else (0.98, 0.14, 0.10))
        c[18:42, lx0:lx0 + 28, 0:3] = col
    draw_sdf_text(c, "4", 256, 138, 86, 118, 10, 16.0, (240, 248, 255, 255))
    draw_sdf_text(c, "248", 108, 160, 34, 48, 8, 7.0, (90, 235, 130, 255))
    draw_sdf_text(c, "1.34", 408, 160, 30, 44, 6, 6.0, (250, 210, 60, 255))
    textures["dash_screen"] = save_load_pack_texture(os.path.join(tex_dir, "dash_screen.png"), c, "sRGB")

    # 3.9 Subtle Pitch-Black Honeycomb Mesh Texture for Front Radiator Grille
    w, h = 256, 256
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    gx = np.abs(np.sin(xx * math.pi / 16.0))
    gy = np.abs(np.sin(yy * math.pi / 16.0))
    grid_line = ((gx < 0.18) | (gy < 0.18)).astype(np.float32)
    c = np.zeros((h, w, 4), dtype=np.float32)
    c[..., 0] = 0.004 + grid_line * 0.022
    c[..., 1] = 0.005 + grid_line * 0.024
    c[..., 2] = 0.006 + grid_line * 0.028
    c[..., 3] = 1.0
    textures["grille_mesh"] = save_load_pack_texture(os.path.join(tex_dir, "grille_mesh.png"), c, "sRGB")

    return textures


# =============================================================================
# 4. PBR CYCLES MATERIALS (DEEP JET CARBON #0A0C0F & RICH CHARTREUSE-LIME)
# =============================================================================

def build_materials(textures):
    mats = {}

    # 4.1 Unified Body Livery Material:
    # Rich Chartreuse-Lime linear (0.30, 0.37, 0.003) [Roughness=0.14, Coat=1.0]
    # <-> Deep Jet Matte-Carbon [0.006, 0.007, 0.009] [Roughness=0.42, Coat=0.08, Specular=0.18]
    m = bpy.data.materials.new("Mat_Body_Livery")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")

    tc = nt.nodes.new("ShaderNodeTexCoord")
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    sep_n = nt.nodes.new("ShaderNodeSeparateXYZ")
    sep_p = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(geom.outputs["Normal"], sep_n.inputs["Vector"])
    nt.links.new(tc.outputs["Object"], sep_p.inputs["Vector"])

    # Object (X, Y) -> Top Mask UV
    mp_top = nt.nodes.new("ShaderNodeMapping")
    mp_top.inputs["Location"].default_value = (0.5, 0.5, 0.0)
    mp_top.inputs["Scale"].default_value = (1.0 / 2.30, 1.0 / 4.70, 1.0)
    nt.links.new(tc.outputs["Object"], mp_top.inputs["Vector"])
    tex_top = nt.nodes.new("ShaderNodeTexImage")
    tex_top.image = textures["mask_top"]
    tex_top.extension = "CLIP"
    nt.links.new(mp_top.outputs["Vector"], tex_top.inputs["Vector"])

    nz_gate = nt.nodes.new("ShaderNodeMath")
    nz_gate.operation = "GREATER_THAN"
    nz_gate.inputs[1].default_value = 0.32
    nt.links.new(sep_n.outputs["Z"], nz_gate.inputs[0])
    top_gated = nt.nodes.new("ShaderNodeMath")
    top_gated.operation = "MULTIPLY"
    nt.links.new(tex_top.outputs["Color"], top_gated.inputs[0])
    nt.links.new(nz_gate.outputs["Value"], top_gated.inputs[1])

    # Object (Y, Z) -> Side Mask UV
    comb_side = nt.nodes.new("ShaderNodeCombineXYZ")
    math_uy = nt.nodes.new("ShaderNodeMath")
    math_uy.operation = "MULTIPLY_ADD"
    math_uy.inputs[1].default_value = 1.0 / 4.70
    math_uy.inputs[2].default_value = 0.5
    nt.links.new(sep_p.outputs["Y"], math_uy.inputs[0])
    math_vz = nt.nodes.new("ShaderNodeMath")
    math_vz.operation = "MULTIPLY"
    math_vz.inputs[1].default_value = 1.0 / 1.40
    nt.links.new(sep_p.outputs["Z"], math_vz.inputs[0])
    nt.links.new(math_uy.outputs["Value"], comb_side.inputs["X"])
    nt.links.new(math_vz.outputs["Value"], comb_side.inputs["Y"])
    tex_side = nt.nodes.new("ShaderNodeTexImage")
    tex_side.image = textures["mask_side"]
    tex_side.extension = "CLIP"
    nt.links.new(comb_side.outputs["Vector"], tex_side.inputs["Vector"])

    carbon_mask = nt.nodes.new("ShaderNodeMath")
    carbon_mask.operation = "MAXIMUM"
    carbon_mask.use_clamp = True
    nt.links.new(top_gated.outputs["Value"], carbon_mask.inputs[0])
    nt.links.new(tex_side.outputs["Color"], carbon_mask.inputs[1])

    # Carbon twill micro-weave bump
    mp_cw = nt.nodes.new("ShaderNodeMapping")
    mp_cw.inputs["Scale"].default_value = (34.0, 34.0, 34.0)
    nt.links.new(tc.outputs["Object"], mp_cw.inputs["Vector"])
    tex_cw = nt.nodes.new("ShaderNodeTexImage")
    tex_cw.image = textures["carbon_twill"]
    tex_cw.projection = "BOX"
    tex_cw.projection_blend = 0.2
    nt.links.new(mp_cw.outputs["Vector"], tex_cw.inputs["Vector"])

    # Deepened metallic chartreuse-lime (0.30, 0.37, 0.003) <-> Deep jet matte-carbon (0.006, 0.007, 0.009)
    mix_col = nt.nodes.new("ShaderNodeMix")
    mix_col.data_type = "RGBA"
    mix_col.inputs["A"].default_value = (0.30, 0.37, 0.003, 1.0)
    mix_col.inputs["B"].default_value = (0.006, 0.007, 0.009, 1.0)
    nt.links.new(carbon_mask.outputs["Value"], mix_col.inputs["Factor"])
    nt.links.new(mix_col.outputs["Result"], bsdf.inputs["Base Color"])

    # Roughness: 0.14 (gloss lime) <-> 0.42 (deep jet matte carbon)
    map_r = nt.nodes.new("ShaderNodeMapRange")
    map_r.inputs["To Min"].default_value = 0.14
    map_r.inputs["To Max"].default_value = 0.42
    nt.links.new(carbon_mask.outputs["Value"], map_r.inputs["Value"])
    nt.links.new(map_r.outputs["Result"], bsdf.inputs["Roughness"])

    # Coat Weight: 1.0 (lime) <-> 0.08 (matte carbon)
    map_c = nt.nodes.new("ShaderNodeMapRange")
    map_c.inputs["To Min"].default_value = 1.0
    map_c.inputs["To Max"].default_value = 0.08
    nt.links.new(carbon_mask.outputs["Value"], map_c.inputs["Value"])
    nt.links.new(map_c.outputs["Result"], bsdf.inputs["Coat Weight"])

    # Metallic: 0.50 (lime metallic flake) <-> 0.06 (carbon)
    map_m = nt.nodes.new("ShaderNodeMapRange")
    map_m.inputs["To Min"].default_value = 0.50
    map_m.inputs["To Max"].default_value = 0.06
    nt.links.new(carbon_mask.outputs["Value"], map_m.inputs["Value"])
    nt.links.new(map_m.outputs["Result"], bsdf.inputs["Metallic"])

    # Specular IOR Level: 0.50 (lime) <-> 0.18 (keeps carbon deep jet-black under bright studio lights!)
    map_s = nt.nodes.new("ShaderNodeMapRange")
    map_s.inputs["To Min"].default_value = 0.50
    map_s.inputs["To Max"].default_value = 0.18
    nt.links.new(carbon_mask.outputs["Value"], map_s.inputs["Value"])
    if "Specular IOR Level" in bsdf.inputs:
        nt.links.new(map_s.outputs["Result"], bsdf.inputs["Specular IOR Level"])

    bump_str = nt.nodes.new("ShaderNodeMath")
    bump_str.operation = "MULTIPLY"
    bump_str.inputs[1].default_value = 0.055
    nt.links.new(carbon_mask.outputs["Value"], bump_str.inputs[0])
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Distance"].default_value = 0.0015
    nt.links.new(bump_str.outputs["Value"], bump.inputs["Strength"])
    nt.links.new(tex_cw.outputs["Color"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    set_bsdf_input(bsdf, "Coat Roughness", 0.04)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    mats["body_livery"] = m

    # 4.2 Standalone Rich Chartreuse-Lime Paint (Wing top, mirrors, accent stripe)
    m = bpy.data.materials.new("Paint_LimeYellow")
    m.use_nodes = True
    bsdf = m.node_tree.nodes["Principled BSDF"]
    set_bsdf_input(bsdf, "Base Color", (0.30, 0.37, 0.003, 1.0))
    set_bsdf_input(bsdf, "Metallic", 0.50)
    set_bsdf_input(bsdf, "Roughness", 0.14)
    set_bsdf_input(bsdf, "Coat Weight", 1.0)
    set_bsdf_input(bsdf, "Coat Roughness", 0.035)
    set_bsdf_input(bsdf, "Specular IOR Level", 0.50)
    mats["paint_yellow"] = m

    # 4.3 Deep Jet Matte-Carbon (#0A0C0F) — TRUE deep jet black, never medium slate grey!
    m = bpy.data.materials.new("Mat_Matte_Carbon")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (34.0, 34.0, 34.0)
    tex_cw = nt.nodes.new("ShaderNodeTexImage")
    tex_cw.image = textures["carbon_twill"]
    tex_cw.projection = "BOX"
    tex_cw.projection_blend = 0.2
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.06
    bump.inputs["Distance"].default_value = 0.0015
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
    nt.links.new(mp.outputs["Vector"], tex_cw.inputs["Vector"])
    nt.links.new(tex_cw.outputs["Color"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    set_bsdf_input(bsdf, "Base Color", (0.005, 0.006, 0.008, 1.0))
    set_bsdf_input(bsdf, "Metallic", 0.06)
    set_bsdf_input(bsdf, "Roughness", 0.44)
    set_bsdf_input(bsdf, "Coat Weight", 0.08)
    set_bsdf_input(bsdf, "Coat Roughness", 0.25)
    set_bsdf_input(bsdf, "Specular IOR Level", 0.18)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    mats["carbon_matte"] = m

    # 4.4 Deep Gloss Pitch-Black Headlight Bowl & Trim (#040507)
    m = bpy.data.materials.new("Trim_PitchBlackGloss")
    m.use_nodes = True
    bsdf = m.node_tree.nodes["Principled BSDF"]
    set_bsdf_input(bsdf, "Base Color", (0.003, 0.004, 0.005, 1.0))
    set_bsdf_input(bsdf, "Metallic", 0.08)
    set_bsdf_input(bsdf, "Roughness", 0.14)
    set_bsdf_input(bsdf, "Coat Weight", 0.65)
    set_bsdf_input(bsdf, "Coat Roughness", 0.05)
    set_bsdf_input(bsdf, "Specular IOR Level", 0.28)
    mats["gloss_black"] = m

    # 4.5 Pitch-Black Matte Inner Cabin Tub & Radiator Recess (#050608)
    m = bpy.data.materials.new("Interior_PitchBlackMatte")
    m.use_nodes = True
    bsdf = m.node_tree.nodes["Principled BSDF"]
    set_bsdf_input(bsdf, "Base Color", (0.004, 0.005, 0.006, 1.0))
    set_bsdf_input(bsdf, "Metallic", 0.02)
    set_bsdf_input(bsdf, "Roughness", 0.84)
    set_bsdf_input(bsdf, "Specular IOR Level", 0.12)
    mats["interior_dark"] = m

    # 4.6 Pitch-Black Front Grille Honeycomb Mesh
    m = bpy.data.materials.new("Grille_PitchBlackMesh")
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (14.0, 14.0, 14.0)
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = textures["grille_mesh"]
    tex.projection = "BOX"
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
    nt.links.new(mp.outputs["Vector"], tex.inputs["Vector"])
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    set_bsdf_input(bsdf, "Metallic", 0.12)
    set_bsdf_input(bsdf, "Roughness", 0.55)
    set_bsdf_input(bsdf, "Specular IOR Level", 0.16)
    mats["grille_mesh"] = m

    # 4.7 Satin-Black Forged Wheel Rim
    m = bpy.data.materials.new("Wheel_SatinBlack")
    m.use_nodes = True
    bsdf = m.node_tree.nodes["Principled BSDF"]
    set_bsdf_input(bsdf, "Base Color", (0.008, 0.010, 0.012, 1.0))
    set_bsdf_input(bsdf, "Metallic", 0.82)
    set_bsdf_input(bsdf, "Roughness", 0.25)
    set_bsdf_input(bsdf, "Coat Weight", 0.24)
    set_bsdf_input(bsdf, "Coat Roughness", 0.16)
    mats["wheel_black"] = m

    # 4.8 Red Anodized Caliper / Center-Lock & Red Harness Fabric
    m = bpy.data.materials.new("Accent_RaceRed")
    m.use_nodes = True
    bsdf = m.node_tree.nodes["Principled BSDF"]
    set_bsdf_input(bsdf, "Base Color", hex_to_linear_rgba("#C81218"))
    set_bsdf_input(bsdf, "Metallic", 0.35)
    set_bsdf_input(bsdf, "Roughness", 0.20)
    set_bsdf_input(bsdf, "Coat Weight", 0.85)
    set_bsdf_input(bsdf, "Coat Roughness", 0.08)
    mats["race_red"] = m

    m = bpy.data.materials.new("Harness_RedFabric")
    m.use_nodes = True
    bsdf = m.node_tree.nodes["Principled BSDF"]
    set_bsdf_input(bsdf, "Base Color", hex_to_linear_rgba("#B6161C"))
    set_bsdf_input(bsdf, "Metallic", 0.0)
    set_bsdf_input(bsdf, "Roughness", 0.85)
    mats["harness_red"] = m

    # 4.9 Tire Tread & Upright DUNLOP Sidewall
    m = bpy.data.materials.new("Tire_Rubber")
    m.use_nodes = True
    bsdf = m.node_tree.nodes["Principled BSDF"]
    set_bsdf_input(bsdf, "Base Color", (0.008, 0.009, 0.011, 1.0))
    set_bsdf_input(bsdf, "Metallic", 0.0)
    set_bsdf_input(bsdf, "Roughness", 0.74)
    set_bsdf_input(bsdf, "Specular IOR Level", 0.18)
    mats["tire_rubber"] = m

    m = bpy.data.materials.new("Tire_Sidewall_Dunlop")
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = textures["tire_sidewall"]
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    set_bsdf_input(bsdf, "Metallic", 0.0)
    set_bsdf_input(bsdf, "Roughness", 0.64)
    set_bsdf_input(bsdf, "Specular IOR Level", 0.18)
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

    # 4.11 Thin-Glass Physical Fresnel + Transparent + Light Path -> Is Shadow Ray Bypass
    def make_thin_glass(name, trans_color, ior=1.44, gloss_rough=0.012, max_refl=0.28):
        mg = bpy.data.materials.new(name)
        mg.use_nodes = True
        nt = mg.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")

        transp = nt.nodes.new("ShaderNodeBsdfTransparent")
        transp.inputs["Color"].default_value = trans_color
        glossy = nt.nodes.new("ShaderNodeBsdfGlossy")
        glossy.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
        glossy.inputs["Roughness"].default_value = gloss_rough

        fresnel = nt.nodes.new("ShaderNodeFresnel")
        fresnel.inputs["IOR"].default_value = ior
        scale_f = nt.nodes.new("ShaderNodeMath")
        scale_f.operation = "MULTIPLY"
        scale_f.inputs[1].default_value = max_refl
        scale_f.use_clamp = True
        nt.links.new(fresnel.outputs["Fac"], scale_f.inputs[0])

        mix_vis = nt.nodes.new("ShaderNodeMixShader")
        nt.links.new(scale_f.outputs["Value"], mix_vis.inputs["Fac"])
        nt.links.new(transp.outputs["BSDF"], mix_vis.inputs[1])
        nt.links.new(glossy.outputs["BSDF"], mix_vis.inputs[2])

        lp = nt.nodes.new("ShaderNodeLightPath")
        shadow_transp = nt.nodes.new("ShaderNodeBsdfTransparent")
        shadow_transp.inputs["Color"].default_value = (0.98, 0.99, 1.0, 1.0)
        mix_sh = nt.nodes.new("ShaderNodeMixShader")
        nt.links.new(lp.outputs["Is Shadow Ray"], mix_sh.inputs["Fac"])
        nt.links.new(mix_vis.outputs["Shader"], mix_sh.inputs[1])
        nt.links.new(shadow_transp.outputs["BSDF"], mix_sh.inputs[2])
        nt.links.new(mix_sh.outputs["Shader"], out.inputs["Surface"])
        return mg

    mats["glass_cabin"] = make_thin_glass("Glass_Cabin", (0.52, 0.56, 0.60, 1.0), ior=1.48, gloss_rough=0.015, max_refl=0.35)
    mats["glass_headlight"] = make_thin_glass("Glass_HeadlightCover", (0.96, 0.98, 1.0, 1.0), ior=1.44, gloss_rough=0.010, max_refl=0.22)
    mats["glass_taillight"] = make_thin_glass("Glass_TaillightCover", (0.45, 0.04, 0.05, 1.0), ior=1.46, gloss_rough=0.015, max_refl=0.28)

    # 4.12 Emissive LED Matrix Optics (Emission Strength = 32.0) & Crimson Taillight Bar
    m = bpy.data.materials.new("LED_HeadlightDRL")
    m.use_nodes = True
    bsdf = m.node_tree.nodes["Principled BSDF"]
    set_bsdf_input(bsdf, "Base Color", (0.98, 0.99, 1.0, 1.0))
    set_bsdf_input(bsdf, "Emission Color", (0.94, 0.98, 1.0, 1.0))
    set_bsdf_input(bsdf, "Emission Strength", 32.0)
    mats["led_white"] = m

    m = bpy.data.materials.new("LED_TaillightRed")
    m.use_nodes = True
    bsdf = m.node_tree.nodes["Principled BSDF"]
    set_bsdf_input(bsdf, "Base Color", (0.94, 0.03, 0.03, 1.0))
    set_bsdf_input(bsdf, "Emission Color", (1.0, 0.035, 0.025, 1.0))
    set_bsdf_input(bsdf, "Emission Strength", 22.0)
    mats["led_red"] = m

    # 4.13 Chrome / Burnt-Titanium Exhaust (KEEP b2 WIN!)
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
    cr.color_ramp.elements[0].color = hex_to_linear_rgba("#3458B8")
    cr.color_ramp.elements[1].position = 1.0
    cr.color_ramp.elements[1].color = hex_to_linear_rgba("#B8A488")
    e_mid = cr.color_ramp.elements.new(0.42)
    e_mid.color = hex_to_linear_rgba("#8A5E7A")
    nt.links.new(tc.outputs["Generated"], sep.inputs["Vector"])
    nt.links.new(sep.outputs["Y"], cr.inputs["Fac"])
    nt.links.new(cr.outputs["Color"], bsdf.inputs["Base Color"])
    set_bsdf_input(bsdf, "Metallic", 0.95)
    set_bsdf_input(bsdf, "Roughness", 0.22)
    mats["titanium"] = m

    # 4.14 Crisp Decal Materials
    def make_decal_mat(name, image, alpha_blend=True, roughness=0.28, metallic=0.05, coat=0.14, spec=0.22, emissive=0.0):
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
        set_bsdf_input(bsdf, "Coat Weight", coat if emissive == 0.0 else 0.05)
        set_bsdf_input(bsdf, "Coat Roughness", 0.08)
        set_bsdf_input(bsdf, "Specular IOR Level", spec)
        if emissive > 0.0:
            nt.links.new(tex.outputs["Color"], bsdf.inputs["Emission Color"])
            set_bsdf_input(bsdf, "Emission Strength", emissive)
        return md

    mats["decal_plate"] = make_decal_mat("Decal_LicensePlate", textures["plate"], alpha_blend=False, roughness=0.24, coat=0.20, spec=0.30)
    mats["decal_door"] = make_decal_mat("Decal_Door17", textures["door_livery"], alpha_blend=True, roughness=0.32, coat=0.12, spec=0.20)
    mats["decal_sunstrip"] = make_decal_mat("Decal_Sunstrip", textures["sunstrip"], alpha_blend=True, roughness=0.22, coat=0.25, spec=0.24)
    mats["decal_nose_dunlop"] = make_decal_mat("Decal_NoseDunlop", textures["nose_dunlop"], alpha_blend=True, roughness=0.32, coat=0.12, spec=0.20)
    mats["decal_bumper_gt"] = make_decal_mat("Decal_BumperGT", textures["bumper_gt"], alpha_blend=True, roughness=0.32, coat=0.12, spec=0.20)
    mats["dash_screen"] = make_decal_mat("Dash_TelemetryScreen", textures["dash_screen"], alpha_blend=False, roughness=0.10, emissive=6.5)

    return mats


# =============================================================================
# 5. GEOMETRY HELPERS & RAYCAST CONFORMAL DECAL PROJECTION
# =============================================================================

def add_tube_path(bm, points, radius, segments=10, closed=False):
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
            ring.append(bm.verts.new(p_vec + (side * math.cos(a) + binorm * math.sin(a)) * radius))
        rings.append(ring)

    count = n if closed else n - 1
    for i in range(count):
        r0 = rings[i]
        r1 = rings[(i + 1) % n]
        for s in range(segments):
            sn = (s + 1) % segments
            bm.faces.new((r0[s], r0[sn], r1[sn], r1[s]))


def build_uv_grid_object(name, eval_point_fn, u_steps, v_steps, mat, parent, collection):
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    grid = []
    for j in range(v_steps + 1):
        v = j / v_steps
        row = []
        for i in range(u_steps + 1):
            u = i / u_steps
            row.append(bm.verts.new(eval_point_fn(u, v)))
        grid.append(row)

    for j in range(v_steps):
        for i in range(u_steps):
            f = bm.faces.new((grid[j][i], grid[j][i + 1], grid[j + 1][i + 1], grid[j + 1][i]))
            uvs = [
                (i / u_steps, j / v_steps),
                ((i + 1) / u_steps, j / v_steps),
                ((i + 1) / u_steps, (j + 1) / v_steps),
                (i / u_steps, (j + 1) / v_steps),
            ]
            for loop, uv in zip(f.loops, uvs):
                loop[uv_layer].uv = uv

    return create_mesh_object(name, bm, mat=mat, parent=parent, smooth=True, collection=collection)


def project_decal_onto_body(name, eval_ray_fn, u_steps, v_steps, eval_body, offset_m, mat, parent, collection):
    def eval_pt(u, v):
        orig, direction, fallback = eval_ray_fn(u, v)
        hit, loc, norm, _ = eval_body.ray_cast(orig, direction)
        if hit:
            if norm.dot(direction) > 0.0:
                norm = -norm
            return loc + norm.normalized() * offset_m
        return fallback

    return build_uv_grid_object(name, eval_pt, u_steps, v_steps, mat, parent, collection)


# =============================================================================
# 6. C1 CATMULL-ROM PORSCHE 911 GT3 R BODY PROFILE CURVES
# =============================================================================

FRONT_AXLE_Y = 1.34
REAR_AXLE_Y = -1.16
FRONT_TIRE_R = 0.335
REAR_TIRE_R = 0.350
FRONT_TRACK_X = 0.855
REAR_TRACK_X = 0.875

KNOTS_Z_CENTERLINE = [
    (-2.22, 0.785), (-2.05, 0.850), (-1.70, 0.895), (-1.50, 0.840),
    (0.84, 0.780), (1.15, 0.745), (1.48, 0.675), (1.78, 0.575),
    (2.04, 0.455), (2.18, 0.375), (2.23, 0.320),
]

KNOTS_Z_FENDER_PEAK = [
    (-2.22, 0.780), (-1.95, 0.835), (-1.45, 0.895), (-1.05, 0.905),
    (-0.55, 0.860), (0.10, 0.825), (0.84, 0.810), (1.18, 0.845),
    (1.46, 0.835), (1.75, 0.715), (2.02, 0.545), (2.18, 0.415), (2.23, 0.340),
]

KNOTS_Z_BELTLINE = [
    (-2.22, 0.760), (-1.85, 0.815), (-1.20, 0.865), (-0.55, 0.840),
    (0.15, 0.810), (0.84, 0.795), (1.35, 0.780), (1.78, 0.665),
    (2.06, 0.495), (2.20, 0.375), (2.23, 0.310),
]

KNOTS_HW_HAUNCH = [
    (-2.22, 0.830), (-1.95, 0.940), (-1.55, 1.015), (-1.16, 1.040),
    (-0.75, 0.970), (-0.35, 0.910), (0.35, 0.905), (0.88, 0.945),
    (1.34, 1.015), (1.72, 0.965), (2.02, 0.895), (2.18, 0.790), (2.23, 0.700),
]

KNOTS_HW_SILL = [
    (-2.22, 0.740), (-1.85, 0.860), (-1.16, 0.920), (-0.55, 0.885),
    (0.55, 0.880), (1.34, 0.905), (1.85, 0.880), (2.12, 0.810), (2.23, 0.680),
]

# Smooth unbroken curved Porsche 911 teardrop roofline (rounded A-pillar -> roof corner!)
KNOTS_Z_ROOF = [
    (-1.72, 0.885), (-1.40, 0.968), (-1.04, 1.084), (-0.66, 1.196),
    (-0.32, 1.258), (-0.04, 1.275), (0.14, 1.260), (0.28, 1.214),
    (0.46, 1.102), (0.66, 0.955), (0.86, 0.795),
]

KNOTS_HW_ROOF = [
    (-1.72, 0.600), (-1.35, 0.560), (-0.85, 0.535), (-0.30, 0.548),
    (0.14, 0.562), (0.36, 0.595), (0.60, 0.652), (0.86, 0.715),
]


def z_centerline(y):
    return eval_catmull_rom_1d(KNOTS_Z_CENTERLINE, y)


def z_fender_peak(y):
    return eval_catmull_rom_1d(KNOTS_Z_FENDER_PEAK, y)


def z_beltline(y):
    return eval_catmull_rom_1d(KNOTS_Z_BELTLINE, y)


def hw_haunch(y):
    return eval_catmull_rom_1d(KNOTS_HW_HAUNCH, y)


def hw_sill(y):
    return eval_catmull_rom_1d(KNOTS_HW_SILL, y)


def z_roof(y):
    return eval_catmull_rom_1d(KNOTS_Z_ROOF, y)


def hw_roof(y):
    return eval_catmull_rom_1d(KNOTS_HW_ROOF, y)


def wheel_arch_z(y):
    z_base = 0.105
    dy_f = abs(y - FRONT_AXLE_Y)
    r_f = 0.378
    if dy_f < r_f:
        z_base = max(z_base, min(FRONT_TIRE_R + math.sqrt(max(0.0, r_f * r_f - dy_f * dy_f)), 0.700))
    dy_r = abs(y - REAR_AXLE_Y)
    r_r = 0.395
    if dy_r < r_r:
        z_base = max(z_base, min(REAR_TIRE_R + math.sqrt(max(0.0, r_r * r_r - dy_r * dy_r)), 0.735))
    return z_base


# =============================================================================
# 7. MAIN BODY SPLINE LOFT (DEEP OPEN HEADLIGHT CAVITIES + DEEP RADIATOR MOUTH)
# =============================================================================

def build_main_body_shell(mats, parent, collection):
    """Build GT3_Body_Main via C1 Catmull-Rom spline loft (36 stations x 18 cross-section
    points) with X Mirror (use_clip=True, bisect) + Subsurf(2,2).
    Headlight cavities are deeply depressed (-0.115 m) so the 6-layer LED Matrix units
    sit 100% unobstructed inside open pitch-black pockets!
    """
    bm = bmesh.new()

    y_stations = [
        2.23, 2.21, 2.17, 2.10, 2.02, 1.93, 1.84, 1.75, 1.66, 1.57,
        1.48, 1.38, 1.28, 1.18, 1.07, 0.96, 0.85, 0.72, 0.54, 0.32,
        0.08, -0.16, -0.38, -0.56, -0.68, -0.80, -0.94, -1.08, -1.22,
        -1.36, -1.52, -1.68, -1.84, -2.00, -2.13, -2.22,
    ]
    u_vals = [
        0.00, 0.06, 0.13, 0.21, 0.29, 0.37, 0.45, 0.52, 0.59,
        0.66, 0.73, 0.80, 0.86, 0.91, 0.95, 0.98, 1.00, 1.04,
    ]

    rings = []
    for y in y_stations:
        zc = z_centerline(y)
        zf = z_fender_peak(y)
        hw_h = hw_haunch(y)
        hw_s = hw_sill(y)
        z_low = wheel_arch_z(y)

        if y > 1.78:
            z_low = max(z_low, 0.095 + 0.015 * smoothstep(1.78, 2.23, y))
        elif y < -1.78:
            z_low = max(z_low, 0.135 + 0.145 * smoothstep(-1.78, -2.22, y))

        row = []
        for idx_u, u in enumerate(u_vals):
            if u <= 0.45:
                t = u / 0.45
                x = 0.0 if idx_u == 0 else hw_h * (0.82 * t)
                s_peak = math.sin(t * math.pi * 0.5)
                z = zc * (1.0 - s_peak) + zf * s_peak

                # Deep smooth U-shaped hood air extractor (-0.105 m cosine blend)
                if 0.86 <= y <= 1.52 and x < 0.34:
                    uy = 0.5 * (1.0 - math.cos(2.0 * math.pi * smoothstep(0.86, 1.52, y)))
                    ux = 1.0 - smoothstep(0.20, 0.33, x)
                    z -= 0.105 * uy * ux

                if -1.52 < y < 0.80 and x < hw_h * 0.70:
                    z = min(z, 0.76)

            elif u <= 1.00:
                t = (u - 0.45) / 0.55
                x_top = hw_h * 0.82
                x_mid = hw_h
                x_bot = hw_s
                if t < 0.45:
                    tt = t / 0.45
                    x = x_top + (x_mid - x_top) * math.sin(tt * math.pi * 0.5)
                else:
                    tt = (t - 0.45) / 0.55
                    x = x_mid + (x_bot - x_mid) * (tt ** 1.45)
                z = zf * (1.0 - t) + z_low * t

                # Recessed D-shaped rear brake scoop
                if -0.84 <= y <= -0.56 and 0.42 <= z <= 0.73:
                    sy = math.sin(smoothstep(-0.84, -0.56, y) * math.pi)
                    sz = math.sin(smoothstep(0.42, 0.73, z) * math.pi)
                    x -= 0.088 * sy * sz
            else:
                x = max(0.0, hw_s - 0.09)
                z = z_low

            y_pt, z_pt, x_pt = y, z, x

            # Taut front bumper tuck + WIDE, DEEP open pitch-black front radiator grille cavity
            if y > 2.00 and z < 0.36:
                t_low = smoothstep(0.36, 0.095, z)
                y_pt -= 0.060 * t_low * smoothstep(2.00, 2.23, y)
                if x < 0.75 and z < 0.34:
                    mouth_x = 1.0 - smoothstep(0.64, 0.75, x)
                    mouth_z = math.sin(smoothstep(0.095, 0.34, z) * math.pi)
                    y_pt -= 0.165 * mouth_x * mouth_z

            # DEEP open teardrop-oval headlight cavity depression (-0.115 m Z, -0.055 m Y)
            # Guarantees ZERO yellow/grey fender skin ever covers the 6-layer LED Matrix unit!
            if 1.44 <= y <= 1.88 and x >= 0.46 and z > 0.44:
                du = (x - 0.675) / 0.148
                dv = (y - 1.655) / 0.188
                dist2 = du * du + dv * dv
                if dist2 < 1.0:
                    dep = (1.0 - dist2) ** 0.55
                    z_pt -= 0.115 * dep
                    y_pt -= 0.055 * dep

            # Recessed horizontal rear taillight fascia channel
            if y < -2.11 and 0.61 <= z <= 0.75 and x < 0.80:
                rz = math.sin(smoothstep(0.61, 0.75, z) * math.pi)
                rx = 1.0 - smoothstep(0.72, 0.80, x)
                y_pt += 0.048 * rz * rx

            row.append(bm.verts.new((x_pt, y_pt, z_pt)))
        rings.append(row)

    n_r = len(rings)
    n_c = len(rings[0])
    for r in range(n_r - 1):
        for c in range(n_c - 1):
            bm.faces.new((rings[r][c], rings[r + 1][c], rings[r + 1][c + 1], rings[r][c + 1]))

    f_center = bm.verts.new((0.0, 2.04, 0.22))
    for c in range(n_c - 1):
        bm.faces.new((rings[0][c + 1], f_center, rings[0][c]))

    r_center = bm.verts.new((0.0, -2.18, 0.50))
    for c in range(n_c - 1):
        bm.faces.new((rings[-1][c], r_center, rings[-1][c + 1]))

    body_obj = create_mesh_object(
        "GT3_Body_Main",
        bm,
        mat=mats["body_livery"],
        parent=parent,
        smooth=True,
        collection=collection,
    )

    mir = body_obj.modifiers.new("Mirror_X", type="MIRROR")
    mir.use_axis = (True, False, False)
    mir.use_clip = True
    mir.use_bisect_axis = (True, False, False)
    mir.merge_threshold = 0.002

    sub = body_obj.modifiers.new("Subsurf", type="SUBSURF")
    sub.levels = 2
    sub.render_levels = 2

    return body_obj


# =============================================================================
# 8. SMOOTH TEARDROP GREENHOUSE, UNOBSTRUCTED 6-LAYER LED HEADLIGHTS & TAILLIGHT
# =============================================================================

def build_greenhouse_and_glass(mats, parent, collection):
    objs = []

    # 1) Matte-Carbon Teardrop Roof Panel + Rear Fastback Glass (smooth arch from y=+0.28!)
    bm = bmesh.new()
    y_roof = np.linspace(0.28, -1.68, 18)
    rings = []
    for y in y_roof:
        rw = hw_roof(y)
        rz = z_roof(y)
        row = []
        for s in np.linspace(-1.0, 1.0, 11):
            x = s * rw
            crown = 0.020 * (1.0 - s * s)
            row.append(bm.verts.new((x, y, rz + crown)))
        rings.append(row)
    for r in range(len(rings) - 1):
        for c in range(len(rings[0]) - 1):
            f = bm.faces.new((rings[r][c], rings[r + 1][c], rings[r + 1][c + 1], rings[r][c + 1]))
            cy = f.calc_center_median().y
            cx = abs(f.calc_center_median().x)
            if -1.56 < cy < -0.58 and cx < hw_roof(cy) * 0.78:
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

    # 2) Curved Windshield Thin-Glass (blends smoothly into rounded roof header at y=+0.28)
    bm = bmesh.new()
    y_ws = np.linspace(0.86, 0.28, 12)
    ws_rings = []
    for y in y_ws:
        rw = hw_roof(y)
        rz = z_roof(y)
        row = []
        for s in np.linspace(-1.0, 1.0, 13):
            x = s * rw
            y_wrap = y - 0.048 * (s * s)
            z_wrap = rz + 0.015 * (1.0 - s * s)
            row.append(bm.verts.new((x, y_wrap, z_wrap)))
        ws_rings.append(row)
    for r in range(len(ws_rings) - 1):
        for c in range(len(ws_rings[0]) - 1):
            bm.faces.new((ws_rings[r][c], ws_rings[r + 1][c], ws_rings[r + 1][c + 1], ws_rings[r][c + 1]))
    objs.append(create_mesh_object("Glass_Windshield", bm, mat=mats["glass_cabin"], parent=parent, smooth=True, collection=collection))

    # 3) Upright "GRAN TURISMO" Windshield Sunstrip
    def sunstrip_pt(u, v):
        s = 1.0 - 2.0 * u
        y = 0.42 - v * 0.14
        rw = hw_roof(y) * 0.965
        rz = z_roof(y)
        x = s * rw
        y_wrap = y - 0.048 * (s * s) + 0.004
        z_wrap = rz + 0.015 * (1.0 - s * s) + 0.004
        return Vector((x, y_wrap, z_wrap))

    objs.append(build_uv_grid_object("Decal_Sunstrip", sunstrip_pt, 16, 4, mats["decal_sunstrip"], parent, collection))

    # 4) Smooth Side Windows, Rounded Teardrop Quarter-Glass & Smooth Unbroken Arch Pillars
    for side, tag in [(-1.0, "L"), (1.0, "R")]:
        bm = bmesh.new()
        y_sw = np.linspace(0.76, -1.28, 22)
        sw_rings = []
        for y in y_sw:
            rw = hw_roof(y)
            rz = z_roof(y)
            zb = z_beltline(y)
            hw = hw_haunch(y) * 0.85
            top_z = max(rz - 0.022, zb + 0.02)
            bot_z = zb + 0.012
            row = []
            for t in np.linspace(0.0, 1.0, 5):
                z = bot_z * (1.0 - t) + top_z * t
                x = side * (hw * (1.0 - t) + rw * t + 0.020 * math.sin(t * math.pi))
                row.append(bm.verts.new((x, y, z)))
            sw_rings.append(row)
        for r in range(len(sw_rings) - 1):
            for c in range(len(sw_rings[0]) - 1):
                bm.faces.new((sw_rings[r][c], sw_rings[r + 1][c], sw_rings[r + 1][c + 1], sw_rings[r][c + 1]))
        objs.append(create_mesh_object(f"Glass_SideWindow_{tag}", bm, mat=mats["glass_cabin"], parent=parent, smooth=True, collection=collection))

        bm_p = bmesh.new()
        arch_pts = []
        for y in np.linspace(0.84, -1.36, 28):
            rw = hw_roof(y) + 0.012
            rz = z_roof(y) - 0.008
            wrap_y = y - 0.026 * smoothstep(0.20, 0.84, y)
            arch_pts.append((side * rw, wrap_y, rz))
        add_tube_path(bm_p, arch_pts, radius=0.026, segments=10)

        c_pts = [
            (side * (hw_roof(-1.34) + 0.01), -1.34, z_roof(-1.34) - 0.01),
            (side * (hw_haunch(-1.42) * 0.78), -1.42, z_beltline(-1.42) + 0.07),
            (side * (hw_haunch(-1.26) * 0.85), -1.26, z_beltline(-1.26) + 0.02),
            (side * (hw_haunch(-0.85) * 0.86), -0.85, z_beltline(-0.85) + 0.012),
        ]
        add_tube_path(bm_p, c_pts, radius=0.028, segments=10)

        y_b = -0.34
        add_tube_path(
            bm_p,
            [
                (side * (hw_haunch(y_b) * 0.855), y_b, z_beltline(y_b) + 0.01),
                (side * (hw_roof(y_b) + 0.012), y_b - 0.04, z_roof(y_b) - 0.018),
            ],
            radius=0.022,
            segments=8,
        )
        if side < 0:
            add_tube_path(bm_p, [(0.02, 0.83, 0.81), (-0.18, 0.63, 0.95), (-0.36, 0.43, 1.07)], radius=0.008, segments=6)

        objs.append(create_mesh_object(f"Trim_Pillars_{tag}", bm_p, mat=mats["gloss_black"], parent=parent, smooth=True, collection=collection))

    return objs


def build_photoreal_headlights_and_taillight(mats, eval_body, parent, collection):
    """Build 6-layer photoreal 3D LED Matrix headlight units calibrated to the EXACT
    fender rim height via ray_cast so the deep pitch-black bowl, chrome bi-LED projector,
    and 4 glowing Porsche quad LED DRL pods (Emission=32) are 100% unobstructed and
    razor-sharp through the clear Fresnel polycarbonate cover in shot_01 & shot_04!
    """
    objs = []

    for side, tag in [(-1.0, "L"), (1.0, "R")]:
        # Sample 4 perimeter rim points on the undepressed fender rim around (side*0.675, 1.655)
        rim_samples = []
        for ox, oy in [(0.0, 0.195), (0.0, -0.195), (side * 0.150, 0.0), (-side * 0.150, 0.0)]:
            h, loc, _, _ = eval_body.ray_cast(Vector((side * 0.675 + ox, 1.655 + oy, 1.6)), Vector((0.0, 0.0, -1.0)))
            if h:
                rim_samples.append(loc)
        if len(rim_samples) == 4:
            origin = (rim_samples[0] + rim_samples[1] + rim_samples[2] + rim_samples[3]) * 0.25
            v_fwd = (rim_samples[0] - rim_samples[1]).normalized()
            v_out = (rim_samples[2] - rim_samples[3]).normalized()
            v_up = v_out.cross(v_fwd).normalized() if side < 0 else v_fwd.cross(v_out).normalized()
            if v_up.z < 0:
                v_up = -v_up
            v_side = v_fwd.cross(v_up).normalized()
            v_fwd = v_up.cross(v_side).normalized()
            rot = Matrix((v_side, v_fwd, v_up)).transposed()
        else:
            origin = Vector((side * 0.675, 1.655, 0.728))
            rot = Euler((math.radians(-33.0), math.radians(side * 14.0), math.radians(-side * 9.0)), "XYZ").to_matrix()

        # Layer 1: Deep gloss pitch-black (#040507) concave teardrop bowl seated inside open cavity
        bm_b = bmesh.new()
        rings_b = []
        for rad in [0.02, 0.35, 0.68, 0.92, 1.02]:
            row = []
            for s in range(32):
                a = 2.0 * math.pi * s / 32
                lx = math.cos(a) * 0.138 * rad
                ly = math.sin(a) * 0.178 * rad
                # Deep concave bowl dropping -0.068 m below fender rim (strictly above depressed -0.115 m floor!)
                lz = -0.068 * (1.0 - rad * rad) + 0.002
                row.append(bm_b.verts.new(origin + rot @ Vector((lx, ly, lz))))
            rings_b.append(row)
        for r_i in range(len(rings_b) - 1):
            for s in range(32):
                sn = (s + 1) % 32
                bm_b.faces.new((rings_b[r_i][s], rings_b[r_i + 1][s], rings_b[r_i + 1][sn], rings_b[r_i][sn]))
        objs.append(create_mesh_object(f"Headlight_L1_Bowl_{tag}", bm_b, mat=mats["gloss_black"], parent=parent, smooth=True, collection=collection))

        # Layer 2: Chamfered satin-black outer bezel trim ring flush on the fender rim
        bm_bz = bmesh.new()
        bz_pts = [origin + rot @ Vector((math.cos(2 * math.pi * s / 36) * 0.140, math.sin(2 * math.pi * s / 36) * 0.180, 0.004)) for s in range(36)]
        add_tube_path(bm_bz, bz_pts, radius=0.011, segments=8, closed=True)
        objs.append(create_mesh_object(f"Headlight_L2_Bezel_{tag}", bm_bz, mat=mats["carbon_matte"], parent=parent, smooth=True, collection=collection))

        # Layer 3: Chrome bi-LED projector barrel + gleaming convex optic dome
        bm_pr = bmesh.new()
        bmesh.ops.create_cone(
            bm_pr,
            cap_ends=True,
            cap_tris=False,
            segments=28,
            radius1=0.048,
            radius2=0.038,
            depth=0.046,
            matrix=Matrix.Translation(Vector((0.0, 0.0, -0.034))),
        )
        for v in bm_pr.verts:
            v.co = origin + rot @ v.co
        objs.append(create_mesh_object(f"Headlight_L3_ProjectorBarrel_{tag}", bm_pr, mat=mats["chrome"], parent=parent, smooth=True, collection=collection))

        bm_pd = bmesh.new()
        bmesh.ops.create_uvsphere(bm_pd, u_segments=20, v_segments=12, radius=0.032)
        for v in bm_pd.verts:
            v.co.z = v.co.z * 0.65 - 0.010
            v.co = origin + rot @ v.co
        objs.append(create_mesh_object(f"Headlight_L3_ProjectorLens_{tag}", bm_pd, mat=mats["led_white"], parent=parent, smooth=True, collection=collection))

        # Layer 4: 4 sculpted Porsche quad-LED DRL pods (brushed collars + bright white Emission=32 optics!)
        bm_col = bmesh.new()
        bm_drl = bmesh.new()
        drl_offsets = [(-0.062, 0.072), (0.062, 0.072), (-0.064, -0.072), (0.064, -0.072)]
        for ox, oy in drl_offsets:
            m_col = Matrix.Translation((ox, oy, -0.018)) @ Matrix.Diagonal((0.036, 0.022, 0.018, 1.0))
            bmesh.ops.create_cube(bm_col, size=1.0, matrix=m_col)
            m_em = Matrix.Translation((ox, oy, -0.008)) @ Matrix.Diagonal((0.028, 0.015, 0.010, 1.0))
            bmesh.ops.create_cube(bm_drl, size=1.0, matrix=m_em)
        for v in bm_col.verts:
            v.co = origin + rot @ v.co
        for v in bm_drl.verts:
            v.co = origin + rot @ v.co
        objs.append(create_mesh_object(f"Headlight_L4_DRLCollars_{tag}", bm_col, mat=mats["chrome"], parent=parent, smooth=False, collection=collection))
        objs.append(create_mesh_object(f"Headlight_L4_QuadDRL_{tag}", bm_drl, mat=mats["led_white"], parent=parent, smooth=False, collection=collection))

        # Layer 5: Subtle horizontal internal cooling fins / accent strips
        bm_fin = bmesh.new()
        for fy in (-0.122, 0.122):
            m_f = Matrix.Translation((0.0, fy, -0.022)) @ Matrix.Diagonal((0.095, 0.009, 0.012, 1.0))
            bmesh.ops.create_cube(bm_fin, size=1.0, matrix=m_f)
        for v in bm_fin.verts:
            v.co = origin + rot @ v.co
        objs.append(create_mesh_object(f"Headlight_L5_Fins_{tag}", bm_fin, mat=mats["chrome"], parent=parent, smooth=False, collection=collection))

        # Layer 6: Curved domed clear polycarbonate cover (thin-glass Fresnel + Is Shadow Ray bypass)
        bm_cv = bmesh.new()
        rings_c = []
        for rad in [0.02, 0.35, 0.70, 0.96, 1.02]:
            row = []
            for s in range(32):
                a = 2.0 * math.pi * s / 32
                lx = math.cos(a) * 0.138 * rad
                ly = math.sin(a) * 0.178 * rad
                lz = 0.028 * (1.0 - rad * rad) + 0.008
                row.append(bm_cv.verts.new(origin + rot @ Vector((lx, ly, lz))))
            rings_c.append(row)
        for r_i in range(len(rings_c) - 1):
            for s in range(32):
                sn = (s + 1) % 32
                bm_cv.faces.new((rings_c[r_i][s], rings_c[r_i + 1][s], rings_c[r_i + 1][sn], rings_c[r_i][sn]))
        objs.append(create_mesh_object(f"Headlight_L6_ClearCover_{tag}", bm_cv, mat=mats["glass_headlight"], parent=parent, smooth=True, collection=collection))

    # Crisp Recessed Matte-Black Horizontal Rear Fascia Band wrapping smoothly around curved LED taillight bar
    bm_rf = bmesh.new()
    rf_rows = []
    for z_off in (-0.052, 0.052):
        row = []
        for s in np.linspace(-1.0, 1.0, 29):
            x = s * 0.80
            y = -2.185 + 0.062 * (s * s)
            z = 0.680 - 0.014 * (s * s) + z_off
            row.append(bm_rf.verts.new((x, y, z)))
        rf_rows.append(row)
    for i in range(len(rf_rows[0]) - 1):
        bm_rf.faces.new((rf_rows[0][i], rf_rows[0][i + 1], rf_rows[1][i + 1], rf_rows[1][i]))
    objs.append(create_mesh_object("Rear_FasciaBlackBand", bm_rf, mat=mats["gloss_black"], parent=parent, smooth=True, collection=collection))

    # Curved Crimson-Red LED Taillight Bar nested inside the matte-black rear fascia band
    bm_tl = bmesh.new()
    tl_pts = []
    for s in np.linspace(-1.0, 1.0, 29):
        x = s * 0.77
        y = -2.202 + 0.060 * (s * s)
        z = 0.680 - 0.014 * (s * s)
        tl_pts.append((x, y, z))
    add_tube_path(bm_tl, tl_pts, radius=0.012, segments=10)
    objs.append(create_mesh_object("Rear_LEDTaillightBar", bm_tl, mat=mats["led_red"], parent=parent, smooth=True, collection=collection))

    bm_tlg = bmesh.new()
    tlg_pts = [(p[0], p[1] - 0.010, p[2]) for p in tl_pts]
    add_tube_path(bm_tlg, tlg_pts, radius=0.019, segments=10)
    objs.append(create_mesh_object("Rear_TaillightCover", bm_tlg, mat=mats["glass_taillight"], parent=parent, smooth=True, collection=collection))

    return objs


# =============================================================================
# 9. AERO PACKAGE, CLEAN SPLITTER, SWAN-NECK WING, DIFFUSER & TITANIUM EXHAUSTS
# =============================================================================

def build_aero_package(mats, eval_body, parent, collection):
    objs = []

    # 1) Clean Single Flush Matte-Carbon Front Splitter ending strictly flush with upturned end-fence!
    # (Deleted stray rear double-sheet tab/spike ahead of front tire!)
    bm = bmesh.new()
    xs = np.linspace(-0.91, 0.91, 29)
    tf, tb, bf, bb = [], [], [], []
    for x in xs:
        s = abs(x) / 0.91
        y_f = 2.248 - 0.20 * (s ** 2.1)
        # Taper rear edge cleanly forward at outer corners to end flush at y=1.86 with the end-fence!
        y_b = 1.76 + 0.10 * (s ** 1.6)
        tf.append(bm.verts.new((x, y_f, 0.092)))
        tb.append(bm.verts.new((x, y_b, 0.094)))
        bf.append(bm.verts.new((x, y_f - 0.008, 0.068)))
        bb.append(bm.verts.new((x, y_b, 0.068)))
    for i in range(len(xs) - 1):
        bm.faces.new((tb[i], tf[i], tf[i + 1], tb[i + 1]))
        bm.faces.new((bf[i], bb[i], bb[i + 1], bf[i + 1]))
        bm.faces.new((bf[i], tf[i], tf[i + 1], bf[i + 1]))
    # Vertical upturned end-fences strictly flush with outer splitter edge (y = 1.86..2.06)
    for side in (-1.0, 1.0):
        m_ef = Matrix.Translation((side * 0.912, 1.96, 0.130)) @ Matrix.Diagonal((0.012, 0.20, 0.105, 1.0))
        bmesh.ops.create_cube(bm, size=1.0, matrix=m_ef)
    objs.append(create_mesh_object("Aero_FrontSplitter", bm, mat=mats["carbon_matte"], parent=parent, smooth=True, collection=collection))

    # 2) Deep Pitch-Black Recessed Front Grille Cavity + Subtle Honeycomb Mesh + 4 Thin Dark Vertical Vanes
    bm_gm = bmesh.new()
    bmesh.ops.create_cube(bm_gm, size=1.0, matrix=Matrix.Translation((0.0, 2.02, 0.215)) @ Matrix.Diagonal((1.46, 0.04, 0.25, 1.0)))
    objs.append(create_mesh_object("Aero_FrontGrilleMesh", bm_gm, mat=mats["grille_mesh"], parent=parent, smooth=False, collection=collection))

    bm = bmesh.new()
    # 4 thin dark vertical splitter vanes strictly behind license plate (zero overlap with plate text!)
    for vx in (-0.52, -0.24, 0.24, 0.52):
        bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((vx, 2.10, 0.205)) @ Matrix.Diagonal((0.012, 0.12, 0.20, 1.0)))
    # Recessed dark cooling louvers inside U-shaped hood air extractor
    for ly in (0.96, 1.06, 1.16, 1.26, 1.36):
        m_slat = (
            Matrix.Translation((0.0, ly, 0.64 - (ly - 0.96) * 0.13))
            @ Euler((math.radians(30), 0, 0)).to_matrix().to_4x4()
            @ Matrix.Diagonal((0.48, 0.040, 0.010, 1.0))
        )
        bmesh.ops.create_cube(bm, size=1.0, matrix=m_slat)
    objs.append(create_mesh_object("Aero_RadiatorVanesAndHoodLouvers", bm, mat=mats["interior_dark"], parent=parent, smooth=False, collection=collection))

    # 3) 2 Pairs of Razor-Thin Curved Matte-Carbon Dive-Plane Canards
    for side, tag in [(-1.0, "L"), (1.0, "R")]:
        bm = bmesh.new()
        for z_base, y_start, width_out in [(0.195, 2.04, 0.058), (0.285, 1.98, 0.050)]:
            rows_t, rows_b = [], []
            for t in np.linspace(0.0, 1.0, 12):
                y = y_start - t * 0.30
                z = z_base + (t ** 1.35) * 0.095
                orig = Vector((side * 1.8, y, z))
                hit, loc, _, _ = eval_body.ray_cast(orig, Vector((-side, 0.0, 0.0)))
                p_in = loc - Vector((side * 0.012, 0.0, 0.0)) if hit else Vector((side * (hw_haunch(y) * 0.92), y, z))
                out_w = width_out * math.sin(t * math.pi * 0.85 + 0.12)
                p_out = p_in + Vector((side * (out_w + 0.012), -0.015, 0.010))
                rows_t.append((bm.verts.new(p_in + Vector((0, 0, 0.004))), bm.verts.new(p_out + Vector((0, 0, 0.003)))))
                rows_b.append((bm.verts.new(p_in - Vector((0, 0, 0.004))), bm.verts.new(p_out - Vector((0, 0, 0.003)))))
            for i in range(len(rows_t) - 1):
                bm.faces.new((rows_t[i][0], rows_t[i][1], rows_t[i + 1][1], rows_t[i + 1][0]))
                bm.faces.new((rows_b[i][1], rows_b[i][0], rows_b[i + 1][0], rows_b[i + 1][1]))
                bm.faces.new((rows_b[i][1], rows_t[i][1], rows_t[i + 1][1], rows_b[i + 1][1]))
        objs.append(create_mesh_object(f"Aero_DivePlaneCanards_{tag}", bm, mat=mats["carbon_matte"], parent=parent, smooth=True, collection=collection))

        # 4) Flush Recessed Front Fender Cooling Louvers
        bm_lv = bmesh.new()
        for k in range(5):
            yl = 1.44 - k * 0.052
            x0, x1 = side * 0.72, side * 0.86
            hit0, l0, n0, _ = eval_body.ray_cast(Vector((x0, yl, 1.8)), Vector((0, 0, -1)))
            hit1, l1, n1, _ = eval_body.ray_cast(Vector((x1, yl, 1.8)), Vector((0, 0, -1)))
            if hit0 and hit1:
                p0 = l0 + n0.normalized() * 0.003
                p1 = l1 + n1.normalized() * 0.003
                p2 = p1 + Vector((0, -0.024, 0.004))
                p3 = p0 + Vector((0, -0.024, 0.004))
                bm_lv.faces.new((bm_lv.verts.new(p0), bm_lv.verts.new(p1), bm_lv.verts.new(p2), bm_lv.verts.new(p3)))
        objs.append(create_mesh_object(f"Aero_FenderLouvers_{tag}", bm_lv, mat=mats["interior_dark"], parent=parent, smooth=False, collection=collection))

        # 5) 3 Horizontal Internal Vanes INSIDE Recessed D-Shaped Rear Brake Scoop
        bm_dv = bmesh.new()
        for vz in (0.50, 0.57, 0.64):
            bmesh.ops.create_cube(bm_dv, size=1.0, matrix=Matrix.Translation((side * 0.905, -0.71, vz)) @ Matrix.Diagonal((0.055, 0.16, 0.009, 1.0)))
        objs.append(create_mesh_object(f"Aero_DScoopInternalVanes_{tag}", bm_dv, mat=mats["interior_dark"], parent=parent, smooth=False, collection=collection))

        # 6) Smooth Full-Length Matte-Carbon Side Skirt Blending into Thin Curved End-Vane
        bm_sk = bmesh.new()
        ys_sk = np.linspace(0.92, -0.76, 14)
        s_rows = []
        for y in ys_sk:
            x_in = side * (hw_sill(y) - 0.04)
            x_out = side * (hw_sill(y) + 0.055)
            z_top = 0.118 + (0.048 * smoothstep(-0.52, -0.76, y))
            z_bot = 0.088
            s_rows.append([
                bm_sk.verts.new((x_in, y, z_bot)),
                bm_sk.verts.new((x_out, y, z_bot)),
                bm_sk.verts.new((x_out, y, z_top)),
                bm_sk.verts.new((x_in, y, 0.118)),
            ])
        for i in range(len(s_rows) - 1):
            for k in range(4):
                kn = (k + 1) % 4
                bm_sk.faces.new((s_rows[i][k], s_rows[i + 1][k], s_rows[i + 1][kn], s_rows[i][kn]))
        objs.append(create_mesh_object(f"Aero_SideSkirt_{tag}", bm_sk, mat=mats["carbon_matte"], parent=parent, smooth=True, collection=collection))

        # 7) Small Recessed Flush Door Pull Pocket
        bm_dh = bmesh.new()
        hit_dh, loc_dh, norm_dh, _ = eval_body.ray_cast(Vector((side * 1.8, -0.24, 0.72)), Vector((-side, 0, 0)))
        dh_pos = (loc_dh + norm_dh.normalized() * 0.004) if hit_dh else Vector((side * 0.90, -0.24, 0.72))
        bmesh.ops.create_cube(bm_dh, size=1.0, matrix=Matrix.Translation(dh_pos) @ Matrix.Diagonal((0.014, 0.125, 0.024, 1.0)))
        objs.append(create_mesh_object(f"Body_DoorHandle_{tag}", bm_dh, mat=mats["gloss_black"], parent=parent, smooth=True, collection=collection))

        # 8) Sculpted GT3 Side Mirror
        bm_ms = bmesh.new()
        add_tube_path(
            bm_ms,
            [(side * 0.84, 0.42, 0.79), (side * 0.95, 0.39, 0.84), (side * 1.04, 0.36, 0.88)],
            radius=0.017,
            segments=8,
        )
        objs.append(create_mesh_object(f"Mirror_Stalk_{tag}", bm_ms, mat=mats["carbon_matte"], parent=parent, smooth=True, collection=collection))

        bm_mc = bmesh.new()
        bmesh.ops.create_uvsphere(bm_mc, u_segments=18, v_segments=10, radius=1.0)
        for v in bm_mc.verts:
            v.co.x = v.co.x * 0.092 + side * 1.055
            v.co.y = v.co.y * 0.066 + 0.36
            v.co.z = v.co.z * 0.046 + 0.89
        objs.append(create_mesh_object(f"Mirror_Cap_{tag}", bm_mc, mat=mats["paint_yellow"], parent=parent, smooth=True, collection=collection))

    # 9) Swan-Neck Rear Wing (KEEP b2 WIN!)
    bm_w = bmesh.new()
    chord = 0.34
    y_le = -1.98
    z_wing = 1.245
    prof_pts = []
    u_ch = np.linspace(0.0, 1.0, 13)
    for t in u_ch:
        prof_pts.append((y_le - t * chord, z_wing + 0.012 * math.sin(t * math.pi) + 0.036 * t))
    for t in reversed(u_ch[1:-1]):
        prof_pts.append((y_le - t * chord, z_wing - 0.042 * math.sin(t * math.pi) + 0.036 * t))

    x_span = np.linspace(-0.94, 0.94, 19)
    w_rings = [[bm_w.verts.new((x, py, pz + 0.015 * ((abs(x) / 0.94) ** 2))) for (py, pz) in prof_pts] for x in x_span]
    n_p = len(prof_pts)
    for i in range(len(w_rings) - 1):
        for j in range(n_p):
            jn = (j + 1) % n_p
            f = bm_w.faces.new((w_rings[i][j], w_rings[i + 1][j], w_rings[i + 1][jn], w_rings[i][jn]))
            f.material_index = 0 if j < len(u_ch) - 1 else 1
    m_gf = Matrix.Translation((0.0, y_le - chord + 0.004, z_wing + 0.052)) @ Matrix.Diagonal((1.88, 0.007, 0.022, 1.0))
    res = bmesh.ops.create_cube(bm_w, size=1.0, matrix=m_gf)
    for v in res["verts"]:
        for f in v.link_faces:
            f.material_index = 1
    objs.append(
        create_mesh_object(
            "Wing_Mainplane", bm_w, mat=[mats["paint_yellow"], mats["carbon_matte"]], parent=parent, smooth=True, collection=collection
        )
    )

    bm_sp = bmesh.new()
    bm_bolts = bmesh.new()
    bm_ep_accent = bmesh.new()
    for side in (-1.0, 1.0):
        px = side * 0.34
        bmesh.ops.create_cube(bm_sp, size=1.0, matrix=Matrix.Translation((px, -1.84, 0.865)) @ Matrix.Diagonal((0.046, 0.16, 0.042, 1.0)))
        pylon_pts = [
            (px, -1.84, 0.87), (px, -1.91, 1.02), (px, -1.97, 1.18),
            (px, -1.99, 1.315), (px, -2.08, 1.322), (px, -2.12, 1.268),
        ]
        rings_p = []
        for k, p in enumerate(pylon_pts):
            pv = Vector(p)
            tang = (Vector(pylon_pts[min(k + 1, len(pylon_pts) - 1)]) - Vector(pylon_pts[max(k - 1, 0)])).normalized()
            side_v = Vector((1, 0, 0))
            norm_v = side_v.cross(tang).normalized()
            rings_p.append([
                bm_sp.verts.new(pv + side_v * (math.cos(2 * math.pi * s / 10) * 0.010) + norm_v * (math.sin(2 * math.pi * s / 10) * 0.034))
                for s in range(10)
            ])
        for k in range(len(rings_p) - 1):
            for s in range(10):
                sn = (s + 1) % 10
                bm_sp.faces.new((rings_p[k][s], rings_p[k][sn], rings_p[k + 1][sn], rings_p[k + 1][s]))

        bmesh.ops.create_cube(bm_sp, size=1.0, matrix=Matrix.Translation((px, -2.12, 1.270)) @ Matrix.Diagonal((0.036, 0.115, 0.032, 1.0)))
        for by in (-2.085, -2.12, -2.155):
            for bs in (-1.0, 1.0):
                bmesh.ops.create_cone(
                    bm_bolts,
                    cap_ends=True,
                    cap_tris=False,
                    segments=6,
                    radius1=0.0065,
                    radius2=0.0065,
                    depth=0.007,
                    matrix=Matrix.Translation((px + bs * 0.020, by, 1.272)) @ Euler((0, math.pi * 0.5, 0)).to_matrix().to_4x4(),
                )

        ex = side * 0.948
        ep_poly = [(-1.92, 1.285), (-2.01, 1.325), (-2.34, 1.318), (-2.37, 1.155), (-2.22, 1.055), (-1.97, 1.095)]
        v_in = [bm_sp.verts.new((ex - side * 0.006, py, pz)) for (py, pz) in ep_poly]
        v_out = [bm_sp.verts.new((ex + side * 0.006, py, pz)) for (py, pz) in ep_poly]
        bm_sp.faces.new(v_in)
        bm_sp.faces.new(list(reversed(v_out)))
        for k in range(len(ep_poly)):
            kn = (k + 1) % len(ep_poly)
            bm_sp.faces.new((v_in[k], v_in[kn], v_out[kn], v_out[k]))

        bmesh.ops.create_cube(
            bm_ep_accent,
            size=1.0,
            matrix=Matrix.Translation((ex + side * 0.008, -2.15, 1.285)) @ Matrix.Diagonal((0.004, 0.31, 0.024, 1.0)),
        )

    objs.append(create_mesh_object("Wing_SwanNeckAndEndplates", bm_sp, mat=mats["carbon_matte"], parent=parent, smooth=False, collection=collection))
    objs.append(create_mesh_object("Wing_ClevisHexBolts", bm_bolts, mat=mats["chrome"], parent=parent, smooth=False, collection=collection))
    objs.append(create_mesh_object("Wing_EndplateAccent", bm_ep_accent, mat=mats["paint_yellow"], parent=parent, smooth=False, collection=collection))

    # 10) Tucked 5-Strake Matte-Carbon Rear Diffuser (KEEP b2 WIN!)
    bm_d = bmesh.new()
    m_tray = Matrix.Translation((0.0, -1.96, 0.165)) @ Euler((math.radians(-14), 0, 0)).to_matrix().to_4x4() @ Matrix.Diagonal((1.34, 0.38, 0.022, 1.0))
    bmesh.ops.create_cube(bm_d, size=1.0, matrix=m_tray)
    for sx in (-0.54, -0.31, 0.0, 0.31, 0.54):
        s_len = 0.32 - 0.06 * (abs(sx) / 0.54)
        s_h = 0.15 - 0.03 * (abs(sx) / 0.54)
        bmesh.ops.create_cube(bm_d, size=1.0, matrix=Matrix.Translation((sx, -2.01, 0.175)) @ Matrix.Diagonal((0.014, s_len, s_h, 1.0)))
    objs.append(create_mesh_object("Aero_RearDiffuser5Strake", bm_d, mat=mats["carbon_matte"], parent=parent, smooth=False, collection=collection))

    # 11) Dual Center-Exit Heat-Blued Burnt-Titanium Exhaust Tips (KEEP b2 WIN!)
    for side, tag in [(-1.0, "L"), (1.0, "R")]:
        bm_ex = bmesh.new()
        r_out, r_in = 0.050, 0.043
        y0, y1 = -1.96, -2.21
        z_ex = 0.215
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


# =============================================================================
# 10. DARK INNER CABIN TUB, ROLL CAGE, SEAT, HARNESS, SAFETY NET & MOTEC DASH
# =============================================================================

def build_dark_interior_cockpit(mats, parent, collection):
    objs = []

    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((0.0, -0.14, 0.24)) @ Matrix.Diagonal((1.40, 2.02, 0.10, 1.0)))
    for side in (-1.0, 1.0):
        bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((side * 0.72, -0.06, 0.54)) @ Matrix.Diagonal((0.08, 1.78, 0.58, 1.0)))
    bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((0.0, 0.62, 0.56)) @ Matrix.Diagonal((1.38, 0.18, 0.56, 1.0)))
    bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((0.0, 0.50, 0.73)) @ Matrix.Diagonal((1.34, 0.42, 0.22, 1.0)))
    bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((0.0, 0.06, 0.45)) @ Matrix.Diagonal((0.24, 1.16, 0.34, 1.0)))
    bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((0.0, -0.78, 0.62)) @ Matrix.Diagonal((1.34, 0.16, 0.68, 1.0)))
    bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((0.0, -1.16, 0.74)) @ Matrix.Diagonal((1.16, 0.76, 0.14, 1.0)))
    bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((0.0, -0.18, 1.225)) @ Matrix.Diagonal((0.92, 0.78, 0.03, 1.0)))
    objs.append(create_mesh_object("Interior_DarkCabinTub", bm, mat=mats["interior_dark"], parent=parent, smooth=False, collection=collection))

    bm_rc = bmesh.new()
    add_tube_path(
        bm_rc,
        [(-0.56, -0.44, 0.28), (-0.54, -0.44, 0.92), (-0.46, -0.42, 1.17), (0.46, -0.42, 1.17), (0.54, -0.44, 0.92), (0.56, -0.44, 0.28)],
        radius=0.022,
        segments=10,
    )
    for side in (-1.0, 1.0):
        add_tube_path(
            bm_rc,
            [(side * 0.56, 0.60, 0.30), (side * 0.57, 0.56, 0.78), (side * 0.48, 0.16, 1.16), (side * 0.46, -0.42, 1.17), (side * 0.44, -1.14, 0.86)],
            radius=0.020,
            segments=10,
        )
    add_tube_path(bm_rc, [(-0.48, 0.16, 1.16), (0.48, 0.16, 1.16)], radius=0.019, segments=8)
    add_tube_path(bm_rc, [(-0.46, -0.42, 1.14), (0.44, -1.10, 0.84)], radius=0.018, segments=8)
    add_tube_path(bm_rc, [(0.46, -0.42, 1.14), (-0.44, -1.10, 0.84)], radius=0.018, segments=8)
    objs.append(create_mesh_object("Interior_RollCage", bm_rc, mat=mats["gloss_black"], parent=parent, smooth=True, collection=collection))

    bm_st = bmesh.new()
    bmesh.ops.create_cube(bm_st, size=1.0, matrix=Matrix.Translation((-0.34, -0.02, 0.36)) @ Matrix.Diagonal((0.46, 0.48, 0.12, 1.0)))
    bmesh.ops.create_cube(
        bm_st,
        size=1.0,
        matrix=Matrix.Translation((-0.34, -0.28, 0.70)) @ Euler((math.radians(-18), 0, 0)).to_matrix().to_4x4() @ Matrix.Diagonal((0.46, 0.11, 0.68, 1.0)),
    )
    for s in (-1.0, 1.0):
        bmesh.ops.create_cube(bm_st, size=1.0, matrix=Matrix.Translation((-0.34 + s * 0.22, -0.26, 0.90)) @ Matrix.Diagonal((0.06, 0.20, 0.22, 1.0)))
    objs.append(create_mesh_object("Interior_BucketSeat", bm_st, mat=mats["interior_dark"], parent=parent, smooth=True, collection=collection))

    bm_hr = bmesh.new()
    for sx in (-0.43, -0.25):
        add_tube_path(
            bm_hr,
            [(sx, -0.40, 0.84), (sx, -0.23, 0.85), (sx, -0.14, 0.62), (-0.34 + (sx + 0.34) * 0.3, -0.04, 0.46)],
            radius=0.018,
            segments=6,
        )
    objs.append(create_mesh_object("Interior_RedHarness", bm_hr, mat=mats["harness_red"], parent=parent, smooth=True, collection=collection))

    bm_net = bmesh.new()
    for z_line in (0.88, 0.96, 1.04):
        add_tube_path(bm_net, [(-0.60, 0.16, z_line), (-0.59, -0.34, z_line + 0.03)], radius=0.006, segments=6)
    for y_line in (0.10, -0.02, -0.14, -0.26):
        add_tube_path(bm_net, [(-0.61, y_line, 0.84), (-0.55, y_line, 1.11)], radius=0.006, segments=6)
    objs.append(create_mesh_object("Interior_SafetyNet", bm_net, mat=mats["interior_dark"], parent=parent, smooth=False, collection=collection))

    bm_sw = bmesh.new()
    add_tube_path(bm_sw, [(-0.34, 0.54, 0.72), (-0.34, 0.28, 0.79)], radius=0.022, segments=10)
    sw_pts = [(-0.34 + math.cos(2 * math.pi * s / 20) * 0.145, 0.27, 0.79 + math.sin(2 * math.pi * s / 20) * 0.115) for s in range(21)]
    add_tube_path(bm_sw, sw_pts, radius=0.016, segments=8, closed=True)
    bmesh.ops.create_cube(bm_sw, size=1.0, matrix=Matrix.Translation((-0.34, 0.275, 0.79)) @ Matrix.Diagonal((0.24, 0.025, 0.09, 1.0)))
    objs.append(create_mesh_object("Interior_SteeringWheel", bm_sw, mat=mats["carbon_matte"], parent=parent, smooth=True, collection=collection))

    def dash_pt(u, v):
        return Vector((-0.44 + u * 0.20, 0.42 - v * 0.02, 0.78 + v * 0.11))

    objs.append(build_uv_grid_object("Interior_MoTeCDash", dash_pt, 2, 2, mats["dash_screen"], parent, collection))
    return objs


# =============================================================================
# 11. 4 GROUNDED CENTER-LOCK 10-SPOKE WHEELS WITH UPRIGHT DUNLOP ARCS
# =============================================================================

def build_wheel_assembly(name_prefix, x_center, y_center, radius, width, is_left, mats, parent, collection):
    objs = []
    side = -1.0 if is_left else 1.0
    z_center = radius

    wheel_root = bpy.data.objects.new(f"{name_prefix}_Root", None)
    wheel_root.location = (x_center, y_center, z_center)
    wheel_root.parent = parent
    collection.objects.link(wheel_root)

    rim_r = radius * 0.65
    half_w = width * 0.5
    segs = 48

    bm_t = bmesh.new()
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
    rings = []
    for s in range(segs):
        a = 2.0 * math.pi * s / segs
        ca, sa = math.cos(a), math.sin(a)
        rings.append([bm_t.verts.new((px, ca * pr, sa * pr)) for (px, pr) in prof])
    for s in range(segs):
        sn = (s + 1) % segs
        for k in range(len(prof) - 1):
            bm_t.faces.new((rings[s][k], rings[sn][k], rings[sn][k + 1], rings[s][k + 1]))
    objs.append(create_mesh_object(f"{name_prefix}_Tire", bm_t, mat=mats["tire_rubber"], parent=wheel_root, smooth=True, collection=collection))

    bm_sw = bmesh.new()
    uv_layer = bm_sw.loops.layers.uv.new("UVMap")
    r_in_sw = rim_r * 1.01
    r_out_sw = radius * 0.965
    x_sw = side * (half_w * 1.024)
    in_v, out_v = [], []
    for s in range(segs):
        a = 2.0 * math.pi * s / segs
        ca, sa = math.cos(a), math.sin(a)
        in_v.append(bm_sw.verts.new((x_sw, ca * r_in_sw, sa * r_in_sw)))
        out_v.append(bm_sw.verts.new((x_sw, ca * r_out_sw, sa * r_out_sw)))
    for s in range(segs):
        sn = (s + 1) % segs
        f = bm_sw.faces.new((in_v[s], out_v[s], out_v[sn], in_v[sn])) if is_left else bm_sw.faces.new((in_v[sn], out_v[sn], out_v[s], in_v[s]))
        for loop in f.loops:
            co = loop.vert.co
            u_dir = -co.y if is_left else co.y
            loop[uv_layer].uv = (0.5 + u_dir / (radius * 2.0), 0.5 + co.z / (radius * 2.0))
    objs.append(create_mesh_object(f"{name_prefix}_SidewallDunlop", bm_sw, mat=mats["tire_sidewall"], parent=wheel_root, smooth=True, collection=collection))

    bm_rim = bmesh.new()
    barrel_prof = [
        (-half_w * 0.90, rim_r * 0.92),
        (-half_w * 0.90, rim_r * 1.01),
        (half_w * 0.90, rim_r * 1.01),
        (half_w * 0.90, rim_r * 0.92),
    ]
    b_rings = [[bm_rim.verts.new((px, math.cos(2 * math.pi * s / segs) * pr, math.sin(2 * math.pi * s / segs) * pr)) for (px, pr) in barrel_prof] for s in range(segs)]
    for s in range(segs):
        sn = (s + 1) % segs
        for k in range(len(barrel_prof)):
            kn = (k + 1) % len(barrel_prof)
            bm_rim.faces.new((b_rings[s][k], b_rings[sn][k], b_rings[sn][kn], b_rings[s][kn]))

    x_hub = side * (half_w * 0.48)
    x_lip = side * (half_w * 0.86)
    for pair in range(5):
        base_a = 2.0 * math.pi * pair / 5.0
        for sub_s in (-1.0, 1.0):
            a_hub = base_a + sub_s * 0.14
            a_rim = base_a + sub_s * 0.34
            p0 = Vector((x_hub, math.cos(a_hub) * 0.055, math.sin(a_hub) * 0.055))
            p1 = Vector((x_hub * 0.38 + x_lip * 0.62, math.cos((a_hub + a_rim) * 0.5) * (rim_r * 0.55), math.sin((a_hub + a_rim) * 0.5) * (rim_r * 0.55)))
            p2 = Vector((x_lip, math.cos(a_rim) * (rim_r * 0.94), math.sin(a_rim) * (rim_r * 0.94)))
            add_tube_path(bm_rim, [p0, p1, p2], radius=0.014, segments=8)

    bmesh.ops.create_cone(
        bm_rim,
        cap_ends=True,
        cap_tris=False,
        segments=24,
        radius1=0.068,
        radius2=0.058,
        depth=0.052,
        matrix=Matrix.Translation((x_hub, 0, 0)) @ Euler((0, math.pi * 0.5, 0)).to_matrix().to_4x4(),
    )
    objs.append(create_mesh_object(f"{name_prefix}_Rim10Spoke", bm_rim, mat=mats["wheel_black"], parent=wheel_root, smooth=True, collection=collection))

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

    rotor_r = rim_r * 0.80
    x_rotor = side * (half_w * 0.12)
    bm_rot = bmesh.new()
    uv_r = bm_rot.loops.layers.uv.new("UVMap")
    bmesh.ops.create_cone(
        bm_rot,
        cap_ends=True,
        cap_tris=False,
        segments=36,
        radius1=rotor_r,
        radius2=rotor_r,
        depth=0.024,
        matrix=Matrix.Translation((x_rotor, 0, 0)) @ Euler((0, math.pi * 0.5, 0)).to_matrix().to_4x4(),
    )
    for f in bm_rot.faces:
        for loop in f.loops:
            co = loop.vert.co
            loop[uv_r].uv = (0.5 + co.y / (rotor_r * 2.0), 0.5 + co.z / (rotor_r * 2.0))
    objs.append(create_mesh_object(f"{name_prefix}_BrakeRotor", bm_rot, mat=mats["brake_rotor"], parent=wheel_root, smooth=True, collection=collection))

    bm_cal = bmesh.new()
    cal_y_sign = -1.0 if y_center > 0 else 1.0
    a0 = math.radians(-26) if cal_y_sign > 0 else math.radians(154)
    a1 = math.radians(26) if cal_y_sign > 0 else math.radians(206)
    c_rings = []
    for a in np.linspace(a0, a1, 7):
        ca, sa = math.cos(a), math.sin(a)
        r0, r1 = rotor_r * 0.68, rotor_r * 1.04
        x_in = x_rotor - side * 0.030
        x_out = x_rotor + side * 0.032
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

    bm_wl = bmesh.new()
    wl_r = radius + 0.042
    wl_segs = 18
    wl_rings = [
        [
            bm_wl.verts.new((-side * half_w * 0.95, math.cos(math.pi * s / wl_segs) * wl_r, math.sin(math.pi * s / wl_segs) * wl_r)),
            bm_wl.verts.new((side * half_w * 0.85, math.cos(math.pi * s / wl_segs) * wl_r, math.sin(math.pi * s / wl_segs) * wl_r)),
        ]
        for s in range(wl_segs + 1)
    ]
    for s in range(wl_segs):
        bm_wl.faces.new((wl_rings[s][0], wl_rings[s + 1][0], wl_rings[s + 1][1], wl_rings[s][1]))
    objs.append(create_mesh_object(f"{name_prefix}_WheelWellLiner", bm_wl, mat=mats["interior_dark"], parent=wheel_root, smooth=True, collection=collection))

    return objs


# =============================================================================
# 12. RAY-CAST CONFORMAL DECALS (NOSE DUNLOP +0.007m!) & FRONT LICENSE PLATE
# =============================================================================

def build_livery_decals_and_plate(mats, eval_body, parent, collection):
    objs = []

    # 1) Unobstructed Upright Front License Plate ("GT3-R #17")
    bm_pl = bmesh.new()
    pw, ph, pd = 0.50, 0.114, 0.012
    plate_center = Vector((0.0, 2.226, 0.325))
    plate_rot = Euler((math.radians(-6.0), 0, 0)).to_matrix()
    bmesh.ops.create_cube(
        bm_pl,
        size=1.0,
        matrix=Matrix.Translation(plate_center) @ plate_rot.to_4x4() @ Matrix.Diagonal((pw, pd, ph, 1.0)),
    )
    objs.append(create_mesh_object("Front_PlateBacking", bm_pl, mat=mats["gloss_black"], parent=parent, smooth=False, collection=collection))

    def plate_pt(u, v):
        x = (0.5 - u) * pw
        return plate_center + plate_rot @ Vector((x, 0.0075, (v - 0.5) * ph))

    objs.append(build_uv_grid_object("Front_LicensePlate", plate_pt, 2, 2, mats["decal_plate"], parent, collection))

    # 2) Ray-Cast Projected Nose "DUNLOP" Decal — raised to n_offset = +0.007 m & 24x8 grid (ZERO clipping!)
    def nose_ray(u, v):
        x = (0.5 - u) * 0.64
        y = 2.135 - v * 0.155
        orig = Vector((x, y, 1.5))
        direction = Vector((0.0, 0.0, -1.0))
        fallback = Vector((x, y, z_centerline(y) + 0.008))
        return orig, direction, fallback

    objs.append(
        project_decal_onto_body(
            "Decal_NoseDunlop", nose_ray, 24, 8, eval_body, 0.007, mats["decal_nose_dunlop"], parent, collection
        )
    )

    # 3) Side Decals (Both Sides, Ray-Cast Projected, Upright & Unclipped!)
    for side, tag in [(-1.0, "L"), (1.0, "R")]:
        def make_door_ray(s_sign):
            def d_ray(u, v):
                y = (0.64 - u * 1.02) if s_sign < 0 else (-0.38 + u * 1.02)
                z = 0.21 + v * 0.54
                orig = Vector((s_sign * 2.0, y, z))
                direction = Vector((-s_sign, 0.0, 0.0))
                fallback = Vector((s_sign * (hw_haunch(y) + 0.005), y, z))
                return orig, direction, fallback
            return d_ray

        objs.append(
            project_decal_onto_body(
                f"Decal_Door17_{tag}", make_door_ray(side), 16, 10, eval_body, 0.004, mats["decal_door"], parent, collection
            )
        )

        def make_bumper_gt_ray(s_sign):
            def b_ray(u, v):
                y = (2.10 - u * 0.28) if s_sign < 0 else (1.82 + u * 0.28)
                z = 0.345 + v * 0.068
                orig = Vector((s_sign * 2.0, y, z))
                direction = Vector((-s_sign, 0.0, 0.0))
                fallback = Vector((s_sign * (hw_haunch(y) + 0.005), y, z))
                return orig, direction, fallback
            return b_ray

        objs.append(
            project_decal_onto_body(
                f"Decal_BumperGT_{tag}", make_bumper_gt_ray(side), 12, 4, eval_body, 0.0045, mats["decal_bumper_gt"], parent, collection
            )
        )

        def make_fender_dunlop_ray(s_sign):
            def fd_ray(u, v):
                y = (1.54 - u * 0.38) if s_sign < 0 else (1.16 + u * 0.38)
                z = 0.725 + v * 0.065
                orig = Vector((s_sign * 2.0, y, z))
                direction = Vector((-s_sign, 0.0, 0.0))
                fallback = Vector((s_sign * (hw_haunch(y) + 0.005), y, z))
                return orig, direction, fallback
            return fd_ray

        objs.append(
            project_decal_onto_body(
                f"Decal_FenderDunlop_{tag}", make_fender_dunlop_ray(side), 12, 4, eval_body, 0.0045, mats["decal_nose_dunlop"], parent, collection
            )
        )

    return objs


def build_complete_car(mats, car_collection):
    car_root = bpy.data.objects.new("Porsche_911_GT3_R_17", None)
    car_collection.objects.link(car_root)

    body_obj = build_main_body_shell(mats, car_root, car_collection)
    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    eval_body = body_obj.evaluated_get(depsgraph)

    build_greenhouse_and_glass(mats, car_root, car_collection)
    build_photoreal_headlights_and_taillight(mats, eval_body, car_root, car_collection)
    build_aero_package(mats, eval_body, car_root, car_collection)
    build_dark_interior_cockpit(mats, car_root, car_collection)
    build_livery_decals_and_plate(mats, eval_body, car_root, car_collection)

    build_wheel_assembly("Wheel_FL", -FRONT_TRACK_X, FRONT_AXLE_Y, FRONT_TIRE_R, 0.30, True, mats, car_root, car_collection)
    build_wheel_assembly("Wheel_FR", FRONT_TRACK_X, FRONT_AXLE_Y, FRONT_TIRE_R, 0.30, False, mats, car_root, car_collection)
    build_wheel_assembly("Wheel_RL", -REAR_TRACK_X, REAR_AXLE_Y, REAR_TIRE_R, 0.33, True, mats, car_root, car_collection)
    build_wheel_assembly("Wheel_RR", REAR_TRACK_X, REAR_AXLE_Y, REAR_TIRE_R, 0.33, False, mats, car_root, car_collection)

    bpy.context.view_layer.update()
    _, _, min_z, _ = compute_car_bounds_and_tris(car_collection)
    if abs(min_z) > 1e-7:
        car_root.location.z -= min_z
        bpy.context.view_layer.update()

    return car_root


# =============================================================================
# 13. STUDIO CYCLORAMA, LIGHTING, CAMERAS, METRICS & GLB EXPORT
# =============================================================================

def build_studio_environment(studio_collection):
    bm = bmesh.new()
    w_half = 18.0
    pts_yz = [
        (16.0, 0.0), (-6.0, 0.0), (-8.5, 0.35), (-10.5, 1.45),
        (-12.0, 3.60), (-12.5, 8.50), (-12.5, 14.0),
    ]
    rows = [[bm.verts.new((-w_half, y, z)), bm.verts.new((w_half, y, z))] for (y, z) in pts_yz]
    for i in range(len(rows) - 1):
        bm.faces.new((rows[i][0], rows[i][1], rows[i + 1][1], rows[i + 1][0]))

    mat_floor = bpy.data.materials.new("Studio_LightGreySweep")
    mat_floor.use_nodes = True
    bsdf = mat_floor.node_tree.nodes["Principled BSDF"]
    set_bsdf_input(bsdf, "Base Color", hex_to_linear_rgba("#ECEEF1"))
    set_bsdf_input(bsdf, "Roughness", 0.84)
    set_bsdf_input(bsdf, "Specular IOR Level", 0.20)
    create_mesh_object("Studio_Cyclorama", bm, mat=mat_floor, smooth=True, collection=studio_collection)

    world = bpy.data.worlds.new("Studio_World")
    bpy.context.scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = hex_to_linear_rgba("#EEF0F3")
    bg.inputs["Strength"].default_value = 0.65

    def add_area_light(name, loc, target, energy, size_x, size_y, color=(1.0, 1.0, 1.0)):
        ld = bpy.data.lights.new(name, type="AREA")
        ld.shape = "RECTANGLE"
        ld.size = size_x
        ld.size_y = size_y
        ld.energy = energy
        ld.color = color
        lo = bpy.data.objects.new(name, ld)
        lo.location = loc
        lo.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
        studio_collection.objects.link(lo)
        return lo

    add_area_light("Light_OverheadStrip", (0.0, 0.2, 4.4), (0.0, 0.0, 0.6), energy=1200.0, size_x=2.4, size_y=7.2, color=(1.0, 0.995, 0.985))
    add_area_light("Light_KeyFrontLeft", (-4.8, 4.2, 2.5), (0.0, 0.3, 0.62), energy=850.0, size_x=4.2, size_y=2.6, color=(1.0, 0.99, 0.97))
    add_area_light("Light_FillRight", (5.2, 1.5, 2.2), (0.0, 0.0, 0.60), energy=480.0, size_x=4.2, size_y=2.4, color=(0.95, 0.97, 1.0))
    add_area_light("Light_RimRear", (2.8, -5.2, 2.8), (0.0, -0.8, 0.80), energy=600.0, size_x=3.8, size_y=2.0, color=(0.96, 0.98, 1.0))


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
    cam_data = bpy.data.cameras.new(name)
    cam_data.lens = focal_mm
    cam_data.sensor_width = 36.0
    cam_data.clip_start = 0.05
    cam_data.clip_end = 100.0
    cam_obj = bpy.data.objects.new(name, cam_data)
    studio_collection.objects.link(cam_obj)

    dir_n = Vector(direction_vec).normalized()
    tgt = Vector(target)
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

    req_dist = 1.4
    for p in pts:
        rel = p - tgt
        cx = abs(rel.dot(right_v))
        cy = abs(rel.dot(up_v))
        cz = rel.dot(dir_n)
        d_needed = max(cx / max(tan_x, 1e-4), cy / max(tan_y, 1e-4)) + cz
        if d_needed > req_dist:
            req_dist = d_needed

    cam_obj.location = tgt + dir_n * req_dist
    return cam_obj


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

    scene.cycles.use_denoising = True
    try:
        scene.cycles.denoiser = "OPENIMAGEDENOISE"
        scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    except Exception:
        pass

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

    try:
        scene.view_settings.view_transform = "AgX"
        try:
            scene.view_settings.look = "AgX - Medium High Contrast"
        except Exception:
            scene.view_settings.look = "None"
    except Exception:
        scene.view_settings.view_transform = "Filmic"
    scene.view_settings.exposure = -0.38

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

    dims = [round(max_v.x - min_v.x, 4), round(max_v.y - min_v.y, 4), round(max_v.z - min_v.z, 4)]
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

    detail_pts = [
        Vector((-1.05, 0.98, 0.00)),
        Vector((-0.32, 2.24, 0.88)),
        Vector((-1.05, 2.24, 0.00)),
        Vector((-0.32, 0.98, 0.88)),
    ]

    shots = {
        "1": (
            "shot_01_front_3quarter.png",
            create_auto_framed_camera(
                "Cam_01_Front3Q",
                direction_vec=(-0.74, 0.82, 0.20),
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
                direction_vec=(-0.72, -0.84, 0.25),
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
        metrics = write_metrics_json(os.path.join(args.out, f"gt3_metrics_shot_{key}.json"), car_col, dt)
        print(f"[SHOT {key}] Rendered {out_png} in {dt:.2f}s | tris={metrics['total_car_tris']} min_z={metrics['min_z_m']}")

    if args.shot == "all":
        write_metrics_json(os.path.join(args.out, "gt3_metrics_shot_all.json"), car_col, time.time() - total_start)


if __name__ == "__main__":
    main()
