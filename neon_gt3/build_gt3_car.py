#!/usr/bin/env python3
"""
build_gt3_car.py (v6)
Merged best of v4 + v5: Porsche 911 GT3 R (#17 DUNLOP / GRAN TURISMO)
for headless Blender 5.0.1 CPU (Cycles + OIDN + AgX).

Coordinate system:
  +Y = Forward (nose splitter tip at Y = +2.305 m, rear tail at Y = -2.260 m)
  +X = Right (passenger), -X = Left (driver, facing hero 3/4 camera)
  +Z = Up, Z = 0.000 m = Studio floor (exact tire contact, min_z_m = 0.0)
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

# ==============================================================================
# 1. CONSTANTS & DIMENSIONS (REAL-WORLD METRIC)
# ==============================================================================
Y_FRONT_AXLE = 1.260
Y_REAR_AXLE = -1.190
WHEELBASE = Y_FRONT_AXLE - Y_REAR_AXLE  # 2.450 m

R_TIRE_FRONT = 0.348
W_TIRE_FRONT = 0.305
X_WHEEL_FRONT = 0.818

R_TIRE_REAR = 0.358
W_TIRE_REAR = 0.335
X_WHEEL_REAR = 0.835

ARCH_CLEARANCE = 0.048
SPLITTER_Z = 0.075

BODY_Y_MIN = -2.260
BODY_Y_MAX = 2.260
BODY_X_SPAN = 1.040
BODY_Z_MIN = 0.070
BODY_Z_MAX = 1.290

# Rich saturated acid lime-yellow (#B5C20E) & deep matte carbon (#111316)
LIME_HEX = (0xB5 / 255.0, 0xC2 / 255.0, 0x0E / 255.0)
CARBON_DARK_HEX = (0x11 / 255.0, 0x13 / 255.0, 0x16 / 255.0)


def srgb_to_linear_channel(c):
    if c <= 0.04045:
        return c / 12.92
    return ((c + 0.055) / 1.055) ** 2.4


def srgb_to_linear(rgb, alpha=1.0):
    return (
        srgb_to_linear_channel(rgb[0]),
        srgb_to_linear_channel(rgb[1]),
        srgb_to_linear_channel(rgb[2]),
        alpha,
    )


def hex_to_linear(hex_str, alpha=1.0):
    h = hex_str.lstrip("#")
    r = int(h[0:2], 16) / 255.0
    g = int(h[2:4], 16) / 255.0
    b = int(h[4:6], 16) / 255.0
    return srgb_to_linear((r, g, b), alpha)


# ==============================================================================
# 2. PURE-NUMPY ANTI-ALIASED SDF VECTOR FONT & GRAPHICS ENGINE
# ==============================================================================
VECTOR_GLYPHS = {
    "A": [((0.08, 1.0), (0.50, 0.0)), ((0.50, 0.0), (0.92, 1.0)), ((0.24, 0.65), (0.76, 0.65))],
    "B": [
        ((0.15, 0.0), (0.15, 1.0)), ((0.15, 0.0), (0.68, 0.0)), ((0.68, 0.0), (0.85, 0.16)),
        ((0.85, 0.16), (0.85, 0.34)), ((0.85, 0.34), (0.68, 0.48)), ((0.15, 0.48), (0.70, 0.48)),
        ((0.70, 0.48), (0.88, 0.62)), ((0.88, 0.62), (0.88, 0.84)), ((0.88, 0.84), (0.70, 1.0)),
        ((0.70, 1.0), (0.15, 1.0)),
    ],
    "C": [
        ((0.88, 0.18), (0.68, 0.0)), ((0.68, 0.0), (0.32, 0.0)), ((0.32, 0.0), (0.12, 0.22)),
        ((0.12, 0.22), (0.12, 0.78)), ((0.12, 0.78), (0.32, 1.0)), ((0.32, 1.0), (0.68, 1.0)),
        ((0.68, 1.0), (0.88, 0.82)),
    ],
    "D": [
        ((0.14, 0.0), (0.14, 1.0)), ((0.14, 0.0), (0.62, 0.0)), ((0.62, 0.0), (0.88, 0.24)),
        ((0.88, 0.24), (0.88, 0.76)), ((0.88, 0.76), (0.62, 1.0)), ((0.62, 1.0), (0.14, 1.0)),
    ],
    "E": [((0.16, 0.0), (0.16, 1.0)), ((0.16, 0.0), (0.86, 0.0)), ((0.16, 0.49), (0.74, 0.49)), ((0.16, 1.0), (0.86, 1.0))],
    "F": [((0.16, 0.0), (0.16, 1.0)), ((0.16, 0.0), (0.86, 0.0)), ((0.16, 0.49), (0.74, 0.49))],
    "G": [
        ((0.88, 0.18), (0.68, 0.0)), ((0.68, 0.0), (0.32, 0.0)), ((0.32, 0.0), (0.12, 0.22)),
        ((0.12, 0.22), (0.12, 0.78)), ((0.12, 0.78), (0.32, 1.0)), ((0.32, 1.0), (0.72, 1.0)),
        ((0.72, 1.0), (0.88, 0.82)), ((0.88, 0.82), (0.88, 0.52)), ((0.52, 0.52), (0.88, 0.52)),
    ],
    "H": [((0.15, 0.0), (0.15, 1.0)), ((0.85, 0.0), (0.85, 1.0)), ((0.15, 0.50), (0.85, 0.50))],
    "I": [((0.50, 0.0), (0.50, 1.0)), ((0.24, 0.0), (0.76, 0.0)), ((0.24, 1.0), (0.76, 1.0))],
    "K": [((0.16, 0.0), (0.16, 1.0)), ((0.86, 0.0), (0.18, 0.52)), ((0.34, 0.40), (0.88, 1.0))],
    "L": [((0.16, 0.0), (0.16, 1.0)), ((0.16, 1.0), (0.86, 1.0))],
    "M": [((0.10, 1.0), (0.10, 0.0)), ((0.10, 0.0), (0.50, 0.56)), ((0.50, 0.56), (0.90, 0.0)), ((0.90, 0.0), (0.90, 1.0))],
    "N": [((0.14, 1.0), (0.14, 0.0)), ((0.14, 0.0), (0.86, 1.0)), ((0.86, 1.0), (0.86, 0.0))],
    "O": [
        ((0.32, 0.0), (0.68, 0.0)), ((0.68, 0.0), (0.88, 0.22)), ((0.88, 0.22), (0.88, 0.78)),
        ((0.88, 0.78), (0.68, 1.0)), ((0.68, 1.0), (0.32, 1.0)), ((0.32, 1.0), (0.12, 0.78)),
        ((0.12, 0.78), (0.12, 0.22)), ((0.12, 0.22), (0.32, 0.0)),
    ],
    "P": [
        ((0.16, 0.0), (0.16, 1.0)), ((0.16, 0.0), (0.70, 0.0)), ((0.70, 0.0), (0.88, 0.16)),
        ((0.88, 0.16), (0.88, 0.40)), ((0.88, 0.40), (0.70, 0.54)), ((0.70, 0.54), (0.16, 0.54)),
    ],
    "R": [
        ((0.16, 0.0), (0.16, 1.0)), ((0.16, 0.0), (0.68, 0.0)), ((0.68, 0.0), (0.86, 0.16)),
        ((0.86, 0.16), (0.86, 0.38)), ((0.86, 0.38), (0.68, 0.52)), ((0.68, 0.52), (0.16, 0.52)),
        ((0.52, 0.52), (0.88, 1.0)),
    ],
    "S": [
        ((0.86, 0.16), (0.68, 0.0)), ((0.68, 0.0), (0.30, 0.0)), ((0.30, 0.0), (0.14, 0.16)),
        ((0.14, 0.16), (0.14, 0.34)), ((0.14, 0.34), (0.30, 0.46)), ((0.30, 0.46), (0.70, 0.54)),
        ((0.70, 0.54), (0.86, 0.66)), ((0.86, 0.66), (0.86, 0.84)), ((0.86, 0.84), (0.68, 1.0)),
        ((0.68, 1.0), (0.30, 1.0)), ((0.30, 1.0), (0.14, 0.84)),
    ],
    "T": [((0.10, 0.0), (0.90, 0.0)), ((0.50, 0.0), (0.50, 1.0))],
    "U": [
        ((0.14, 0.0), (0.14, 0.78)), ((0.14, 0.78), (0.32, 1.0)), ((0.32, 1.0), (0.68, 1.0)),
        ((0.68, 1.0), (0.86, 0.78)), ((0.86, 0.78), (0.86, 0.0)),
    ],
    "W": [((0.08, 0.0), (0.26, 1.0)), ((0.26, 1.0), (0.50, 0.38)), ((0.50, 0.38), (0.74, 1.0)), ((0.74, 1.0), (0.92, 0.0))],
    "0": [
        ((0.32, 0.0), (0.68, 0.0)), ((0.68, 0.0), (0.86, 0.22)), ((0.86, 0.22), (0.86, 0.78)),
        ((0.86, 0.78), (0.68, 1.0)), ((0.68, 1.0), (0.32, 1.0)), ((0.32, 1.0), (0.14, 0.78)),
        ((0.14, 0.78), (0.14, 0.22)), ((0.14, 0.22), (0.32, 0.0)),
    ],
    "1": [((0.24, 0.22), (0.54, 0.0)), ((0.54, 0.0), (0.54, 1.0)), ((0.22, 1.0), (0.84, 1.0))],
    "2": [
        ((0.16, 0.22), (0.34, 0.0)), ((0.34, 0.0), (0.70, 0.0)), ((0.70, 0.0), (0.86, 0.20)),
        ((0.86, 0.20), (0.86, 0.36)), ((0.86, 0.36), (0.14, 1.0)), ((0.14, 1.0), (0.88, 1.0)),
    ],
    "3": [
        ((0.18, 0.14), (0.34, 0.0)), ((0.34, 0.0), (0.72, 0.0)), ((0.72, 0.0), (0.86, 0.18)),
        ((0.86, 0.18), (0.86, 0.36)), ((0.86, 0.36), (0.66, 0.48)), ((0.42, 0.48), (0.66, 0.48)),
        ((0.66, 0.48), (0.86, 0.62)), ((0.86, 0.62), (0.86, 0.82)), ((0.86, 0.82), (0.70, 1.0)),
        ((0.70, 1.0), (0.32, 1.0)), ((0.32, 1.0), (0.16, 0.86)),
    ],
    "4": [((0.70, 1.0), (0.70, 0.0)), ((0.70, 0.0), (0.14, 0.68)), ((0.14, 0.68), (0.90, 0.68))],
    "7": [((0.14, 0.0), (0.88, 0.0)), ((0.88, 0.0), (0.36, 1.0))],
    "8": [
        ((0.32, 0.0), (0.68, 0.0)), ((0.68, 0.0), (0.84, 0.18)), ((0.84, 0.18), (0.84, 0.36)),
        ((0.84, 0.36), (0.66, 0.48)), ((0.66, 0.48), (0.34, 0.48)), ((0.34, 0.48), (0.16, 0.36)),
        ((0.16, 0.36), (0.16, 0.18)), ((0.16, 0.18), (0.32, 0.0)), ((0.34, 0.48), (0.14, 0.64)),
        ((0.14, 0.64), (0.14, 0.84)), ((0.14, 0.84), (0.32, 1.0)), ((0.32, 1.0), (0.68, 1.0)),
        ((0.68, 1.0), (0.86, 0.84)), ((0.86, 0.84), (0.86, 0.64)), ((0.86, 0.64), (0.66, 0.48)),
    ],
    "-": [((0.20, 0.50), (0.80, 0.50))],
    ":": [((0.48, 0.28), (0.52, 0.32)), ((0.48, 0.72), (0.52, 0.76))],
    ".": [((0.46, 0.90), (0.54, 0.96))],
    "#": [((0.34, 0.06), (0.24, 0.94)), ((0.74, 0.06), (0.64, 0.94)), ((0.12, 0.34), (0.88, 0.34)), ((0.08, 0.68), (0.84, 0.68))],
    " ": [],
}


def blend_rgba(canvas, mask, color_rgb, write_alpha=False):
    m = np.clip(mask, 0.0, 1.0)
    col = np.array(color_rgb, dtype=np.float32).reshape(1, 1, 3)
    if write_alpha:
        canvas[..., :3] = col
        canvas[..., 3] = np.maximum(canvas[..., 3], m)
    else:
        m3 = m[..., None]
        canvas[..., :3] = canvas[..., :3] * (1.0 - m3) + col * m3


def draw_rect_aa(canvas, x0, y0, x1, y1, color_rgb, feather=1.2):
    h, w, _ = canvas.shape
    ix0 = max(0, int(math.floor(min(x0, x1) - feather - 2)))
    ix1 = min(w, int(math.ceil(max(x0, x1) + feather + 2)))
    iy0 = max(0, int(math.floor(min(y0, y1) - feather - 2)))
    iy1 = min(h, int(math.ceil(max(y0, y1) + feather + 2)))
    if ix1 <= ix0 or iy1 <= iy0:
        return
    yy, xx = np.mgrid[iy0:iy1, ix0:ix1].astype(np.float32)
    dx = np.maximum(min(x0, x1) - xx, xx - max(x0, x1))
    dy = np.maximum(min(y0, y1) - yy, yy - max(y0, y1))
    d = np.maximum(dx, dy)
    mask = np.clip(0.5 - d / max(feather, 0.5), 0.0, 1.0)
    blend_rgba(canvas[iy0:iy1, ix0:ix1], mask, color_rgb)


def draw_polygon_aa(canvas, pts, color_rgb, feather=1.5):
    h, w, _ = canvas.shape
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    ix0 = max(0, int(math.floor(min(xs) - feather - 2)))
    ix1 = min(w, int(math.ceil(max(xs) + feather + 2)))
    iy0 = max(0, int(math.floor(min(ys) - feather - 2)))
    iy1 = min(h, int(math.ceil(max(ys) + feather + 2)))
    if ix1 <= ix0 or iy1 <= iy0:
        return
    yy, xx = np.mgrid[iy0:iy1, ix0:ix1].astype(np.float32)
    n = len(pts)
    inside = np.zeros_like(xx, dtype=bool)
    min_dist = np.full_like(xx, 1e9, dtype=np.float32)
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        cond = ((y1 > yy) != (y2 > yy)) & (xx < (x2 - x1) * (yy - y1) / ((y2 - y1) + 1e-9) + x1)
        inside ^= cond
        vx, vy = x2 - x1, y2 - y1
        seg_len2 = vx * vx + vy * vy + 1e-9
        t = np.clip(((xx - x1) * vx + (yy - y1) * vy) / seg_len2, 0.0, 1.0)
        px, py = x1 + t * vx, y1 + t * vy
        dist = np.sqrt((xx - px) ** 2 + (yy - py) ** 2)
        min_dist = np.minimum(min_dist, dist)
    signed_d = np.where(inside, -min_dist, min_dist)
    mask = np.clip(0.5 - signed_d / max(feather, 0.5), 0.0, 1.0)
    blend_rgba(canvas[iy0:iy1, ix0:ix1], mask, color_rgb)


def draw_segments_aa(canvas, segments, stroke_px, color_rgb, feather=1.2, write_alpha=False):
    if not segments:
        return
    h, w, _ = canvas.shape
    xs = [p[0] for seg in segments for p in seg]
    ys = [p[1] for seg in segments for p in seg]
    pad = stroke_px + feather + 3.0
    ix0 = max(0, int(math.floor(min(xs) - pad)))
    ix1 = min(w, int(math.ceil(max(xs) + pad)))
    iy0 = max(0, int(math.floor(min(ys) - pad)))
    iy1 = min(h, int(math.ceil(max(ys) + pad)))
    if ix1 <= ix0 or iy1 <= iy0:
        return
    yy, xx = np.mgrid[iy0:iy1, ix0:ix1].astype(np.float32)
    min_dist = np.full_like(xx, 1e9, dtype=np.float32)
    for (x1, y1), (x2, y2) in segments:
        vx, vy = x2 - x1, y2 - y1
        l2 = vx * vx + vy * vy + 1e-9
        t = np.clip(((xx - x1) * vx + (yy - y1) * vy) / l2, 0.0, 1.0)
        px, py = x1 + t * vx, y1 + t * vy
        dist = np.sqrt((xx - px) ** 2 + (yy - py) ** 2)
        min_dist = np.minimum(min_dist, dist)
    mask = np.clip(0.5 - (min_dist - stroke_px * 0.5) / max(feather, 0.6), 0.0, 1.0)
    blend_rgba(canvas[iy0:iy1, ix0:ix1], mask, color_rgb, write_alpha=write_alpha)


def draw_sdf_text_np(
    canvas,
    text,
    cx,
    cy,
    char_w,
    char_h,
    stroke_px,
    color_rgb,
    spacing=0.22,
    italic=0.0,
    angle_deg=0.0,
    flip_x=False,
    flip_y=False,
    write_alpha=False,
):
    text = text.upper()
    n = len(text)
    if n == 0:
        return
    step = char_w * (1.0 + spacing)
    total_w = n * char_w + (n - 1) * char_w * spacing
    rad = math.radians(angle_deg)
    ca, sa = math.cos(rad), math.sin(rad)

    segs = []
    for idx, ch in enumerate(text):
        glyph = VECTOR_GLYPHS.get(ch, [])
        gx0 = -total_w * 0.5 + idx * step
        for (ax, ay), (bx, by) in glyph:
            p1x = gx0 + ax * char_w + (0.5 - ay) * char_h * italic
            p1y = (ay - 0.5) * char_h
            p2x = gx0 + bx * char_w + (0.5 - by) * char_h * italic
            p2y = (by - 0.5) * char_h
            if flip_x:
                p1x, p2x = -p1x, -p2x
            if flip_y:
                p1y, p2y = -p1y, -p2y
            r1x = cx + p1x * ca - p1y * sa
            r1y = cy + p1x * sa + p1y * ca
            r2x = cx + p2x * ca - p2y * sa
            r2y = cy + p2x * sa + p2y * ca
            segs.append(((r1x, r1y), (r2x, r2y)))
    draw_segments_aa(canvas, segs, stroke_px, color_rgb, feather=1.15, write_alpha=write_alpha)


def pack_numpy_texture(name, rgba_canvas, tex_dir):
    h, w, _ = rgba_canvas.shape
    flipped = np.ascontiguousarray(rgba_canvas[::-1, :, :], dtype=np.float32)
    img = bpy.data.images.new(name=name, width=w, height=h, alpha=True, float_buffer=False)
    img.pixels.foreach_set(flipped.ravel())
    img.update()
    png_path = os.path.join(tex_dir, f"{name}.png")
    img.filepath_raw = png_path
    img.file_format = "PNG"
    img.save()
    img.reload()
    img.colorspace_settings.name = "sRGB"
    img.pack()
    return img


# ==============================================================================
# 3. PROCEDURAL LIVERY, TIRE, PLATE, SUNSTRIP, NOSE DUNLOP & MOTEC TEXTURES
# ==============================================================================
def build_textures(tex_dir):
    textures = {}
    lime = LIME_HEX
    blk = CARBON_DARK_HEX
    deep_blk = (0.040, 0.045, 0.055)
    wht = (0.94, 0.95, 0.96)
    ylw_tire = (0.86, 0.89, 0.14)

    # ---- 3A. TOP BODY LIVERY (2048 x 2048) ----
    tw, th = 2048, 2048
    top_c = np.zeros((th, tw, 4), dtype=np.float32)
    top_c[..., :3] = lime
    top_c[..., 3] = 1.0

    def tx(x_m):
        return ((x_m + BODY_X_SPAN) / (2.0 * BODY_X_SPAN)) * tw

    def ty(y_m):
        v = (y_m - BODY_Y_MIN) / (BODY_Y_MAX - BODY_Y_MIN)
        return (1.0 - v) * th

    # Bold matte-carbon twin hood racing stripes flanking the deep U-duct
    for sx in (-1.0, 1.0):
        outer_pts = [
            (tx(sx * 0.13), ty(1.88)),
            (tx(sx * 0.40), ty(1.88)),
            (tx(sx * 0.48), ty(0.54)),
            (tx(sx * 0.21), ty(0.54)),
        ]
        draw_polygon_aa(top_c, outer_pts, blk, feather=2.0)
        inner_pts = [
            (tx(sx * 0.035), ty(1.84)),
            (tx(sx * 0.095), ty(1.84)),
            (tx(sx * 0.14), ty(0.60)),
            (tx(sx * 0.075), ty(0.60)),
        ]
        draw_polygon_aa(top_c, inner_pts, blk, feather=1.8)

    # Dark U-duct basin lining
    draw_rect_aa(top_c, tx(-0.34), ty(1.52), tx(0.34), ty(0.76), deep_blk, feather=3.0)

    # Rear engine deck carbon wrap + center lime spine
    draw_polygon_aa(
        top_c,
        [(tx(-0.56), ty(-0.78)), (tx(0.56), ty(-0.78)), (tx(0.98), ty(-1.20)),
         (tx(1.02), ty(-2.26)), (tx(-1.02), ty(-2.26)), (tx(-0.98), ty(-1.20))],
        blk,
        feather=3.0,
    )
    draw_rect_aa(top_c, tx(-0.18), ty(-0.88), tx(0.18), ty(-2.06), lime, feather=2.5)

    # Fender arch DUNLOP decals on both front shoulders
    draw_sdf_text_np(
        top_c, "DUNLOP", cx=tx(-0.81), cy=ty(1.26),
        char_w=34.0, char_h=30.0, stroke_px=6.5, color_rgb=deep_blk,
        spacing=0.15, angle_deg=-90.0,
    )
    draw_sdf_text_np(
        top_c, "DUNLOP", cx=tx(0.81), cy=ty(1.26),
        char_w=34.0, char_h=30.0, stroke_px=6.5, color_rgb=deep_blk,
        spacing=0.15, angle_deg=90.0,
    )
    textures["body_top"] = pack_numpy_texture("Livery_Body_Top_2048", top_c, tex_dir)

    # ---- 3B. SIDE BODY LIVERY (2048 x 1024) ----
    sw, sh = 2048, 1024
    side_c = np.zeros((sh, sw, 4), dtype=np.float32)
    side_c[..., :3] = lime
    side_c[..., 3] = 1.0

    def sy_u(y_m):
        return ((BODY_Y_MAX - y_m) / (BODY_Y_MAX - BODY_Y_MIN)) * sw

    def sz_v(z_m):
        v = (z_m - BODY_Z_MIN) / (BODY_Z_MAX - BODY_Z_MIN)
        return (1.0 - v) * sh

    # Rear quarter matte-carbon wrap + diagonal racing slashes behind door
    rear_poly = [
        (sy_u(-0.82), sz_v(1.28)),
        (sy_u(-2.26), sz_v(1.28)),
        (sy_u(-2.26), sz_v(0.07)),
        (sy_u(-0.52), sz_v(0.07)),
        (sy_u(-0.72), sz_v(0.36)),
        (sy_u(-0.92), sz_v(0.74)),
        (sy_u(-0.68), sz_v(0.95)),
    ]
    draw_polygon_aa(side_c, rear_poly, blk, feather=2.5)
    draw_polygon_aa(
        side_c,
        [(sy_u(-0.34), sz_v(0.14)), (sy_u(-0.46), sz_v(0.14)),
         (sy_u(-0.76), sz_v(0.62)), (sy_u(-0.66), sz_v(0.62))],
        blk,
        feather=2.0,
    )
    draw_polygon_aa(
        side_c,
        [(sy_u(-0.20), sz_v(0.14)), (sy_u(-0.27), sz_v(0.14)),
         (sy_u(-0.52), sz_v(0.54)), (sy_u(-0.46), sz_v(0.54))],
        blk,
        feather=1.8,
    )
    draw_rect_aa(side_c, sy_u(0.92), sz_v(0.165), sy_u(-0.88), sz_v(0.07), blk, feather=1.8)

    # Door #17 number box
    bx0, bx1 = sy_u(0.46), sy_u(-0.10)
    by0, by1 = sz_v(0.72), sz_v(0.24)
    draw_rect_aa(side_c, bx0, by0, bx1, by1, deep_blk, feather=1.2)
    draw_rect_aa(side_c, bx0 + 8, by0 + 8, bx1 - 8, by1 - 8, lime, feather=1.0)
    draw_rect_aa(side_c, bx0 + 6, by0 + 6, bx1 - 6, by0 + 62, deep_blk, feather=1.0)
    draw_sdf_text_np(
        side_c, "GRAN TURISMO", cx=(bx0 + bx1) * 0.5, cy=by0 + 34,
        char_w=15.0, char_h=24.0, stroke_px=3.8, color_rgb=lime, spacing=0.16,
    )
    draw_sdf_text_np(
        side_c, "17", cx=(bx0 + bx1) * 0.5 - 4, cy=(by0 + by1) * 0.5 + 4,
        char_w=78.0, char_h=170.0, stroke_px=20.0, color_rgb=deep_blk, spacing=0.18, italic=0.16,
    )
    draw_rect_aa(side_c, bx0 + 8, by1 - 54, bx1 - 8, by1 - 46, deep_blk, feather=1.0)
    draw_sdf_text_np(
        side_c, "DUNLOP", cx=(bx0 + bx1) * 0.5, cy=by1 - 24,
        char_w=24.0, char_h=28.0, stroke_px=5.2, color_rgb=deep_blk, spacing=0.18, italic=0.10,
    )

    # Flying Dunlop "D" chevron logo
    dcx, dcy = sy_u(-0.34), sz_v(0.54)
    draw_polygon_aa(
        side_c,
        [(dcx - 52, dcy - 54), (dcx + 18, dcy - 54), (dcx + 74, dcy),
         (dcx + 18, dcy + 54), (dcx - 52, dcy + 54), (dcx - 32, dcy)],
        deep_blk,
        feather=1.5,
    )
    draw_polygon_aa(
        side_c,
        [(dcx - 36, dcy - 38), (dcx + 10, dcy - 38), (dcx + 52, dcy),
         (dcx + 10, dcy + 38), (dcx - 36, dcy + 38), (dcx - 20, dcy)],
        lime,
        feather=1.2,
    )
    draw_sdf_text_np(
        side_c, "D", cx=dcx - 2, cy=dcy,
        char_w=42.0, char_h=50.0, stroke_px=10.0, color_rgb=deep_blk, italic=0.12,
    )

    # Crisp GRAN TURISMO front bumper side decal (cleanly above upper canard)
    gt_cx, gt_cy = sy_u(1.90), sz_v(0.320)
    draw_rect_aa(side_c, gt_cx - 72, gt_cy - 28, gt_cx - 42, gt_cy - 17, deep_blk, feather=1.0)
    draw_rect_aa(side_c, gt_cx - 34, gt_cy - 28, gt_cx - 6, gt_cy - 17, deep_blk, feather=1.0)
    draw_sdf_text_np(
        side_c, "GRAN TURISMO", cx=gt_cx, cy=gt_cy + 2,
        char_w=10.5, char_h=17.5, stroke_px=3.0, color_rgb=deep_blk, spacing=0.16, italic=0.14,
    )

    # Front fender arch DUNLOP side accent
    draw_sdf_text_np(
        side_c, "DUNLOP", cx=sy_u(1.26), cy=sz_v(0.68),
        char_w=24.0, char_h=28.0, stroke_px=5.8, color_rgb=deep_blk, spacing=0.16, italic=0.12,
    )
    draw_sdf_text_np(
        side_c, "GRAN TURISMO", cx=sy_u(-0.88), cy=sz_v(0.28),
        char_w=9.5, char_h=15.0, stroke_px=2.4, color_rgb=lime, spacing=0.15, italic=0.12,
    )
    textures["body_side"] = pack_numpy_texture("Livery_Body_Side_2048", side_c, tex_dir)

    # ---- 3C. ALPHA-MASKED BOLD BLACK "DUNLOP" NOSE BANNER (512 x 160) ----
    nw, nh = 512, 160
    nose_c = np.zeros((nh, nw, 4), dtype=np.float32)
    draw_sdf_text_np(
        nose_c, "DUNLOP", cx=nw * 0.5, cy=nh * 0.52,
        char_w=64.0, char_h=102.0, stroke_px=18.0,
        color_rgb=deep_blk, spacing=0.18, italic=0.18, write_alpha=True,
    )
    textures["nose_dunlop"] = pack_numpy_texture("Nose_Dunlop_512", nose_c, tex_dir)

    # ---- 3D. TIRE SIDEWALL TEXTURE (1024 x 1024) ----
    ts = 1024
    tire_c = np.zeros((ts, ts, 4), dtype=np.float32)
    tire_c[..., :3] = (0.075, 0.080, 0.088)
    tire_c[..., 3] = 1.0

    yy, xx = np.mgrid[0:ts, 0:ts].astype(np.float32)
    cx_t, cy_t = ts * 0.5, ts * 0.5
    rr = np.sqrt((xx - cx_t) ** 2 + (yy - cy_t) ** 2) / (ts * 0.5)
    ang = np.arctan2(yy - cy_t, xx - cx_t)
    ring_mask = np.clip(1.0 - np.abs(rr - 0.875) / 0.018, 0.0, 1.0)
    arc_gap = (np.abs(np.cos(ang)) > 0.48).astype(np.float32)
    blend_rgba(tire_c, ring_mask * arc_gap * 0.92, ylw_tire)

    def draw_arc_word(word, center_ang, r_norm, dir_sign, flip_radial=False):
        span_deg = 58.0
        n = len(word)
        for i, ch in enumerate(word):
            frac = (i / max(n - 1, 1)) - 0.5
            theta = center_ang + dir_sign * math.radians(frac * span_deg)
            px = cx_t + math.cos(theta) * (r_norm * ts * 0.5)
            py = cy_t + math.sin(theta) * (r_norm * ts * 0.5)
            rot_deg = math.degrees(theta) + (90.0 if not flip_radial else -90.0)
            draw_sdf_text_np(
                tire_c, ch, cx=px, cy=py,
                char_w=38.0, char_h=44.0, stroke_px=9.0,
                color_rgb=ylw_tire, angle_deg=rot_deg,
            )

    draw_arc_word("DUNLOP", -math.pi * 0.5, 0.825, +1.0, flip_radial=False)
    draw_arc_word("DUNLOP", +math.pi * 0.5, 0.825, -1.0, flip_radial=True)
    textures["tire_sidewall"] = pack_numpy_texture("Tire_Sidewall_1024", tire_c, tex_dir)

    # ---- 3E. FRONT LICENSE PLATE (512 x 192) ----
    pw, ph = 512, 192
    plate_c = np.zeros((ph, pw, 4), dtype=np.float32)
    plate_c[..., :3] = wht
    plate_c[..., 3] = 1.0
    draw_rect_aa(plate_c, 0, 0, pw, 10, deep_blk)
    draw_rect_aa(plate_c, 0, ph - 10, pw, ph, deep_blk)
    draw_rect_aa(plate_c, 0, 0, 10, ph, deep_blk)
    draw_rect_aa(plate_c, pw - 10, 0, pw, ph, deep_blk)
    draw_rect_aa(plate_c, 10, 10, 62, ph - 10, (0.06, 0.22, 0.62))
    draw_sdf_text_np(
        plate_c, "GT3-R #17", cx=286.0, cy=ph * 0.5,
        char_w=36.0, char_h=88.0, stroke_px=10.0, color_rgb=deep_blk, spacing=0.18,
    )
    textures["plate_front"] = pack_numpy_texture("Plate_Front_512", plate_c, tex_dir)

    # ---- 3F. WINDSHIELD SUNSTRIP (1024 x 192) ----
    ssw, ssh = 1024, 192
    ss_c = np.zeros((ssh, ssw, 4), dtype=np.float32)
    ss_c[..., :3] = deep_blk
    ss_c[..., 3] = 1.0
    draw_rect_aa(ss_c, 0, ssh - 14, ssw, ssh, lime)
    draw_sdf_text_np(
        ss_c, "GRAN TURISMO", cx=ssw * 0.5, cy=ssh * 0.48,
        char_w=54.0, char_h=78.0, stroke_px=12.0, color_rgb=lime, spacing=0.20, italic=0.14,
    )
    textures["sunstrip"] = pack_numpy_texture("Sunstrip_1024", ss_c, tex_dir)

    # ---- 3G. MOTEC DIGITAL DASH DISPLAY (512 x 256) ----
    mw, mh = 512, 256
    motec_c = np.zeros((mh, mw, 4), dtype=np.float32)
    motec_c[..., :3] = (0.03, 0.04, 0.05)
    motec_c[..., 3] = 1.0
    for i in range(12):
        lx = 34 + i * 38
        col = (0.12, 0.92, 0.25) if i < 6 else ((0.96, 0.85, 0.08) if i < 9 else (0.98, 0.14, 0.10))
        draw_rect_aa(motec_c, lx, 14, lx + 26, 36, col)
    draw_sdf_text_np(motec_c, "4", cx=256, cy=128, char_w=76, char_h=118, stroke_px=14, color_rgb=(0.95, 0.98, 0.22))
    draw_sdf_text_np(motec_c, "248", cx=98, cy=115, char_w=30, char_h=48, stroke_px=6.5, color_rgb=(0.88, 0.95, 1.0))
    draw_sdf_text_np(motec_c, "1:42.8", cx=410, cy=115, char_w=22, char_h=38, stroke_px=5.5, color_rgb=(0.25, 0.95, 0.45))
    draw_rect_aa(motec_c, 26, 208, 486, 214, (0.20, 0.35, 0.45))
    textures["motec"] = pack_numpy_texture("MoTeC_Dash_512", motec_c, tex_dir)

    return textures


# ==============================================================================
# 4. MATERIAL LIBRARY
# ==============================================================================
def new_mat(name):
    mat = bpy.data.materials.new(name=name)
    if hasattr(mat, "use_nodes"):
        mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    return mat, nt


def build_materials(textures):
    mats = {}

    # ---- 4A. TRI-PLANAR LIVERY BODY PAINT (#B5C20E LIME + MATTE CARBON) ----
    mat, nt = new_mat("Mat_Body_Livery")
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Metallic"].default_value = 0.08
    bsdf.inputs["Roughness"].default_value = 0.14
    bsdf.inputs["Coat Weight"].default_value = 1.0
    bsdf.inputs["Coat Roughness"].default_value = 0.03
    bsdf.inputs["Specular IOR Level"].default_value = 0.55

    tc = nt.nodes.new("ShaderNodeTexCoord")
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    sep_obj = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Object"], sep_obj.inputs["Vector"])

    m_tu = nt.nodes.new("ShaderNodeMapRange")
    m_tu.clamp = True
    m_tu.inputs["From Min"].default_value = -BODY_X_SPAN
    m_tu.inputs["From Max"].default_value = BODY_X_SPAN
    nt.links.new(sep_obj.outputs["X"], m_tu.inputs["Value"])

    m_tv = nt.nodes.new("ShaderNodeMapRange")
    m_tv.clamp = True
    m_tv.inputs["From Min"].default_value = BODY_Y_MIN
    m_tv.inputs["From Max"].default_value = BODY_Y_MAX
    nt.links.new(sep_obj.outputs["Y"], m_tv.inputs["Value"])

    comb_top = nt.nodes.new("ShaderNodeCombineXYZ")
    nt.links.new(m_tu.outputs["Result"], comb_top.inputs["X"])
    nt.links.new(m_tv.outputs["Result"], comb_top.inputs["Y"])

    tex_top = nt.nodes.new("ShaderNodeTexImage")
    tex_top.image = textures["body_top"]
    tex_top.extension = "EXTEND"
    nt.links.new(comb_top.outputs["Vector"], tex_top.inputs["Vector"])

    m_su = nt.nodes.new("ShaderNodeMapRange")
    m_su.clamp = True
    m_su.inputs["From Min"].default_value = BODY_Y_MAX
    m_su.inputs["From Max"].default_value = BODY_Y_MIN
    nt.links.new(sep_obj.outputs["Y"], m_su.inputs["Value"])

    m_sv = nt.nodes.new("ShaderNodeMapRange")
    m_sv.clamp = True
    m_sv.inputs["From Min"].default_value = BODY_Z_MIN
    m_sv.inputs["From Max"].default_value = BODY_Z_MAX
    nt.links.new(sep_obj.outputs["Z"], m_sv.inputs["Value"])

    comb_side = nt.nodes.new("ShaderNodeCombineXYZ")
    nt.links.new(m_su.outputs["Result"], comb_side.inputs["X"])
    nt.links.new(m_sv.outputs["Result"], comb_side.inputs["Y"])

    tex_side = nt.nodes.new("ShaderNodeTexImage")
    tex_side.image = textures["body_side"]
    tex_side.extension = "EXTEND"
    nt.links.new(comb_side.outputs["Vector"], tex_side.inputs["Vector"])

    sep_n = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(geom.outputs["Normal"], sep_n.inputs["Vector"])
    abs_nz = nt.nodes.new("ShaderNodeMath")
    abs_nz.operation = "ABSOLUTE"
    nt.links.new(sep_n.outputs["Z"], abs_nz.inputs[0])

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.44
    ramp.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
    ramp.color_ramp.elements[1].position = 0.64
    ramp.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)
    nt.links.new(abs_nz.outputs["Value"], ramp.inputs["Fac"])

    mix_col = nt.nodes.new("ShaderNodeMix")
    mix_col.data_type = "RGBA"
    nt.links.new(ramp.outputs["Color"], mix_col.inputs["Factor"])
    nt.links.new(tex_side.outputs["Color"], mix_col.inputs["A"])
    nt.links.new(tex_top.outputs["Color"], mix_col.inputs["B"])

    nt.links.new(mix_col.outputs["Result"], bsdf.inputs["Base Color"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    mats["body"] = mat

    # ---- 4B. ALPHA-MASKED NOSE DUNLOP DECAL ----
    mat, nt = new_mat("Mat_Nose_Dunlop")
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    transp = nt.nodes.new("ShaderNodeBsdfTransparent")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = hex_to_linear("#090A0D")
    bsdf.inputs["Roughness"].default_value = 0.35
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = textures["nose_dunlop"]
    tex.extension = "CLIP"
    mix_s = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(tex.outputs["Alpha"], mix_s.inputs["Fac"])
    nt.links.new(transp.outputs["BSDF"], mix_s.inputs[1])
    nt.links.new(bsdf.outputs["BSDF"], mix_s.inputs[2])
    nt.links.new(mix_s.outputs["Shader"], out.inputs["Surface"])
    mats["nose_dunlop"] = mat

    # ---- 4C. SOLID LIME PAINT ----
    mat, nt = new_mat("Mat_Lime_Paint")
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = srgb_to_linear(LIME_HEX)
    bsdf.inputs["Metallic"].default_value = 0.08
    bsdf.inputs["Roughness"].default_value = 0.14
    bsdf.inputs["Coat Weight"].default_value = 1.0
    bsdf.inputs["Coat Roughness"].default_value = 0.03
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    mats["lime"] = mat

    # ---- 4D. MATTE CARBON FIBER ----
    mat, nt = new_mat("Mat_Carbon_Matte")
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    chk = nt.nodes.new("ShaderNodeTexChecker")
    chk.inputs["Scale"].default_value = 260.0
    chk.inputs["Color1"].default_value = hex_to_linear("#101215")
    chk.inputs["Color2"].default_value = hex_to_linear("#1B1E23")
    nt.links.new(tc.outputs["Object"], chk.inputs["Vector"])
    nt.links.new(chk.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Metallic"].default_value = 0.18
    bsdf.inputs["Roughness"].default_value = 0.34
    bsdf.inputs["Coat Weight"].default_value = 0.35
    bsdf.inputs["Coat Roughness"].default_value = 0.18
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    mats["carbon"] = mat

    # ---- 4E. GLOSS CARBON BLACK & SHADOW BLACK ----
    mat, nt = new_mat("Mat_Gloss_Black")
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = hex_to_linear("#0C0D10")
    bsdf.inputs["Metallic"].default_value = 0.12
    bsdf.inputs["Roughness"].default_value = 0.12
    bsdf.inputs["Coat Weight"].default_value = 0.90
    bsdf.inputs["Coat Roughness"].default_value = 0.04
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    mats["gloss_black"] = mat

    mat, nt = new_mat("Mat_Shadow_Black")
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = hex_to_linear("#07080A")
    bsdf.inputs["Metallic"].default_value = 0.02
    bsdf.inputs["Roughness"].default_value = 0.88
    bsdf.inputs["Specular IOR Level"].default_value = 0.10
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    mats["shadow_black"] = mat

    # ---- 4F. PITCH GLOSS-BLACK HEADLIGHT HOUSING (#0A0C10) & CLEAR DOME ----
    mat, nt = new_mat("Mat_Headlight_Housing")
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = hex_to_linear("#0A0C10")
    bsdf.inputs["Metallic"].default_value = 0.05
    bsdf.inputs["Roughness"].default_value = 0.10
    bsdf.inputs["Specular IOR Level"].default_value = 0.30
    bsdf.inputs["Coat Weight"].default_value = 0.75
    bsdf.inputs["Coat Roughness"].default_value = 0.05
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    mats["hl_housing"] = mat

    mat, nt = new_mat("Mat_Headlight_Glass")
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    transp = nt.nodes.new("ShaderNodeBsdfTransparent")
    transp.inputs["Color"].default_value = (0.98, 0.99, 1.0, 1.0)
    gloss = nt.nodes.new("ShaderNodeBsdfGlossy")
    gloss.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    gloss.inputs["Roughness"].default_value = 0.025
    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.16
    mul = nt.nodes.new("ShaderNodeMath")
    mul.operation = "MULTIPLY"
    mul.inputs[1].default_value = 0.30
    nt.links.new(lw.outputs["Fresnel"], mul.inputs[0])
    mix_s = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(mul.outputs["Value"], mix_s.inputs["Fac"])
    nt.links.new(transp.outputs["BSDF"], mix_s.inputs[1])
    nt.links.new(gloss.outputs["BSDF"], mix_s.inputs[2])
    nt.links.new(mix_s.outputs["Shader"], out.inputs["Surface"])
    mats["hl_glass"] = mat

    mat, nt = new_mat("Mat_Projector_Chrome")
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = hex_to_linear("#78808C")
    bsdf.inputs["Metallic"].default_value = 0.92
    bsdf.inputs["Roughness"].default_value = 0.14
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    mats["projector_chrome"] = mat

    mat, nt = new_mat("Mat_LED_DRL")
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (0.95, 0.98, 1.0, 1.0)
    em.inputs["Strength"].default_value = 18.0
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    mats["led_drl"] = mat

    # ---- 4G. CRYSTAL-CLEAR LIGHTLY TINTED CABIN GLAZING (FULL COCKPIT VISIBILITY) ----
    mat, nt = new_mat("Mat_Cabin_Glass")
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    transp = nt.nodes.new("ShaderNodeBsdfTransparent")
    transp.inputs["Color"].default_value = (0.86, 0.89, 0.92, 1.0)
    gloss = nt.nodes.new("ShaderNodeBsdfGlossy")
    gloss.inputs["Color"].default_value = (0.94, 0.97, 1.0, 1.0)
    gloss.inputs["Roughness"].default_value = 0.02
    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.18
    mul = nt.nodes.new("ShaderNodeMath")
    mul.operation = "MULTIPLY"
    mul.inputs[1].default_value = 0.28
    nt.links.new(lw.outputs["Fresnel"], mul.inputs[0])
    mix_s = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(mul.outputs["Value"], mix_s.inputs["Fac"])
    nt.links.new(transp.outputs["BSDF"], mix_s.inputs[1])
    nt.links.new(gloss.outputs["BSDF"], mix_s.inputs[2])
    nt.links.new(mix_s.outputs["Shader"], out.inputs["Surface"])
    mats["glass"] = mat

    # ---- 4H. TIRES, RIMS, ROTORS, CALIPERS, CENTER-LOCK ----
    mat, nt = new_mat("Mat_Tire_Rubber")
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = hex_to_linear("#141517")
    bsdf.inputs["Roughness"].default_value = 0.78
    bsdf.inputs["Specular IOR Level"].default_value = 0.22
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    mats["tire_tread"] = mat

    mat, nt = new_mat("Mat_Tire_Sidewall")
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = textures["tire_sidewall"]
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.76
    bsdf.inputs["Specular IOR Level"].default_value = 0.24
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    mats["tire_sidewall"] = mat

    mat, nt = new_mat("Mat_Rim_SatinBlack")
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = hex_to_linear("#181A1F")
    bsdf.inputs["Metallic"].default_value = 0.82
    bsdf.inputs["Roughness"].default_value = 0.26
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    mats["rim"] = mat

    mat, nt = new_mat("Mat_Brake_Rotor")
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = hex_to_linear("#8D929A")
    bsdf.inputs["Metallic"].default_value = 0.94
    bsdf.inputs["Roughness"].default_value = 0.28
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    mats["rotor"] = mat

    mat, nt = new_mat("Mat_Caliper_Red")
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = hex_to_linear("#C4161C")
    bsdf.inputs["Metallic"].default_value = 0.22
    bsdf.inputs["Roughness"].default_value = 0.22
    bsdf.inputs["Coat Weight"].default_value = 0.85
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    mats["caliper"] = mat

    mat, nt = new_mat("Mat_CenterLock_Crimson")
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = hex_to_linear("#A81828")
    bsdf.inputs["Metallic"].default_value = 0.86
    bsdf.inputs["Roughness"].default_value = 0.24
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    mats["center_lock"] = mat

    # ---- 4I. TAILBAR, EXHAUST, INTERIOR & DECALS ----
    mat, nt = new_mat("Mat_Tailbar_LED")
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (1.0, 0.06, 0.04, 1.0)
    em.inputs["Strength"].default_value = 14.0
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    mats["tailbar"] = mat

    mat, nt = new_mat("Mat_Titanium_Exhaust")
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = hex_to_linear("#A49A8E")
    bsdf.inputs["Metallic"].default_value = 0.96
    bsdf.inputs["Roughness"].default_value = 0.22
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    mats["exhaust"] = mat

    mat, nt = new_mat("Mat_RollCage")
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = hex_to_linear("#353942")
    bsdf.inputs["Metallic"].default_value = 0.65
    bsdf.inputs["Roughness"].default_value = 0.30
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    mats["roll_cage"] = mat

    mat, nt = new_mat("Mat_Alcantara")
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = hex_to_linear("#16181C")
    bsdf.inputs["Roughness"].default_value = 0.90
    bsdf.inputs["Specular IOR Level"].default_value = 0.15
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    mats["alcantara"] = mat

    mat, nt = new_mat("Mat_Harness_Red")
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = hex_to_linear("#DC181E")
    bsdf.inputs["Roughness"].default_value = 0.62
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    mats["harness_red"] = mat

    mat, nt = new_mat("Mat_Safety_Net")
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = hex_to_linear("#14161A")
    bsdf.inputs["Roughness"].default_value = 0.78
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    mats["safety_net"] = mat

    for key, tex_key, rough, emit in [
        ("plate", "plate_front", 0.28, 0.0),
        ("sunstrip", "sunstrip", 0.32, 0.0),
        ("motec", "motec", 0.18, 2.5),
    ]:
        mat, nt = new_mat(f"Mat_{key}")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = textures[tex_key]
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
        bsdf.inputs["Roughness"].default_value = rough
        if emit > 0.0:
            nt.links.new(tex.outputs["Color"], bsdf.inputs["Emission Color"])
            bsdf.inputs["Emission Strength"].default_value = emit
        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
        mats[key] = mat

    return mats


# ==============================================================================
# 5. GEOMETRY HELPERS
# ==============================================================================
def make_mesh_obj(name, bm, mat, collection, smooth=True, mirror_x=False, subsurf=0):
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    if smooth and len(mesh.polygons) > 0:
        mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    collection.objects.link(obj)
    if mat is not None:
        obj.data.materials.append(mat)
    if mirror_x:
        m = obj.modifiers.new("Mirror", "MIRROR")
        m.use_axis = (True, False, False)
        m.use_clip = True
        m.merge_threshold = 0.002
    if subsurf > 0:
        s = obj.modifiers.new("Subsurf", "SUBSURF")
        s.levels = subsurf
        s.render_levels = subsurf
    return obj


def create_tube(bm, p0, p1, radius, segs=10):
    v0 = Vector(p0)
    v1 = Vector(p1)
    d = v1 - v0
    if d.length < 1e-5:
        return
    z_axis = d.normalized()
    up = Vector((0, 0, 1)) if abs(z_axis.z) < 0.92 else Vector((1, 0, 0))
    x_axis = up.cross(z_axis).normalized()
    y_axis = z_axis.cross(x_axis).normalized()
    ring0, ring1 = [], []
    for i in range(segs):
        a = 2.0 * math.pi * i / segs
        off = (x_axis * math.cos(a) + y_axis * math.sin(a)) * radius
        ring0.append(bm.verts.new(v0 + off))
        ring1.append(bm.verts.new(v1 + off))
    for i in range(segs):
        ni = (i + 1) % segs
        bm.faces.new((ring0[i], ring0[ni], ring1[ni], ring1[i]))
    bm.faces.new(ring0[::-1])
    bm.faces.new(ring1)


def create_box(bm, center, size, rot_euler=(0.0, 0.0, 0.0)):
    mat = (
        Matrix.Translation(Vector(center))
        @ Euler(rot_euler, "XYZ").to_matrix().to_4x4()
        @ Matrix.Diagonal((size[0], size[1], size[2], 1.0))
    )
    bmesh.ops.create_cube(bm, size=1.0, matrix=mat)


# ==============================================================================
# 6. OPEN-GREENHOUSE 26-STATION SCULPTED GT3 LOWER BODY SHELL
#    (STOPS AT BELTLINE OVER COCKPIT SO TRANSPARENT GLAZING SHOWS FULL INTERIOR!)
# ==============================================================================
def arch_lift_z(y):
    lift = 0.0
    for ay, r_tire in ((Y_FRONT_AXLE, R_TIRE_FRONT), (Y_REAR_AXLE, R_TIRE_REAR)):
        r_arch = r_tire + ARCH_CLEARANCE
        dy = abs(y - ay)
        if dy < r_arch:
            arch_z = r_tire + math.sqrt(max(0.0, r_arch * r_arch - dy * dy)) - 0.025
            lift = max(lift, arch_z)
    return lift


def body_station_profile(y):
    """
    10-point half-section for GT3 lower body shell:
      - Open front central radiator mouth (z_bot rises to 0.285 at |x|<=0.52 near nose)
      - Deep 3D carved U-shaped hood air-extractor dip (y = 0.76..1.52, -0.115 m)
      - Raised frog-eye front fender arches (+0.085 m)
      - OPEN COCKPIT TUB across y = +0.52..-1.04 (body folds into interior tub at beltline!)
      - Wide sculpted rear haunches (~2.03 m)
    """
    # Half-width envelope
    if y >= 1.85:
        t = (y - 1.85) / (2.26 - 1.85)
        hw = 0.960 - 0.145 * (t ** 1.65)
    elif y >= 0.85:
        t = (y - 0.85) / 1.00
        hw = 0.945 + 0.035 * math.sin(t * math.pi)
    elif y >= -0.45:
        t = (y - (-0.45)) / 1.30
        hw = 0.965 - 0.020 * math.sin(t * math.pi)
    elif y >= -1.65:
        t = (y - (-1.65)) / 1.20
        hw = 0.985 + 0.032 * math.sin(t * math.pi)
    else:
        t = (-1.65 - y) / (2.26 - 1.65)
        hw = 0.985 - 0.145 * (t ** 1.45)

    # Bottom rocker Z + wheel arch cutout + open front radiator mouth
    z_bot_center = 0.105
    if y >= 2.04:
        # Leave central lower radiator mouth open above splitter!
        z_bot_center = 0.275
    elif y < -1.75:
        z_bot_center = 0.105 + 0.135 * ((-1.75 - y) / 0.51)

    z_bot_outer = 0.095 if y > 1.88 else (0.105 if y > -1.75 else z_bot_center)
    z_sill = max(z_bot_outer, arch_lift_z(y))

    # Beltline shoulder height
    if y >= 0.60:
        t = (y - 0.60) / (2.26 - 0.60)
        z_sh = 0.790 - 0.450 * (t ** 1.15)
    elif y >= -0.60:
        t = (0.60 - y) / 1.20
        z_sh = 0.790 + 0.055 * t
    else:
        t = (-0.60 - y) / (2.26 - 0.60)
        z_sh = 0.845 - 0.095 * (t ** 1.25)

    # Hood / rear deck height
    if y >= 0.56:
        t = (y - 0.56) / (2.26 - 0.56)
        z_top = 0.790 - 0.460 * (t ** 1.12)
    else:
        t = max(0.0, (-1.04 - y) / (2.26 - 1.04))
        z_top = 0.845 - 0.080 * t

    # Deep 3D U-shaped hood air-extractor dip (y = 0.76..1.52)
    hood_dip = 0.0
    if 0.74 <= y <= 1.54:
        fy = math.sin(math.pi * (y - 0.74) / (1.54 - 0.74))
        hood_dip = -0.118 * (fy ** 1.05)

    # Raised frog-eye front fender arches
    fender_crest = 0.0
    if 0.70 <= y <= 2.04:
        ff = math.sin(math.pi * (y - 0.70) / (2.04 - 0.70))
        fender_crest = 0.085 * (ff ** 0.85)

    # Cockpit opening blend: 1.0 inside cockpit (y = +0.46..-0.96), 0.0 on hood & rear deck
    if -0.96 <= y <= 0.46:
        cockpit_open = 1.0
    elif 0.46 < y < 0.58:
        cockpit_open = (0.58 - y) / 0.12
    elif -1.10 < y < -0.96:
        cockpit_open = (y - (-1.10)) / 0.14
    else:
        cockpit_open = 0.0

    # Lower sill & body flank (shared across all stations)
    pts = [
        (0.000, z_bot_center),
        (hw * 0.62, z_bot_center if y >= 2.04 else z_bot_outer + 0.005),
        (hw * 0.94, z_sill),
        (hw * 1.00, z_sill + (z_sh - z_sill) * 0.36),
        (hw * 0.99, z_sill + (z_sh - z_sill) * 0.74),
        (hw * 0.89, z_sh + fender_crest * 0.55),
    ]

    # Top deck OR recessed open cockpit basin
    if cockpit_open > 0.01:
        # Smoothly fold beltline inward & downward to cockpit floor Z = 0.24
        z_in = z_sh * (1.0 - cockpit_open) + 0.24 * cockpit_open
        pts.extend([
            (hw * 0.76, z_sh - 0.010 * cockpit_open),
            (hw * 0.66, z_in + 0.06 * cockpit_open),
            (hw * 0.32, z_in),
            (0.000, z_in),
        ])
    else:
        pts.extend([
            (hw * 0.69, z_sh + fender_crest),
            (hw * 0.41, z_top + fender_crest * 0.22 + hood_dip * 0.20),
            (hw * 0.21, z_top + hood_dip * 0.94),
            (0.000, z_top + hood_dip),
        ])
    return pts


def build_main_body(mats, col):
    bm = bmesh.new()
    stations_y = [
        2.255, 2.18, 2.06, 1.92, 1.74, 1.56, 1.46, 1.32, 1.16, 1.00, 0.84, 0.74,
        0.58, 0.46, 0.24, 0.00, -0.26, -0.54, -0.82, -0.96, -1.10,
        -1.32, -1.58, -1.84, -2.06, -2.245,
    ]
    rings = []
    for y in stations_y:
        prof = body_station_profile(y)
        rings.append([bm.verts.new(Vector((x, y, z))) for (x, z) in prof])

    n_pts = len(rings[0])
    for i in range(len(rings) - 1):
        r0, r1 = rings[i], rings[i + 1]
        for j in range(n_pts - 1):
            bm.faces.new((r0[j], r0[j + 1], r1[j + 1], r1[j]))

    bm.faces.new(rings[0][::-1])
    bm.faces.new(rings[-1])

    body_obj = make_mesh_obj("GT3_Body_Shell", bm, mats["body"], col, smooth=True, mirror_x=True, subsurf=2)
    return body_obj


# ==============================================================================
# 7. FRONT SPLITTER, OPEN RADIATOR MOUTH, TUCKED CHEEK DUCTS, CANARDS, PLATE & DUNLOP
# ==============================================================================
def build_front_aero(body_obj, mats, col):
    objs = []

    # 7A. Full-width carbon front splitter (exact Z = SPLITTER_Z = 0.075 m)
    bm = bmesh.new()
    n_arc = 14
    top_v, bot_v = [], []
    for i in range(n_arc + 1):
        t = i / n_arc
        ang = t * math.pi * 0.5
        x = math.sin(ang) * 0.985
        y_front = 1.62 + math.cos(ang) * 0.685  # tip at Y = +2.305 m
        y_back = 1.56
        top_v.append((bm.verts.new((x, y_front, SPLITTER_Z + 0.022)), bm.verts.new((x, y_back, SPLITTER_Z + 0.022))))
        bot_v.append((bm.verts.new((x, y_front, SPLITTER_Z)), bm.verts.new((x, y_back, SPLITTER_Z))))
    for i in range(n_arc):
        tf0, tb0 = top_v[i]
        tf1, tb1 = top_v[i + 1]
        bf0, bb0 = bot_v[i]
        bf1, bb1 = bot_v[i + 1]
        bm.faces.new((tf0, tf1, tb1, tb0))
        bm.faces.new((bf0, bb0, bb1, bf1))
        bm.faces.new((tf0, bf0, bf1, tf1))
        bm.faces.new((tb0, tb1, bb1, bb0))
    objs.append(make_mesh_obj("GT3_Front_Splitter", bm, mats["carbon"], col, smooth=True, mirror_x=True))

    # 7B. Deep wide recessed matte-black radiator mouth + 5 vertical carbon splitter vanes
    bm_cav = bmesh.new()
    for i in range(8):
        x0 = (i / 8.0) * 0.56
        x1 = ((i + 1) / 8.0) * 0.56
        y0 = 2.235 - 0.14 * (x0 / 0.56) ** 2
        y1 = 2.235 - 0.14 * (x1 / 0.56) ** 2
        v0 = bm_cav.verts.new((x0, y0 - 0.10, 0.092))
        v1 = bm_cav.verts.new((x1, y1 - 0.10, 0.092))
        v2 = bm_cav.verts.new((x1, y1 - 0.10, 0.285))
        v3 = bm_cav.verts.new((x0, y0 - 0.10, 0.285))
        bm_cav.faces.new((v0, v1, v2, v3))
        u0 = bm_cav.verts.new((x0, y0, 0.285))
        u1 = bm_cav.verts.new((x1, y1, 0.285))
        bm_cav.faces.new((v3, v2, u1, u0))
    objs.append(make_mesh_obj("GT3_Radiator_Cavity", bm_cav, mats["shadow_black"], col, smooth=False, mirror_x=True))

    bm_vanes = bmesh.new()
    for vx in (0.0, 0.22, 0.44):
        yf = 2.245 - 0.13 * (vx / 0.56) ** 2
        create_box(bm_vanes, (vx, yf - 0.04, 0.188), (0.016, 0.12, 0.190))
    create_box(bm_vanes, (0.28, 2.185, 0.188), (0.56, 0.025, 0.016))
    objs.append(make_mesh_obj("GT3_Radiator_Vanes", bm_vanes, mats["carbon"], col, smooth=False, mirror_x=True))

    # 7C. Tucked, curved, rounded GT3 cheek brake ducts (flush inside bumper profile, ZERO protruding box!)
    bm_cheek = bmesh.new()
    bm_cheek_in = bmesh.new()
    n_c = 6
    c_rings = []
    for i in range(n_c + 1):
        t = i / n_c
        x_val = 0.54 + t * 0.24
        y_arc = 2.13 - 0.22 * (t ** 1.45)
        z_top = 0.268 - 0.050 * (t ** 1.3)
        z_bot = 0.098
        ring = [
            bm_cheek.verts.new((x_val, y_arc - 0.055, z_bot)),
            bm_cheek.verts.new((x_val, y_arc, z_bot)),
            bm_cheek.verts.new((x_val, y_arc - 0.008, z_top)),
            bm_cheek.verts.new((x_val, y_arc - 0.065, z_top)),
        ]
        c_rings.append(ring)
    for i in range(n_c):
        r0, r1 = c_rings[i], c_rings[i + 1]
        for j in range(4):
            nj = (j + 1) % 4
            bm_cheek.faces.new((r0[j], r1[j], r1[nj], r0[nj]))
    bm_cheek.faces.new(c_rings[0][::-1])
    bm_cheek.faces.new(c_rings[-1])
    objs.append(make_mesh_obj("GT3_Cheek_Duct_Shroud", bm_cheek, mats["carbon"], col, smooth=True, mirror_x=True))

    for i in range(n_c):
        t0, t1 = i / n_c, (i + 1) / n_c
        x0, x1 = 0.55 + t0 * 0.22, 0.55 + t1 * 0.22
        y0, y1 = 2.09 - 0.21 * (t0 ** 1.45), 2.09 - 0.21 * (t1 ** 1.45)
        zt0, zt1 = 0.255 - 0.048 * (t0 ** 1.3), 0.255 - 0.048 * (t1 ** 1.3)
        v0 = bm_cheek_in.verts.new((x0, y0, 0.104))
        v1 = bm_cheek_in.verts.new((x1, y1, 0.104))
        v2 = bm_cheek_in.verts.new((x1, y1, zt1))
        v3 = bm_cheek_in.verts.new((x0, y0, zt0))
        bm_cheek_in.faces.new((v0, v1, v2, v3))
    objs.append(make_mesh_obj("GT3_Cheek_Duct_Grille", bm_cheek_in, mats["shadow_black"], col, smooth=False, mirror_x=True))

    # 7D. Dual gloss-black curved dive-plane canards
    bm_can = bmesh.new()
    for z_base, y_off, w_out in ((0.142, 0.02, 0.072), (0.212, -0.02, 0.064)):
        prev_ring = None
        for i in range(7):
            t = i / 6.0
            y = 1.98 + y_off - t * 0.34
            x_in = 0.855 + 0.065 * math.sin(t * math.pi * 0.55)
            x_out = x_in + w_out * math.sin(t * math.pi * 0.85 + 0.15)
            z = z_base + 0.088 * (t ** 1.35)
            ring = [
                bm_can.verts.new((x_in, y, z)),
                bm_can.verts.new((x_out, y, z + 0.012)),
                bm_can.verts.new((x_out, y, z + 0.022)),
                bm_can.verts.new((x_in, y, z + 0.014)),
            ]
            if prev_ring is not None:
                for j in range(4):
                    nj = (j + 1) % 4
                    bm_can.faces.new((prev_ring[j], ring[j], ring[nj], prev_ring[nj]))
            prev_ring = ring
    objs.append(make_mesh_obj("GT3_Front_Canards", bm_can, mats["gloss_black"], col, smooth=True, mirror_x=True))

    # 7E. RESTORED Front License Plate proud in front of nose bumper (upright GT3-R #17!)
    bm_pl = bmesh.new()
    uv_layer = bm_pl.loops.layers.uv.new("UVMap")
    pw, ph = 0.255, 0.062
    z_mid = 0.258
    y_bot = 2.276
    y_top = 2.262
    verts_pl = [
        bm_pl.verts.new((-pw, y_bot, z_mid - ph)),
        bm_pl.verts.new((+pw, y_bot, z_mid - ph)),
        bm_pl.verts.new((+pw, y_top, z_mid + ph)),
        bm_pl.verts.new((-pw, y_top, z_mid + ph)),
    ]
    face_pl = bm_pl.faces.new(verts_pl)
    for loop in face_pl.loops:
        vx = loop.vert.co.x
        vz = loop.vert.co.z
        u = 1.0 - (vx + pw) / (2.0 * pw)
        v = (vz - (z_mid - ph)) / (2.0 * ph)
        loop[uv_layer].uv = (u, v)
    objs.append(make_mesh_obj("GT3_Front_Plate", bm_pl, mats["plate"], col, smooth=False))

    # Slim black plate backing frame
    bm_pb = bmesh.new()
    create_box(bm_pb, (0.0, 2.256, z_mid), (pw * 2.04, 0.018, ph * 2.08), (-0.11, 0.0, 0.0))
    objs.append(make_mesh_obj("GT3_Front_Plate_Back", bm_pb, mats["gloss_black"], col, smooth=False))

    # 7F. Raycast-conformed bold matte-black "DUNLOP" nose banner directly above license plate
    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    eval_body = body_obj.evaluated_get(depsgraph)

    bm_nd = bmesh.new()
    uv_nd = bm_nd.loops.layers.uv.new("UVMap")
    nx, ny = 10, 4
    x_span = 0.38
    y_rear, y_front = 1.94, 2.16
    grid = []
    for iy in range(ny + 1):
        row = []
        ty_f = iy / ny
        yv = y_rear + ty_f * (y_front - y_rear)
        for ix in range(nx + 1):
            tx_f = ix / nx
            # +X is left (u=0), -X is right (u=1) when viewed from front (+Y -> -Y)
            xv = x_span * (1.0 - 2.0 * tx_f)
            hit, loc, norm, _ = eval_body.ray_cast(Vector((xv, yv, 2.0)), Vector((0.0, 0.0, -1.0)))
            if hit:
                if norm.z < 0.0:
                    norm = -norm
                pt = loc + norm.normalized() * 0.004
            else:
                pt = Vector((xv, yv, 0.38))
            row.append((bm_nd.verts.new(pt), tx_f, 1.0 - ty_f))
        grid.append(row)
    for iy in range(ny):
        for ix in range(nx):
            v00, u00, w00 = grid[iy][ix]
            v10, u10, w10 = grid[iy][ix + 1]
            v11, u11, w11 = grid[iy + 1][ix + 1]
            v01, u01, w01 = grid[iy + 1][ix]
            f = bm_nd.faces.new((v00, v01, v11, v10))
            for loop, uv in zip(f.loops, [(u00, w00), (u01, w01), (u11, w11), (u10, w10)]):
                loop[uv_nd].uv = uv
    objs.append(make_mesh_obj("GT3_Nose_Dunlop_Decal", bm_nd, mats["nose_dunlop"], col, smooth=True))

    return objs


# ==============================================================================
# 8. RAYCAST-MOUNTED FLUSH FROG-EYE HEADLIGHTS (PITCH GLOSS-BLACK #0A0C10 BEZEL)
# ==============================================================================
def build_headlights(body_obj, mats, col):
    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    eval_body = body_obj.evaluated_get(depsgraph)

    hit, loc, norm, _ = eval_body.ray_cast(Vector((0.655, 1.560, 2.0)), Vector((0.0, 0.0, -1.0)))
    if not hit:
        loc = Vector((0.655, 1.560, 0.565))
        norm = Vector((0.18, 0.44, 0.88)).normalized()

    if norm.z < 0.0:
        norm = -norm
    z_axis = norm.normalized()
    y_hint = Vector((0.0, 1.0, 0.0))
    x_axis = y_hint.cross(z_axis).normalized()
    y_axis = z_axis.cross(x_axis).normalized()

    center = loc + z_axis * 0.011
    basis = Matrix((
        (x_axis.x, y_axis.x, z_axis.x, center.x),
        (x_axis.y, y_axis.y, z_axis.y, center.y),
        (x_axis.z, y_axis.z, z_axis.z, center.z),
        (0.0, 0.0, 0.0, 1.0),
    ))

    objs = []
    rx, ry = 0.118, 0.175
    segs = 28

    # Pitch gloss-black inner housing dish (#0A0C10)
    bm_h = bmesh.new()
    ring_out, ring_rim, ring_in = [], [], []
    for i in range(segs):
        a = 2.0 * math.pi * i / segs
        ca, sa = math.cos(a), math.sin(a)
        taper = 1.0 - 0.12 * max(0.0, sa)
        px, py = ca * rx * taper, sa * ry
        ring_out.append(bm_h.verts.new(basis @ Vector((px * 1.04, py * 1.04, -0.022))))
        ring_rim.append(bm_h.verts.new(basis @ Vector((px, py, 0.004))))
        ring_in.append(bm_h.verts.new(basis @ Vector((px * 0.86, py * 0.86, -0.032))))
    center_bot = bm_h.verts.new(basis @ Vector((0.0, 0.0, -0.042)))
    for i in range(segs):
        ni = (i + 1) % segs
        bm_h.faces.new((ring_out[i], ring_out[ni], ring_rim[ni], ring_rim[i]))
        bm_h.faces.new((ring_rim[i], ring_rim[ni], ring_in[ni], ring_in[i]))
        bm_h.faces.new((ring_in[i], ring_in[ni], center_bot))
    objs.append(make_mesh_obj("GT3_Headlight_Housing", bm_h, mats["hl_housing"], col, smooth=True, mirror_x=True))

    # Central chrome projector barrel + auxiliary bulb
    bm_p = bmesh.new()
    for (px, py, pz, pr, ph) in ((0.0, -0.015, -0.014, 0.042, 0.024), (-0.015, 0.068, -0.018, 0.024, 0.018)):
        m = basis @ Matrix.Translation((px, py, pz))
        bmesh.ops.create_cone(bm_p, cap_ends=True, cap_tris=False, segments=20, radius1=pr, radius2=pr * 0.88, depth=ph, matrix=m)
    objs.append(make_mesh_obj("GT3_Headlight_Projectors", bm_p, mats["projector_chrome"], col, smooth=True, mirror_x=True))

    # 4 crisp white LED DRL dots
    bm_led = bmesh.new()
    for (lx, ly) in ((-0.052, 0.032), (0.052, 0.032), (-0.048, -0.062), (0.048, -0.062)):
        m = basis @ Matrix.Translation((lx, ly, -0.008))
        bmesh.ops.create_icosphere(bm_led, subdivisions=2, radius=0.012, matrix=m)
    objs.append(make_mesh_obj("GT3_Headlight_DRL", bm_led, mats["led_drl"], col, smooth=True, mirror_x=True))

    # Thin crystal-clear domed glass lens cover
    bm_g = bmesh.new()
    g_rings = []
    for k in range(5):
        frac = 1.0 - k * 0.22
        dome_z = 0.005 + 0.030 * math.sqrt(max(0.0, 1.0 - frac * frac))
        ring = []
        for i in range(segs):
            a = 2.0 * math.pi * i / segs
            ca, sa = math.cos(a), math.sin(a)
            taper = 1.0 - 0.12 * max(0.0, sa)
            ring.append(bm_g.verts.new(basis @ Vector((ca * rx * taper * frac, sa * ry * frac, dome_z))))
        g_rings.append(ring)
    apex = bm_g.verts.new(basis @ Vector((0.0, 0.0, 0.036)))
    for k in range(len(g_rings) - 1):
        r0, r1 = g_rings[k], g_rings[k + 1]
        for i in range(segs):
            ni = (i + 1) % segs
            bm_g.faces.new((r0[i], r0[ni], r1[ni], r1[i]))
    for i in range(segs):
        ni = (i + 1) % segs
        bm_g.faces.new((g_rings[-1][i], g_rings[-1][ni], apex))
    objs.append(make_mesh_obj("GT3_Headlight_Glass", bm_g, mats["hl_glass"], col, smooth=True, mirror_x=True))

    return objs


# ==============================================================================
# 9. DEEP HOOD U-DUCT, RAYCAST FLUSH FENDER LOUVERS, TUCKED D-SCOOP, SKIRTS & MIRRORS
# ==============================================================================
def build_body_details(body_obj, mats, col):
    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    eval_body = body_obj.evaluated_get(depsgraph)
    objs = []

    # 9A. Deep recessed matte-carbon U-shaped hood air-extractor trough + 4 thin louver bars
    bm_ud = bmesh.new()
    stations = [
        (1.48, 0.25, 0.432),
        (1.32, 0.30, 0.455),
        (1.12, 0.32, 0.498),
        (0.92, 0.30, 0.565),
        (0.76, 0.24, 0.642),
    ]
    prev = None
    for y, hw, z_floor in stations:
        ring = [
            bm_ud.verts.new((0.0, y, z_floor)),
            bm_ud.verts.new((hw * 0.84, y, z_floor + 0.008)),
            bm_ud.verts.new((hw, y, z_floor + 0.088)),
            bm_ud.verts.new((hw + 0.028, y, z_floor + 0.095)),
        ]
        if prev is not None:
            for j in range(3):
                bm_ud.faces.new((prev[j], prev[j + 1], ring[j + 1], ring[j]))
        prev = ring
    for ly, lz in ((1.36, 0.466), (1.22, 0.490), (1.08, 0.524), (0.94, 0.572)):
        create_box(bm_ud, (0.140, ly, lz), (0.27, 0.020, 0.009), (0.22, 0.0, 0.0))
    objs.append(make_mesh_obj("GT3_Hood_UDuct", bm_ud, mats["carbon"], col, smooth=True, mirror_x=True))

    # 9B. FIX 4: Raycast-recessed FLUSH front fender louvers (ZERO floating dominoes!)
    bm_lv = bmesh.new()
    bm_lv_bg = bmesh.new()
    for i in range(6):
        ly = 1.42 - i * 0.050
        lx = 0.745
        hit, loc, norm, _ = eval_body.ray_cast(Vector((lx, ly, 2.0)), Vector((0.0, 0.0, -1.0)))
        if not hit:
            continue
        if norm.z < 0.0:
            norm = -norm
        z_ax = norm.normalized()
        x_ax = Vector((0.0, 1.0, 0.0)).cross(z_ax).normalized()
        y_ax = z_ax.cross(x_ax).normalized()
        basis = Matrix((
            (x_ax.x, y_ax.x, z_ax.x, loc.x),
            (x_ax.y, y_ax.y, z_ax.y, loc.y),
            (x_ax.z, y_ax.z, z_ax.z, loc.z),
            (0.0, 0.0, 0.0, 1.0),
        ))
        # Dark recessed shadow vent strip flush on surface (+0.001 m)
        m_bg = basis @ Matrix.Translation((0.0, 0.0, 0.0015)) @ Matrix.Diagonal((0.125, 0.032, 0.003, 1.0))
        bmesh.ops.create_cube(bm_lv_bg, size=1.0, matrix=m_bg)
        # Slim angled carbon louver vane (+0.004 m flush on fender curve)
        m_sl = (
            basis
            @ Matrix.Translation((0.0, 0.0, 0.0045))
            @ Euler((-0.24, 0.0, 0.0), "XYZ").to_matrix().to_4x4()
            @ Matrix.Diagonal((0.122, 0.018, 0.004, 1.0))
        )
        bmesh.ops.create_cube(bm_lv, size=1.0, matrix=m_sl)
    objs.append(make_mesh_obj("GT3_Fender_Louver_Vents", bm_lv_bg, mats["shadow_black"], col, smooth=False, mirror_x=True))
    objs.append(make_mesh_obj("GT3_Fender_Louvers", bm_lv, mats["carbon"], col, smooth=False, mirror_x=True))

    # 9C. Tucked & sharpened D-shaped rear-quarter side brake intake scoop
    bm_sc = bmesh.new()
    bm_sc_in = bmesh.new()
    n_arc = 10
    front_outer, front_inner, rear_taper = [], [], []
    for i in range(n_arc + 1):
        t = i / n_arc
        ang = -math.pi * 0.5 + t * math.pi
        z = 0.565 + math.sin(ang) * 0.175
        x_flush = 0.962 + 0.022 * math.cos(ang)
        x_lip = x_flush + 0.012 * math.cos(ang)
        x_deep = x_flush - 0.075
        y_front = -0.575 - 0.035 * (1.0 - math.cos(ang))
        y_rear = -0.890 + 0.040 * abs(math.sin(ang))
        front_outer.append(bm_sc.verts.new((x_lip, y_front, z)))
        front_inner.append(bm_sc.verts.new((x_deep, y_front - 0.03, z)))
        rear_taper.append(bm_sc.verts.new((x_flush - 0.008, y_rear, z)))
    for i in range(n_arc):
        bm_sc.faces.new((front_outer[i], front_outer[i + 1], rear_taper[i + 1], rear_taper[i]))
        bm_sc.faces.new((front_inner[i], front_outer[i], front_outer[i + 1], front_inner[i + 1]))
    for vz in (0.485, 0.565, 0.645):
        create_box(bm_sc, (0.935, -0.635, vz), (0.075, 0.115, 0.008))
    objs.append(make_mesh_obj("GT3_Rear_Intake_Scoop", bm_sc, mats["carbon"], col, smooth=True, mirror_x=True))

    in_pts = []
    for i in range(n_arc + 1):
        t = i / n_arc
        ang = -math.pi * 0.5 + t * math.pi
        z = 0.565 + math.sin(ang) * 0.162
        x_cav = 0.905 + 0.015 * math.cos(ang)
        y_cav = -0.625 - 0.03 * (1.0 - math.cos(ang))
        in_pts.append(bm_sc_in.verts.new((x_cav, y_cav, z)))
    c_mid = bm_sc_in.verts.new((0.895, -0.78, 0.565))
    for i in range(n_arc):
        bm_sc_in.faces.new((in_pts[i], in_pts[i + 1], c_mid))
    objs.append(make_mesh_obj("GT3_Rear_Intake_Cavity", bm_sc_in, mats["shadow_black"], col, smooth=False, mirror_x=True))

    # 9D. Flared matte-carbon side skirts
    bm_sk = bmesh.new()
    create_box(bm_sk, (0.955, 0.04, 0.095), (0.11, 1.72, 0.024))
    create_box(bm_sk, (0.995, -0.74, 0.125), (0.024, 0.22, 0.082), (0.0, 0.0, -0.08))
    objs.append(make_mesh_obj("GT3_Side_Skirts", bm_sk, mats["carbon"], col, smooth=True, mirror_x=True))

    # 9E. Two-tone aerodynamic wing mirrors (gloss-black stalk/lower + acid lime-yellow upper cap)
    bm_ms = bmesh.new()
    create_tube(bm_ms, (0.76, 0.34, 0.80), (0.95, 0.29, 0.87), 0.016, segs=10)
    create_box(bm_ms, (0.985, 0.28, 0.875), (0.135, 0.095, 0.032), (0.0, -0.06, -0.14))
    objs.append(make_mesh_obj("GT3_Mirror_Stalk", bm_ms, mats["gloss_black"], col, smooth=True, mirror_x=True))

    bm_mc = bmesh.new()
    m_cap = (
        Matrix.Translation((0.990, 0.285, 0.900))
        @ Euler((0.0, -0.06, -0.14), "XYZ").to_matrix().to_4x4()
        @ Matrix.Diagonal((0.145, 0.105, 0.044, 1.0))
    )
    bmesh.ops.create_icosphere(bm_mc, subdivisions=2, radius=0.5, matrix=m_cap)
    objs.append(make_mesh_obj("GT3_Mirror_Cap", bm_mc, mats["lime"], col, smooth=True, mirror_x=True))

    # 9F. Single-arm racing windshield wiper (clearly visible outside clear windshield!)
    bm_wp = bmesh.new()
    create_tube(bm_wp, (0.04, 0.56, 0.80), (-0.28, 0.22, 1.08), 0.0085, segs=8)
    create_tube(bm_wp, (-0.12, 0.39, 0.94), (-0.42, 0.10, 1.17), 0.0065, segs=8)
    objs.append(make_mesh_obj("GT3_Wiper", bm_wp, mats["gloss_black"], col, smooth=True))

    return objs


# ==============================================================================
# 10. GREENHOUSE PILLARS, CARBON ROOF, TRANSPARENT GLAZING, SUNSTRIP & REAR AERO
# ==============================================================================
def build_greenhouse_and_rear(mats, col):
    objs = []

    # 10A. Sleek carbon-black Roof Panel + A-pillars, B-pillars & Fastback C-pillars
    bm_rfp = bmesh.new()
    roof_stations = [
        (-0.04, 0.54, 1.258, 1.242),
        (-0.24, 0.57, 1.278, 1.260),
        (-0.48, 0.57, 1.272, 1.254),
        (-0.72, 0.55, 1.225, 1.206),
        (-0.92, 0.53, 1.158, 1.140),
    ]
    r_rings = []
    for y, hw, zc, ze in roof_stations:
        r_rings.append([
            bm_rfp.verts.new((0.0, y, zc)),
            bm_rfp.verts.new((hw * 0.55, y, zc - 0.005)),
            bm_rfp.verts.new((hw, y, ze)),
            bm_rfp.verts.new((hw, y, ze - 0.022)),
            bm_rfp.verts.new((0.0, y, zc - 0.022)),
        ])
    for i in range(len(r_rings) - 1):
        r0, r1 = r_rings[i], r_rings[i + 1]
        for j in range(4):
            bm_rfp.faces.new((r0[j], r1[j], r1[j + 1], r0[j + 1]))
    # A-pillar, B-pillar, roof cant-rail & fastback C-pillar
    create_tube(bm_rfp, (0.68, 0.52, 0.790), (0.54, -0.04, 1.242), 0.022, segs=10)  # A-pillar
    create_tube(bm_rfp, (0.71, -0.48, 0.835), (0.57, -0.48, 1.250), 0.015, segs=8)   # B-pillar
    create_tube(bm_rfp, (0.53, -0.90, 1.145), (0.69, -1.68, 0.855), 0.028, segs=10)  # C-pillar fastback arch
    create_tube(bm_rfp, (0.68, 0.52, 0.790), (0.74, -0.98, 0.845), 0.014, segs=8)    # Beltline window seal
    objs.append(make_mesh_obj("GT3_Roof_And_Pillars", bm_rfp, mats["carbon"], col, smooth=True, mirror_x=True))

    # Lime cant-rail accent strip along outer roof edge (matches reference!)
    bm_cr = bmesh.new()
    create_tube(bm_cr, (0.545, -0.05, 1.246), (0.575, -0.48, 1.258), 0.012, segs=8)
    create_tube(bm_cr, (0.575, -0.48, 1.258), (0.545, -0.90, 1.150), 0.012, segs=8)
    objs.append(make_mesh_obj("GT3_Roof_CantRail", bm_cr, mats["lime"], col, smooth=True, mirror_x=True))

    # 10B. RESTORED Crystal-clear lightly-tinted Glazing (Windshield, Side Windows, Fastback Glass)
    bm_gl = bmesh.new()
    # Curved 4x4 Windshield mesh
    ws_grid = []
    for iy in range(5):
        ty = iy / 4.0
        y_c = 0.54 * (1.0 - ty) + (-0.04) * ty
        z_c = 0.792 * (1.0 - ty) + 1.252 * ty
        hw = 0.67 * (1.0 - ty) + 0.535 * ty
        row = []
        for ix in range(4):
            tx = ix / 3.0
            x_val = tx * hw
            y_bow = y_c - 0.055 * (tx ** 2)
            z_bow = z_c - 0.014 * (tx ** 2)
            row.append(bm_gl.verts.new((x_val, y_bow, z_bow)))
        ws_grid.append(row)
    for iy in range(4):
        for ix in range(3):
            bm_gl.faces.new((ws_grid[iy][ix], ws_grid[iy][ix + 1], ws_grid[iy + 1][ix + 1], ws_grid[iy + 1][ix]))

    # Side door + rear quarter window glass
    sw_pts = [
        bm_gl.verts.new((0.68, 0.48, 0.800)),
        bm_gl.verts.new((0.72, -0.48, 0.840)),
        bm_gl.verts.new((0.73, -0.96, 0.855)),
        bm_gl.verts.new((0.61, -1.28, 0.965)),
        bm_gl.verts.new((0.53, -0.88, 1.145)),
        bm_gl.verts.new((0.565, -0.48, 1.248)),
        bm_gl.verts.new((0.535, -0.05, 1.238)),
    ]
    bm_gl.faces.new(sw_pts)

    # Sloped rear fastback window glass
    rw_pts = [
        bm_gl.verts.new((0.0, -0.91, 1.152)),
        bm_gl.verts.new((0.52, -0.90, 1.140)),
        bm_gl.verts.new((0.62, -1.68, 0.850)),
        bm_gl.verts.new((0.0, -1.72, 0.862)),
    ]
    bm_gl.faces.new(rw_pts)
    objs.append(make_mesh_obj("GT3_Cabin_Glazing", bm_gl, mats["glass"], col, smooth=True, mirror_x=True))

    # 10C. RESTORED Windshield GRAN TURISMO Sunstrip (outside windshield top, upright left-to-right!)
    bm_ss = bmesh.new()
    uv_ss = bm_ss.loops.layers.uv.new("UVMap")
    v_ss = [
        bm_ss.verts.new((-0.555, 0.055, 1.162)),
        bm_ss.verts.new((+0.555, 0.055, 1.162)),
        bm_ss.verts.new((+0.530, -0.042, 1.252)),
        bm_ss.verts.new((-0.530, -0.042, 1.252)),
    ]
    f_ss = bm_ss.faces.new(v_ss)
    for loop, uv in zip(f_ss.loops, [(1.0, 0.0), (0.0, 0.0), (0.0, 1.0), (1.0, 1.0)]):
        loop[uv_ss].uv = uv
    objs.append(make_mesh_obj("GT3_Sunstrip", bm_ss, mats["sunstrip"], col, smooth=False))

    # 10D. Full-width wrapped carbon rear fascia + bright red LED taillight bar
    bm_rf = bmesh.new()
    for i in range(10):
        t0, t1 = i / 10.0, (i + 1) / 10.0
        x0, x1 = t0 * 0.85, t1 * 0.85
        y0 = -2.248 + 0.14 * (t0 ** 2)
        y1 = -2.248 + 0.14 * (t1 ** 2)
        v0 = bm_rf.verts.new((x0, y0, 0.34))
        v1 = bm_rf.verts.new((x1, y1, 0.34))
        v2 = bm_rf.verts.new((x1, y1, 0.72))
        v3 = bm_rf.verts.new((x0, y0, 0.72))
        bm_rf.faces.new((v0, v3, v2, v1))
    objs.append(make_mesh_obj("GT3_Rear_Fascia", bm_rf, mats["carbon"], col, smooth=True, mirror_x=True))

    bm_tl = bmesh.new()
    for i in range(10):
        t0, t1 = i / 10.0, (i + 1) / 10.0
        x0, x1 = t0 * 0.82, t1 * 0.82
        y0 = -2.256 + 0.14 * (t0 ** 2)
        y1 = -2.256 + 0.14 * (t1 ** 2)
        v0 = bm_tl.verts.new((x0, y0, 0.650))
        v1 = bm_tl.verts.new((x1, y1, 0.650))
        v2 = bm_tl.verts.new((x1, y1, 0.688))
        v3 = bm_tl.verts.new((x0, y0, 0.688))
        bm_tl.faces.new((v0, v3, v2, v1))
    objs.append(make_mesh_obj("GT3_Rear_Tailbar", bm_tl, mats["tailbar"], col, smooth=True, mirror_x=True))

    # 10E. 4-fin carbon rear diffuser + twin center titanium exhaust tips
    bm_df = bmesh.new()
    create_box(bm_df, (0.36, -2.08, 0.21), (0.72, 0.42, 0.025), (0.20, 0.0, 0.0))
    for fx in (0.16, 0.36, 0.56, 0.74):
        create_box(bm_df, (fx, -2.14, 0.19), (0.016, 0.36, 0.165), (0.14, 0.0, 0.0))
    objs.append(make_mesh_obj("GT3_Rear_Diffuser", bm_df, mats["carbon"], col, smooth=False, mirror_x=True))

    bm_ex = bmesh.new()
    m = Matrix.Translation((0.075, -2.24, 0.275)) @ Euler((math.pi * 0.5, 0.0, 0.0), "XYZ").to_matrix().to_4x4()
    bmesh.ops.create_cone(bm_ex, cap_ends=False, cap_tris=False, segments=20, radius1=0.046, radius2=0.044, depth=0.18, matrix=m)
    objs.append(make_mesh_obj("GT3_Exhaust_Tips", bm_ex, mats["exhaust"], col, smooth=True, mirror_x=True))

    # 10F. Swan-neck GT3 rear wing + endplates + lime stripe
    bm_wg = bmesh.new()
    af_pts = [
        (-1.82, 1.155), (-1.92, 1.178), (-2.04, 1.192), (-2.16, 1.215),
        (-2.16, 1.202), (-2.02, 1.168), (-1.90, 1.148),
    ]
    r_in = [bm_wg.verts.new((0.0, py, pz)) for py, pz in af_pts]
    r_out = [bm_wg.verts.new((0.94, py - 0.015, pz + 0.012)) for py, pz in af_pts]
    for i in range(len(af_pts)):
        ni = (i + 1) % len(af_pts)
        bm_wg.faces.new((r_in[i], r_in[ni], r_out[ni], r_out[i]))
    create_box(bm_wg, (0.952, -2.01, 1.165), (0.016, 0.44, 0.245))
    objs.append(make_mesh_obj("GT3_Rear_Wing", bm_wg, mats["carbon"], col, smooth=True, mirror_x=True))

    bm_ws = bmesh.new()
    create_box(bm_ws, (0.963, -2.01, 1.225), (0.004, 0.36, 0.042))
    objs.append(make_mesh_obj("GT3_Wing_Endplate_Stripe", bm_ws, mats["lime"], col, smooth=False, mirror_x=True))

    bm_py = bmesh.new()
    py_pts = [(0.34, -1.66, 0.85), (0.34, -1.78, 1.14), (0.34, -1.86, 1.235), (0.34, -1.94, 1.205)]
    for i in range(len(py_pts) - 1):
        create_tube(bm_py, py_pts[i], py_pts[i + 1], 0.017, segs=10)
    objs.append(make_mesh_obj("GT3_Wing_Pylons", bm_py, mats["gloss_black"], col, smooth=True, mirror_x=True))

    return objs


# ==============================================================================
# 11. HIGH-DETAIL VISIBLE COCKPIT INTERIOR (100% VISIBLE THROUGH CLEAR GLAZING!)
# ==============================================================================
def build_cockpit_interior(mats, col):
    objs = []

    bm_in = bmesh.new()
    create_box(bm_in, (0.0, -0.10, 0.22), (1.34, 1.36, 0.05))
    create_box(bm_in, (0.0, 0.36, 0.72), (1.24, 0.34, 0.16), (-0.12, 0.0, 0.0))
    create_box(bm_in, (0.0, 0.05, 0.44), (0.20, 0.88, 0.34))
    create_box(bm_in, (0.34, -0.12, 0.26), (0.04, 0.62, 0.025))
    create_box(bm_in, (0.54, -0.12, 0.26), (0.04, 0.62, 0.025))
    objs.append(make_mesh_obj("GT3_Cockpit_Tub", bm_in, mats["alcantara"], col, smooth=False))

    # FIA winged bucket seat (driver side -X = -0.35)
    bm_st = bmesh.new()
    create_box(bm_st, (-0.35, -0.18, 0.36), (0.44, 0.48, 0.08), (-0.10, 0.0, 0.0))
    create_box(bm_st, (-0.35, -0.44, 0.69), (0.44, 0.08, 0.66), (0.22, 0.0, 0.0))
    for sx in (-0.56, -0.14):
        create_box(bm_st, (sx, -0.22, 0.44), (0.06, 0.46, 0.16))
        create_box(bm_st, (sx, -0.48, 0.92), (0.05, 0.22, 0.21), (0.18, 0.0, 0.0))
    objs.append(make_mesh_obj("GT3_Bucket_Seat", bm_st, mats["carbon"], col, smooth=True))

    # Vivid red 6-point FIA harness + passenger fire extinguisher + console kill switch
    bm_hr = bmesh.new()
    for sx in (-0.44, -0.26):
        create_tube(bm_hr, (sx, -0.58, 0.86), (sx, -0.39, 0.82), 0.022, segs=8)
        create_tube(bm_hr, (sx, -0.39, 0.82), (sx, -0.24, 0.46), 0.024, segs=8)
    m_ext = Matrix.Translation((0.36, 0.10, 0.31)) @ Euler((0.0, math.pi * 0.5, 0.18), "XYZ").to_matrix().to_4x4()
    bmesh.ops.create_cone(bm_hr, cap_ends=True, cap_tris=False, segments=16, radius1=0.055, radius2=0.055, depth=0.34, matrix=m_ext)
    create_box(bm_hr, (0.02, 0.22, 0.625), (0.024, 0.024, 0.020))
    objs.append(make_mesh_obj("GT3_Harness_And_Extinguisher", bm_hr, mats["harness_red"], col, smooth=True))

    # Multi-point FIA steel roll cage (main hoop, A-pillar, roof halo, harness bar, rear stays, door X-bars)
    bm_rc = bmesh.new()
    r_bar = 0.022
    for sx in (-1.0, 1.0):
        create_tube(bm_rc, (sx * 0.62, -0.52, 0.24), (sx * 0.55, -0.52, 1.19), r_bar)
        create_tube(bm_rc, (sx * 0.60, 0.42, 0.34), (sx * 0.51, -0.04, 1.19), r_bar)
        create_tube(bm_rc, (sx * 0.51, -0.04, 1.19), (sx * 0.55, -0.52, 1.19), r_bar)
        create_tube(bm_rc, (sx * 0.55, -0.52, 1.19), (sx * 0.46, -1.26, 0.62), r_bar)
        create_tube(bm_rc, (sx * 0.62, 0.38, 0.42), (sx * 0.62, -0.50, 0.64), r_bar * 0.85)
        create_tube(bm_rc, (sx * 0.62, 0.38, 0.64), (sx * 0.62, -0.50, 0.42), r_bar * 0.85)
    create_tube(bm_rc, (-0.51, -0.04, 1.19), (0.51, -0.04, 1.19), r_bar)
    create_tube(bm_rc, (-0.55, -0.52, 1.19), (0.55, -0.52, 1.19), r_bar)
    create_tube(bm_rc, (-0.58, -0.52, 0.82), (0.58, -0.52, 0.82), r_bar)
    create_tube(bm_rc, (-0.55, -0.52, 1.19), (0.58, -0.52, 0.28), r_bar * 0.9)
    objs.append(make_mesh_obj("GT3_Roll_Cage", bm_rc, mats["roll_cage"], col, smooth=True))

    # Flat-bottom GT3 steering wheel, column, sequential shifter, handbrake & rearview mirror
    bm_sw = bmesh.new()
    create_tube(bm_sw, (-0.35, 0.42, 0.72), (-0.35, 0.14, 0.76), 0.022, segs=10)
    n_w = 24
    w_pts = []
    for i in range(n_w):
        a = 2.0 * math.pi * i / n_w
        wx = -0.35 + math.cos(a) * 0.155
        wz = 0.76 + max(-0.115, math.sin(a) * 0.145)
        w_pts.append((wx, 0.13, wz))
    for i in range(n_w):
        create_tube(bm_sw, w_pts[i], w_pts[(i + 1) % n_w], 0.015, segs=8)
    create_box(bm_sw, (-0.35, 0.13, 0.76), (0.14, 0.03, 0.08))
    create_tube(bm_sw, (-0.04, 0.04, 0.58), (-0.06, 0.02, 0.80), 0.011, segs=8)
    create_tube(bm_sw, (0.04, -0.06, 0.58), (0.04, -0.14, 0.74), 0.010, segs=8)
    create_box(bm_sw, (0.0, 0.06, 1.14), (0.18, 0.03, 0.048))
    objs.append(make_mesh_obj("GT3_Steering_And_Controls", bm_sw, mats["gloss_black"], col, smooth=True))

    bm_mk = bmesh.new()
    create_box(bm_mk, (-0.35, 0.13, 0.905), (0.024, 0.034, 0.022))
    objs.append(make_mesh_obj("GT3_Wheel_Marker", bm_mk, mats["lime"], col, smooth=False))

    # Glowing MoTeC digital lap-timer display
    bm_mt = bmesh.new()
    uv_mt = bm_mt.loops.layers.uv.new("UVMap")
    v_mt = [
        bm_mt.verts.new((-0.44, 0.25, 0.79)),
        bm_mt.verts.new((-0.26, 0.25, 0.79)),
        bm_mt.verts.new((-0.26, 0.27, 0.88)),
        bm_mt.verts.new((-0.44, 0.27, 0.88)),
    ]
    f_mt = bm_mt.faces.new(v_mt)
    for loop, uv in zip(f_mt.loops, [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]):
        loop[uv_mt].uv = uv
    objs.append(make_mesh_obj("GT3_MoTeC_Display", bm_mt, mats["motec"], col, smooth=False))

    # Driver-side window safety net (-X side)
    bm_net = bmesh.new()
    for iz in range(5):
        z = 0.86 + iz * 0.068
        create_tube(bm_net, (-0.66, 0.18, z), (-0.66, -0.44, z + 0.03), 0.005, segs=6)
    for iy in range(6):
        y = 0.14 - iy * 0.11
        create_tube(bm_net, (-0.66, y, 0.85), (-0.62, y - 0.02, 1.16), 0.005, segs=6)
    objs.append(make_mesh_obj("GT3_Window_Safety_Net", bm_net, mats["safety_net"], col, smooth=False))

    return objs


# ==============================================================================
# 12. 10-SPOKE WHEELS, UPRIGHT DUNLOP SIDEWALLS, CROSS-DRILLED ROTORS & CALIPERS
# ==============================================================================
def build_single_wheel(name, cx, cy, r_tire, w_tire, is_left, mats, col):
    objs = []
    out_sign = -1.0 if is_left else 1.0
    cz = r_tire
    r_rim = r_tire * 0.68
    segs = 44

    # Tire tread + rounded shoulders
    bm_t = bmesh.new()
    prof = [
        (-w_tire * 0.50, r_rim),
        (-w_tire * 0.50, r_tire * 0.90),
        (-w_tire * 0.44, r_tire * 0.985),
        (-w_tire * 0.30, r_tire),
        (+w_tire * 0.30, r_tire),
        (+w_tire * 0.44, r_tire * 0.985),
        (+w_tire * 0.50, r_tire * 0.90),
        (+w_tire * 0.50, r_rim),
    ]
    rings = []
    for i in range(segs):
        a = 2.0 * math.pi * i / segs
        ca, sa = math.cos(a), math.sin(a)
        rings.append([bm_t.verts.new((cx + px, cy + ca * pr, cz + sa * pr)) for (px, pr) in prof])
    for i in range(segs):
        ni = (i + 1) % segs
        r0, r1 = rings[i], rings[ni]
        for j in range(len(prof) - 1):
            bm_t.faces.new((r0[j], r1[j], r1[j + 1], r0[j + 1]))
    objs.append(make_mesh_obj(f"{name}_Tire", bm_t, mats["tire_tread"], col, smooth=True))

    # Outer sidewall decal ring (verified upright DUNLOP arcs)
    bm_sw = bmesh.new()
    uv_sw = bm_sw.loops.layers.uv.new("UVMap")
    x_sw = cx + out_sign * (w_tire * 0.502)
    r_in_sw, r_out_sw = r_rim * 1.01, r_tire * 0.92
    v_in, v_out = [], []
    for i in range(segs):
        a = 2.0 * math.pi * i / segs
        ca, sa = math.cos(a), math.sin(a)
        v_in.append(bm_sw.verts.new((x_sw, cy + ca * r_in_sw, cz + sa * r_in_sw)))
        v_out.append(bm_sw.verts.new((x_sw, cy + ca * r_out_sw, cz + sa * r_out_sw)))
    for i in range(segs):
        ni = (i + 1) % segs
        verts_f = (v_in[i], v_out[i], v_out[ni], v_in[ni]) if is_left else (v_in[ni], v_out[ni], v_out[i], v_in[i])
        f = bm_sw.faces.new(verts_f)
        for loop in f.loops:
            dy = (loop.vert.co.y - cy) / r_tire
            dz = (loop.vert.co.z - cz) / r_tire
            u = 0.5 + dy * 0.49 * out_sign
            v = 0.5 + dz * 0.49
            loop[uv_sw].uv = (u, v)
    objs.append(make_mesh_obj(f"{name}_Sidewall", bm_sw, mats["tire_sidewall"], col, smooth=True))

    # 10-spoke satin-black alloy rim
    bm_r = bmesh.new()
    m_bar = Matrix.Translation((cx, cy, cz)) @ Euler((0.0, math.pi * 0.5, 0.0), "XYZ").to_matrix().to_4x4()
    bmesh.ops.create_cone(bm_r, cap_ends=False, cap_tris=False, segments=36, radius1=r_rim, radius2=r_rim, depth=w_tire * 0.88, matrix=m_bar)
    m_hub = Matrix.Translation((cx + out_sign * 0.04, cy, cz)) @ Euler((0.0, math.pi * 0.5, 0.0), "XYZ").to_matrix().to_4x4()
    bmesh.ops.create_cone(bm_r, cap_ends=True, cap_tris=False, segments=24, radius1=0.072, radius2=0.068, depth=0.09, matrix=m_hub)
    for i in range(10):
        a = 2.0 * math.pi * i / 10.0 + (0.14 if i % 2 == 0 else -0.14)
        a_hub = 2.0 * math.pi * (i // 2) / 5.0
        p0 = (cx + out_sign * 0.078, cy + math.cos(a_hub) * 0.055, cz + math.sin(a_hub) * 0.055)
        p1 = (cx + out_sign * (w_tire * 0.42), cy + math.cos(a) * (r_rim * 0.96), cz + math.sin(a) * (r_rim * 0.96))
        create_tube(bm_r, p0, p1, 0.0135, segs=8)
    objs.append(make_mesh_obj(f"{name}_Rim", bm_r, mats["rim"], col, smooth=True))

    # Cross-drilled brushed-steel brake rotor
    bm_rt = bmesh.new()
    x_rot = cx + out_sign * 0.015
    m_rt = Matrix.Translation((x_rot, cy, cz)) @ Euler((0.0, math.pi * 0.5, 0.0), "XYZ").to_matrix().to_4x4()
    bmesh.ops.create_cone(bm_rt, cap_ends=True, cap_tris=False, segments=32, radius1=r_rim * 0.80, radius2=r_rim * 0.80, depth=0.028, matrix=m_rt)
    objs.append(make_mesh_obj(f"{name}_Rotor", bm_rt, mats["rotor"], col, smooth=True))

    bm_dr = bmesh.new()
    for i in range(18):
        a = 2.0 * math.pi * i / 18.0
        for rr in (0.125, 0.155, 0.180):
            m_d = Matrix.Translation((x_rot + out_sign * 0.015, cy + math.cos(a) * rr, cz + math.sin(a) * rr)) @ Euler((0.0, math.pi * 0.5, 0.0), "XYZ").to_matrix().to_4x4()
            bmesh.ops.create_cone(bm_dr, cap_ends=True, cap_tris=False, segments=6, radius1=0.004, radius2=0.004, depth=0.004, matrix=m_d)
    objs.append(make_mesh_obj(f"{name}_Rotor_Drills", bm_dr, mats["shadow_black"], col, smooth=False))

    # Vivid red 6-piston brake caliper
    bm_cal = bmesh.new()
    cal_y = cy - 0.145 if cy > 0 else cy + 0.145
    create_box(bm_cal, (x_rot + out_sign * 0.018, cal_y, cz + 0.02), (0.072, 0.088, 0.165), (0.18, 0.0, 0.0))
    objs.append(make_mesh_obj(f"{name}_Caliper", bm_cal, mats["caliper"], col, smooth=True))

    # 3D beveled crimson hex center-lock nut (#A81828)
    bm_cl = bmesh.new()
    m_cl = Matrix.Translation((cx + out_sign * 0.095, cy, cz)) @ Euler((0.0, math.pi * 0.5, 0.0), "XYZ").to_matrix().to_4x4()
    bmesh.ops.create_cone(bm_cl, cap_ends=True, cap_tris=False, segments=6, radius1=0.044, radius2=0.036, depth=0.042, matrix=m_cl)
    objs.append(make_mesh_obj(f"{name}_CenterLock", bm_cl, mats["center_lock"], col, smooth=False))

    return objs


def build_all_wheels(mats, col):
    objs = []
    specs = [
        ("Wheel_FL", -X_WHEEL_FRONT, Y_FRONT_AXLE, R_TIRE_FRONT, W_TIRE_FRONT, True),
        ("Wheel_FR", +X_WHEEL_FRONT, Y_FRONT_AXLE, R_TIRE_FRONT, W_TIRE_FRONT, False),
        ("Wheel_RL", -X_WHEEL_REAR, Y_REAR_AXLE, R_TIRE_REAR, W_TIRE_REAR, True),
        ("Wheel_RR", +X_WHEEL_REAR, Y_REAR_AXLE, R_TIRE_REAR, W_TIRE_REAR, False),
    ]
    for name, cx, cy, rt, wt, is_l in specs:
        objs.extend(build_single_wheel(name, cx, cy, rt, wt, is_l, mats, col))
    return objs


# ==============================================================================
# 13. SEAMLESS 360-DEGREE STUDIO CYCLORAMA, LIGHTING & CAMERAS
# ==============================================================================
def build_studio(studio_col):
    mat, nt = new_mat("Mat_Studio_Cyclorama")
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = hex_to_linear("#EFEFEF")
    bsdf.inputs["Roughness"].default_value = 0.86
    bsdf.inputs["Specular IOR Level"].default_value = 0.15

    geom = nt.nodes.new("ShaderNodeNewGeometry")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(geom.outputs["Normal"], sep.inputs["Vector"])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.0
    ramp.color_ramp.elements[0].color = (1.0, 1.0, 1.0, 1.0)
    ramp.color_ramp.elements[1].position = 0.72
    ramp.color_ramp.elements[1].color = (0.0, 0.0, 0.0, 1.0)
    nt.links.new(sep.outputs["Z"], ramp.inputs["Fac"])

    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = hex_to_linear("#F2F2F2")
    em.inputs["Strength"].default_value = 2.35

    mix_s = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(ramp.outputs["Color"], mix_s.inputs["Fac"])
    nt.links.new(bsdf.outputs["BSDF"], mix_s.inputs[1])
    nt.links.new(em.outputs["Emission"], mix_s.inputs[2])
    nt.links.new(mix_s.outputs["Shader"], out.inputs["Surface"])

    bm = bmesh.new()
    segs = 64
    prof = [
        (0.0, 0.0), (14.0, 0.0), (18.5, 0.35), (22.0, 1.6),
        (25.0, 4.2), (27.5, 8.5), (29.0, 15.0), (30.0, 24.0),
    ]
    rings = []
    for r, z in prof:
        if r == 0.0:
            rings.append([bm.verts.new((0.0, 0.0, 0.0))])
        else:
            rings.append([bm.verts.new((math.cos(2 * math.pi * i / segs) * r, math.sin(2 * math.pi * i / segs) * r, z)) for i in range(segs)])
    c0 = rings[0][0]
    for i in range(segs):
        ni = (i + 1) % segs
        bm.faces.new((c0, rings[1][i], rings[1][ni]))
    for k in range(1, len(rings) - 1):
        r0, r1 = rings[k], rings[k + 1]
        for i in range(segs):
            ni = (i + 1) % segs
            bm.faces.new((r0[i], r1[i], r1[ni], r0[ni]))
    make_mesh_obj("Studio_Cyclorama", bm, mat, studio_col, smooth=True)

    world = bpy.data.worlds.new("Studio_World")
    bpy.context.scene.world = world
    if hasattr(world, "use_nodes"):
        world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = hex_to_linear("#ECECEC")
        bg.inputs["Strength"].default_value = 0.68

    def add_area_light(name, loc, target, energy, size_x, size_y):
        ldata = bpy.data.lights.new(name=name, type="AREA")
        ldata.energy = energy
        ldata.shape = "RECTANGLE"
        ldata.size = size_x
        ldata.size_y = size_y
        lobj = bpy.data.objects.new(name, ldata)
        studio_col.objects.link(lobj)
        lobj.location = Vector(loc)
        lobj.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
        return lobj

    add_area_light("Key_Overhead", (0.0, 0.2, 5.4), (0.0, 0.0, 0.5), 1650.0, 3.8, 6.2)
    add_area_light("Key_FrontLeft", (-4.8, 3.6, 2.5), (0.0, 0.3, 0.55), 880.0, 3.2, 2.2)
    add_area_light("Fill_Right", (5.2, 1.2, 2.2), (0.0, 0.0, 0.55), 520.0, 3.4, 2.0)
    add_area_light("Rim_Rear", (-2.6, -5.2, 2.8), (0.0, -0.4, 0.65), 620.0, 3.2, 1.8)


def create_camera(name, loc, target, lens_mm, studio_col):
    cdata = bpy.data.cameras.new(name=name)
    cdata.lens = lens_mm
    cdata.clip_start = 0.05
    cdata.clip_end = 200.0
    cobj = bpy.data.objects.new(name, cdata)
    studio_col.objects.link(cobj)
    cobj.location = Vector(loc)
    cobj.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    return cobj


# ==============================================================================
# 14. GROUNDING, METRICS, RENDER & GLB EXPORT
# ==============================================================================
def compute_car_bounds_and_tris(car_col):
    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    min_c = Vector((1e9, 1e9, 1e9))
    max_c = Vector((-1e9, -1e9, -1e9))
    total_tris = 0
    mesh_objs = [o for o in car_col.objects if o.type == "MESH"]
    for obj in mesh_objs:
        ev = obj.evaluated_get(depsgraph)
        me = ev.to_mesh()
        me.calc_loop_triangles()
        total_tris += len(me.loop_triangles)
        mat_w = obj.matrix_world
        for v in me.vertices:
            wp = mat_w @ v.co
            min_c.x = min(min_c.x, wp.x)
            min_c.y = min(min_c.y, wp.y)
            min_c.z = min(min_c.z, wp.z)
            max_c.x = max(max_c.x, wp.x)
            max_c.y = max(max_c.y, wp.y)
            max_c.z = max(max_c.z, wp.z)
        ev.to_mesh_clear()
    return min_c, max_c, total_tris, len(mesh_objs)


def ground_car_exact(car_col):
    min_c, _, _, _ = compute_car_bounds_and_tris(car_col)
    if abs(min_c.z) > 1e-6:
        for obj in car_col.objects:
            obj.location.z -= min_c.z
        bpy.context.view_layer.update()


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
    scene.render.image_settings.color_mode = "RGBA"

    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        scene.view_settings.look = "None"
    scene.view_settings.exposure = -1.85


def parse_args():
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    parser = argparse.ArgumentParser(description="Build & render GT3 race car (v6)")
    parser.add_argument("--out", required=True, help="Output directory")
    parser.add_argument("--samples", type=int, default=48)
    parser.add_argument("--res-x", type=int, default=1280)
    parser.add_argument("--res-y", type=int, default=720)
    parser.add_argument("--shot", default="all", choices=["all", "1", "2", "3", "4", "export"])
    return parser.parse_args(argv)


def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    t_start = time.time()

    bpy.ops.wm.read_factory_settings(use_empty=True)

    car_col = bpy.data.collections.new("GT3_Car")
    studio_col = bpy.data.collections.new("Studio")
    bpy.context.scene.collection.children.link(car_col)
    bpy.context.scene.collection.children.link(studio_col)

    tex_dir = tempfile.mkdtemp(prefix="gt3_tex_")
    try:
        textures = build_textures(tex_dir)
        mats = build_materials(textures)

        # Build car assembly
        body_obj = build_main_body(mats, car_col)
        build_front_aero(body_obj, mats, car_col)
        build_headlights(body_obj, mats, car_col)
        build_body_details(body_obj, mats, car_col)
        build_greenhouse_and_rear(mats, car_col)
        build_cockpit_interior(mats, car_col)
        build_all_wheels(mats, car_col)

        # Guarantee exact Z = 0.000 m floor contact
        ground_car_exact(car_col)
        min_c, max_c, total_tris, total_objs = compute_car_bounds_and_tris(car_col)
        dims = [round(max_c.x - min_c.x, 4), round(max_c.y - min_c.y, 4), round(max_c.z - min_c.z, 4)]

        if args.shot == "export":
            bpy.ops.object.select_all(action="DESELECT")
            for obj in car_col.objects:
                obj.select_set(True)
            glb_path = os.path.join(args.out, "gt3_racecar.glb")
            bpy.ops.export_scene.gltf(
                filepath=glb_path,
                export_format="GLB",
                use_selection=True,
                export_apply=True,
                export_yup=True,
            )
            elapsed = round(time.time() - t_start, 2)
            export_metrics = {
                "total_car_tris": total_tris,
                "total_objects": total_objs,
                "blender_version": bpy.app.version_string,
                "render_s": elapsed,
                "dimensions_xyz_m": dims,
                "min_z_m": round(min_c.z, 6),
                "glb_path": glb_path,
            }
            with open(os.path.join(args.out, "gt3_export_metrics.json"), "w", encoding="utf-8") as f:
                json.dump(export_metrics, f, indent=2)
            with open(os.path.join(args.out, f"gt3_metrics_shot_{args.shot}.json"), "w", encoding="utf-8") as f:
                json.dump(export_metrics, f, indent=2)
            return

        build_studio(studio_col)
        configure_render(args.samples, args.res_x, args.res_y)

        cams = {
            "1": ("shot_01_front_3quarter.png", create_camera("Cam_01", (-3.55, 3.65, 1.18), (0.05, 0.15, 0.56), 44.0, studio_col)),
            "2": ("shot_02_side_profile.png", create_camera("Cam_02", (-6.80, 0.02, 0.72), (0.0, 0.02, 0.62), 68.0, studio_col)),
            "3": ("shot_03_rear_3quarter.png", create_camera("Cam_03", (-3.55, -3.75, 1.25), (0.05, -0.15, 0.60), 42.0, studio_col)),
            "4": ("shot_04_detail_wheel_headlight.png", create_camera("Cam_04", (-2.15, 2.05, 0.68), (-0.42, 1.32, 0.44), 58.0, studio_col)),
        }

        shots_to_run = ["1", "2", "3", "4"] if args.shot == "all" else [args.shot]
        for s_key in shots_to_run:
            fname, cam_obj = cams[s_key]
            bpy.context.scene.camera = cam_obj
            bpy.context.scene.render.filepath = os.path.join(args.out, fname)
            bpy.ops.render.render(write_still=True)

        elapsed = round(time.time() - t_start, 2)
        metrics = {
            "total_car_tris": total_tris,
            "total_objects": total_objs,
            "blender_version": bpy.app.version_string,
            "render_s": elapsed,
            "dimensions_xyz_m": dims,
            "min_z_m": round(min_c.z, 6),
        }
        with open(os.path.join(args.out, f"gt3_metrics_shot_{args.shot}.json"), "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)
    finally:
        shutil.rmtree(tex_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
