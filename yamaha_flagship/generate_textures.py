#!/usr/bin/env python3
"""
Generate 2K procedural PBR textures for the 5 Yamaha Flagship 3D Hero Models.
All textures are saved as PNG and packed into both .glb exports and Cycles renders.
"""
import os
import math
import numpy as np
from PIL import Image

TEX_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "textures"
)
os.makedirs(TEX_DIR, exist_ok=True)


def save_rgb(arr, name):
    arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    Image.fromarray(arr, mode="RGB").save(os.path.join(TEX_DIR, name))


def save_gray(arr, name):
    arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    Image.fromarray(arr, mode="L").save(os.path.join(TEX_DIR, name))


def fbm2d(h, w, octaves=5, base_freq=4, seed=42):
    rng = np.random.default_rng(seed)
    out = np.zeros((h, w), dtype=np.float32)
    amp = 0.5
    norm = 0.0
    for o in range(octaves):
        f = base_freq * (2 ** o)
        grid = rng.random((f + 1, f + 1), dtype=np.float32)
        y = np.linspace(0, f, h, endpoint=False)
        x = np.linspace(0, f, w, endpoint=False)
        yi = np.floor(y).astype(np.int32)
        xi = np.floor(x).astype(np.int32)
        yf = (y - yi)[:, None]
        xf = (x - xi)[None, :]
        # smoothstep
        yf = yf * yf * (3.0 - 2.0 * yf)
        xf = xf * xf * (3.0 - 2.0 * xf)
        v00 = grid[yi[:, None], xi[None, :]]
        v10 = grid[yi[:, None], (xi + 1)[None, :]]
        v01 = grid[(yi + 1)[:, None], xi[None, :]]
        v11 = grid[(yi + 1)[:, None], (xi + 1)[None, :]]
        v0 = v00 * (1 - xf) + v10 * xf
        v1 = v01 * (1 - xf) + v11 * xf
        val = v0 * (1 - yf) + v1 * yf
        out += val * amp
        norm += amp
        amp *= 0.5
    return out / norm


def gen_tortoiseshell(size=1024):
    """Organic amber/mahogany tortoiseshell pickguard pattern (#4A1E1B base)."""
    n1 = fbm2d(size, size, octaves=5, base_freq=6, seed=101)
    n2 = fbm2d(size, size, octaves=4, base_freq=14, seed=202)
    # Domain-warped organic mottling
    blob = np.sin((n1 * 9.0 + n2 * 3.5) * math.pi) * 0.5 + 0.5
    blob = np.power(blob, 1.8)
    # Palette: deep obsidian-mahogany -> rich oxblood #4A1E1B -> translucent amber-gold
    c_dark = np.array([0.055, 0.016, 0.012], dtype=np.float32)
    c_mid = np.array([0.290, 0.118, 0.106], dtype=np.float32)   # #4A1E1B
    c_amber = np.array([0.680, 0.285, 0.075], dtype=np.float32)
    t1 = np.clip(blob * 1.6, 0.0, 1.0)[..., None]
    t2 = np.clip((blob - 0.55) * 2.3, 0.0, 1.0)[..., None]
    col = c_dark * (1 - t1) + c_mid * t1
    col = col * (1 - t2) + c_amber * t2
    save_rgb(col, "tortoiseshell_albedo.png")


def gen_revstar_swift_blue_stripes(size=1024):
    """
    Swift Blue (#2B5B84) with razor-sharp dual satin-cream racing stripes (#EDE4D0)
    mapped cleanly in normalized body UV space (U = X across body, V = Z along length).
    """
    u = np.linspace(0.0, 1.0, size, dtype=np.float32)[None, :]
    v = np.linspace(0.0, 1.0, size, dtype=np.float32)[:, None]
    # Base Swift Blue #2B5B84 with ultra-fine metallic flake
    rng = np.random.default_rng(77)
    flake = rng.normal(0.0, 0.012, (size, size, 1)).astype(np.float32)
    base = np.array([0.169, 0.357, 0.518], dtype=np.float32)[None, None, :] + flake
    # Dual racing stripes offset slightly toward the treble side (classic Revstar look)
    # Main wide stripe + thin pinstripe next to it
    s1 = np.abs(u - 0.595) < 0.030
    s2 = np.abs(u - 0.655) < 0.012
    stripe_mask = (s1 | s2).astype(np.float32)[..., None]
    cream = np.array([0.929, 0.894, 0.816], dtype=np.float32)[None, None, :]
    albedo = base * (1.0 - stripe_mask) + cream * stripe_mask
    # Roughness: gloss blue (0.12), satin cream stripes (0.28)
    rough = np.full((size, size), 0.12, dtype=np.float32)
    rough = rough * (1.0 - stripe_mask[..., 0]) + 0.28 * stripe_mask[..., 0]
    save_rgb(albedo, "revstar_swift_blue_albedo.png")
    save_gray(rough, "revstar_swift_blue_roughness.png")


def gen_spruce_top(size=1024):
    """
    Solid Engelmann Spruce top in Natural Torrefied honey-amber (#D49B54)
    with fine vertical wood-grain albedo, normal map, and roughness (0.22-0.38).
    """
    u = np.linspace(0.0, 1.0, size, dtype=np.float32)[None, :]
    v = np.linspace(0.0, 1.0, size, dtype=np.float32)[:, None]
    warp = fbm2d(size, size, octaves=4, base_freq=4, seed=303) * 0.025
    # Fine vertical grain lines (silking + annual rings)
    grain1 = np.sin((u + warp) * 260.0 * math.pi) * 0.5 + 0.5
    grain2 = np.sin((u * 1.03 - warp * 0.7) * 520.0 * math.pi) * 0.5 + 0.5
    medullary = np.sin((v + warp * 0.4) * 90.0 * math.pi) * 0.5 + 0.5
    grain = 0.65 * grain1 + 0.25 * grain2 + 0.10 * medullary
    # Bookmatched subtle center seam shimmer
    seam = np.abs(u - 0.5) * 0.12
    c_light = np.array([0.875, 0.665, 0.375], dtype=np.float32)  # warm honey spruce
    c_dark = np.array([0.745, 0.515, 0.255], dtype=np.float32)   # #D49B54 mid-tone
    g = np.clip(grain, 0.0, 1.0)[..., None]
    col = c_dark * (1.0 - g) + c_light * g - seam[..., None] * 0.25
    save_rgb(col, "ll16_spruce_albedo.png")

    # Roughness variation 0.22 - 0.38
    rough = 0.22 + 0.16 * (1.0 - grain)
    save_gray(rough, "ll16_spruce_roughness.png")

    # Tangent-space normal map from grain height
    gx = np.gradient(grain, axis=1) * 2.2
    gy = np.gradient(grain, axis=0) * 0.8
    nz = np.ones_like(gx)
    length = np.sqrt(gx * gx + gy * gy + nz * nz)
    norm_rgb = np.stack([-gx / length, -gy / length, nz / length], axis=-1) * 0.5 + 0.5
    save_rgb(norm_rgb, "ll16_spruce_normal.png")


def gen_rosewood(size=1024):
    """Deep chocolate rosewood for LL16 back/sides and fretboards."""
    u = np.linspace(0.0, 1.0, size, dtype=np.float32)[None, :]
    warp = fbm2d(size, size, octaves=5, base_freq=5, seed=404) * 0.08
    grain = np.sin((u + warp) * 75.0 * math.pi) * 0.5 + 0.5
    pores = fbm2d(size, size, octaves=3, base_freq=32, seed=405)
    c_dark = np.array([0.075, 0.032, 0.022], dtype=np.float32)
    c_mid = np.array([0.210, 0.095, 0.062], dtype=np.float32)
    col = c_dark * (1 - grain[..., None]) + c_mid * grain[..., None]
    col *= (0.85 + 0.25 * pores[..., None])
    save_rgb(col, "rosewood_albedo.png")


def gen_slg200s_crimson_burst(size=1024):
    """
    Translucent Black (#14161A) fading subtly to Crimson Burst (#5A1220) along outer ribs
    with subtle dark wood grain underneath.
    """
    u = np.linspace(0.0, 1.0, size, dtype=np.float32)[None, :]
    v = np.linspace(0.0, 1.0, size, dtype=np.float32)[:, None]
    dist = np.sqrt((u - 0.5) ** 2 + (v - 0.5) ** 2) * 1.9
    t = np.clip((dist - 0.22) / 0.65, 0.0, 1.0)
    t = t * t * (3.0 - 2.0 * t)
    wood = fbm2d(size, size, octaves=4, base_freq=10, seed=505)
    grain = (np.sin((u + wood * 0.05) * 90.0 * math.pi) * 0.5 + 0.5) * 0.14
    c_black = np.array([0.078, 0.086, 0.102], dtype=np.float32)   # #14161A
    c_crimson = np.array([0.353, 0.071, 0.125], dtype=np.float32) # #5A1220
    col = c_black * (1.0 - t[..., None]) + c_crimson * t[..., None]
    col = col * (0.88 + grain[..., None])
    save_rgb(col, "slg200s_crimson_burst_albedo.png")


def gen_brushed_metal(size=1024):
    """Anisotropic brushed aerospace aluminum roughness map for Yamaha Emblem."""
    rng = np.random.default_rng(606)
    streaks = rng.normal(0.20, 0.035, (size, 1)).astype(np.float32)
    fine = rng.normal(0.0, 0.012, (size, size)).astype(np.float32)
    rough = np.clip(np.repeat(streaks, size, axis=1) + fine, 0.12, 0.30)
    save_gray(rough, "brushed_metal_roughness.png")


if __name__ == "__main__":
    gen_tortoiseshell()
    gen_revstar_swift_blue_stripes()
    gen_spruce_top()
    gen_rosewood()
    gen_slg200s_crimson_burst()
    gen_brushed_metal()
    print("Generated all 2K PBR textures in:", TEX_DIR)
