#!/usr/bin/env python3
"""
build_nyc_landmarks.py — Headless Blender 5.0.1 Cycles AgX & glTF 2.0 Pipeline
for "NYC Velo" (6 Museum-Grade Architectural Hero Landmarks).

Usage:
  blender --background --python build_nyc_landmarks.py -- \
    --out ./out --samples 64 --res-x 1280 --res-y 720 --shot all

Allowed dependencies: Python stdlib, bpy, bmesh, mathutils, numpy.
"""

import argparse
import json
import math
import os
import sys
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector

GROUND_Z = 0.0
TEXTURE_STATS = {}
GLASS_MATERIAL_REFS = []


# =============================================================================
# CLI & SCENE BOOTSTRAP
# =============================================================================

def parse_args():
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    else:
        argv = []

    parser = argparse.ArgumentParser(description="NYC Velo Landmark Builder (Blender 5.0.1)")
    parser.add_argument("--out", type=str, default="./nyc_landmarks_out", help="Output directory")
    parser.add_argument("--samples", type=int, default=64, help="Cycles samples")
    parser.add_argument("--res-x", type=int, default=1280, help="Render width")
    parser.add_argument("--res-y", type=int, default=720, help="Render height")
    parser.add_argument(
        "--shot",
        type=str,
        default="all",
        choices=["all", "1", "2", "3", "4", "export"],
        help="Shot to render or export",
    )
    return parser.parse_args(argv)


def reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0
    return scene


def configure_cycles(scene, samples, res_x, res_y):
    scene.render.engine = "CYCLES"
    scene.cycles.samples = max(1, int(samples))
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.02
    scene.cycles.max_bounces = 8
    scene.cycles.diffuse_bounces = 4
    scene.cycles.glossy_bounces = 4
    scene.cycles.transmission_bounces = 6
    scene.cycles.transparent_max_bounces = 8
    scene.cycles.sample_clamp_indirect = 8.0

    # Auto-detect GPU (Colab CUDA/OPTIX) with safe CPU fallback (GitHub Actions)
    device_selected = "CPU"
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        for compute_type in ("OPTIX", "CUDA"):
            try:
                prefs.compute_device_type = compute_type
                prefs.get_devices()
                gpu_devs = [d for d in prefs.devices if d.type != "CPU"]
                if gpu_devs:
                    for d in prefs.devices:
                        d.use = True
                    scene.cycles.device = "GPU"
                    device_selected = f"GPU ({compute_type})"
                    break
            except Exception:
                continue
        if device_selected == "CPU":
            scene.cycles.device = "CPU"
    except Exception:
        scene.cycles.device = "CPU"

    # OIDN denoising
    try:
        scene.cycles.use_denoising = True
        scene.cycles.denoiser = "OPENIMAGEDENOISE"
        scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    except Exception:
        pass

    scene.render.resolution_x = int(res_x)
    scene.render.resolution_y = int(res_y)
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"

    # AgX Color Management
    try:
        scene.view_settings.view_transform = "AgX"
        try:
            scene.view_settings.look = "AgX - Punchy"
        except Exception:
            try:
                scene.view_settings.look = "AgX - Medium High Contrast"
            except Exception:
                scene.view_settings.look = "None"
    except Exception:
        scene.view_settings.view_transform = "Filmic"
        scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    print(f"[Cycles] Device={device_selected}, Samples={samples}, Res={res_x}x{res_y}, "
          f"View={scene.view_settings.view_transform}/{scene.view_settings.look}")


def ensure_collection(name, parent=None):
    if name in bpy.data.collections:
        col = bpy.data.collections[name]
    else:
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


# =============================================================================
# PROCEDURAL NUMPY TEXTURES (DISK -> RELOAD -> COLORSPACE -> PACK + STATS)
# =============================================================================

def _value_noise_2d(h, w, grid_h, grid_w, seed=0):
    rng = np.random.default_rng(seed)
    grid = rng.random((grid_h + 1, grid_w + 1), dtype=np.float32)
    grid[-1, :] = grid[0, :]
    grid[:, -1] = grid[:, 0]

    ys = np.linspace(0, grid_h, h, endpoint=False, dtype=np.float32)
    xs = np.linspace(0, grid_w, w, endpoint=False, dtype=np.float32)
    yi = np.floor(ys).astype(np.int32)
    xi = np.floor(xs).astype(np.int32)
    yf = ys - yi
    xf = xs - xi
    # Smoothstep
    yf = yf * yf * (3.0 - 2.0 * yf)
    xf = xf * xf * (3.0 - 2.0 * xf)

    v00 = grid[yi[:, None], xi[None, :]]
    v10 = grid[yi[:, None], (xi + 1)[None, :]]
    v01 = grid[(yi + 1)[:, None], xi[None, :]]
    v11 = grid[(yi + 1)[:, None], (xi + 1)[None, :]]

    top = v00 * (1.0 - xf[None, :]) + v10 * xf[None, :]
    bot = v01 * (1.0 - xf[None, :]) + v11 * xf[None, :]
    return top * (1.0 - yf[:, None]) + bot * yf[:, None]


def _fbm_2d(h, w, octaves=4, base_grid=8, seed=0):
    acc = np.zeros((h, w), dtype=np.float32)
    amp = 0.5
    norm = 0.0
    for i in range(octaves):
        g = base_grid * (2 ** i)
        acc += amp * _value_noise_2d(h, w, g, g, seed=seed + i * 31)
        norm += amp
        amp *= 0.5
    return acc / max(norm, 1e-6)


def create_and_pack_texture(name, arr_rgba, tex_dir, colorspace="sRGB"):
    """
    Blender 5.0.1 safe numpy texture pipeline:
    write PNG -> remove memory image -> reload via load() -> set colorspace -> pack() -> verify stats.
    """
    os.makedirs(tex_dir, exist_ok=True)
    arr = np.clip(arr_rgba.astype(np.float32), 0.0, 1.0)
    h, w, c = arr.shape
    if c != 4:
        raise ValueError(f"Expected RGBA array for {name}, got shape {arr.shape}")

    tmp_img = bpy.data.images.new(f"__tmp_{name}", width=w, height=h, alpha=True)
    tmp_img.pixels.foreach_set(arr.ravel())
    png_path = os.path.abspath(os.path.join(tex_dir, f"{name}.png"))
    tmp_img.filepath_raw = png_path
    tmp_img.file_format = "PNG"
    tmp_img.save()
    bpy.data.images.remove(tmp_img)

    loaded = bpy.data.images.load(png_path, check_existing=False)
    loaded.name = name
    loaded.colorspace_settings.name = colorspace
    loaded.pack()

    # Read back pixels to verify non-zero packed texture
    px = np.empty(h * w * 4, dtype=np.float32)
    loaded.pixels.foreach_get(px)
    px = px.reshape((h, w, 4))

    stats = {}
    for idx, ch in enumerate(("R", "G", "B", "A")):
        ch_data = px[:, :, idx]
        stats[ch] = {
            "min": round(float(ch_data.min()), 4),
            "mean": round(float(ch_data.mean()), 4),
            "max": round(float(ch_data.max()), 4),
        }
    TEXTURE_STATS[name] = {
        "resolution": [w, h],
        "colorspace": colorspace,
        "channels": stats,
    }
    print(
        f"[Texture] {name} ({w}x{h}, {colorspace}) | "
        f"R:{stats['R']['min']:.3f}/{stats['R']['mean']:.3f}/{stats['R']['max']:.3f} "
        f"G:{stats['G']['min']:.3f}/{stats['G']['mean']:.3f}/{stats['G']['max']:.3f} "
        f"B:{stats['B']['min']:.3f}/{stats['B']['mean']:.3f}/{stats['B']['max']:.3f} "
        f"A:{stats['A']['min']:.3f}/{stats['A']['mean']:.3f}/{stats['A']['max']:.3f}"
    )
    return loaded


def build_all_textures(out_dir):
    tex_dir = os.path.join(out_dir, "textures")
    textures = {}

    # 1. Times Square Billboard A: Vibrant Neon Magenta/Cyan Concentric Rings & Diagonal Light Beams
    w, h = 512, 512
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u = xx / w
    v = yy / h
    cx, cy = u - 0.5, v - 0.5
    rad = np.sqrt(cx * cx + cy * cy)
    ang = np.arctan2(cy, cx)

    bg_r = 0.06 + 0.14 * (1.0 - v)
    bg_g = 0.03 + 0.08 * u
    bg_b = 0.18 + 0.28 * (1.0 - rad)

    rings = np.clip(np.sin(rad * 48.0) * 0.5 + 0.5, 0.0, 1.0) ** 4
    diag_beam = np.exp(-((u * 0.85 - v * 0.72 + 0.08) ** 2) / 0.008)
    diag_beam2 = np.exp(-((u * 0.85 + v * 0.65 - 0.82) ** 2) / 0.005)
    grid_h = (np.abs(np.sin(v * math.pi * 16.0)) > 0.96).astype(np.float32)
    grid_v = (np.abs(np.sin(u * math.pi * 16.0)) > 0.96).astype(np.float32)
    sunburst = np.clip(np.cos(ang * 12.0), 0.0, 1.0) ** 3 * np.exp(-rad * 2.5)
    led_mask = 0.86 + 0.14 * (np.sin(xx * 1.57) * np.sin(yy * 1.57))

    r = (bg_r + 0.95 * diag_beam + 0.85 * rings * (0.4 + 0.6 * u) + 0.7 * sunburst + 0.25 * grid_h) * led_mask
    g = (bg_g + 0.18 * diag_beam + 0.92 * diag_beam2 + 0.65 * rings * (1.0 - u) + 0.25 * grid_v) * led_mask
    b = (bg_b + 0.75 * diag_beam + 0.98 * diag_beam2 + 0.95 * rings + 0.35 * (grid_h + grid_v)) * led_mask
    # Crisp dark outer frame border
    border = ((u < 0.025) | (u > 0.975) | (v < 0.025) | (v > 0.975)).astype(np.float32)
    r = r * (1.0 - 0.85 * border)
    g = g * (1.0 - 0.85 * border)
    b = b * (1.0 - 0.85 * border)
    arr_a = np.stack([r, g, b, np.ones_like(r)], axis=-1)
    textures["ts_billboard_neon_a"] = create_and_pack_texture("ts_billboard_neon_a", arr_a, tex_dir, "sRGB")

    # 2. Times Square Billboard B: Electric Gold / Royal Cobalt Geometric Prism & Equalizer Bars
    bar_idx = np.floor(u * 20.0)
    bar_h = 0.22 + 0.58 * (0.5 + 0.5 * np.sin(bar_idx * 1.37 + 0.6))
    in_bar = ((v < bar_h) & ((u * 20.0 - bar_idx) > 0.15) & ((u * 20.0 - bar_idx) < 0.85)).astype(np.float32)
    stripe_diag = (np.sin((u * 10.0 + v * 6.0) * math.pi) > 0.55).astype(np.float32)
    halo = np.exp(-(((u - 0.5) ** 2 + (v - 0.62) ** 2) / 0.045))

    r2 = (0.04 + 0.96 * in_bar * (0.65 + 0.35 * v) + 0.98 * halo + 0.18 * stripe_diag) * led_mask
    g2 = (0.10 + 0.68 * in_bar * (0.3 + 0.7 * u) + 0.78 * halo + 0.45 * stripe_diag) * led_mask
    b2 = (0.36 + 0.20 * in_bar + 0.30 * halo + 0.92 * stripe_diag) * led_mask
    r2 = r2 * (1.0 - 0.85 * border)
    g2 = g2 * (1.0 - 0.85 * border)
    b2 = b2 * (1.0 - 0.85 * border)
    arr_b = np.stack([r2, g2, b2, np.ones_like(r2)], axis=-1)
    textures["ts_billboard_neon_b"] = create_and_pack_texture("ts_billboard_neon_b", arr_b, tex_dir, "sRGB")

    # 3. Times Square Billboard C: Emerald / Coral / Violet Geometric City Wave & Diamond Matrix
    diamond = np.abs(np.sin((u + v) * math.pi * 8.0) * np.sin((u - v) * math.pi * 8.0))
    wave1 = np.exp(-((v - (0.35 + 0.18 * np.sin(u * math.pi * 4.0))) ** 2) / 0.004)
    wave2 = np.exp(-((v - (0.65 + 0.14 * np.cos(u * math.pi * 6.0))) ** 2) / 0.004)
    r3 = (0.06 + 0.98 * wave1 + 0.22 * wave2 + 0.45 * (diamond ** 3)) * led_mask
    g3 = (0.12 + 0.34 * wave1 + 0.95 * wave2 + 0.78 * (diamond ** 2) * (1.0 - v)) * led_mask
    b3 = (0.22 + 0.42 * wave1 + 0.78 * wave2 + 0.85 * (diamond ** 2) * v) * led_mask
    r3 = r3 * (1.0 - 0.85 * border)
    g3 = g3 * (1.0 - 0.85 * border)
    b3 = b3 * (1.0 - 0.85 * border)
    arr_c = np.stack([r3, g3, b3, np.ones_like(r3)], axis=-1)
    textures["ts_billboard_neon_c"] = create_and_pack_texture("ts_billboard_neon_c", arr_c, tex_dir, "sRGB")

    # 4. Wet Asphalt Puddle Roughness Map (Non-Color)
    fbm_puddle = _fbm_2d(h, w, octaves=5, base_grid=6, seed=101)
    micro = _value_noise_2d(h, w, 64, 64, seed=202)
    # Puddles where fbm < 0.46 have low roughness ~0.04; damp asphalt ~0.48-0.66
    t_puddle = np.clip((fbm_puddle - 0.40) / 0.16, 0.0, 1.0)
    t_puddle = t_puddle * t_puddle * (3.0 - 2.0 * t_puddle)
    rough = 0.035 * (1.0 - t_puddle) + (0.46 + 0.22 * micro) * t_puddle
    arr_r = np.stack([rough, rough, rough, np.ones_like(rough)], axis=-1)
    textures["ts_wet_asphalt_rough"] = create_and_pack_texture("ts_wet_asphalt_rough", arr_r, tex_dir, "Non-Color")

    # 5. Statue of Liberty Verdigris Oxidized Copper Patina (#4F9A8A base)
    streak = _value_noise_2d(h, w, 6, 48, seed=303) * 0.55 + _fbm_2d(h, w, octaves=4, base_grid=8, seed=304) * 0.45
    crevice = _fbm_2d(h, w, octaves=3, base_grid=12, seed=305)
    # Target base #4F9A8A = (0.310, 0.604, 0.541)
    vr = np.clip(0.24 + 0.14 * streak - 0.06 * (1.0 - crevice), 0.12, 0.48)
    vg = np.clip(0.50 + 0.20 * streak - 0.09 * (1.0 - crevice), 0.30, 0.78)
    vb = np.clip(0.45 + 0.18 * streak - 0.08 * (1.0 - crevice), 0.28, 0.72)
    arr_v = np.stack([vr, vg, vb, np.ones_like(vr)], axis=-1)
    textures["liberty_verdigris"] = create_and_pack_texture("liberty_verdigris", arr_v, tex_dir, "sRGB")

    # 6. Limestone & Gothic Ashlar Masonry Texture
    stone_n = _fbm_2d(h, w, octaves=4, base_grid=10, seed=404)
    row_f = (v * 16.0) % 1.0
    row_i = np.floor(v * 16.0)
    col_f = ((u * 8.0) + 0.5 * (row_i % 2.0)) % 1.0
    mortar = ((row_f < 0.045) | (col_f < 0.025)).astype(np.float32)
    block_var = _value_noise_2d(h, w, 16, 8, seed=405)
    base_l = (0.68 + 0.14 * stone_n + 0.08 * (block_var - 0.5)) * (1.0 - 0.26 * mortar)
    lr = np.clip(base_l * 1.02, 0.25, 0.92)
    lg = np.clip(base_l * 0.97, 0.24, 0.89)
    lb = np.clip(base_l * 0.88, 0.22, 0.82)
    arr_l = np.stack([lr, lg, lb, np.ones_like(lr)], axis=-1)
    textures["limestone_masonry"] = create_and_pack_texture("limestone_masonry", arr_l, tex_dir, "sRGB")

    return textures


# =============================================================================
# MATERIAL LIBRARY (PBR + CYCLES LIGHTPATH GLASS + GLTF COMPAT)
# =============================================================================

def set_bsdf_input(bsdf, name, value):
    if name in bsdf.inputs:
        bsdf.inputs[name].default_value = value


def make_pbr_material(
    name,
    color=(0.7, 0.7, 0.7, 1.0),
    metallic=0.0,
    roughness=0.5,
    coat=0.0,
    emission=None,
    emission_strength=0.0,
    image=None,
    roughness_image=None,
    uv_scale=(1.0, 1.0),
):
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (500, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (180, 0)

    set_bsdf_input(bsdf, "Base Color", color)
    set_bsdf_input(bsdf, "Metallic", metallic)
    set_bsdf_input(bsdf, "Roughness", roughness)
    set_bsdf_input(bsdf, "Coat Weight", coat)
    if emission is not None and emission_strength > 0.0:
        set_bsdf_input(bsdf, "Emission Color", emission)
        set_bsdf_input(bsdf, "Emission Strength", emission_strength)

    tc = None
    mp = None
    if image is not None or roughness_image is not None:
        tc = nt.nodes.new("ShaderNodeTexCoord")
        tc.location = (-600, 0)
        mp = nt.nodes.new("ShaderNodeMapping")
        mp.location = (-400, 0)
        mp.inputs["Scale"].default_value = (uv_scale[0], uv_scale[1], 1.0)
        nt.links.new(tc.outputs["UV"], mp.inputs["Vector"])

    if image is not None:
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.location = (-140, 140)
        tex.image = image
        nt.links.new(mp.outputs["Vector"], tex.inputs["Vector"])
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
        if emission_strength > 0.0 and "Emission Color" in bsdf.inputs:
            nt.links.new(tex.outputs["Color"], bsdf.inputs["Emission Color"])

    if roughness_image is not None:
        rtex = nt.nodes.new("ShaderNodeTexImage")
        rtex.location = (-140, -160)
        rtex.image = roughness_image
        nt.links.new(mp.outputs["Vector"], rtex.inputs["Vector"])
        nt.links.new(rtex.outputs["Color"], bsdf.inputs["Roughness"])

    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def make_architectural_glass_material(
    name,
    color=(0.35, 0.62, 0.78, 1.0),
    roughness=0.06,
    metallic=0.08,
    transmission=0.65,
    alpha=0.58,
    coat=0.45,
    emission=None,
    emission_strength=0.0,
):
    """
    Architectural glass using ShaderNodeLightPath["Is Shadow Ray"] mixed with
    ShaderNodeBsdfTransparent so interior glow reads cleanly in Cycles.
    Registers into GLASS_MATERIAL_REFS so glTF export can cleanly bind Principled BSDF.
    """
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (600, 0)

    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (60, 120)
    set_bsdf_input(bsdf, "Base Color", color)
    set_bsdf_input(bsdf, "Metallic", metallic)
    set_bsdf_input(bsdf, "Roughness", roughness)
    set_bsdf_input(bsdf, "IOR", 1.52)
    set_bsdf_input(bsdf, "Transmission Weight", transmission)
    set_bsdf_input(bsdf, "Alpha", alpha)
    set_bsdf_input(bsdf, "Coat Weight", coat)
    if emission is not None and emission_strength > 0.0:
        set_bsdf_input(bsdf, "Emission Color", emission)
        set_bsdf_input(bsdf, "Emission Strength", emission_strength)

    trans = nt.nodes.new("ShaderNodeBsdfTransparent")
    trans.location = (60, -200)
    trans.inputs["Color"].default_value = (
        min(1.0, color[0] * 0.45 + 0.55),
        min(1.0, color[1] * 0.45 + 0.55),
        min(1.0, color[2] * 0.45 + 0.55),
        1.0,
    )

    lp = nt.nodes.new("ShaderNodeLightPath")
    lp.location = (60, 340)

    mix = nt.nodes.new("ShaderNodeMixShader")
    mix.location = (360, 40)

    nt.links.new(lp.outputs["Is Shadow Ray"], mix.inputs["Fac"])
    nt.links.new(bsdf.outputs["BSDF"], mix.inputs[1])
    nt.links.new(trans.outputs["BSDF"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])

    GLASS_MATERIAL_REFS.append((mat, bsdf, mix, out))
    return mat


def set_glass_export_mode(for_gltf=False):
    """Toggle architectural glass between Cycles LightPath shadow bypass and direct Principled glTF."""
    for mat, bsdf, mix, out in GLASS_MATERIAL_REFS:
        nt = mat.node_tree
        for link in list(out.inputs["Surface"].links):
            nt.links.remove(link)
        if for_gltf:
            nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
        else:
            nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])


def build_materials(textures):
    m = {}
    # Times Square
    m["wet_asphalt"] = make_pbr_material(
        "Mat_WetAsphalt",
        color=(0.045, 0.048, 0.055, 1.0),
        metallic=0.0,
        roughness=0.25,
        coat=0.35,
        roughness_image=textures["ts_wet_asphalt_rough"],
        uv_scale=(3.0, 4.0),
    )
    m["curb_granite"] = make_pbr_material("Mat_CurbGranite", (0.28, 0.28, 0.30, 1.0), 0.0, 0.68)
    m["dark_steel"] = make_pbr_material("Mat_DarkSteel", (0.11, 0.12, 0.14, 1.0), 0.85, 0.34)
    m["brushed_steel"] = make_pbr_material("Mat_BrushedSteel", (0.72, 0.75, 0.79, 1.0), 0.92, 0.24)
    m["ts_masonry"] = make_pbr_material(
        "Mat_TS_Masonry",
        color=(0.42, 0.39, 0.36, 1.0),
        metallic=0.0,
        roughness=0.72,
        image=textures["limestone_masonry"],
        uv_scale=(2.0, 4.0),
    )
    m["ts_led_a"] = make_pbr_material(
        "Mat_TS_LED_A",
        color=(1.0, 1.0, 1.0, 1.0),
        metallic=0.05,
        roughness=0.18,
        emission=(1.0, 1.0, 1.0, 1.0),
        emission_strength=4.5,
        image=textures["ts_billboard_neon_a"],
    )
    m["ts_led_b"] = make_pbr_material(
        "Mat_TS_LED_B",
        color=(1.0, 1.0, 1.0, 1.0),
        metallic=0.05,
        roughness=0.18,
        emission=(1.0, 1.0, 1.0, 1.0),
        emission_strength=4.2,
        image=textures["ts_billboard_neon_b"],
    )
    m["ts_led_c"] = make_pbr_material(
        "Mat_TS_LED_C",
        color=(1.0, 1.0, 1.0, 1.0),
        metallic=0.05,
        roughness=0.18,
        emission=(1.0, 1.0, 1.0, 1.0),
        emission_strength=4.0,
        image=textures["ts_billboard_neon_c"],
    )
    m["tkts_ruby_glass"] = make_architectural_glass_material(
        "Mat_TKTS_RubyGlass",
        color=(0.86, 0.05, 0.09, 1.0),
        roughness=0.09,
        metallic=0.05,
        transmission=0.68,
        alpha=0.78,
        coat=0.7,
        emission=(0.95, 0.06, 0.08, 1.0),
        emission_strength=2.2,
    )
    m["tkts_core_glow"] = make_pbr_material(
        "Mat_TKTS_CoreGlow",
        color=(1.0, 0.14, 0.12, 1.0),
        roughness=0.3,
        emission=(1.0, 0.10, 0.10, 1.0),
        emission_strength=6.5,
    )
    m["nye_ball_glow"] = make_pbr_material(
        "Mat_NYEBallGlow",
        color=(1.0, 0.96, 0.88, 1.0),
        roughness=0.15,
        emission=(1.0, 0.92, 0.78, 1.0),
        emission_strength=10.0,
    )
    m["warm_window_glow"] = make_pbr_material(
        "Mat_WarmWindowGlow",
        color=(1.0, 0.82, 0.52, 1.0),
        roughness=0.22,
        emission=(1.0, 0.76, 0.42, 1.0),
        emission_strength=3.2,
    )
    m["cool_window_glow"] = make_pbr_material(
        "Mat_CoolWindowGlow",
        color=(0.68, 0.86, 1.0, 1.0),
        roughness=0.18,
        emission=(0.55, 0.78, 1.0, 1.0),
        emission_strength=2.0,
    )

    # Statue of Liberty
    m["fort_wood_stone"] = make_pbr_material(
        "Mat_FortWoodStone",
        color=(0.52, 0.48, 0.43, 1.0),
        metallic=0.0,
        roughness=0.78,
        image=textures["limestone_masonry"],
        uv_scale=(6.0, 2.0),
    )
    m["pedestal_granite"] = make_pbr_material(
        "Mat_PedestalGranite",
        color=(0.68, 0.64, 0.58, 1.0),
        metallic=0.0,
        roughness=0.66,
        image=textures["limestone_masonry"],
        uv_scale=(4.0, 4.0),
    )
    m["pedestal_recess"] = make_pbr_material("Mat_PedestalRecess", (0.24, 0.22, 0.20, 1.0), 0.0, 0.82)
    m["verdigris_copper"] = make_pbr_material(
        "Mat_VerdigrisCopper",
        color=(0.310, 0.604, 0.541, 1.0),
        metallic=0.35,
        roughness=0.48,
        image=textures["liberty_verdigris"],
        uv_scale=(2.0, 3.0),
    )
    m["torch_gold"] = make_pbr_material("Mat_TorchGold", (0.94, 0.72, 0.24, 1.0), 0.92, 0.22)
    m["torch_flame"] = make_pbr_material(
        "Mat_TorchFlame",
        color=(1.0, 0.71, 0.25, 1.0),
        metallic=0.15,
        roughness=0.18,
        emission=(1.0, 0.706, 0.251, 1.0),  # #FFB440
        emission_strength=14.0,
    )

    # Empire State
    m["esb_limestone"] = make_pbr_material(
        "Mat_ESB_Limestone",
        color=(0.76, 0.72, 0.65, 1.0),
        metallic=0.0,
        roughness=0.62,
        image=textures["limestone_masonry"],
        uv_scale=(4.0, 8.0),
    )
    m["esb_bronze"] = make_pbr_material("Mat_ESB_Bronze", (0.16, 0.13, 0.10, 1.0), 0.78, 0.36)
    m["esb_glass"] = make_architectural_glass_material(
        "Mat_ESB_Glass",
        color=(0.18, 0.24, 0.32, 1.0),
        roughness=0.08,
        metallic=0.15,
        transmission=0.45,
        alpha=0.72,
        coat=0.5,
    )
    m["spire_beacon"] = make_pbr_material(
        "Mat_SpireBeacon",
        color=(1.0, 0.92, 0.75, 1.0),
        roughness=0.15,
        emission=(1.0, 0.88, 0.65, 1.0),
        emission_strength=12.0,
    )

    # One WTC
    m["wtc_podium_granite"] = make_pbr_material("Mat_WTC_Granite", (0.18, 0.20, 0.23, 1.0), 0.12, 0.42)
    m["wtc_glass"] = make_architectural_glass_material(
        "Mat_WTC_Glass",
        color=(0.24, 0.56, 0.76, 1.0),
        roughness=0.04,
        metallic=0.22,
        transmission=0.58,
        alpha=0.66,
        coat=0.85,
    )
    m["wtc_mullion"] = make_pbr_material("Mat_WTC_Mullion", (0.76, 0.80, 0.85, 1.0), 0.92, 0.22)
    m["wtc_ring_glow"] = make_pbr_material(
        "Mat_WTC_RingGlow",
        color=(0.68, 0.92, 1.0, 1.0),
        roughness=0.15,
        emission=(0.55, 0.88, 1.0, 1.0),
        emission_strength=9.0,
    )
    m["wtc_spire_white"] = make_pbr_material("Mat_WTC_SpireWhite", (0.86, 0.88, 0.90, 1.0), 0.45, 0.28)

    # Chrysler
    m["chrysler_brick"] = make_pbr_material(
        "Mat_ChryslerBrick",
        color=(0.82, 0.80, 0.76, 1.0),
        metallic=0.0,
        roughness=0.58,
        image=textures["limestone_masonry"],
        uv_scale=(3.0, 6.0),
    )
    m["chrysler_dark_brick"] = make_pbr_material("Mat_ChryslerDarkBrick", (0.28, 0.28, 0.30, 1.0), 0.05, 0.62)
    m["chrysler_steel"] = make_pbr_material("Mat_ChryslerSteel", (0.80, 0.83, 0.86, 1.0), 0.94, 0.20, coat=0.35)
    m["chrysler_crown_glow"] = make_pbr_material(
        "Mat_ChryslerCrownGlow",
        color=(1.0, 0.90, 0.66, 1.0),
        roughness=0.14,
        emission=(1.0, 0.86, 0.56, 1.0),
        emission_strength=7.5,
    )

    # Brooklyn Bridge
    m["bridge_limestone"] = make_pbr_material(
        "Mat_BridgeLimestone",
        color=(0.56, 0.52, 0.47, 1.0),
        metallic=0.0,
        roughness=0.74,
        image=textures["limestone_masonry"],
        uv_scale=(4.0, 5.0),
    )
    m["bridge_steel"] = make_pbr_material("Mat_BridgeSteel", (0.26, 0.24, 0.22, 1.0), 0.78, 0.42)
    m["bridge_cable"] = make_pbr_material("Mat_BridgeCable", (0.62, 0.64, 0.67, 1.0), 0.88, 0.30)
    m["bridge_timber"] = make_pbr_material("Mat_BridgeTimber", (0.42, 0.28, 0.16, 1.0), 0.0, 0.72)
    m["bridge_road"] = make_pbr_material("Mat_BridgeRoad", (0.12, 0.12, 0.13, 1.0), 0.0, 0.65)
    m["lamp_globe"] = make_pbr_material(
        "Mat_LampGlobe",
        color=(1.0, 0.88, 0.62, 1.0),
        roughness=0.15,
        emission=(1.0, 0.82, 0.48, 1.0),
        emission_strength=9.0,
    )

    # Shot-only backdrop materials (never exported)
    m["harbor_water"] = make_pbr_material("Mat_HarborWater", (0.03, 0.07, 0.11, 1.0), 0.05, 0.09, coat=0.6)
    m["plinth_dark"] = make_pbr_material("Mat_PlinthDark", (0.05, 0.055, 0.065, 1.0), 0.15, 0.22, coat=0.35)
    return m


# =============================================================================
# BMESH GEOMETRY PRIMITIVES & UV HELPERS
# =============================================================================

def _ensure_uv_layer(bm):
    uv_layer = bm.loops.layers.uv.active
    if uv_layer is None:
        uv_layer = bm.loops.layers.uv.new("UVMap")
    return uv_layer


def apply_box_uv(bm, scale=0.12):
    uv_layer = _ensure_uv_layer(bm)
    for f in bm.faces:
        n = f.normal
        ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
        for loop in f.loops:
            co = loop.vert.co
            if az >= ax and az >= ay:
                loop[uv_layer].uv = (co.x * scale, co.y * scale)
            elif ax >= ay:
                loop[uv_layer].uv = (co.y * scale, co.z * scale)
            else:
                loop[uv_layer].uv = (co.x * scale, co.z * scale)


def finalize_bmesh_object(bm, name, col, parent=None, materials=None, smooth=False, box_uv_scale=0.12):
    if box_uv_scale is not None:
        apply_box_uv(bm, scale=box_uv_scale)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    if smooth:
        for f in bm.faces:
            f.smooth = True

    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new(name, mesh)
    link_to_collection(obj, col)
    if parent is not None:
        obj.parent = parent
    if materials:
        for mat in materials:
            mesh.materials.append(mat)
    return obj


def bm_add_box(bm, center, size, mat_index=0, rot_euler=None):
    """Add an axis-aligned or rotated box centered at `center` with `(sx, sy, sz)` dimensions."""
    sx, sy, sz = size
    mat = Matrix.Translation(Vector(center))
    if rot_euler is not None:
        mat = mat @ Euler(rot_euler, "XYZ").to_matrix().to_4x4()
    mat = mat @ Matrix.Diagonal((sx, sy, sz, 1.0))
    res = bmesh.ops.create_cube(bm, size=1.0, matrix=mat)
    verts = set(res["verts"])
    for f in bm.faces:
        if all(v in verts for v in f.verts):
            f.material_index = mat_index
    return res["verts"]


def bm_add_cylinder(bm, p0, p1, r0, r1=None, segments=12, mat_index=0, cap_ends=True):
    """Add a tapered cylinder/cone between 3D points p0 and p1 using bmesh.ops.create_cone(radius1=, radius2=)."""
    if r1 is None:
        r1 = r0
    v0 = Vector(p0)
    v1 = Vector(p1)
    dv = v1 - v0
    length = dv.length
    if length < 1e-5:
        return []
    mid = (v0 + v1) * 0.5
    z_axis = Vector((0.0, 0.0, 1.0))
    rot = z_axis.rotation_difference(dv.normalized()).to_matrix().to_4x4()
    mat = Matrix.Translation(mid) @ rot
    res = bmesh.ops.create_cone(
        bm,
        cap_ends=cap_ends,
        cap_tris=False,
        segments=segments,
        radius1=r0,
        radius2=r1,
        depth=length,
        matrix=mat,
    )
    verts = set(res["verts"])
    for f in bm.faces:
        if all(v in verts for v in f.verts):
            f.material_index = mat_index
    return res["verts"]


def bm_add_tube_along_points(bm, pts, radius, segments=6, mat_index=0):
    """Sweep a smooth tube along a polyline of 3D Vector points."""
    if len(pts) < 2:
        return
    rings = []
    for i, p in enumerate(pts):
        if i == 0:
            tangent = (pts[1] - pts[0]).normalized()
        elif i == len(pts) - 1:
            tangent = (pts[-1] - pts[-2]).normalized()
        else:
            tangent = (pts[i + 1] - pts[i - 1]).normalized()
        up = Vector((0.0, 0.0, 1.0))
        if abs(tangent.dot(up)) > 0.96:
            up = Vector((1.0, 0.0, 0.0))
        side = tangent.cross(up).normalized()
        binorm = side.cross(tangent).normalized()

        ring = []
        for s in range(segments):
            a = 2.0 * math.pi * s / segments
            offset = (side * math.cos(a) + binorm * math.sin(a)) * radius
            ring.append(bm.verts.new(p + offset))
        rings.append(ring)

    for i in range(len(rings) - 1):
        r0 = rings[i]
        r1 = rings[i + 1]
        for s in range(segments):
            sn = (s + 1) % segments
            try:
                f = bm.faces.new((r0[s], r0[sn], r1[sn], r1[s]))
                f.material_index = mat_index
                f.smooth = True
            except ValueError:
                pass


def bm_add_tapered_quad_prism(bm, xy_bot, xy_top, z0, z1, mat_index=0, cap_bot=True, cap_top=True):
    """Extrude an arbitrary 2D polygon from z0 (xy_bot) to z1 (xy_top)."""
    n = len(xy_bot)
    vb = [bm.verts.new((x, y, z0)) for (x, y) in xy_bot]
    vt = [bm.verts.new((x, y, z1)) for (x, y) in xy_top]
    for i in range(n):
        j = (i + 1) % n
        f = bm.faces.new((vb[i], vb[j], vt[j], vt[i]))
        f.material_index = mat_index
    if cap_bot:
        fb = bm.faces.new(list(reversed(vb)))
        fb.material_index = mat_index
    if cap_top:
        ft = bm.faces.new(vt)
        ft.material_index = mat_index
    return vb, vt


def bm_add_curved_led_panel(bm, center_xy, radius, ang_start, ang_end, z0, z1, segs_u=18, mat_index=0, thickness=0.35, bezel_mat=1):
    """Build a curved panoramic LED screen with clean 0..1 UV mapping on the front face + dark steel backing."""
    uv_layer = _ensure_uv_layer(bm)
    cx, cy = center_xy
    front_b, front_t = [], []
    back_b, back_t = [], []
    r_back = max(0.2, radius - thickness)

    for i in range(segs_u + 1):
        t = i / segs_u
        a = ang_start + (ang_end - ang_start) * t
        ca, sa = math.cos(a), math.sin(a)
        front_b.append(bm.verts.new((cx + radius * ca, cy + radius * sa, z0)))
        front_t.append(bm.verts.new((cx + radius * ca, cy + radius * sa, z1)))
        back_b.append(bm.verts.new((cx + r_back * ca, cy + r_back * sa, z0)))
        back_t.append(bm.verts.new((cx + r_back * ca, cy + r_back * sa, z1)))

    for i in range(segs_u):
        u0 = i / segs_u
        u1 = (i + 1) / segs_u
        # Front glowing LED face
        f = bm.faces.new((front_b[i], front_b[i + 1], front_t[i + 1], front_t[i]))
        f.material_index = mat_index
        f.smooth = True
        uvs = [(u0, 0.0), (u1, 0.0), (u1, 1.0), (u0, 1.0)]
        for loop, uv in zip(f.loops, uvs):
            loop[uv_layer].uv = uv

        # Back housing
        fb = bm.faces.new((back_b[i + 1], back_b[i], back_t[i], back_t[i + 1]))
        fb.material_index = bezel_mat
        # Top & bottom bezels
        ft = bm.faces.new((front_t[i], front_t[i + 1], back_t[i + 1], back_t[i]))
        ft.material_index = bezel_mat
        fd = bm.faces.new((back_b[i], back_b[i + 1], front_b[i + 1], front_b[i]))
        fd.material_index = bezel_mat

    # Side endcaps
    f_left = bm.faces.new((back_b[0], front_b[0], front_t[0], back_t[0]))
    f_left.material_index = bezel_mat
    f_right = bm.faces.new((front_b[-1], back_b[-1], back_t[-1], front_t[-1]))
    f_right.material_index = bezel_mat


def catmull_rom(p0, p1, p2, p3, t):
    """Standard uniform Catmull-Rom spline interpolation."""
    t2 = t * t
    t3 = t2 * t
    return 0.5 * (
        (2.0 * p1)
        + (-p0 + p2) * t
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
    )


def eval_catmull_rom_chain(points, t):
    """Evaluate a piecewise Catmull-Rom spline across control points for t in [0, 1]."""
    n = len(points)
    if n == 1:
        return points[0]
    u = max(0.0, min(1.0, t)) * (n - 1)
    i = min(int(math.floor(u)), n - 2)
    lt = u - i
    p0 = points[max(0, i - 1)]
    p1 = points[i]
    p2 = points[i + 1]
    p3 = points[min(n - 1, i + 2)]
    return catmull_rom(p0, p1, p2, p3, lt)


def create_root_empty(name, col):
    empty = bpy.data.objects.new(name, None)
    empty.empty_display_type = "PLAIN_AXES"
    empty.empty_display_size = 2.0
    empty.location = (0.0, 0.0, GROUND_Z)
    link_to_collection(empty, col)
    return empty


# =============================================================================
# LANDMARK 1: TIMES SQUARE HERO (One Times Square + TKTS Red Steps + Curved LEDs)
# =============================================================================

def build_times_square(mats):
    col = ensure_collection("LM_TimesSquare")
    root = create_root_empty("ROOT_TimesSquare", col)

    # 1. Wet Asphalt Bowtie Plaza Slab & Beveled Curbs (min_z = 0.0)
    bm_plaza = bmesh.new()
    bm_add_box(bm_plaza, (0.0, 6.0, 0.06), (44.0, 56.0, 0.12), mat_index=0)
    # Raised pedestrian island around TKTS & One Times Square
    bm_add_box(bm_plaza, (0.0, 19.5, 0.16), (17.5, 20.5, 0.12), mat_index=1)
    bm_add_box(bm_plaza, (0.0, 0.0, 0.16), (17.6, 17.6, 0.12), mat_index=1)
    # East & West sidewalk aprons
    bm_add_box(bm_plaza, (-19.0, 12.0, 0.16), (6.0, 44.0, 0.12), mat_index=1)
    bm_add_box(bm_plaza, (19.0, 12.0, 0.16), (6.0, 44.0, 0.12), mat_index=1)
    finalize_bmesh_object(
        bm_plaza, "TS_WetPlaza", col, root,
        [mats["wet_asphalt"], mats["curb_granite"]],
        box_uv_scale=0.05,
    )

    # 2. One Times Square Tapered Trapezoidal Tower + Stepped Crown + Flagpole + NYE Ball
    bm_tower = bmesh.new()
    # Tapered wedge plan: narrow north nose at Y=+7.4, wider south base at Y=-7.4
    def wedge_poly(scale_x, scale_y, y_shift=0.0):
        return [
            (-7.6 * scale_x, -7.4 * scale_y + y_shift),
            (7.6 * scale_x, -7.4 * scale_y + y_shift),
            (3.1 * scale_x, 7.4 * scale_y + y_shift),
            (-3.1 * scale_x, 7.4 * scale_y + y_shift),
        ]

    # Podium (Z = 0.22 .. 13.0)
    bm_add_tapered_quad_prism(bm_tower, wedge_poly(1.0, 1.0), wedge_poly(0.96, 0.98), 0.22, 13.0, mat_index=0)
    # Storefront glowing display bay on front wedge
    bm_add_tapered_quad_prism(bm_tower, wedge_poly(0.84, 1.03), wedge_poly(0.84, 1.03), 0.5, 5.2, mat_index=3)
    # Main tapered shaft (Z = 13.0 .. 52.0)
    bm_add_tapered_quad_prism(bm_tower, wedge_poly(0.94, 0.96), wedge_poly(0.78, 0.86), 13.0, 52.0, mat_index=0)
    # Horizontal cornice bands
    for cz in (13.0, 52.0, 61.0, 68.0):
        sc = 1.0 - (cz - 13.0) * 0.0045
        bm_add_tapered_quad_prism(bm_tower, wedge_poly(sc * 1.03, sc * 1.02), wedge_poly(sc * 1.03, sc * 1.02), cz - 0.5, cz + 0.5, mat_index=1)
    # Stepped setback crown (Z = 52 .. 68)
    bm_add_tapered_quad_prism(bm_tower, wedge_poly(0.72, 0.78), wedge_poly(0.62, 0.70), 52.0, 61.0, mat_index=0)
    bm_add_tapered_quad_prism(bm_tower, wedge_poly(0.54, 0.60), wedge_poly(0.46, 0.52), 61.0, 68.0, mat_index=0)
    # Crown glowing parapet windows
    bm_add_tapered_quad_prism(bm_tower, wedge_poly(0.56, 0.62), wedge_poly(0.56, 0.62), 62.5, 65.5, mat_index=3)
    # Penthouse mechanical box
    bm_add_box(bm_tower, (0.0, -0.5, 71.0), (5.2, 6.2, 6.0), mat_index=1)
    # Flagpole mast (Z = 74 .. 92)
    bm_add_cylinder(bm_tower, (0.0, 0.2, 74.0), (0.0, 0.2, 92.0), 0.34, 0.14, segments=10, mat_index=2)
    # Illuminated New Year's Ball (Z = 87.5, radius = 2.15 m) — inner glowing sphere + outer geodesic lattice
    res_core = bmesh.ops.create_icosphere(
        bm_tower, subdivisions=2, radius=1.85,
        matrix=Matrix.Translation((0.0, 0.2, 87.5)),
    )
    core_v = set(res_core["verts"])
    for f in bm_tower.faces:
        if all(v in core_v for v in f.verts):
            f.material_index = 4
            f.smooth = True
    # Outer metallic latitude/longitude ribs around the NYE ball
    for ring_i in range(6):
        ang = math.pi * ring_i / 6.0
        pts = []
        for s in range(17):
            th = 2.0 * math.pi * s / 16.0
            x = 2.15 * math.sin(th) * math.cos(ang)
            y = 0.2 + 2.15 * math.sin(th) * math.sin(ang)
            z = 87.5 + 2.15 * math.cos(th)
            pts.append(Vector((x, y, z)))
        bm_add_tube_along_points(bm_tower, pts, 0.065, segments=5, mat_index=2)

    # Rear steel billboard truss ribs along One Times Square sides
    for z_rib in range(10, 50, 6):
        bm_add_box(bm_tower, (0.0, 6.6, float(z_rib)), (8.8, 0.45, 0.35), mat_index=1)

    finalize_bmesh_object(
        bm_tower, "TS_OneTimesSquare", col, root,
        [mats["ts_masonry"], mats["dark_steel"], mats["brushed_steel"], mats["warm_window_glow"], mats["nye_ball_glow"]],
        box_uv_scale=0.10,
    )

    # 3. Iconic Curved Panoramic LED Wrap Screens (One Times Square + Flanking Canyon)
    bm_leds = bmesh.new()
    # 3 stacked curved screens wrapping One Times Square north nose (facing +Y toward TKTS)
    bm_add_curved_led_panel(bm_leds, (0.0, 2.2), 6.3, math.radians(32), math.radians(148), 7.5, 19.5, segs_u=18, mat_index=0, bezel_mat=3)
    bm_add_curved_led_panel(bm_leds, (0.0, 1.8), 6.1, math.radians(36), math.radians(144), 20.5, 34.5, segs_u=18, mat_index=1, bezel_mat=3)
    bm_add_curved_led_panel(bm_leds, (0.0, 1.4), 5.8, math.radians(40), math.radians(140), 35.5, 49.5, segs_u=18, mat_index=2, bezel_mat=3)
    # Top ticker ribbon band
    bm_add_curved_led_panel(bm_leds, (0.0, 2.3), 6.45, math.radians(28), math.radians(152), 5.5, 7.1, segs_u=18, mat_index=1, bezel_mat=3)

    # East Canyon Panoramic Curved LED Mega-Screen (X ~ +16, curving toward plaza center)
    bm_add_curved_led_panel(bm_leds, (24.5, 14.0), 9.6, math.radians(130), math.radians(230), 7.0, 22.0, segs_u=20, mat_index=2, bezel_mat=3)
    bm_add_curved_led_panel(bm_leds, (24.5, 14.0), 9.5, math.radians(134), math.radians(226), 23.2, 36.5, segs_u=20, mat_index=0, bezel_mat=3)

    # West Canyon Panoramic Curved LED Mega-Screen (X ~ -16, curving toward plaza center)
    bm_add_curved_led_panel(bm_leds, (-24.5, 14.0), 9.6, math.radians(-50), math.radians(50), 7.0, 22.0, segs_u=20, mat_index=1, bezel_mat=3)
    bm_add_curved_led_panel(bm_leds, (-24.5, 14.0), 9.5, math.radians(-46), math.radians(46), 23.2, 36.5, segs_u=20, mat_index=2, bezel_mat=3)

    finalize_bmesh_object(
        bm_leds, "TS_CurvedLEDScreens", col, root,
        [mats["ts_led_a"], mats["ts_led_b"], mats["ts_led_c"], mats["dark_steel"]],
        box_uv_scale=None,  # Preserve exact 0..1 curved panel UVs
    )

    # 4. TKTS Duffy Square Translucent Glowing Ruby-Red Glass Triangular Stepped Staircase (27 steps, Z=0..5.5 m)
    bm_tkts = bmesh.new()
    n_steps = 27
    y_start = 12.2
    y_end = 26.2
    z_start = 0.22
    z_end = 5.50
    w_start = 8.4
    w_end = 14.8
    step_d = (y_end - y_start) / n_steps
    step_h = (z_end - z_start) / n_steps

    for i in range(n_steps):
        t0 = i / n_steps
        t1 = (i + 1) / n_steps
        y0 = y_start + i * step_d
        y1 = y0 + step_d + 0.04
        z_top = z_start + (i + 1) * step_h
        z_bot = z_start + i * step_h
        half_w = 0.5 * (w_start + (w_end - w_start) * 0.5 * (t0 + t1))
        # Ruby-red glass tread & riser block
        bm_add_box(bm_tkts, (0.0, 0.5 * (y0 + y1), 0.5 * (z_bot + z_top)), (2.0 * half_w, step_d + 0.04, step_h + 0.03), mat_index=0)
        # Inner glowing under-glass light bar
        bm_add_box(bm_tkts, (0.0, y0 + 0.35 * step_d, z_top - 0.55 * step_h), (2.0 * half_w - 0.5, step_d * 0.45, step_h * 0.38), mat_index=1)

    # Top observation landing platform (Y = 26.2 .. 28.4, Z = 5.5)
    bm_add_box(bm_tkts, (0.0, 27.3, 5.38), (w_end, 2.2, 0.24), mat_index=0)
    # Ticket booth enclosure underneath high end
    bm_add_box(bm_tkts, (0.0, 25.8, 2.65), (w_end - 1.2, 4.6, 4.9), mat_index=2)
    bm_add_box(bm_tkts, (0.0, 27.95, 2.3), (w_end - 2.4, 0.4, 3.4), mat_index=3)

    # Dark steel side stringers + handrails + balusters along both tapered edges
    for side in (-1.0, 1.0):
        p_bot = Vector((side * (w_start * 0.5 + 0.12), y_start, z_start + 0.95))
        p_top = Vector((side * (w_end * 0.5 + 0.12), y_end, z_end + 0.95))
        p_back = Vector((side * (w_end * 0.5 + 0.12), 28.35, z_end + 0.95))
        bm_add_cylinder(bm_tkts, p_bot, p_top, 0.06, 0.06, segments=8, mat_index=2)
        bm_add_cylinder(bm_tkts, p_top, p_back, 0.06, 0.06, segments=8, mat_index=2)
        # Side glass/steel stringer beam
        bm_add_cylinder(
            bm_tkts,
            Vector((side * (w_start * 0.5 + 0.12), y_start, z_start + 0.15)),
            Vector((side * (w_end * 0.5 + 0.12), y_end, z_end - 0.10)),
            0.14, 0.14, segments=6, mat_index=2,
        )
        # Vertical balusters
        for b_i in range(0, 9):
            tb = b_i / 8.0
            bx = side * (0.5 * (w_start + (w_end - w_start) * tb) + 0.12)
            by = y_start + (y_end - y_start) * tb
            bz = z_start + (z_end - z_start) * tb
            bm_add_cylinder(bm_tkts, (bx, by, bz), (bx, by, bz + 0.95), 0.035, 0.035, segments=6, mat_index=2)
    # Rear safety rail across top landing
    bm_add_cylinder(bm_tkts, (-w_end * 0.5, 28.35, z_end + 0.95), (w_end * 0.5, 28.35, z_end + 0.95), 0.06, 0.06, segments=8, mat_index=2)

    finalize_bmesh_object(
        bm_tkts, "TS_TKTS_RedSteps", col, root,
        [mats["tkts_ruby_glass"], mats["tkts_core_glow"], mats["dark_steel"], mats["warm_window_glow"]],
        box_uv_scale=0.2,
    )

    # 5. Flanking Podium Towers, Street Bollards & Twin-Arm Streetlamps
    bm_ctx = bmesh.new()
    for side in (-1.0, 1.0):
        px = side * 21.5
        bm_add_box(bm_ctx, (px, 14.0, 21.0), (7.0, 34.0, 42.0), mat_index=0)
        # Storefront glowing windows facing plaza
        for wy in (-1.0, 5.5, 12.0, 18.5, 25.0):
            bm_add_box(bm_ctx, (side * 17.9, wy, 3.0), (0.35, 4.8, 4.6), mat_index=2)
            # Upper office window bands
            for wz in (11.0, 16.0, 21.0, 26.0, 31.0, 36.0):
                bm_add_box(bm_ctx, (side * 17.9, wy, wz), (0.3, 4.4, 2.2), mat_index=3 if (int(wy + wz) % 3 == 0) else 1)

        # 9 Street Bollards along each side of plaza
        for bi in range(9):
            by = -4.0 + bi * 4.0
            bx = side * 12.8
            bm_add_cylinder(bm_ctx, (bx, by, 0.12), (bx, by, 1.08), 0.14, 0.13, segments=8, mat_index=1)
            bm_add_cylinder(bm_ctx, (bx, by, 1.02), (bx, by, 1.10), 0.145, 0.145, segments=8, mat_index=2)

        # 2 Sleek NYC Twin-Arm Streetlamps per side
        for ly in (6.0, 24.0):
            lx = side * 14.5
            bm_add_cylinder(bm_ctx, (lx, ly, 0.12), (lx, ly, 7.6), 0.14, 0.08, segments=8, mat_index=1)
            bm_add_cylinder(bm_ctx, (lx, ly, 7.4), (lx - side * 1.8, ly, 7.9), 0.05, 0.04, segments=6, mat_index=1)
            bm_add_box(bm_ctx, (lx - side * 1.85, ly, 7.82), (0.55, 0.32, 0.16), mat_index=2)

    finalize_bmesh_object(
        bm_ctx, "TS_CanyonPodiumsAndFurniture", col, root,
        [mats["ts_masonry"], mats["dark_steel"], mats["warm_window_glow"], mats["cool_window_glow"]],
        box_uv_scale=0.08,
    )
    return root


# =============================================================================
# LANDMARK 2: STATUE OF LIBERTY & FORT WOOD STAR PEDESTAL
# =============================================================================

def build_statue_of_liberty(mats):
    col = ensure_collection("LM_StatueOfLiberty")
    root = create_root_empty("ROOT_StatueOfLiberty", col)

    # 1. Authentic 11-Pointed Fort Wood Star Bastion Base (Z = 0.0 .. 8.0 m)
    bm_fort = bmesh.new()
    n_points = 11
    star_bot = []
    star_top = []
    r_out_b, r_in_b = 20.8, 13.6
    r_out_t, r_in_t = 19.6, 13.0
    for i in range(n_points * 2):
        ang = (i * math.pi / n_points) - math.pi * 0.5
        if i % 2 == 0:
            star_bot.append((r_out_b * math.cos(ang), r_out_b * math.sin(ang)))
            star_top.append((r_out_t * math.cos(ang), r_out_t * math.sin(ang)))
        else:
            star_bot.append((r_in_b * math.cos(ang), r_in_b * math.sin(ang)))
            star_top.append((r_in_t * math.cos(ang), r_in_t * math.sin(ang)))

    bm_add_tapered_quad_prism(bm_fort, star_bot, star_top, 0.0, 7.6, mat_index=0)
    # Stone parapet coping lip (Z = 7.6 .. 8.15)
    star_coping = [(x * 1.015, y * 1.015) for (x, y) in star_top]
    bm_add_tapered_quad_prism(bm_fort, star_coping, star_coping, 7.6, 8.15, mat_index=1)
    # Inner star terrace platform (Z = 7.6 .. 8.0)
    bm_add_cylinder(bm_fort, (0.0, 0.0, 7.5), (0.0, 0.0, 8.0), 12.2, 12.2, segments=22, mat_index=1)
    # Grand entrance stair flight on front (-Y)
    for si in range(10):
        sz = 0.4 + si * 0.76
        sy = -19.2 + si * 0.62
        bm_add_box(bm_fort, (0.0, sy, sz * 0.5), (4.8, 0.85, sz), mat_index=1)

    finalize_bmesh_object(
        bm_fort, "Liberty_FortWoodStar", col, root,
        [mats["fort_wood_stone"], mats["pedestal_granite"]],
        box_uv_scale=0.06,
    )

    # 2. Neoclassical Granite Pedestal (Z = 8.0 .. 28.0 m)
    bm_ped = bmesh.new()
    # Battered lower masonry base (Z = 8.0 .. 13.5)
    def sq(w):
        h = w * 0.5
        return [(-h, -h), (h, -h), (h, h), (-h, h)]

    bm_add_tapered_quad_prism(bm_ped, sq(12.2), sq(10.6), 8.0, 11.2, mat_index=0)
    bm_add_tapered_quad_prism(bm_ped, sq(11.1), sq(11.1), 11.2, 11.8, mat_index=0)
    bm_add_tapered_quad_prism(bm_ped, sq(10.2), sq(9.4), 11.8, 13.8, mat_index=0)

    # Main Pedestal Shaft with Recessed Colonnade Arcade (Z = 13.8 .. 23.6)
    bm_add_tapered_quad_prism(bm_ped, sq(8.8), sq(8.2), 13.8, 23.6, mat_index=1)  # Dark recessed core
    # Corner battered masonry pilasters
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            bm_add_box(bm_ped, (sx * 4.15, sy * 4.15, 18.7), (1.75, 1.75, 9.8), mat_index=0)
    # Recessed Ionic colonnade columns & entablature on all 4 facades
    for rot_k in range(4):
        ang = rot_k * math.pi * 0.5
        ca, sa = math.cos(ang), math.sin(ang)

        def rot_pt(x, y):
            return (x * ca - y * sa, x * sa + y * ca)

        # Lower sill & upper entablature lintel
        p_sill = rot_pt(0.0, -4.42)
        bm_add_box(bm_ped, (p_sill[0], p_sill[1], 14.35), (6.6, 0.7, 1.1), mat_index=0, rot_euler=(0, 0, ang))
        bm_add_box(bm_ped, (p_sill[0], p_sill[1], 22.85), (6.8, 0.85, 1.4), mat_index=0, rot_euler=(0, 0, ang))
        # 4 Columns per arcade bay
        for cx in (-2.25, -0.75, 0.75, 2.25):
            pc = rot_pt(cx, -4.32)
            bm_add_cylinder(bm_ped, (pc[0], pc[1], 14.9), (pc[0], pc[1], 22.15), 0.28, 0.24, segments=10, mat_index=0)
            bm_add_box(bm_ped, (pc[0], pc[1], 22.15), (0.72, 0.72, 0.34), mat_index=0, rot_euler=(0, 0, ang))
        # Decorative frieze dentils
        for dx in (-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0):
            pd = rot_pt(dx, -4.78)
            bm_add_box(bm_ped, (pd[0], pd[1], 23.85), (0.42, 0.38, 0.42), mat_index=0, rot_euler=(0, 0, ang))

    # Observation Balcony Cornice & Balustrade (Z = 23.6 .. 26.6)
    bm_add_tapered_quad_prism(bm_ped, sq(9.2), sq(10.5), 23.6, 24.7, mat_index=0)
    bm_add_tapered_quad_prism(bm_ped, sq(10.5), sq(10.5), 24.7, 25.3, mat_index=0)
    # Balcony parapet rails
    for rot_k in range(4):
        ang = rot_k * math.pi * 0.5
        ca, sa = math.cos(ang), math.sin(ang)
        px, py = (0.0 * ca - (-4.95) * sa, 0.0 * sa + (-4.95) * ca)
        bm_add_box(bm_ped, (px, py, 25.95), (10.1, 0.42, 1.15), mat_index=0, rot_euler=(0, 0, ang))

    # Upper Plinth under Lady Liberty (Z = 25.3 .. 28.0)
    bm_add_tapered_quad_prism(bm_ped, sq(7.8), sq(7.0), 25.3, 28.0, mat_index=0)

    finalize_bmesh_object(
        bm_ped, "Liberty_GranitePedestal", col, root,
        [mats["pedestal_granite"], mats["pedestal_recess"]],
        box_uv_scale=0.10,
    )

    # 3. Sculpted Lady Liberty Figure (Z = 28.0 .. 62.0 m) — Catmull-Rom Draped Robe, Arm, Tablet, Crown, Torch
    bm_statue = bmesh.new()
    uv_layer = _ensure_uv_layer(bm_statue)

    # Catmull-Rom anatomical profile control points for draped robe (Z = 28.0 .. 50.6)
    # Each control point: (rx, ry, x_shift, y_shift, fold_amp)
    profile_ctrl = [
        Vector((3.35, 2.75, 0.05, 0.05, 0.26)),   # Hem at Z=28.0
        Vector((2.95, 2.38, 0.14, 0.08, 0.24)),   # Lower shins
        Vector((2.58, 2.08, 0.22, 0.06, 0.22)),   # Knees (contrapposto)
        Vector((2.32, 1.88, 0.16, 0.00, 0.20)),   # Thighs
        Vector((2.24, 1.72, -0.05, -0.04, 0.18)), # Hips
        Vector((1.88, 1.48, -0.08, -0.02, 0.15)), # Gathered waist
        Vector((2.18, 1.62, -0.02, -0.06, 0.16)), # Draped chest / stola
        Vector((2.46, 1.48, 0.04, 0.00, 0.12)),   # Broad shoulders
        Vector((1.42, 1.05, 0.02, 0.02, 0.05)),   # Collarbone taper (Z=50.6)
    ]

    n_slices = 36
    n_seg = 44
    z_robe_0 = 28.0
    z_robe_1 = 50.6

    # Build smooth draped robe loft with Catmull-Rom flutes & diagonal toga sash
    robe_rings = []
    for iz in range(n_slices + 1):
        t = iz / n_slices
        z = z_robe_0 + (z_robe_1 - z_robe_0) * t
        # Evaluate Catmull-Rom on rx, ry, x_off, y_off, fold_amp
        rx = eval_catmull_rom_chain([p.x for p in profile_ctrl], t)
        ry = eval_catmull_rom_chain([p.y for p in profile_ctrl], t)
        x_off = eval_catmull_rom_chain([p.z for p in profile_ctrl], t)
        y_off = eval_catmull_rom_chain([p.w for p in profile_ctrl], t) if hasattr(profile_ctrl[0], "w") else 0.0
        # Compute fold_amp cleanly from separate list
        fold_amps = [0.26, 0.24, 0.22, 0.20, 0.18, 0.15, 0.16, 0.12, 0.05]
        y_offs = [0.05, 0.08, 0.06, 0.00, -0.04, -0.02, -0.06, 0.00, 0.02]
        f_amp = eval_catmull_rom_chain(fold_amps, t)
        y_off = eval_catmull_rom_chain(y_offs, t)

        ring = []
        for iseg in range(n_seg):
            a = 2.0 * math.pi * iseg / n_seg
            # Multi-harmonic classical vertical drapery flutes + diagonal toga fold
            flute_primary = math.sin(a * 11.0 + 0.6 * math.sin(t * math.pi * 2.0))
            flute_secondary = 0.45 * math.cos(a * 7.0 - t * 2.4)
            # Diagonal toga sash ridge sweeping from left shoulder to right hip
            sash = 0.18 * math.exp(-(((t - 0.58) - 0.22 * math.sin(a - 0.5)) ** 2) / 0.012)
            # Slight stepping-foot forward bulge near bottom front (-Y)
            foot_bulge = 0.35 * max(0.0, -math.sin(a)) * ((1.0 - t) ** 3)

            r_mod = 1.0 + (f_amp * (0.65 * flute_primary + 0.35 * flute_secondary) / max(rx, 1.0)) + sash + foot_bulge * 0.18
            x = x_off + rx * r_mod * math.cos(a)
            y = y_off + ry * r_mod * math.sin(a)
            ring.append(bm_statue.verts.new((x, y, z)))
        robe_rings.append(ring)

    for iz in range(n_slices):
        v0 = iz / n_slices
        v1 = (iz + 1) / n_slices
        for iseg in range(n_seg):
            jn = (iseg + 1) % n_seg
            u0 = iseg / n_seg
            u1 = (iseg + 1) / n_seg
            f = bm_statue.faces.new((robe_rings[iz][iseg], robe_rings[iz][jn], robe_rings[iz + 1][jn], robe_rings[iz + 1][iseg]))
            f.material_index = 0
            f.smooth = True
            for loop, uv in zip(f.loops, [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]):
                loop[uv_layer].uv = uv
    # Cap bottom & top of robe
    fb_robe = bm_statue.faces.new(list(reversed(robe_rings[0])))
    fb_robe.material_index = 0
    ft_robe = bm_statue.faces.new(robe_rings[-1])
    ft_robe.material_index = 0

    # Neck & Classical Sculpted Head (Z = 50.4 .. 54.6 m, facing -Y)
    head_z = [50.4, 51.0, 51.5, 52.0, 52.6, 53.2, 53.8, 54.3, 54.6]
    head_rx = [0.78, 0.66, 0.72, 0.96, 1.08, 1.12, 1.04, 0.72, 0.25]
    head_ry = [0.76, 0.68, 0.84, 1.18, 1.26, 1.28, 1.20, 0.84, 0.28]
    head_rings = []
    h_seg = 24
    for kz, (z, rx, ry) in enumerate(zip(head_z, head_rx, head_ry)):
        ring = []
        for s in range(h_seg):
            a = 2.0 * math.pi * s / h_seg
            # Subtle nose bridge protrusion facing -Y (a = -pi/2) and classical hair bun facing +Y
            nose = 0.16 * (max(0.0, -math.sin(a)) ** 8) if kz in (3, 4) else 0.0
            brow = 0.08 * (max(0.0, -math.sin(a)) ** 4) if kz == 5 else 0.0
            hair_wave = 0.07 * math.sin(a * 10.0) if (kz >= 4 and math.sin(a) > -0.3) else 0.0
            bun = 0.24 * (max(0.0, math.sin(a)) ** 4) if kz in (3, 4) else 0.0
            x = (rx + hair_wave) * math.cos(a)
            y = (ry + nose + brow + bun + hair_wave) * math.sin(a) - (0.08 if kz >= 3 else 0.0)
            ring.append(bm_statue.verts.new((x, y, z)))
        head_rings.append(ring)

    for iz in range(len(head_rings) - 1):
        for s in range(h_seg):
            sn = (s + 1) % h_seg
            f = bm_statue.faces.new((head_rings[iz][s], head_rings[iz][sn], head_rings[iz + 1][sn], head_rings[iz + 1][s]))
            f.material_index = 0
            f.smooth = True
    f_htop = bm_statue.faces.new(head_rings[-1])
    f_htop.material_index = 0

    # Iconic 7-Ray Sunburst Crown Diadem & Spikes (Z = 53.5 .. 56.8 m)
    # Diadem curved band wrapping the upper forehead (-Y side)
    band_pts_b, band_pts_t = [], []
    for i in range(17):
        a = math.radians(-175 + i * (170 / 16))
        r_d = 1.24
        band_pts_b.append(bm_statue.verts.new((r_d * math.cos(a), r_d * math.sin(a) - 0.10, 53.45)))
        band_pts_t.append(bm_statue.verts.new((r_d * 1.08 * math.cos(a), r_d * 1.08 * math.sin(a) - 0.12, 54.18)))
    for i in range(16):
        f = bm_statue.faces.new((band_pts_b[i], band_pts_b[i + 1], band_pts_t[i + 1], band_pts_t[i]))
        f.material_index = 0
        f.smooth = True
    # 7 Radial Sunburst Spikes
    for ray_i in range(7):
        frac = (ray_i - 3.0) / 3.0  # -1 .. +1
        az = math.radians(-90.0 + frac * 78.0)
        elev = math.radians(24.0 + 36.0 * (1.0 - abs(frac) * 0.72))
        base_p = Vector((1.22 * math.cos(az), 1.22 * math.sin(az) - 0.12, 53.95))
        dir_v = Vector((math.cos(elev) * math.cos(az), math.cos(elev) * math.sin(az) * 0.45, math.sin(elev))).normalized()
        spike_len = 2.65 + 0.55 * (1.0 - abs(frac))
        bm_add_cylinder(bm_statue, base_p, base_p + dir_v * spike_len, 0.17, 0.025, segments=6, mat_index=0)

    # Raised Right Arm holding Torch (Right side is -X when facing -Y)
    arm_pts = [
        Vector((-2.15, -0.10, 49.4)),
        Vector((-2.75, -0.25, 51.6)),
        Vector((-3.10, -0.35, 54.2)),
        Vector((-3.25, -0.45, 56.6)),
        Vector((-3.28, -0.48, 57.6)),
    ]
    arm_r = [0.92, 0.78, 0.54, 0.42, 0.36]
    for i in range(len(arm_pts) - 1):
        bm_add_cylinder(bm_statue, arm_pts[i], arm_pts[i + 1], arm_r[i], arm_r[i + 1], segments=12, mat_index=0)
    # Draped sleeve cuff hanging from right elbow
    bm_add_cylinder(bm_statue, (-2.65, -0.20, 51.8), (-2.95, -0.25, 49.4), 0.72, 0.96, segments=12, mat_index=0)

    # Torch Handle, Gallery Balcony, Lantern & Gilded Glowing Flame (Z = 57.2 .. 62.0 m)
    tx, ty = -3.28, -0.48
    bm_add_cylinder(bm_statue, (tx, ty, 56.9), (tx, ty, 58.7), 0.24, 0.34, segments=10, mat_index=0)
    # Octagonal torch observation balcony
    bm_add_cylinder(bm_statue, (tx, ty, 58.65), (tx, ty, 59.05), 0.92, 0.98, segments=8, mat_index=0)
    bm_add_cylinder(bm_statue, (tx, ty, 59.05), (tx, ty, 59.45), 0.96, 0.96, segments=8, mat_index=1)
    # Sculpted gilded glowing teardrop flame (Z = 59.4 .. 62.0 m)
    flame_z = [59.4, 59.8, 60.3, 60.9, 61.5, 62.0]
    flame_r = [0.46, 0.68, 0.64, 0.44, 0.22, 0.03]
    f_rings = []
    for iz, (fz, fr) in enumerate(zip(flame_z, flame_r)):
        ring = []
        for s in range(12):
            a = 2.0 * math.pi * s / 12.0 + iz * 0.25
            wob = 1.0 + 0.16 * math.sin(a * 3.0)
            ring.append(bm_statue.verts.new((tx + fr * wob * math.cos(a), ty + fr * wob * math.sin(a), fz)))
        f_rings.append(ring)
    for iz in range(len(f_rings) - 1):
        for s in range(12):
            sn = (s + 1) % 12
            f = bm_statue.faces.new((f_rings[iz][s], f_rings[iz][sn], f_rings[iz + 1][sn], f_rings[iz + 1][s]))
            f.material_index = 2
            f.smooth = True
    f_ftip = bm_statue.faces.new(f_rings[-1])
    f_ftip.material_index = 2

    # Left Arm cradling Tabula Ansata Tablet (+X side when facing -Y)
    bm_add_cylinder(bm_statue, (2.15, -0.05, 49.0), (2.55, -0.55, 46.2), 0.85, 0.68, segments=10, mat_index=0)
    bm_add_cylinder(bm_statue, (2.55, -0.55, 46.2), (1.75, -1.55, 45.8), 0.64, 0.46, segments=10, mat_index=0)
    # Tabula Ansata (dovetail-handled classical tablet angled cleanly on left hip/chest)
    bm_add_box(bm_statue, (1.85, -1.78, 46.9), (2.15, 0.42, 3.65), mat_index=0, rot_euler=(math.radians(8), math.radians(-14), math.radians(-24)))
    # Tablet recessed inner border panel
    bm_add_box(bm_statue, (1.80, -1.96, 46.9), (1.65, 0.14, 3.05), mat_index=0, rot_euler=(math.radians(8), math.radians(-14), math.radians(-24)))

    finalize_bmesh_object(
        bm_statue, "Liberty_StatueFigure", col, root,
        [mats["verdigris_copper"], mats["torch_gold"], mats["torch_flame"]],
        smooth=True,
        box_uv_scale=0.14,
    )
    return root


# =============================================================================
# LANDMARK 3: EMPIRE STATE BUILDING (1:4 Showcase Scale = 110.8 m; 443.2 m real)
# =============================================================================

def build_empire_state(mats):
    col = ensure_collection("LM_EmpireState")
    root = create_root_empty("ROOT_EmpireState", col)

    bm = bmesh.new()

    def add_deco_tier(z0, z1, wx, wy, rib_step=1.65, add_windows=True):
        """Build an Art Deco limestone tier with recessed window bays, bronze spandrels & vertical pier ribs."""
        h = z1 - z0
        zc = 0.5 * (z0 + z1)
        # Inner core (dark bronze/glass recess)
        bm_add_box(bm, (0.0, 0.0, zc), (wx - 0.55, wy - 0.55, h), mat_index=1)
        # Corner limestone piers
        cw = min(1.5, wx * 0.14)
        for sx in (-1.0, 1.0):
            for sy in (-1.0, 1.0):
                bm_add_box(bm, (sx * (wx * 0.5 - cw * 0.5), sy * (wy * 0.5 - cw * 0.5), zc), (cw, cw, h), mat_index=0)
        # Vertical limestone pier ribs along X faces (front/back)
        nx = max(2, int((wx - 2.0 * cw) / rib_step))
        for i in range(1, nx):
            x = -wx * 0.5 + cw + (wx - 2.0 * cw) * (i / nx)
            for sy in (-1.0, 1.0):
                bm_add_box(bm, (x, sy * (wy * 0.5 - 0.28), zc), (0.58, 0.56, h), mat_index=0)
                # Brushed nickel vertical trim strip
                bm_add_box(bm, (x, sy * (wy * 0.5 + 0.01), zc), (0.14, 0.10, h), mat_index=2)
        # Vertical ribs along Y faces (left/right)
        ny = max(2, int((wy - 2.0 * cw) / rib_step))
        for i in range(1, ny):
            y = -wy * 0.5 + cw + (wy - 2.0 * cw) * (i / ny)
            for sx in (-1.0, 1.0):
                bm_add_box(bm, (sx * (wx * 0.5 - 0.28), y, zc), (0.56, 0.58, h), mat_index=0)
                bm_add_box(bm, (sx * (wx * 0.5 + 0.01), y, zc), (0.10, 0.14, h), mat_index=2)

        # Horizontal window glow strips + bronze spandrels
        if add_windows:
            n_floors = max(2, int(h / 2.2))
            for fi in range(n_floors):
                fz = z0 + (fi + 0.5) * (h / n_floors)
                mat_w = 4 if ((fi * 7 + int(z0)) % 3 != 0) else 3
                bm_add_box(bm, (0.0, 0.0, fz), (wx - 0.35, wy - 0.35, 0.72), mat_index=mat_w)
        # Top setback cornice coping
        bm_add_box(bm, (0.0, 0.0, z1 - 0.32), (wx + 0.28, wy + 0.28, 0.64), mat_index=0)

    # 1. 5-Story Limestone Podium Base (Z = 0.0 .. 9.5 m)
    add_deco_tier(0.0, 9.5, 30.0, 18.6, rib_step=2.4, add_windows=True)
    # Recessed grand Art Deco lobby entrance portal (-Y facade)
    bm_add_box(bm, (0.0, -9.35, 3.6), (7.2, 0.65, 7.2), mat_index=1)
    bm_add_box(bm, (0.0, -9.45, 3.2), (5.4, 0.45, 5.6), mat_index=4)

    # 2. Lower Setback Wings (Z = 9.5 .. 26.0 m)
    add_deco_tier(9.5, 19.0, 24.5, 15.2, rib_step=2.2)
    add_deco_tier(19.0, 26.0, 19.8, 13.0, rib_step=2.0)

    # 3. Main Iconic Art Deco Tower Shaft (Z = 26.0 .. 74.0 m) with side setback shoulders
    add_deco_tier(26.0, 74.0, 14.8, 11.4, rib_step=1.85)
    # Twin stepped side shoulders rising to Z = 62 m
    add_deco_tier(26.0, 56.0, 17.8, 7.2, rib_step=2.1)

    # 4. Upper Setbacks & 86th-Floor Observation Deck Collar (Z = 74.0 .. 86.0 m)
    add_deco_tier(74.0, 81.5, 11.6, 9.0, rib_step=1.7)
    add_deco_tier(81.5, 85.8, 9.2, 7.4, rib_step=1.6)
    # Cantilevered observation deck collar + glowing floodlight band
    bm_add_box(bm, (0.0, 0.0, 86.2), (9.8, 8.0, 0.85), mat_index=0)
    bm_add_box(bm, (0.0, 0.0, 85.5), (9.3, 7.5, 0.45), mat_index=5)

    # 5. Cylindrical Dirigible Mooring Mast & Illuminated Spire Beacon (Z = 86.0 .. 110.8 m)
    bm_add_cylinder(bm, (0.0, 0.0, 86.5), (0.0, 0.0, 96.5), 2.85, 2.35, segments=16, mat_index=3)
    # 16 Brushed stainless vertical fins hugging the mooring mast drum
    for k in range(16):
        a = 2.0 * math.pi * k / 16.0
        p0 = Vector((2.92 * math.cos(a), 2.92 * math.sin(a), 86.6))
        p1 = Vector((2.42 * math.cos(a), 2.42 * math.sin(a), 96.4))
        bm_add_cylinder(bm, p0, p1, 0.14, 0.11, segments=5, mat_index=2)
    # Illuminated crown glass drum ring
    bm_add_cylinder(bm, (0.0, 0.0, 94.6), (0.0, 0.0, 96.4), 2.46, 2.38, segments=16, mat_index=5)
    # Conical cap + broadcast spire mast (Z = 96.5 .. 110.8 m)
    bm_add_cylinder(bm, (0.0, 0.0, 96.5), (0.0, 0.0, 99.0), 2.35, 0.65, segments=16, mat_index=2)
    bm_add_cylinder(bm, (0.0, 0.0, 99.0), (0.0, 0.0, 110.2), 0.52, 0.10, segments=12, mat_index=2)
    # 3 Broadcast antenna rings
    for rz, rr in ((101.5, 1.05), (104.8, 0.82), (107.6, 0.58)):
        bm_add_cylinder(bm, (0.0, 0.0, rz - 0.12), (0.0, 0.0, rz + 0.12), rr, rr, segments=12, mat_index=2)
    # Illuminated spire beacon tip
    res_b = bmesh.ops.create_icosphere(bm, subdivisions=2, radius=0.42, matrix=Matrix.Translation((0.0, 0.0, 110.38)))
    bv = set(res_b["verts"])
    for f in bm.faces:
        if all(v in bv for v in f.verts):
            f.material_index = 5
            f.smooth = True

    finalize_bmesh_object(
        bm, "EmpireState_Tower", col, root,
        [
            mats["esb_limestone"],
            mats["esb_bronze"],
            mats["brushed_steel"],
            mats["esb_glass"],
            mats["warm_window_glow"],
            mats["spire_beacon"],
        ],
        box_uv_scale=0.06,
    )
    return root


# =============================================================================
# LANDMARK 4: ONE WORLD TRADE CENTER (1:4 Showcase Scale = 135.3 m; 541.3 m real)
# =============================================================================

def build_one_wtc(mats):
    col = ensure_collection("LM_OneWTC")
    root = create_root_empty("ROOT_OneWTC", col)

    bm = bmesh.new()

    # 1. Cubic Granite & Glass-Fin Podium Base (Z = 0.0 .. 16.5 m)
    a = 7.75  # 15.5 m x 15.5 m podium
    bm_add_box(bm, (0.0, 0.0, 8.25), (2.0 * a, 2.0 * a, 16.5), mat_index=0)
    # Vertical angled glass/steel fin louvers wrapping all 4 podium faces
    for side in range(4):
        ang = side * math.pi * 0.5
        ca, sa = math.cos(ang), math.sin(ang)
        for i in range(-6, 7):
            lx = i * 1.12
            px = lx * ca - (-a - 0.14) * sa
            py = lx * sa + (-a - 0.14) * ca
            bm_add_box(bm, (px, py, 9.2), (0.22, 0.34, 14.2), mat_index=2, rot_euler=(0, 0, ang))
        # High-ceiling illuminated lobby entrance band
        ex = 0.0 * ca - (-a - 0.05) * sa
        ey = 0.0 * sa + (-a - 0.05) * ca
        bm_add_box(bm, (ex, ey, 1.8), (8.2, 0.25, 3.2), mat_index=3, rot_euler=(0, 0, ang))
    # Horizontal reveal collar at Z = 16.5
    bm_add_box(bm, (0.0, 0.0, 16.5), (2.0 * a + 0.35, 2.0 * a + 0.35, 0.6), mat_index=2)

    # 2. Iconic 8 Interlocking Isosceles-Triangle Chamfered Glass Faces (Z = 16.5 .. 104.5 m)
    z0, z1 = 16.5, 104.5
    b_rot = a * 1.04  # Top rotated square half-diagonal for crisp octagon mid-section
    bot_pts = [
        Vector((-a, -a, z0)),
        Vector((a, -a, z0)),
        Vector((a, a, z0)),
        Vector((-a, a, z0)),
    ]
    top_pts = [
        Vector((0.0, -b_rot, z1)),
        Vector((b_rot, 0.0, z1)),
        Vector((0.0, b_rot, z1)),
        Vector((-b_rot, 0.0, z1)),
    ]

    # Build 8 subdivided triangular glass curtain-wall faces + interior glowing floor plates
    def add_subdivided_tri_face(p0, p1, p2, rows=12, mat_idx=1):
        """Subdivide an isosceles glass face into horizontal floor strips for crisp specular/curtain-wall bands."""
        ring_verts = []
        for r in range(rows + 1):
            t = r / rows
            if r == rows:
                ring_verts.append([bm.verts.new(p2)])
            else:
                va = p0.lerp(p2, t)
                vb = p1.lerp(p2, t)
                cols = max(1, int(round((1.0 - t) * 5)))
                row_v = [bm.verts.new(va.lerp(vb, c / cols)) for c in range(cols + 1)]
                ring_verts.append(row_v)
        # Connect adjacent rows cleanly with triangles/quads
        for r in range(rows):
            ra = ring_verts[r]
            rb = ring_verts[r + 1]
            # Fan/strip triangulation between ra and rb
            ia, ib = 0, 0
            na, nb = len(ra) - 1, len(rb) - 1
            while ia < na or ib < nb:
                if ia < na and (ib == nb or (ia / max(na, 1)) <= (ib / max(nb, 1))):
                    f = bm.faces.new((ra[ia], ra[ia + 1], rb[ib]))
                    f.material_index = mat_idx
                    ia += 1
                else:
                    f = bm.faces.new((ra[ia], rb[ib + 1], rb[ib]))
                    f.material_index = mat_idx
                    ib += 1

    # 4 Upward-pointing isosceles triangles (base at z0, apex at z1)
    for i in range(4):
        p0 = bot_pts[i]
        p1 = bot_pts[(i + 1) % 4]
        p2 = top_pts[i]
        add_subdivided_tri_face(p0, p1, p2, rows=12, mat_idx=1)

    # 4 Downward-pointing isosceles triangles (base at z1, apex at z0)
    for i in range(4):
        p0 = top_pts[i]
        p1 = top_pts[(i + 1) % 4]
        p2 = bot_pts[(i + 1) % 4]
        add_subdivided_tri_face(p1, p0, p2, rows=12, mat_idx=1)

    # Beveled steel edge mullions along all 8 diagonal chamfer arrises + top & bottom rings
    for i in range(4):
        bm_add_cylinder(bm, bot_pts[i], top_pts[i], 0.24, 0.24, segments=6, mat_index=2)
        bm_add_cylinder(bm, bot_pts[(i + 1) % 4], top_pts[i], 0.24, 0.24, segments=6, mat_index=2)
        bm_add_cylinder(bm, top_pts[i], top_pts[(i + 1) % 4], 0.28, 0.28, segments=6, mat_index=2)

    # Inner illuminated structural core & floor slab bands (visible softly through Cycles glass)
    bm_add_box(bm, (0.0, 0.0, 60.5), (6.6, 6.6, 86.0), mat_index=0)
    for fz in range(22, 102, 6):
        bm_add_box(bm, (0.0, 0.0, float(fz)), (8.6, 8.6, 0.9), mat_index=5)

    # 3. Parapet Crown & Glowing Communication Ring (Z = 104.5 .. 111.0 m)
    bm_add_tapered_quad_prism(
        bm,
        [(p.x * 0.96, p.y * 0.96) for p in top_pts],
        [(p.x * 0.92, p.y * 0.92) for p in top_pts],
        104.5, 107.6, mat_index=2,
    )
    # Circular glowing communication ring (radius = 4.2 m at Z = 109.5 m)
    ring_pts = [Vector((4.2 * math.cos(2.0 * math.pi * k / 24), 4.2 * math.sin(2.0 * math.pi * k / 24), 109.5)) for k in range(25)]
    bm_add_tube_along_points(bm, ring_pts, 0.34, segments=8, mat_index=3)
    # 8 steel truss struts supporting the communication ring
    for k in range(8):
        ang = 2.0 * math.pi * k / 8.0
        bm_add_cylinder(bm, (0.8 * math.cos(ang), 0.8 * math.sin(ang), 107.5), (4.1 * math.cos(ang), 4.1 * math.sin(ang), 109.4), 0.14, 0.12, segments=6, mat_index=2)

    # 4. Lit Pinnacle Spire (Z = 107.5 .. 135.3 m)
    bm_add_cylinder(bm, (0.0, 0.0, 107.5), (0.0, 0.0, 121.0), 0.95, 0.52, segments=12, mat_index=4)
    bm_add_cylinder(bm, (0.0, 0.0, 121.0), (0.0, 0.0, 134.6), 0.46, 0.11, segments=10, mat_index=4)
    # Spire mid-level glowing collar & pinnacle beacon
    bm_add_cylinder(bm, (0.0, 0.0, 120.6), (0.0, 0.0, 121.8), 0.72, 0.72, segments=12, mat_index=3)
    res_tip = bmesh.ops.create_icosphere(bm, subdivisions=2, radius=0.46, matrix=Matrix.Translation((0.0, 0.0, 134.85)))
    tv = set(res_tip["verts"])
    for f in bm.faces:
        if all(v in tv for v in f.verts):
            f.material_index = 3
            f.smooth = True

    finalize_bmesh_object(
        bm, "OneWTC_Tower", col, root,
        [
            mats["wtc_podium_granite"],
            mats["wtc_glass"],
            mats["wtc_mullion"],
            mats["wtc_ring_glow"],
            mats["wtc_spire_white"],
            mats["cool_window_glow"],
        ],
        box_uv_scale=0.05,
    )
    return root


# =============================================================================
# LANDMARK 5: CHRYSLER BUILDING (1:4 Showcase Scale = 79.8 m; 319.0 m real)
# =============================================================================

def build_chrysler(mats):
    col = ensure_collection("LM_Chrysler")
    root = create_root_empty("ROOT_Chrysler", col)

    bm = bmesh.new()

    def add_shaft_tier(z0, z1, w, window_rows):
        zc = 0.5 * (z0 + z1)
        h = z1 - z0
        bm_add_box(bm, (0.0, 0.0, zc), (w, w, h), mat_index=0)
        # Dark gray vertical corner spandrel bands (signature Chrysler contrast)
        bm_add_box(bm, (0.0, 0.0, z1 - 0.35), (w + 0.25, w + 0.25, 0.70), mat_index=1)
        for fi in range(window_rows):
            fz = z0 + (fi + 0.5) * (h / window_rows)
            # Recessed dark window band with warm lit strips
            bm_add_box(bm, (0.0, 0.0, fz), (w + 0.06, w - 1.6, 0.65), mat_index=1)
            bm_add_box(bm, (0.0, 0.0, fz), (w - 1.6, w + 0.06, 0.65), mat_index=1)
            if fi % 2 == 0:
                bm_add_box(bm, (0.0, 0.0, fz), (w + 0.09, w - 2.2, 0.36), mat_index=3)
                bm_add_box(bm, (0.0, 0.0, fz), (w - 2.2, w + 0.09, 0.36), mat_index=3)

    # 1. Brick-and-White Art Deco Shaft Setbacks (Z = 0.0 .. 50.0 m)
    add_shaft_tier(0.0, 10.5, 16.0, 4)
    # Art Deco arched bronze lobby entrance (-Y)
    bm_add_box(bm, (0.0, -8.1, 3.2), (4.6, 0.5, 6.4), mat_index=1)
    bm_add_box(bm, (0.0, -8.18, 2.8), (3.2, 0.35, 5.2), mat_index=3)

    add_shaft_tier(10.5, 22.0, 13.6, 5)
    add_shaft_tier(22.0, 34.5, 11.4, 5)
    add_shaft_tier(34.5, 50.0, 9.4, 7)

    # Stylized Art Deco Stainless-Steel Corner Eagles / Gargoyles at Z = 34.5 m and Z = 50.0 m
    for gz, gw, glen in ((34.4, 5.7, 2.1), (49.8, 4.7, 2.4)):
        for sx in (-1.0, 1.0):
            for sy in (-1.0, 1.0):
                p0 = Vector((sx * gw, sy * gw, gz))
                p1 = Vector((sx * (gw + glen), sy * (gw + glen), gz + 0.55))
                bm_add_cylinder(bm, p0, p1, 0.42, 0.08, segments=6, mat_index=2)

    # 2. 7 Tiered Stainless-Steel Sunburst Terraced Arches + Glowing Triangular Crown Windows (Z = 50.0 .. 69.5 m)
    n_tiers = 7
    z_crown_0 = 50.0
    z_crown_1 = 69.6
    tier_h = (z_crown_1 - z_crown_0) / n_tiers

    for ti in range(n_tiers):
        frac = ti / n_tiers
        tz0 = z_crown_0 + ti * tier_h
        tz1 = tz0 + tier_h * 1.12
        # Cruciform width tapers smoothly along an ogive curve
        half_w = 4.65 * ((1.0 - frac * 0.80) ** 0.88)
        arch_r = half_w * 0.96
        depth = half_w * 0.92

        # Inner stepped core drum
        bm_add_box(bm, (0.0, 0.0, 0.5 * (tz0 + tz1)), (half_w * 1.82, half_w * 1.82, tier_h * 1.02), mat_index=2)

        # Build arched sunburst steel cladding + 7 radial glowing triangular windows on all 4 facades
        n_arch_segs = 14
        for face_k in range(4):
            ang_f = face_k * math.pi * 0.5
            ca, sa = math.cos(ang_f), math.sin(ang_f)

            def to_world(lx, ly, lz):
                return Vector((lx * ca - ly * sa, lx * sa + ly * ca, lz))

            # Arch rib rim (semi-elliptical steel terrace lip)
            arch_pts = []
            for s in range(n_arch_segs + 1):
                th = math.pi * s / n_arch_segs
                lx = arch_r * math.cos(th)
                lz = tz0 + (tier_h * 1.25) * math.sin(th)
                arch_pts.append(to_world(lx, -depth - 0.16, lz))
            bm_add_tube_along_points(bm, arch_pts, 0.16 * (1.0 - frac * 0.45), segments=6, mat_index=2)

            # 7 Radial glowing triangular sunburst windows nested inside each arch
            n_wins = 7 if ti < 5 else 5
            for wi in range(n_wins):
                wa = math.radians(18.0 + wi * (144.0 / max(1, n_wins - 1)))
                r_in = arch_r * 0.42
                r_out = arch_r * 0.84
                d_ang = math.radians(7.5)
                v_apex = bm.verts.new(to_world(r_in * math.cos(wa), -depth - 0.19, tz0 + tier_h * 0.22 + (r_in * 0.42) * math.sin(wa)))
                v_l = bm.verts.new(to_world(r_out * math.cos(wa - d_ang), -depth - 0.19, tz0 + tier_h * 0.22 + (tier_h * 0.96) * math.sin(wa - d_ang)))
                v_r = bm.verts.new(to_world(r_out * math.cos(wa + d_ang), -depth - 0.19, tz0 + tier_h * 0.22 + (tier_h * 0.96) * math.sin(wa + d_ang)))
                try:
                    fw = bm.faces.new((v_apex, v_l, v_r))
                    fw.material_index = 3
                except ValueError:
                    pass

    # 3. Iconic Tapered Stainless-Steel Needle Spire (Z = 69.5 .. 79.8 m)
    bm_add_cylinder(bm, (0.0, 0.0, 69.2), (0.0, 0.0, 71.2), 1.05, 0.48, segments=8, mat_index=2)
    bm_add_cylinder(bm, (0.0, 0.0, 71.2), (0.0, 0.0, 79.8), 0.45, 0.03, segments=8, mat_index=2)

    finalize_bmesh_object(
        bm, "Chrysler_Tower", col, root,
        [
            mats["chrysler_brick"],
            mats["chrysler_dark_brick"],
            mats["chrysler_steel"],
            mats["chrysler_crown_glow"],
        ],
        box_uv_scale=0.08,
    )
    return root


# =============================================================================
# LANDMARK 6: BROOKLYN BRIDGE (Twin Gothic Arched Tower + Deck + Catenary & Stays)
# =============================================================================

def build_brooklyn_bridge(mats):
    col = ensure_collection("LM_BrooklynBridge")
    root = create_root_empty("ROOT_BrooklynBridge", col)

    # 1. Twin-Pointed Gothic Limestone Arched Tower (X = -3.4..+3.4, Y = -7.6..+7.6, Z = 0..34.5 m)
    bm_tower = bmesh.new()

    # Heavy battered granite foundation pier (Z = 0.0 .. 9.6 m) with triangular cutwater prows
    pier_bot = [
        (-3.8, -7.8), (3.8, -7.8), (4.6, 0.0), (3.8, 7.8), (-3.8, 7.8), (-4.6, 0.0)
    ]
    pier_top = [
        (-3.4, -7.5), (3.4, -7.5), (3.9, 0.0), (3.4, 7.5), (-3.4, 7.5), (-3.9, 0.0)
    ]
    bm_add_tapered_quad_prism(bm_tower, pier_bot, pier_top, 0.0, 9.6, mat_index=0)
    # Stone water-table belt course at Z = 9.6
    bm_add_box(bm_tower, (0.0, 0.0, 9.75), (7.4, 15.6, 0.65), mat_index=0)

    # 3 Massive Stepped Chamfered Buttress Piers (Left Y=-6.4, Center Y=0.0, Right Y=+6.4)
    for py, pw in ((-6.3, 2.5), (0.0, 2.4), (6.3, 2.5)):
        # Lower buttress shaft (Z = 9.6 .. 22.0)
        bm_add_box(bm_tower, (0.0, py, 15.8), (6.4, pw, 12.4), mat_index=0)
        # Stepped chamfered buttress projections on +-X faces
        bm_add_box(bm_tower, (0.0, py, 14.5), (7.2, pw * 0.72, 9.8), mat_index=0)
        # Upper buttress shaft (Z = 22.0 .. 31.5)
        bm_add_box(bm_tower, (0.0, py, 26.75), (5.8, pw * 0.92, 9.5), mat_index=0)
        bm_add_box(bm_tower, (0.0, py, 25.5), (6.4, pw * 0.62, 7.0), mat_index=0)

    # 2 True Pointed Gothic Lancet Arches spanning between buttresses (Y centers = -3.15, +3.15)
    # Arch springline at Z = 20.5 m, pointed apex at Z = 27.6 m, spandrel masonry filled to Z = 31.5 m
    for ay in (-3.15, 3.15):
        half_span = 2.02
        z_spring = 20.5
        z_apex = 27.6
        z_spandrel_top = 31.5
        n_half = 8
        # Build left & right pointed arch curves meeting cleanly at apex
        arch_curve = []
        for i in range(n_half + 1):
            t = i / n_half
            # Pointed Gothic profile: smooth ogive from (-half_span, z_spring) to (0, z_apex)
            ly = ay - half_span * (1.0 - t)
            lz = z_spring + (z_apex - z_spring) * math.sin(t * math.pi * 0.5) ** 0.82
            arch_curve.append((ly, lz))
        for i in range(1, n_half + 1):
            t = i / n_half
            ly = ay + half_span * t
            lz = z_spring + (z_apex - z_spring) * math.sin((1.0 - t) * math.pi * 0.5) ** 0.82
            arch_curve.append((ly, lz))

        # Extrude spandrel wall above the pointed arch curve from X = -2.85 to X = +2.85
        for i in range(len(arch_curve) - 1):
            y0, z0 = arch_curve[i]
            y1, z1 = arch_curve[i + 1]
            # Front, back, soffit (underside of pointed arch), and top faces
            v_f0 = bm_tower.verts.new((-2.85, y0, z0))
            v_f1 = bm_tower.verts.new((-2.85, y1, z1))
            v_ft1 = bm_tower.verts.new((-2.85, y1, z_spandrel_top))
            v_ft0 = bm_tower.verts.new((-2.85, y0, z_spandrel_top))

            v_b0 = bm_tower.verts.new((2.85, y0, z0))
            v_b1 = bm_tower.verts.new((2.85, y1, z1))
            v_bt1 = bm_tower.verts.new((2.85, y1, z_spandrel_top))
            v_bt0 = bm_tower.verts.new((2.85, y0, z_spandrel_top))

            for verts_q in (
                (v_f0, v_f1, v_ft1, v_ft0),
                (v_b1, v_b0, v_bt0, v_bt1),
                (v_f0, v_b0, v_b1, v_f1),  # Gothic arch soffit
                (v_ft0, v_ft1, v_bt1, v_bt0),
            ):
                f = bm_tower.faces.new(verts_q)
                f.material_index = 0

        # Chamfered Gothic voussoir trim molding on both +-X facades
        for sx in (-2.95, 2.95):
            pts_trim = [Vector((sx, py, pz)) for (py, pz) in arch_curve]
            bm_add_tube_along_points(bm_tower, pts_trim, 0.22, segments=6, mat_index=0)

    # Stepped Corbeled Gothic Cornice & Parapet Crown (Z = 31.5 .. 34.5 m)
    bm_add_box(bm_tower, (0.0, 0.0, 32.0), (6.4, 15.2, 1.0), mat_index=0)
    bm_add_box(bm_tower, (0.0, 0.0, 32.95), (7.1, 15.9, 0.9), mat_index=0)
    bm_add_box(bm_tower, (0.0, 0.0, 33.9), (6.6, 15.4, 1.0), mat_index=0)
    # 4 Steel cable saddles on top of tower (Z = 34.4 .. 35.0)
    cable_ys = (-6.4, -2.0, 2.0, 6.4)
    for cy in cable_ys:
        bm_add_box(bm_tower, (0.0, cy, 34.65), (2.2, 0.95, 0.75), mat_index=1)

    finalize_bmesh_object(
        bm_tower, "Bridge_GothicTower", col, root,
        [mats["bridge_limestone"], mats["bridge_steel"]],
        box_uv_scale=0.07,
    )

    # 2. Dual-Deck Roadway, Stiffening Trusses & Elevated Central Timber Promenade (X = -42 .. +42)
    bm_deck = bmesh.new()
    span_half = 42.0
    z_deck = 9.8
    # Dual asphalt roadway lanes (passing cleanly through the two Gothic arches)
    bm_add_box(bm_deck, (0.0, -3.9, z_deck), (2.0 * span_half, 4.4, 0.55), mat_index=0)
    bm_add_box(bm_deck, (0.0, 3.9, z_deck), (2.0 * span_half, 4.4, 0.55), mat_index=0)
    # Lower steel cross-girders every 4 m
    for gx in range(-40, 41, 4):
        bm_add_box(bm_deck, (float(gx), 0.0, z_deck - 0.55), (0.45, 14.4, 0.65), mat_index=1)
    # 4 Longitudinal steel stiffening truss chords + diagonal Warren bracing
    for ty in (-6.4, -1.65, 1.65, 6.4):
        bm_add_box(bm_deck, (0.0, ty, z_deck - 0.25), (2.0 * span_half, 0.26, 0.28), mat_index=1)
        bm_add_box(bm_deck, (0.0, ty, z_deck + 1.55), (2.0 * span_half, 0.24, 0.24), mat_index=1)
        # Diagonal truss web struts
        for tx in range(-40, 40, 4):
            if abs(tx + 2) < 3.5:
                continue  # Clear tower masonry
            bm_add_cylinder(bm_deck, (tx, ty, z_deck - 0.2), (tx + 2.0, ty, z_deck + 1.55), 0.075, 0.075, segments=5, mat_index=1)
            bm_add_cylinder(bm_deck, (tx + 2.0, ty, z_deck + 1.55), (tx + 4.0, ty, z_deck - 0.2), 0.075, 0.075, segments=5, mat_index=1)

    # Iconic Elevated Central Timber Boardwalk Promenade (Z = 11.45 m, width = 2.9 m)
    bm_add_box(bm_deck, (0.0, 0.0, 11.45), (2.0 * span_half, 2.9, 0.26), mat_index=2)
    # Promenade handrails
    for py in (-1.42, 1.42):
        bm_add_box(bm_deck, (0.0, py, 12.45), (2.0 * span_half, 0.08, 0.08), mat_index=1)
    # Vintage warm globe lampposts along the promenade
    for lx in (-34, -22, -10, 10, 22, 34):
        for sy in (-1.38, 1.38):
            bm_add_cylinder(bm_deck, (lx, sy, 11.55), (lx, sy, 14.1), 0.06, 0.045, segments=6, mat_index=1)
            res_g = bmesh.ops.create_icosphere(bm_deck, subdivisions=1, radius=0.24, matrix=Matrix.Translation((lx, sy, 14.28)))
            gv = set(res_g["verts"])
            for f in bm_deck.faces:
                if all(v in gv for v in f.verts):
                    f.material_index = 3
                    f.smooth = True

    finalize_bmesh_object(
        bm_deck, "Bridge_DualDeckAndPromenade", col, root,
        [mats["bridge_road"], mats["bridge_steel"], mats["bridge_timber"], mats["lamp_globe"]],
        box_uv_scale=0.12,
    )

    # 3. Catenary Main Suspension Cables + Fanning Diagonal Stay Cables + Vertical Suspenders
    bm_cables = bmesh.new()

    def catenary_z(x):
        """True hyperbolic cosine catenary dipping gracefully from tower saddle Z=34.8 m."""
        k = 0.032
        z_saddle = 34.8
        # Symmetric catenary arch dropping toward X = +-42
        sag = 21.5
        t = abs(x) / span_half
        # Catenary shape peaking smoothly at tower (x=0) and dipping to low point near mid-span (t=1)
        val = (math.cosh(k * span_half * (1.0 - t)) - 1.0) / (math.cosh(k * span_half) - 1.0)
        return z_saddle - sag * (1.0 - val)

    # 4 Main Catenary Suspension Cables
    n_cat_pts = 33
    for cy in cable_ys:
        pts = []
        for i in range(n_cat_pts):
            x = -span_half + (2.0 * span_half) * (i / (n_cat_pts - 1))
            pts.append(Vector((x, cy, catenary_z(x))))
        bm_add_tube_along_points(bm_cables, pts, 0.24, segments=8, mat_index=0)

        # Vertical Suspenders dropping from main cable to deck truss
        for sx in range(-38, 39, 4):
            if abs(sx) < 4.5:
                continue
            zc = catenary_z(float(sx))
            bm_add_cylinder(bm_cables, (float(sx), cy, zc), (float(sx), cy, z_deck + 1.55), 0.045, 0.045, segments=5, mat_index=0)

        # Iconic Roebling Fanning Diagonal Stay Cables radiating from tower saddle
        saddle_p = Vector((0.0, cy, 34.6))
        for dx in (-36, -30, -24, -18, -12, -7, 7, 12, 18, 24, 30, 36):
            deck_p = Vector((float(dx), cy, z_deck + 1.55))
            bm_add_cylinder(bm_cables, saddle_p, deck_p, 0.038, 0.038, segments=5, mat_index=0)

    finalize_bmesh_object(
        bm_cables, "Bridge_CatenaryAndStayCables", col, root,
        [mats["bridge_cable"]],
        smooth=True,
        box_uv_scale=0.1,
    )
    return root


# =============================================================================
# WORLD SKY, LIGHTING & HERO BEAUTY SHOTS (1..4)
# =============================================================================

def setup_world_sky(scene, horizon_rgb, mid_rgb, zenith_rgb, strength=1.0):
    """
    Blender 5.0.1 safe World shader:
    - Guards `if not world.node_tree:`
    - Configures ColorRamp elements[0] and elements[1] BEFORE calling elements.new(...)
    - Uses TexCoord.Generated.Z where horizon = 0.0
    """
    world = scene.world
    if world is None:
        world = bpy.data.worlds.new("NYC_World")
        scene.world = world
    world.use_nodes = True
    if not world.node_tree:
        return
    nt = world.node_tree
    nt.nodes.clear()

    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-680, 0)
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    sep.location = (-480, 0)
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.location = (-280, 0)
    mr.clamp = True
    mr.inputs["From Min"].default_value = 0.0   # Horizon is Z = 0.0
    mr.inputs["From Max"].default_value = 0.65
    mr.inputs["To Min"].default_value = 0.0
    mr.inputs["To Max"].default_value = 1.0

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.location = (-60, 0)
    # Configure elements[0] and elements[1] BEFORE calling elements.new(...)
    ramp.color_ramp.elements[0].position = 0.0
    ramp.color_ramp.elements[0].color = (*horizon_rgb, 1.0)
    ramp.color_ramp.elements[1].position = 1.0
    ramp.color_ramp.elements[1].color = (*zenith_rgb, 1.0)
    mid_el = ramp.color_ramp.elements.new(0.28)
    mid_el.color = (*mid_rgb, 1.0)

    bg = nt.nodes.new("ShaderNodeBackground")
    bg.location = (240, 0)
    bg.inputs["Strength"].default_value = strength

    out = nt.nodes.new("ShaderNodeOutputWorld")
    out.location = (460, 0)

    nt.links.new(tc.outputs["Generated"], sep.inputs["Vector"])
    nt.links.new(sep.outputs["Z"], mr.inputs["Value"])
    nt.links.new(mr.outputs["Result"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])


def clear_shot_rig(rig_col):
    for obj in list(rig_col.objects):
        bpy.data.objects.remove(obj, do_unlink=True)


def add_light(rig_col, name, light_type, loc, rot_deg, energy, color=(1.0, 1.0, 1.0), size=2.0, helper_fill=False):
    ldata = bpy.data.lights.new(name=name, type=light_type)
    ldata.energy = energy
    ldata.color = color
    if light_type == "AREA":
        ldata.size = size
    elif light_type == "SUN":
        ldata.angle = math.radians(size)
    elif light_type == "POINT":
        ldata.shadow_soft_size = size
    lobj = bpy.data.objects.new(name=name, object_data=ldata)
    lobj.location = loc
    lobj.rotation_euler = tuple(math.radians(a) for a in rot_deg)
    # Prevent specular blowout on helper fill lights
    if helper_fill:
        lobj.visible_glossy = False
    link_to_collection(lobj, rig_col)
    return lobj


def add_camera(rig_col, name, loc, target, lens=32.0):
    cdata = bpy.data.cameras.new(name=name)
    cdata.lens = lens
    cdata.clip_start = 0.2
    cdata.clip_end = 1500.0
    cobj = bpy.data.objects.new(name=name, object_data=cdata)
    cobj.location = Vector(loc)
    direction = Vector(target) - Vector(loc)
    cobj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    link_to_collection(cobj, rig_col)
    return cobj


def add_backdrop_plane(rig_col, name, size, z, mat):
    bm = bmesh.new()
    bm_add_box(bm, (0.0, 0.0, z - 0.1), (size, size, 0.2), mat_index=0)
    return finalize_bmesh_object(bm, name, rig_col, None, [mat], box_uv_scale=0.02)


def set_landmark_visibility_and_pos(roots, active_transforms):
    """Show only active landmarks and position their root empties; hide all others."""
    for lm_name, root_obj in roots.items():
        col = bpy.data.collections[lm_name]
        is_active = lm_name in active_transforms
        col.hide_render = not is_active
        col.hide_viewport = not is_active
        if is_active:
            pos, rot_z_deg = active_transforms[lm_name]
            root_obj.location = Vector(pos)
            root_obj.rotation_euler = (0.0, 0.0, math.radians(rot_z_deg))
        else:
            root_obj.location = Vector((0.0, 0.0, GROUND_Z))
            root_obj.rotation_euler = (0.0, 0.0, 0.0)


def render_shot(scene, shot_id, out_dir, roots, mats):
    rig_col = ensure_collection("LM_ShotRig")
    clear_shot_rig(rig_col)
    set_glass_export_mode(for_gltf=False)

    if shot_id == "1":
        # Shot 1: Times Square Bowtie Dusk/Night Hero Shot
        set_landmark_visibility_and_pos(roots, {"LM_TimesSquare": ((0.0, 0.0, 0.0), 0.0)})
        setup_world_sky(scene, (0.09, 0.06, 0.16), (0.03, 0.04, 0.11), (0.01, 0.015, 0.045), strength=0.75)
        scene.view_settings.exposure = -0.25
        # Soft twilight key + neon bounce helper fills (visible_glossy=False)
        add_light(rig_col, "TS_MoonKey", "SUN", (25, 40, 60), (48, 12, -145), 0.65, (0.65, 0.78, 1.0), size=3.0)
        add_light(rig_col, "TS_MagentaFill", "AREA", (-10, 20, 18), (62, 0, -55), 14000.0, (1.0, 0.25, 0.65), size=14.0, helper_fill=True)
        add_light(rig_col, "TS_CyanFill", "AREA", (12, 16, 22), (65, 0, 55), 12000.0, (0.20, 0.85, 1.0), size=14.0, helper_fill=True)
        add_light(rig_col, "TS_RubyStepsFill", "POINT", (0.0, 20.0, 4.2), (0, 0, 0), 3500.0, (1.0, 0.12, 0.12), size=3.0, helper_fill=True)
        cam = add_camera(rig_col, "Cam_Shot1", (10.5, 40.5, 6.2), (0.0, 6.0, 22.0), lens=26.0)
        out_path = os.path.join(out_dir, "shot_1_times_square.png")

    elif shot_id == "2":
        # Shot 2: Statue of Liberty Golden-Hour Harbor Hero Shot
        set_landmark_visibility_and_pos(roots, {"LM_StatueOfLiberty": ((0.0, 0.0, 0.0), 0.0)})
        add_backdrop_plane(rig_col, "Backdrop_HarborWater", 600.0, -0.05, mats["harbor_water"])
        setup_world_sky(scene, (0.95, 0.48, 0.18), (0.42, 0.36, 0.56), (0.09, 0.16, 0.34), strength=1.15)
        scene.view_settings.exposure = -0.1
        # Warm golden-hour key sun + cool harbor sky fill (visible_glossy=False)
        add_light(rig_col, "Lib_GoldenSun", "SUN", (-50, -60, 40), (68, 0, -42), 4.6, (1.0, 0.74, 0.44), size=1.4)
        add_light(rig_col, "Lib_SkyFill", "AREA", (42, -30, 38), (58, 0, 52), 18000.0, (0.52, 0.72, 1.0), size=24.0, helper_fill=True)
        add_light(rig_col, "Lib_TorchGlow", "POINT", (-3.28, -0.48, 60.8), (0, 0, 0), 4200.0, (1.0, 0.70, 0.25), size=1.2, helper_fill=True)
        cam = add_camera(rig_col, "Cam_Shot2", (28.0, -48.0, 14.5), (-0.5, 0.0, 33.0), lens=34.0)
        out_path = os.path.join(out_dir, "shot_2_statue_of_liberty.png")

    elif shot_id == "3":
        # Shot 3: Manhattan Skyline Trio (Empire State, One WTC, Chrysler)
        set_landmark_visibility_and_pos(
            roots,
            {
                "LM_EmpireState": ((-44.0, 2.0, 0.0), 8.0),
                "LM_OneWTC": ((0.0, -10.0, 0.0), 12.0),
                "LM_Chrysler": ((40.0, 6.0, 0.0), -10.0),
            },
        )
        add_backdrop_plane(rig_col, "Backdrop_SkylinePlinth", 700.0, -0.04, mats["plinth_dark"])
        setup_world_sky(scene, (0.92, 0.44, 0.16), (0.34, 0.30, 0.48), (0.07, 0.11, 0.26), strength=1.05)
        scene.view_settings.exposure = -0.15
        # Dramatic golden rim sun + soft frontal sky fill (visible_glossy=False)
        add_light(rig_col, "Sky_RimSun", "SUN", (100, 60, 70), (66, 0, 125), 5.2, (1.0, 0.70, 0.36), size=1.2)
        add_light(rig_col, "Sky_FrontFill", "AREA", (-40, -140, 70), (68, 0, -18), 85000.0, (0.58, 0.74, 1.0), size=48.0, helper_fill=True)
        cam = add_camera(rig_col, "Cam_Shot3", (6.0, -172.0, 40.0), (-2.0, 0.0, 58.0), lens=42.0)
        out_path = os.path.join(out_dir, "shot_3_manhattan_skyline.png")

    elif shot_id == "4":
        # Shot 4: Brooklyn Bridge Gothic Twin Arch & Cable Harp Dramatic Low Angle
        set_landmark_visibility_and_pos(roots, {"LM_BrooklynBridge": ((0.0, 0.0, 0.0), 0.0)})
        add_backdrop_plane(rig_col, "Backdrop_EastRiver", 600.0, -0.05, mats["harbor_water"])
        setup_world_sky(scene, (0.94, 0.56, 0.26), (0.38, 0.46, 0.66), (0.10, 0.18, 0.38), strength=1.1)
        scene.view_settings.exposure = -0.05
        # Low late-afternoon raking cross-light across Gothic masonry and steel cables
        add_light(rig_col, "Br_CrossSun", "SUN", (-60, -50, 35), (65, 0, -52), 4.8, (1.0, 0.78, 0.50), size=1.2)
        add_light(rig_col, "Br_CoolFill", "AREA", (35, -35, 30), (60, 0, 45), 16000.0, (0.56, 0.76, 1.0), size=24.0, helper_fill=True)
        cam = add_camera(rig_col, "Cam_Shot4", (-34.0, -25.0, 14.0), (1.5, 0.0, 21.5), lens=26.0)
        out_path = os.path.join(out_dir, "shot_4_brooklyn_bridge.png")
    else:
        raise ValueError(f"Unknown shot_id: {shot_id}")

    scene.camera = cam
    scene.render.filepath = os.path.abspath(out_path)
    print(f"[Render] Rendering Shot {shot_id} -> {out_path} ...")
    bpy.ops.render.render(write_still=True)
    print(f"[Render] Completed Shot {shot_id}: {out_path}")


# =============================================================================
# GLB EXPORT & SELF-VERIFYING METRICS JSON
# =============================================================================

LANDMARK_EXPORT_MAP = [
    ("LM_TimesSquare", "times_square_hero.glb", {"real_world_height_m": 110.6, "showcase_scale": 0.83}),
    ("LM_StatueOfLiberty", "statue_of_liberty.glb", {"real_world_height_m": 93.0, "showcase_scale": 0.67}),
    ("LM_EmpireState", "empire_state.glb", {"real_world_height_m": 443.2, "showcase_scale": 0.25}),
    ("LM_OneWTC", "one_wtc.glb", {"real_world_height_m": 541.3, "showcase_scale": 0.25}),
    ("LM_Chrysler", "chrysler.glb", {"real_world_height_m": 319.0, "showcase_scale": 0.25}),
    ("LM_BrooklynBridge", "brooklyn_bridge.glb", {"real_world_tower_height_m": 84.3, "showcase_scale": 0.41}),
]


def measure_collection_metrics(col):
    depsgraph = bpy.context.evaluated_depsgraph_get()
    total_tris = 0
    min_co = Vector((float("inf"), float("inf"), float("inf")))
    max_co = Vector((float("-inf"), float("-inf"), float("-inf")))

    for obj in col.all_objects:
        if obj.type != "MESH":
            continue
        eval_obj = obj.evaluated_get(depsgraph)
        mesh = eval_obj.to_mesh()
        mesh.calc_loop_triangles()
        total_tris += len(mesh.loop_triangles)
        mw = eval_obj.matrix_world
        for v in mesh.vertices:
            co = mw @ v.co
            min_co.x = min(min_co.x, co.x)
            min_co.y = min(min_co.y, co.y)
            min_co.z = min(min_co.z, co.z)
            max_co.x = max(max_co.x, co.x)
            max_co.y = max(max_co.y, co.y)
            max_co.z = max(max_co.z, co.z)
        eval_obj.to_mesh_clear()

    dims = [
        round(float(max_co.x - min_co.x), 3),
        round(float(max_co.y - min_co.y), 3),
        round(float(max_co.z - min_co.z), 3),
    ]
    return {
        "tris": int(total_tris),
        "dimensions_xyz_m": dims,
        "min_z_m": round(float(min_co.z), 4),
        "max_z_m": round(float(max_co.z), 4),
    }


def export_all_landmarks(out_dir, roots):
    # Reset all landmark roots to exact local origin (0, 0, 0)
    for lm_name, root_obj in roots.items():
        col = bpy.data.collections[lm_name]
        col.hide_render = False
        col.hide_viewport = False
        root_obj.location = Vector((0.0, 0.0, GROUND_Z))
        root_obj.rotation_euler = (0.0, 0.0, 0.0)
        root_obj.scale = (1.0, 1.0, 1.0)

    bpy.context.view_layer.update()

    # Switch glass to direct Principled BSDF for clean Three.js WebGL2 glTF PBR export
    set_glass_export_mode(for_gltf=True)

    # Detect Blender 5.0.1 glTF operator property names safely
    gltf_props = set(bpy.ops.export_scene.gltf.get_rna_type().properties.keys())

    metrics = {
        "blender_version": bpy.app.version_string,
        "total_tris": 0,
        "landmarks": {},
        "textures": TEXTURE_STATS,
    }

    for col_name, glb_name, extra_meta in LANDMARK_EXPORT_MAP:
        col = bpy.data.collections[col_name]
        lm_stats = measure_collection_metrics(col)
        lm_stats.update(extra_meta)
        lm_stats["glb_file"] = glb_name
        metrics["landmarks"][col_name] = lm_stats
        metrics["total_tris"] += lm_stats["tris"]

        bpy.ops.object.select_all(action="DESELECT")
        for obj in col.all_objects:
            obj.select_set(True)

        glb_path = os.path.abspath(os.path.join(out_dir, glb_name))
        export_kwargs = {
            "filepath": glb_path,
            "export_format": "GLB",
            "use_selection": True,
            "export_yup": True,
            "export_apply": True,
            "export_materials": "EXPORT",
            "export_texcoords": True,
            "export_normals": True,
        }
        if "export_colors" in gltf_props:
            export_kwargs["export_colors"] = True
        elif "export_vertex_color" in gltf_props:
            export_kwargs["export_vertex_color"] = "ACTIVE"
        if "export_image_format" in gltf_props:
            export_kwargs["export_image_format"] = "AUTO"

        bpy.ops.export_scene.gltf(**export_kwargs)
        size_kb = round(os.path.getsize(glb_path) / 1024.0, 1)
        lm_stats["glb_size_kb"] = size_kb
        print(
            f"[Export] {glb_name:24s} | tris={lm_stats['tris']:6d} | "
            f"dims={lm_stats['dimensions_xyz_m']} m | min_z={lm_stats['min_z_m']:.4f} m | {size_kb} KB"
        )

    # Restore Cycles LightPath glass
    set_glass_export_mode(for_gltf=False)

    metrics_path = os.path.abspath(os.path.join(out_dir, "nyc_landmarks_metrics.json"))
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"[Metrics] Total tris across 6 landmarks: {metrics['total_tris']} -> {metrics_path}")
    return metrics


# =============================================================================
# MAIN ENTRYPOINT
# =============================================================================

def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)

    print(f"=== NYC Velo Landmark Builder | Blender {bpy.app.version_string} ===")
    scene = reset_scene()
    configure_cycles(scene, args.samples, args.res_x, args.res_y)

    textures = build_all_textures(args.out)
    mats = build_materials(textures)

    roots = {
        "LM_TimesSquare": build_times_square(mats),
        "LM_StatueOfLiberty": build_statue_of_liberty(mats),
        "LM_EmpireState": build_empire_state(mats),
        "LM_OneWTC": build_one_wtc(mats),
        "LM_Chrysler": build_chrysler(mats),
        "LM_BrooklynBridge": build_brooklyn_bridge(mats),
    }

    if args.shot == "export":
        export_all_landmarks(args.out, roots)
    elif args.shot in ("1", "2", "3", "4"):
        render_shot(scene, args.shot, args.out, roots, mats)
    elif args.shot == "all":
        export_all_landmarks(args.out, roots)
        for s_id in ("1", "2", "3", "4"):
            render_shot(scene, s_id, args.out, roots, mats)

    print("=== NYC Velo Landmark Pipeline Complete ===")


if __name__ == "__main__":
    main()
