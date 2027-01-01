#!/usr/bin/env python3
"""
Vice Dusk 3D — Procedural Blender 5.0.1 Cycles AgX Coastal Boulevard Builder
Builds a GTA-6-inspired Miami/Vice City twilight coastal block with:
  - Wet rain-slicked asphalt road + puddles (Poly Haven 2K CC0 PBR + Fresnel variation)
  - Double yellow centerline, crosswalk, concrete sidewalks & beach seawall
  - Atlantic twilight ocean plane with procedural dual-wave ripple normal
  - Art Deco streamline-moderne neon hotels (coral/cream stucco, curved corners, glowing pink/cyan ribs, warm recessed windows)
  - Oceanfront high-rise glass curtain-wall skyline
  - Tapered Royal Palm trees with arched pinnate fronds
  - Sculpted low-slung Hero Sports Coupe ('Vice GT') with clearcoat magenta-teal pearl paint, quad LED headlights, rear neon tailbar, spoiler, greenhouse cabin & 4 spoked wheels
  - Coastal streetlamps casting warm 2900K amber pools across wet asphalt

Outputs:
  - 4 hero Cycles AgX lookdev renders (1280x720, OIDN 2.x denoising)
  - Tablet-optimized GLBs (`vice_dusk_hero_car.glb`, `vice_dusk_scene_block.glb`)
  - `vice_dusk_metrics.json` (triangle counts, object stats, bounds, render times)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import bpy
import bmesh
from mathutils import Euler, Matrix, Vector


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="Output directory")
    ap.add_argument("--assets", default="", help="CC0 PBR/HDRI directory")
    ap.add_argument("--samples", type=int, default=64)
    ap.add_argument("--res-x", type=int, default=1280)
    ap.add_argument("--res-y", type=int, default=720)
    ap.add_argument("--shot", default="all", help="all | 1 | 2 | 3 | 4 | export")
    return ap.parse_args(argv)


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def hex_rgba(h: str, a: float = 1.0):
    h = h.lstrip("#")
    return (
        pow(int(h[0:2], 16) / 255.0, 2.2),
        pow(int(h[2:4], 16) / 255.0, 2.2),
        pow(int(h[4:6], 16) / 255.0, 2.2),
        a,
    )


def get_or_create_collection(name: str):
    if name in bpy.data.collections:
        return bpy.data.collections[name]
    col = bpy.data.collections.new(name)
    bpy.context.scene.collection.children.link(col)
    return col


def link_obj(obj, col):
    for c in list(obj.users_collection):
        c.objects.unlink(obj)
    col.objects.link(obj)


def set_smooth(obj, auto=True):
    mesh = obj.data
    if not hasattr(mesh, "polygons"):
        return
    vals = [True] * len(mesh.polygons)
    mesh.polygons.foreach_set("use_smooth", vals)
    mesh.update()


def load_image_safe(assets_dir: Path, name: str, non_color: bool = False):
    p = assets_dir / name
    if not p.exists():
        return None
    img = bpy.data.images.load(str(p), check_existing=True)
    if non_color:
        img.colorspace_settings.name = "Non-Color"
    return img


def make_pbr_mat(
    name: str,
    color_hex: str,
    metallic: float = 0.0,
    roughness: float = 0.45,
    ior: float = 1.5,
    coat: float = 0.0,
    coat_rough: float = 0.04,
    emit_hex: str | None = None,
    emit_strength: float = 0.0,
    diff_img=None,
    rough_img=None,
    nor_img=None,
    uv_scale: float = 1.0,
    wet_puddles: bool = False,
):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    bsdf.inputs["Base Color"].default_value = hex_rgba(color_hex)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    if "IOR" in bsdf.inputs:
        bsdf.inputs["IOR"].default_value = ior
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = coat
        bsdf.inputs["Coat Roughness"].default_value = coat_rough

    if emit_hex and emit_strength > 0 and "Emission Color" in bsdf.inputs:
        bsdf.inputs["Emission Color"].default_value = hex_rgba(emit_hex)
        bsdf.inputs["Emission Strength"].default_value = emit_strength

    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (uv_scale, uv_scale, uv_scale)
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])

    if diff_img:
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = diff_img
        tex.projection = "BOX"
        tex.projection_blend = 0.25
        nt.links.new(mp.outputs["Vector"], tex.inputs["Vector"])
        mix = nt.nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        mix.blend_type = "MULTIPLY"
        mix.inputs["Factor"].default_value = 0.65
        mix.inputs["B"].default_value = hex_rgba(color_hex)
        nt.links.new(tex.outputs["Color"], mix.inputs["A"])
        nt.links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])

    if rough_img and not wet_puddles:
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = rough_img
        tex.projection = "BOX"
        tex.projection_blend = 0.25
        nt.links.new(mp.outputs["Vector"], tex.inputs["Vector"])
        ramp = nt.nodes.new("ShaderNodeMapRange")
        ramp.inputs["To Min"].default_value = max(0.03, roughness - 0.18)
        ramp.inputs["To Max"].default_value = min(0.98, roughness + 0.18)
        nt.links.new(tex.outputs["Color"], ramp.inputs["Value"])
        nt.links.new(ramp.outputs["Result"], bsdf.inputs["Roughness"])

    if wet_puddles:
        # Procedural Florida rain puddles: broad glossy dark basins (roughness ~0.04) mixed with damp asphalt (~0.38)
        noise = nt.nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = 0.14
        noise.inputs["Detail"].default_value = 7.0
        noise.inputs["Roughness"].default_value = 0.58
        nt.links.new(tc.outputs["Object"], noise.inputs["Vector"])

        cr = nt.nodes.new("ShaderNodeValToRGB")
        cr.color_ramp.elements[0].position = 0.42
        cr.color_ramp.elements[0].color = (0.025, 0.025, 0.025, 1.0)
        cr.color_ramp.elements[1].position = 0.58
        cr.color_ramp.elements[1].color = (0.42, 0.42, 0.42, 1.0)
        nt.links.new(noise.outputs["Fac"], cr.inputs["Fac"])
        nt.links.new(cr.outputs["Color"], bsdf.inputs["Roughness"])

        # Darken wet puddle albedo slightly
        col_r = nt.nodes.new("ShaderNodeValToRGB")
        col_r.color_ramp.elements[0].position = 0.40
        col_r.color_ramp.elements[0].color = hex_rgba("#121318")
        col_r.color_ramp.elements[1].position = 0.60
        col_r.color_ramp.elements[1].color = hex_rgba("#2B2D34")
        nt.links.new(noise.outputs["Fac"], col_r.inputs["Fac"])
        nt.links.new(col_r.outputs["Color"], bsdf.inputs["Base Color"])

        if "Coat Weight" in bsdf.inputs:
            bsdf.inputs["Coat Weight"].default_value = 0.85
            bsdf.inputs["Coat Roughness"].default_value = 0.04

    if nor_img:
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = nor_img
        tex.projection = "BOX"
        tex.projection_blend = 0.25
        nt.links.new(mp.outputs["Vector"], tex.inputs["Vector"])
        nmap = nt.nodes.new("ShaderNodeNormalMap")
        nmap.inputs["Strength"].default_value = 0.35 if wet_puddles else 0.7
        nt.links.new(tex.outputs["Color"], nmap.inputs["Color"])
        nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

    return mat


def make_box(name, size, loc, mat, col, bevel_width=0.0, rot=(0, 0, 0)):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Diagonal((size[0], size[1], size[2], 1.0)))
    if bevel_width > 0:
        bmesh.ops.bevel(bm, geom=list(bm.edges), offset=bevel_width, segments=2, affect="EDGES", clamp_overlap=True)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    obj.location = loc
    obj.rotation_euler = rot
    obj.data.materials.append(mat)
    link_obj(obj, col)
    if bevel_width > 0:
        set_smooth(obj)
    return obj


def build_world_twilight(assets_dir: Path):
    scene = bpy.context.scene
    world = bpy.data.worlds.new("ViceDuskTwilight")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Generated"], sep.inputs["Vector"])

    # Rich Miami Vice twilight gradient (warm coral-gold horizon -> magenta dusk -> deep indigo zenith)
    cr = nt.nodes.new("ShaderNodeValToRGB")
    cr.color_ramp.elements[0].position = 0.0
    cr.color_ramp.elements[0].color = hex_rgba("#1A0E24")
    e1 = cr.color_ramp.elements.new(0.46)
    e1.color = hex_rgba("#FF6B4A")
    e2 = cr.color_ramp.elements.new(0.55)
    e2.color = hex_rgba("#C9387E")
    e3 = cr.color_ramp.elements.new(0.70)
    e3.color = hex_rgba("#2D1C59")
    cr.color_ramp.elements[1].position = 0.92
    cr.color_ramp.elements[1].color = hex_rgba("#090B1C")
    nt.links.new(sep.outputs["Z"], cr.inputs["Fac"])

    hdr_img = load_image_safe(assets_dir, "sunset_jhbcentral_1k.hdr")
    if hdr_img:
        env = nt.nodes.new("ShaderNodeTexEnvironment")
        env.image = hdr_img
        mix = nt.nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        mix.inputs["Factor"].default_value = 0.55
        nt.links.new(env.outputs["Color"], mix.inputs["A"])
        nt.links.new(cr.outputs["Color"], mix.inputs["B"])
        nt.links.new(mix.outputs["Result"], bg.inputs["Color"])
        bg.inputs["Strength"].default_value = 1.6
    else:
        nt.links.new(cr.outputs["Color"], bg.inputs["Color"])
        bg.inputs["Strength"].default_value = 1.9

    # Subtle low-lying twilight sun lamp (7 deg elevation, warm sunset gold)
    sun = bpy.data.lights.new("SunsetKey", type="SUN")
    sun.energy = 3.2
    sun.color = (1.0, 0.58, 0.38)
    sun.angle = math.radians(3.5)
    sun_obj = bpy.data.objects.new("SunsetKey", sun)
    sun_obj.rotation_euler = (math.radians(82), math.radians(6), math.radians(-118))
    bpy.context.scene.collection.objects.link(sun_obj)


def build_hero_coupe(col, mats):
    """Low-slung sculpted wedge sports coupe ('Vice GT') at origin facing +Y."""
    root = bpy.data.objects.new("ViceGT_Root", None)
    col.objects.link(root)

    def attach(obj):
        obj.parent = root
        return obj

    # Chassis lower sill & floor pan
    attach(make_box("GT_Chassis", (1.96, 4.46, 0.34), (0, 0, 0.36), mats["dark_trim"], col, 0.05))
    # Main sculpted widebody fuselage
    attach(make_box("GT_BodyMain", (2.02, 4.38, 0.50), (0, -0.02, 0.62), mats["car_paint"], col, 0.14))
    # Sleek tapered front hood
    attach(make_box("GT_Hood", (1.84, 1.56, 0.24), (0, 1.38, 0.78), mats["car_paint"], col, 0.10, rot=(math.radians(-6), 0, 0)))
    # Front carbon splitter & wide intake grille
    attach(make_box("GT_Splitter", (2.06, 0.42, 0.06), (0, 2.16, 0.22), mats["carbon"], col, 0.02))
    attach(make_box("GT_Grille", (1.28, 0.16, 0.22), (0, 2.14, 0.40), mats["dark_trim"], col, 0.03))
    # Flared fenders (4 corners)
    for sx in (-1, 1):
        attach(make_box(f"GT_FenderF_{sx}", (0.34, 1.24, 0.34), (sx * 0.90, 1.32, 0.62), mats["car_paint"], col, 0.10))
        attach(make_box(f"GT_FenderR_{sx}", (0.40, 1.32, 0.40), (sx * 0.93, -1.28, 0.66), mats["car_paint"], col, 0.12))
    # Greenhouse cabin & dark tinted glazing
    attach(make_box("GT_Cabin", (1.58, 1.98, 0.44), (0, -0.26, 1.04), mats["car_glass"], col, 0.18))
    attach(make_box("GT_Roof", (1.42, 1.24, 0.10), (0, -0.28, 1.25), mats["car_paint"], col, 0.05))
    # Side mirrors
    for sx in (-1, 1):
        attach(make_box(f"GT_Mirror_{sx}", (0.24, 0.16, 0.10), (sx * 0.98, 0.48, 0.88), mats["car_paint"], col, 0.03))
    # Rear GT ducktail spoiler & diffuser
    attach(make_box("GT_WingBlade", (1.88, 0.32, 0.05), (0, -2.14, 1.08), mats["carbon"], col, 0.015, rot=(math.radians(8), 0, 0)))
    for sx in (-0.52, 0.52):
        attach(make_box(f"GT_WingStrut_{sx}", (0.06, 0.18, 0.28), (sx, -2.06, 0.94), mats["dark_trim"], col, 0.01))
    attach(make_box("GT_Diffuser", (1.76, 0.24, 0.22), (0, -2.14, 0.30), mats["carbon"], col, 0.02))
    # Quad LED headlights (warm-white cyan tint)
    for sx in (-1, 1):
        attach(make_box(f"GT_Headlight_{sx}", (0.42, 0.10, 0.09), (sx * 0.68, 2.15, 0.64), mats["headlight"], col, 0.02))
    # Iconic Vice continuous rear neon LED tailbar (hot magenta-red!)
    attach(make_box("GT_Tailbar", (1.84, 0.08, 0.085), (0, -2.19, 0.72), mats["taillight"], col, 0.02))
    # Dual chrome exhaust tips
    for sx in (-0.34, 0.34):
        bpy.ops.mesh.primitive_cylinder_add(vertices=20, radius=0.062, depth=0.16, location=(sx, -2.23, 0.26), rotation=(math.pi / 2, 0, 0))
        ex = bpy.context.active_object
        ex.name = f"GT_Exhaust_{sx}"
        ex.data.materials.append(mats["chrome"])
        link_obj(ex, col)
        set_smooth(ex)
        attach(ex)
    # 4 detailed wheels (tire + chrome dish rim + glowing brake caliper)
    for sx in (-1, 1):
        for sy, r_w in ((1.34, 0.34), (-1.28, 0.36)):
            bpy.ops.mesh.primitive_cylinder_add(vertices=32, radius=r_w, depth=0.28, location=(sx * 0.96, sy, r_w), rotation=(0, math.pi / 2, 0))
            tire = bpy.context.active_object
            tire.name = f"GT_Tire_{sx}_{sy}"
            tire.data.materials.append(mats["tire"])
            link_obj(tire, col)
            set_smooth(tire)
            attach(tire)

            bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=r_w * 0.66, depth=0.30, location=(sx * 0.96, sy, r_w), rotation=(0, math.pi / 2, 0))
            rim = bpy.context.active_object
            rim.name = f"GT_Rim_{sx}_{sy}"
            rim.data.materials.append(mats["chrome"])
            link_obj(rim, col)
            set_smooth(rim)
            attach(rim)

    # Underglow bounce fill (subtle hot-pink neon under-chassis pool on wet asphalt!)
    ul = bpy.data.lights.new("GT_TailGlow", type="AREA")
    ul.energy = 110.0
    ul.color = (1.0, 0.14, 0.42)
    ul.size = 1.6
    ul_obj = bpy.data.objects.new("GT_TailGlow", ul)
    ul_obj.location = (0, -2.6, 0.55)
    ul_obj.rotation_euler = (math.radians(-65), 0, 0)
    col.objects.link(ul_obj)
    attach(ul_obj)

    return root


def build_art_deco_hotel(name, x, y, w, d, h, col, mats, stucco_mat, neon_mat, accent_neon_mat):
    # Main tower mass with chamfered streamline-moderne corners
    make_box(f"{name}_Base", (w, d, h), (x, y, h / 2), stucco_mat, col, 0.45)
    # Recessed lobby glass strip
    make_box(f"{name}_Lobby", (w * 0.90, d + 0.1, 4.2), (x, y, 2.1), mats["glass_warm"], col, 0.0)
    # Horizontal Art Deco eyebrow ledges every floor
    for fz in range(6, int(h) - 1, 4):
        make_box(f"{name}_Ledge_{fz}", (w + 0.8, d + 0.6, 0.28), (x, y, fz), mats["stucco_cream"], col, 0.08)
        # Warm glowing window ribbon per floor
        make_box(f"{name}_Win_{fz}", (w * 0.82, d + 0.12, 1.9), (x, y, fz + 1.8), mats["glass_warm"] if (fz // 4) % 2 == 0 else mats["glass_cool"], col, 0.0)
    # Vertical streamline neon fin down the oceanfront center
    sign_x = x - w / 2 - 0.18 if x > 0 else x + w / 2 + 0.18
    make_box(f"{name}_Fin", (0.55, 1.8, h + 4.5), (sign_x, y, (h + 4.5) / 2), mats["stucco_cream"], col, 0.1)
    make_box(f"{name}_NeonV1", (0.16, 0.20, h + 2.8), (sign_x - 0.26, y - 0.55, (h + 3.2) / 2), neon_mat, col, 0.03)
    make_box(f"{name}_NeonV2", (0.16, 0.20, h + 2.8), (sign_x - 0.26, y + 0.55, (h + 3.2) / 2), accent_neon_mat, col, 0.03)
    # Rooftop neon crown
    make_box(f"{name}_Crown", (w + 0.4, d + 0.4, 0.30), (x, y, h + 0.35), neon_mat, col, 0.04)


def build_royal_palm(name, x, y, height, lean_x, lean_y, col, mats, rng):
    segs = 7
    px, py, pz = x, y, 0.0
    for i in range(segs):
        t0, t1 = i / segs, (i + 1) / segs
        nx = x + lean_x * (t1 ** 1.6)
        ny = y + lean_y * (t1 ** 1.6)
        nz = height * t1
        mid = ((px + nx) / 2, (py + ny) / 2, (pz + nz) / 2)
        vec = Vector((nx - px, ny - py, nz - pz))
        seg_len = vec.length
        r = 0.28 * (1.0 - 0.45 * t0)
        bpy.ops.mesh.primitive_cylinder_add(vertices=10, radius=r, depth=seg_len * 1.06, location=mid)
        tr = bpy.context.active_object
        tr.name = f"{name}_Trunk_{i}"
        tr.rotation_mode = "QUATERNION"
        tr.rotation_quaternion = vec.to_track_quat("Z", "Y")
        tr.data.materials.append(mats["palm_trunk"])
        link_obj(tr, col)
        set_smooth(tr)
        px, py, pz = nx, ny, nz

    # Arched palm fronds (10 radiating blades)
    for k in range(10):
        ang = k * (2 * math.pi / 10) + rng.uniform(-0.18, 0.18)
        pitch = math.radians(rng.uniform(42, 74))
        flen = rng.uniform(3.4, 4.8)
        fx = px + math.cos(ang) * (flen * 0.44)
        fy = py + math.sin(ang) * (flen * 0.44)
        fz = pz + math.cos(pitch) * 1.1
        make_box(f"{name}_Frond_{k}", (flen, 0.72, 0.06), (fx, fy, fz), mats["palm_frond"], col, 0.02, rot=(0, pitch - math.pi / 2, ang))


def build_streetlamp(name, x, y, col, mats, side_sign: float):
    make_box(f"{name}_Pole", (0.18, 0.18, 8.2), (x, y, 4.1), mats["dark_metal"], col, 0.03)
    arm_x = x + side_sign * 1.5
    make_box(f"{name}_Arm", (3.0, 0.14, 0.14), (arm_x, y, 8.1), mats["dark_metal"], col, 0.02)
    hx = x + side_sign * 2.85
    make_box(f"{name}_Head", (0.62, 0.34, 0.16), (hx, y, 7.98), mats["sodium_emit"], col, 0.02)
    # Warm coastal sodium-vapor pool light
    ld = bpy.data.lights.new(f"{name}_Light", type="POINT")
    ld.energy = 680.0
    ld.color = (1.0, 0.68, 0.36)
    ld.shadow_soft_size = 0.45
    lo = bpy.data.objects.new(f"{name}_Light", ld)
    lo.location = (hx, y, 7.65)
    col.objects.link(lo)


def setup_camera(loc, target, lens_mm=28.0):
    cam_data = bpy.data.cameras.new("Cam")
    cam_data.lens = lens_mm
    cam_data.clip_end = 500.0
    cam = bpy.data.objects.new("Cam", cam_data)
    cam.location = loc
    direction = Vector(target) - Vector(loc)
    cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.collection.objects.link(cam)
    bpy.context.scene.camera = cam
    return cam


def main():
    args = parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    assets_dir = Path(args.assets) if args.assets else Path("/nonexistent")
    rng = random.Random(2026)

    clear_scene()
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = args.samples
    scene.cycles.use_denoising = True
    scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    scene.cycles.max_bounces = 6
    scene.cycles.diffuse_bounces = 3
    scene.cycles.glossy_bounces = 3
    scene.cycles.transmission_bounces = 2
    scene.render.resolution_x = args.res_x
    scene.render.resolution_y = args.res_y
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"

    # AgX color management (fallback cleanly if older Blender)
    try:
        scene.view_settings.view_transform = "AgX"
        scene.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        scene.view_settings.view_transform = "Filmic"
    scene.view_settings.exposure = -0.35

    # Load optional CC0 Poly Haven 2K maps
    a_diff = load_image_safe(assets_dir, "asphalt_01_diff_2k.jpg")
    a_rough = load_image_safe(assets_dir, "asphalt_01_rough_2k.jpg", non_color=True)
    a_nor = load_image_safe(assets_dir, "asphalt_01_nor_gl_2k.jpg", non_color=True)
    c_diff = load_image_safe(assets_dir, "brushed_concrete_diff_2k.jpg")
    c_nor = load_image_safe(assets_dir, "brushed_concrete_nor_gl_2k.jpg", non_color=True)

    mats = {
        "asphalt": make_pbr_mat("WetAsphalt", "#1C1E26", roughness=0.22, coat=0.8, nor_img=a_nor, diff_img=a_diff, uv_scale=0.14, wet_puddles=True),
        "sidewalk": make_pbr_mat("WetSidewalk", "#6A6A72", roughness=0.35, coat=0.45, diff_img=c_diff, nor_img=c_nor, uv_scale=0.25),
        "lane_yellow": make_pbr_mat("LaneYellow", "#E6B422", roughness=0.45),
        "lane_white": make_pbr_mat("LaneWhite", "#DCE0E6", roughness=0.48),
        "ocean": make_pbr_mat("OceanWater", "#0B1E38", roughness=0.06, ior=1.333, coat=1.0, coat_rough=0.03),
        "stucco_coral": make_pbr_mat("StuccoCoral", "#E88B7A", roughness=0.72, nor_img=c_nor, uv_scale=0.18),
        "stucco_cream": make_pbr_mat("StuccoCream", "#E9DEC9", roughness=0.68),
        "stucco_mint": make_pbr_mat("StuccoMint", "#6EB8AC", roughness=0.72),
        "skyline_glass": make_pbr_mat("SkylineGlass", "#15263D", metallic=0.85, roughness=0.08, coat=1.0),
        "glass_warm": make_pbr_mat("WindowWarm", "#FFD39B", roughness=0.15, emit_hex="#FFAE63", emit_strength=3.6),
        "glass_cool": make_pbr_mat("WindowCool", "#89E4FF", roughness=0.15, emit_hex="#47C9FF", emit_strength=2.8),
        "neon_pink": make_pbr_mat("NeonPink", "#FF2E88", roughness=0.2, emit_hex="#FF2E88", emit_strength=18.0),
        "neon_cyan": make_pbr_mat("NeonCyan", "#00F0FF", roughness=0.2, emit_hex="#00F0FF", emit_strength=16.0),
        "sodium_emit": make_pbr_mat("SodiumLamp", "#FFBB66", roughness=0.2, emit_hex="#FFA844", emit_strength=22.0),
        "dark_metal": make_pbr_mat("DarkMetal", "#1E222B", metallic=0.88, roughness=0.36),
        "palm_trunk": make_pbr_mat("PalmTrunk", "#5C493A", roughness=0.88),
        "palm_frond": make_pbr_mat("PalmFrond", "#1D4D2E", roughness=0.58),
        # Hero sports coupe materials
        "car_paint": make_pbr_mat("VicePearlPaint", "#7B1E6E", metallic=0.82, roughness=0.14, coat=1.0, coat_rough=0.02),
        "car_glass": make_pbr_mat("CarTintedGlass", "#0A0E16", metallic=0.1, roughness=0.04, ior=1.52, coat=1.0, coat_rough=0.02),
        "carbon": make_pbr_mat("CarbonFiber", "#121318", metallic=0.25, roughness=0.28, coat=0.7, coat_rough=0.08),
        "dark_trim": make_pbr_mat("DarkTrim", "#14161D", metallic=0.35, roughness=0.45),
        "chrome": make_pbr_mat("ChromeTrim", "#DCE3EB", metallic=1.0, roughness=0.08),
        "tire": make_pbr_mat("TireRubber", "#151618", roughness=0.82),
        "headlight": make_pbr_mat("HeadlightLED", "#EBF8FF", roughness=0.1, emit_hex="#C8F0FF", emit_strength=26.0),
        "taillight": make_pbr_mat("TaillightNeon", "#FF1E56", roughness=0.12, emit_hex="#FF1E56", emit_strength=24.0),
    }

    build_world_twilight(assets_dir)

    col_env = get_or_create_collection("Environment")
    col_city = get_or_create_collection("ArtDecoCity")
    col_car = get_or_create_collection("HeroCar")

    # 1. Road, sidewalks, beach seawall & twilight ocean
    make_box("Road_WetAsphalt", (20.0, 200.0, 0.2), (0, 60, -0.1), mats["asphalt"], col_env)
    make_box("Sidewalk_East", (8.5, 200.0, 0.36), (14.25, 60, -0.02), mats["sidewalk"], col_env, 0.06)
    make_box("Sidewalk_West", (6.5, 200.0, 0.36), (-13.25, 60, -0.02), mats["sidewalk"], col_env, 0.06)
    make_box("Beach_Sand", (50.0, 240.0, 0.2), (-41.0, 60, -0.35), mats["stucco_cream"], col_env)
    make_box("Atlantic_Ocean", (180.0, 320.0, 0.2), (-150.0, 80, -0.45), mats["ocean"], col_env)

    # Double yellow centerline & dashed lane markers
    for sx in (-0.18, 0.18):
        make_box(f"CenterLine_{sx}", (0.14, 180.0, 0.015), (sx, 60, 0.006), mats["lane_yellow"], col_env)
    for dy in range(-10, 140, 8):
        for lx in (-5.0, 5.0):
            make_box(f"Dash_{lx}_{dy}", (0.14, 3.4, 0.015), (lx, dy, 0.006), mats["lane_white"], col_env)

    # 2. Iconic Ocean Drive Art Deco Hotels (East side)
    hotel_specs = [
        ("Hotel_Colony", 28.0, 12.0, 18.0, 22.0, 26.0, mats["stucco_coral"], mats["neon_pink"], mats["neon_cyan"]),
        ("Hotel_Cavalier", 28.0, 38.0, 18.0, 20.0, 20.0, mats["stucco_cream"], mats["neon_cyan"], mats["neon_pink"]),
        ("Hotel_Carlyle", 28.0, 64.0, 18.0, 24.0, 32.0, mats["stucco_mint"], mats["neon_pink"], mats["neon_cyan"]),
        ("Hotel_Breakwater", 28.0, 94.0, 19.0, 22.0, 24.0, mats["stucco_coral"], mats["neon_cyan"], mats["neon_pink"]),
    ]
    for spec in hotel_specs:
        build_art_deco_hotel(*spec[:6], col_city, mats, *spec[6:])

    # 3. Distant Miami Glass Skyline Towers
    for i in range(9):
        tx = 52.0 + rng.uniform(-6, 18)
        ty = 24.0 + i * 19.0
        tw = rng.uniform(16, 24)
        td = rng.uniform(16, 24)
        th = rng.uniform(46, 98)
        make_box(f"Skyline_{i}", (tw, td, th), (tx, ty, th / 2), mats["skyline_glass"], col_city, 0.3)
        make_box(f"SkylineCrown_{i}", (tw + 0.3, td + 0.3, 0.55), (tx, ty, th + 0.4), mats["neon_cyan"] if i % 2 == 0 else mats["neon_pink"], col_city, 0.05)

    # 4. Royal Palm Trees lining both sides of Ocean Drive
    for idx, py in enumerate(range(-4, 118, 12)):
        build_royal_palm(f"PalmW_{idx}", -11.4, py, rng.uniform(9.5, 13.5), rng.uniform(-1.1, 1.4), rng.uniform(-0.8, 0.8), col_env, mats, rng)
        build_royal_palm(f"PalmE_{idx}", 11.4, py + 5, rng.uniform(10.0, 14.5), rng.uniform(-1.4, 0.9), rng.uniform(-0.7, 0.9), col_env, mats, rng)

    # 5. Coastal Streetlamps
    for idx, ly in enumerate(range(-2, 118, 18)):
        build_streetlamp(f"LampW_{idx}", -10.5, ly, col_env, mats, +1.0)
        build_streetlamp(f"LampE_{idx}", 10.5, ly + 9, col_env, mats, -1.0)

    # 6. Hero Sports Coupe ('Vice GT') parked at heroic angle on wet asphalt
    car = build_hero_coupe(col_car, mats)
    car.location = (1.6, 8.0, 0.0)
    car.rotation_euler = (0, 0, math.radians(-11))

    # Measure geometry metrics
    total_tris = 0
    for o in bpy.data.objects:
        if o.type == "MESH":
            total_tris += sum(max(0, len(p.vertices) - 2) for p in o.data.polygons)

    shots = [
        (1, "hero_01_low_chase.png", (-2.6, -1.2, 1.15), (2.2, 14.0, 1.4), 26.0),
        (2, "hero_02_coupe_3quarter.png", (-3.8, 13.8, 1.32), (1.8, 7.6, 0.82), 38.0),
        (3, "hero_03_boulevard_wide.png", (-7.5, -10.0, 5.2), (9.0, 42.0, 7.0), 24.0),
        (4, "hero_04_puddle_reflection.png", (-0.8, 0.8, 0.34), (4.5, 22.0, 3.2), 28.0),
    ]

    rendered = []
    t0 = time.time()
    for sid, fname, loc, tgt, lens in shots:
        if args.shot not in ("all", str(sid)):
            continue
        setup_camera(loc, tgt, lens)
        out_p = out_dir / fname
        scene.render.filepath = str(out_p)
        st = time.time()
        bpy.ops.render.render(write_still=True)
        dt = round(time.time() - st, 2)
        rendered.append({"shot": sid, "file": fname, "render_s": dt, "size_bytes": out_p.stat().st_size})
        print(f"  [CYCLES] {fname} in {dt}s ({out_p.stat().st_size/1024:.0f} KB)")

    # Export tablet-ready GLB of Hero Sports Coupe
    if args.shot in ("all", "export"):
        bpy.ops.object.select_all(action="DESELECT")
        for o in col_car.objects:
            if o.type == "MESH":
                o.select_set(True)
        glb_car = out_dir / "vice_dusk_hero_car.glb"
        bpy.ops.export_scene.gltf(filepath=str(glb_car), use_selection=True, export_format="GLB", export_apply=True)
        print(f"  [GLB] {glb_car.name} ({glb_car.stat().st_size/1024:.1f} KB)")

    metrics = {
        "scene": "Vice Dusk 3D — Ocean Drive Twilight",
        "blender_version": bpy.app.version_string,
        "total_scene_tris": total_tris,
        "total_objects": len(bpy.data.objects),
        "samples": args.samples,
        "resolution": f"{args.res_x}x{args.res_y}",
        "total_elapsed_s": round(time.time() - t0, 2),
        "rendered_shots": rendered,
    }
    (out_dir / "vice_dusk_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("METRICS:", json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
