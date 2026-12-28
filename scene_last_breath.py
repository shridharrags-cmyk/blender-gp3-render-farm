#!/usr/bin/env python3
"""
THE LAST BREATH — 3D Cel-Shaded NPR Short Film ("Xiao / Miko" Style)
"What If Every Second You Held Your Breath Froze the World?"

384 frames @ 24 fps (16.0 seconds), 1920x1080 Full HD (or custom --res).
100% compatible with Blender 5.0.1 (GitHub Actions 8-shard farm) and Blender 3.4+ (local LookDev).

CLI:
  blender --background --python-exit-code 1 --python scene_last_breath.py -- \
      --start 1 --end 384 --out /path/to/frames/frame_ --samples 48 --res 1920x1080
  # Or fast multi-act lookdev keyframes:
  blender --background --python-exit-code 1 --python scene_last_breath.py -- \
      --frames 48,148,240,345 --out /path/to/lookdev/kf_ --samples 32 --res 1280x720
"""

import argparse
import math
import os
import struct
import sys
import zlib

import bpy
import bmesh
from mathutils import Euler, Matrix, Vector


# ---------------------------------------------------------------------------
# 1. Pure-Python Anti-Aliased 2D Face Sprite Generator (Zero External Deps)
# ---------------------------------------------------------------------------

def write_png_rgba(path, width, height, rgba_bytes):
    """Write an RGBA PNG using only Python stdlib (zlib + struct)."""
    def chunk(tag, data):
        return (
            struct.pack("!I", len(data))
            + tag
            + data
            + struct.pack("!I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    raw = bytearray()
    stride = width * 4
    for y in range(height):
        raw.append(0)
        row_start = y * stride
        raw.extend(rgba_bytes[row_start : row_start + stride])

    ihdr = struct.pack("!IIBBBBB", width, height, 8, 6, 0, 0, 0)
    idat = zlib.compress(bytes(raw), level=6)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")
    with open(path, "wb") as f:
        f.write(png)


def _blend_pixel(buf, w, h, x, y, r, g, b, a):
    if x < 0 or y < 0 or x >= w or y >= h or a <= 0.0:
        return
    idx = (y * w + x) * 4
    da = buf[idx + 3] / 255.0
    out_a = a + da * (1.0 - a)
    if out_a <= 1e-6:
        return
    dr, dg, db = buf[idx] / 255.0, buf[idx + 1] / 255.0, buf[idx + 2] / 255.0
    buf[idx] = int(max(0, min(255, ((r * a + dr * da * (1.0 - a)) / out_a) * 255)))
    buf[idx + 1] = int(max(0, min(255, ((g * a + dg * da * (1.0 - a)) / out_a) * 255)))
    buf[idx + 2] = int(max(0, min(255, ((b * a + db * da * (1.0 - a)) / out_a) * 255)))
    buf[idx + 3] = int(max(0, min(255, out_a * 255)))


def _draw_ellipse(buf, w, h, cx, cy, rx, ry, col, soft=1.8):
    x0 = max(0, int(cx - rx - soft - 2))
    x1 = min(w - 1, int(cx + rx + soft + 2))
    y0 = max(0, int(cy - ry - soft - 2))
    y1 = min(h - 1, int(cy + ry + soft + 2))
    r, g, b, a = col
    for y in range(y0, y1 + 1):
        dy = (y - cy) / max(ry, 1e-5)
        for x in range(x0, x1 + 1):
            dx = (x - cx) / max(rx, 1e-5)
            d = math.sqrt(dx * dx + dy * dy)
            edge = soft / max(min(rx, ry), 1.0)
            if d < 1.0 - edge:
                cov = 1.0
            elif d < 1.0 + edge:
                cov = (1.0 + edge - d) / (2.0 * edge)
            else:
                continue
            _blend_pixel(buf, w, h, x, y, r, g, b, a * cov)


def _draw_capsule(buf, w, h, x0, y0, x1, y1, radius, col, soft=1.5):
    minx = max(0, int(min(x0, x1) - radius - soft - 2))
    maxx = min(w - 1, int(max(x0, x1) + radius + soft + 2))
    miny = max(0, int(min(y0, y1) - radius - soft - 2))
    maxy = min(h - 1, int(max(y0, y1) + radius + soft + 2))
    vx, vy = x1 - x0, y1 - y0
    vlen2 = max(vx * vx + vy * vy, 1e-6)
    r, g, b, a = col
    for y in range(miny, maxy + 1):
        for x in range(minx, maxx + 1):
            t = max(0.0, min(1.0, ((x - x0) * vx + (y - y0) * vy) / vlen2))
            px, py = x0 + t * vx, y0 + t * vy
            d = math.hypot(x - px, y - py)
            if d < radius - soft:
                cov = 1.0
            elif d < radius + soft:
                cov = (radius + soft - d) / (2.0 * soft)
            else:
                continue
            _blend_pixel(buf, w, h, x, y, r, g, b, a * cov)


def _draw_arc(buf, w, h, cx, cy, radius, a0, a1, thickness, col):
    steps = 36
    pts = [
        (cx + radius * math.cos(a0 + (a1 - a0) * i / steps),
         cy + radius * math.sin(a0 + (a1 - a0) * i / steps))
        for i in range(steps + 1)
    ]
    for i in range(steps):
        _draw_capsule(buf, w, h, pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1], thickness, col)


def generate_face_textures(tex_dir):
    """Create crisp 512x512 Xiao-style 2D face decals (focused, smile, sentinel)."""
    os.makedirs(tex_dir, exist_ok=True)
    w = h = 512
    ink = (0.07, 0.07, 0.09, 1.0)
    white = (1.0, 1.0, 1.0, 1.0)
    blush = (0.95, 0.52, 0.56, 0.62)
    cyan_glow = (0.68, 0.90, 1.0, 1.0)

    paths = {}

    # 1. FOCUSED / DETERMINED (Acts 1 & 3)
    buf = bytearray(w * h * 4)
    _draw_ellipse(buf, w, h, 148, 304, 34, 17, blush, soft=8.0)
    _draw_ellipse(buf, w, h, 364, 304, 34, 17, blush, soft=8.0)
    _draw_ellipse(buf, w, h, 198, 250, 22, 34, ink)
    _draw_ellipse(buf, w, h, 314, 250, 22, 34, ink)
    _draw_ellipse(buf, w, h, 191, 236, 7, 9, white)
    _draw_ellipse(buf, w, h, 307, 236, 7, 9, white)
    _draw_capsule(buf, w, h, 162, 186, 226, 200, 9.5, ink)
    _draw_capsule(buf, w, h, 350, 186, 286, 200, 9.5, ink)
    _draw_capsule(buf, w, h, 232, 326, 280, 326, 7.5, ink)
    p = os.path.join(tex_dir, "face_focused.png")
    write_png_rgba(p, w, h, buf)
    paths["focused"] = p

    # 2. GENTLE SMILE / EXHALE (Act 4)
    buf = bytearray(w * h * 4)
    _draw_ellipse(buf, w, h, 144, 302, 38, 19, blush, soft=9.0)
    _draw_ellipse(buf, w, h, 368, 302, 38, 19, blush, soft=9.0)
    _draw_ellipse(buf, w, h, 198, 248, 23, 35, ink)
    _draw_ellipse(buf, w, h, 314, 248, 23, 35, ink)
    _draw_ellipse(buf, w, h, 190, 234, 8, 10, white)
    _draw_ellipse(buf, w, h, 306, 234, 8, 10, white)
    _draw_capsule(buf, w, h, 166, 190, 224, 184, 8.5, ink)
    _draw_capsule(buf, w, h, 346, 190, 288, 184, 8.5, ink)
    _draw_arc(buf, w, h, 256, 302, 38, math.radians(28), math.radians(152), 7.5, ink)
    p = os.path.join(tex_dir, "face_smile.png")
    write_png_rgba(p, w, h, buf)
    paths["smile"] = p

    # 3. SENTINEL VISOR FACE
    buf = bytearray(w * h * 4)
    _draw_ellipse(buf, w, h, 256, 256, 215, 215, (0.04, 0.07, 0.12, 1.0), soft=6.0)
    _draw_ellipse(buf, w, h, 256, 256, 178, 178, cyan_glow, soft=8.0)
    _draw_ellipse(buf, w, h, 206, 250, 18, 28, (0.14, 0.19, 0.28, 1.0))
    _draw_ellipse(buf, w, h, 306, 250, 18, 28, (0.14, 0.19, 0.28, 1.0))
    _draw_capsule(buf, w, h, 174, 204, 232, 206, 8.0, (0.14, 0.19, 0.28, 1.0))
    _draw_capsule(buf, w, h, 338, 204, 280, 206, 8.0, (0.14, 0.19, 0.28, 1.0))
    _draw_ellipse(buf, w, h, 256, 326, 20, 16, (0.14, 0.19, 0.28, 1.0))
    p = os.path.join(tex_dir, "face_sentinel.png")
    write_png_rgba(p, w, h, buf)
    paths["sentinel"] = p

    return paths


# ---------------------------------------------------------------------------
# 2. Blender Version-Safe Helpers & NPR Cel Shader Library (Cycles CPU)
# ---------------------------------------------------------------------------

BLENDER_MAJOR = bpy.app.version[0]


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def set_color_management(scene):
    scene.view_settings.view_transform = "AgX" if BLENDER_MAJOR >= 4 else "Filmic"
    try:
        scene.view_settings.look = "AgX - Medium High Contrast" if BLENDER_MAJOR >= 4 else "Medium High Contrast"
    except Exception:
        scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.05


def get_or_create_ink_material():
    """Backface-culled dark comic ink material for Cycles Inverted-Hull outlines."""
    name = "M_ComicInk_Hull"
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    mix = nt.nodes.new("ShaderNodeMixShader")
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    trans = nt.nodes.new("ShaderNodeBsdfTransparent")
    emit = nt.nodes.new("ShaderNodeEmission")
    emit.inputs["Color"].default_value = (0.012, 0.015, 0.025, 1.0)
    emit.inputs["Strength"].default_value = 1.0

    nt.links.new(geom.outputs["Backfacing"], mix.inputs["Fac"])
    nt.links.new(emit.outputs["Emission"], mix.inputs[1])
    nt.links.new(trans.outputs["BSDF"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    return mat


def add_ink_outline(obj, thickness=0.014):
    """Apply crisp Cycles-compatible Inverted-Hull comic ink outline."""
    if obj.type != "MESH" or len(obj.data.materials) == 0:
        return
    ink_mat = get_or_create_ink_material()
    if ink_mat.name not in [m.name for m in obj.data.materials if m]:
        obj.data.materials.append(ink_mat)
    ink_idx = [m.name for m in obj.data.materials].index(ink_mat.name)

    mod = obj.modifiers.new("InkOutline", "SOLIDIFY")
    mod.thickness = thickness
    mod.offset = 1.0
    mod.use_flip_normals = True
    mod.material_offset = ink_idx
    mod.use_rim = False


def make_cel_material(
    name,
    base_rgb,
    shadow_rgb=None,
    rim_rgb=(1.0, 0.42, 0.16),
    rim_strength=0.85,
    key_dir=(0.55, -0.50, 0.66),
    rim_dir=(0.78, 0.25, 0.55),
    grunge_amount=0.10,
    grunge_scale=10.0,
    glossy_mix=0.06,
):
    """Analytical Cycles NPR Cel Shader with warm Fresnel rim + painted surface tooth."""
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    if shadow_rgb is None:
        shadow_rgb = (base_rgb[0] * 0.46, base_rgb[1] * 0.50, min(1.0, base_rgb[2] * 0.62 + 0.04))

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    texcoord = nt.nodes.new("ShaderNodeTexCoord")

    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = grunge_scale
    noise.inputs["Detail"].default_value = 6.0
    noise.inputs["Roughness"].default_value = 0.65
    nt.links.new(texcoord.outputs["Object"], noise.inputs["Vector"])

    kd = Vector(key_dir).normalized()
    dot_key = nt.nodes.new("ShaderNodeVectorMath")
    dot_key.operation = "DOT_PRODUCT"
    dot_key.inputs[1].default_value = (kd.x, kd.y, kd.z)
    nt.links.new(geom.outputs["Normal"], dot_key.inputs[0])

    grunge_add = nt.nodes.new("ShaderNodeMath")
    grunge_add.operation = "MULTIPLY_ADD"
    grunge_add.inputs[1].default_value = grunge_amount
    nt.links.new(noise.outputs["Fac"], grunge_add.inputs[0])
    nt.links.new(dot_key.outputs["Value"], grunge_add.inputs[2])

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.interpolation = "LINEAR"
    ramp.color_ramp.elements[0].position = 0.02
    ramp.color_ramp.elements[0].color = (*shadow_rgb, 1.0)
    ramp.color_ramp.elements[1].position = 0.14
    ramp.color_ramp.elements[1].color = (*base_rgb, 1.0)
    nt.links.new(grunge_add.outputs["Value"], ramp.inputs["Fac"])

    if BLENDER_MAJOR >= 4:
        tooth_mix = nt.nodes.new("ShaderNodeMix")
        tooth_mix.data_type = "RGBA"
        tooth_mix.blend_type = "MULTIPLY"
        tooth_mix.inputs["Factor"].default_value = grunge_amount * 1.4
        nt.links.new(ramp.outputs["Color"], tooth_mix.inputs[6])
        nt.links.new(noise.outputs["Color"], tooth_mix.inputs[7])
        cel_col_out = tooth_mix.outputs[2]
    else:
        tooth_mix = nt.nodes.new("ShaderNodeMixRGB")
        tooth_mix.blend_type = "MULTIPLY"
        tooth_mix.inputs["Fac"].default_value = grunge_amount * 1.4
        nt.links.new(ramp.outputs["Color"], tooth_mix.inputs["Color1"])
        nt.links.new(noise.outputs["Color"], tooth_mix.inputs["Color2"])
        cel_col_out = tooth_mix.outputs["Color"]

    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.38
    rim_ramp = nt.nodes.new("ShaderNodeValToRGB")
    rim_ramp.color_ramp.elements[0].position = 0.44
    rim_ramp.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
    rim_ramp.color_ramp.elements[1].position = 0.62
    rim_ramp.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)
    nt.links.new(lw.outputs["Facing"], rim_ramp.inputs["Fac"])

    rd = Vector(rim_dir).normalized()
    dot_rim = nt.nodes.new("ShaderNodeVectorMath")
    dot_rim.operation = "DOT_PRODUCT"
    dot_rim.inputs[1].default_value = (rd.x, rd.y, rd.z)
    nt.links.new(geom.outputs["Normal"], dot_rim.inputs[0])

    rim_dir_ramp = nt.nodes.new("ShaderNodeValToRGB")
    rim_dir_ramp.color_ramp.elements[0].position = -0.05
    rim_dir_ramp.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
    rim_dir_ramp.color_ramp.elements[1].position = 0.35
    rim_dir_ramp.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)
    nt.links.new(dot_rim.outputs["Value"], rim_dir_ramp.inputs["Fac"])

    rim_mask = nt.nodes.new("ShaderNodeMath")
    rim_mask.operation = "MULTIPLY"
    nt.links.new(rim_ramp.outputs["Color"], rim_mask.inputs[0])
    nt.links.new(rim_dir_ramp.outputs["Color"], rim_mask.inputs[1])

    rim_scaled = nt.nodes.new("ShaderNodeMath")
    rim_scaled.operation = "MULTIPLY"
    rim_scaled.inputs[1].default_value = rim_strength
    nt.links.new(rim_mask.outputs["Value"], rim_scaled.inputs[0])

    if BLENDER_MAJOR >= 4:
        rim_add = nt.nodes.new("ShaderNodeMix")
        rim_add.data_type = "RGBA"
        rim_add.blend_type = "ADD"
        nt.links.new(rim_scaled.outputs["Value"], rim_add.inputs["Factor"])
        nt.links.new(cel_col_out, rim_add.inputs[6])
        rim_add.inputs[7].default_value = (*rim_rgb, 1.0)
        final_col_out = rim_add.outputs[2]
    else:
        rim_add = nt.nodes.new("ShaderNodeMixRGB")
        rim_add.blend_type = "ADD"
        nt.links.new(rim_scaled.outputs["Value"], rim_add.inputs["Fac"])
        nt.links.new(cel_col_out, rim_add.inputs["Color1"])
        rim_add.inputs["Color2"].default_value = (*rim_rgb, 1.0)
        final_col_out = rim_add.outputs["Color"]

    emit = nt.nodes.new("ShaderNodeEmission")
    emit.inputs["Strength"].default_value = 0.92
    nt.links.new(final_col_out, emit.inputs["Color"])

    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.45 if glossy_mix > 0 else 0.75
    nt.links.new(final_col_out, bsdf.inputs["Base Color"])

    sh_mix = nt.nodes.new("ShaderNodeMixShader")
    sh_mix.inputs["Fac"].default_value = 0.68
    nt.links.new(bsdf.outputs["BSDF"], sh_mix.inputs[1])
    nt.links.new(emit.outputs["Emission"], sh_mix.inputs[2])
    nt.links.new(sh_mix.outputs["Shader"], out.inputs["Surface"])
    return mat


def make_emissive_material(name, rgb, strength=6.0):
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    emit = nt.nodes.new("ShaderNodeEmission")
    emit.inputs["Color"].default_value = (*rgb, 1.0)
    emit.inputs["Strength"].default_value = strength
    nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])
    return mat


def make_face_decal_material(name, png_path, is_emissive=False, emit_strength=2.2):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    tex = nt.nodes.new("ShaderNodeTexImage")
    img = bpy.data.images.load(png_path, check_existing=True)
    img.pack()
    tex.image = img
    tex.extension = "CLIP"

    trans = nt.nodes.new("ShaderNodeBsdfTransparent")
    emit = nt.nodes.new("ShaderNodeEmission")
    emit.inputs["Strength"].default_value = emit_strength if is_emissive else 0.95
    nt.links.new(tex.outputs["Color"], emit.inputs["Color"])

    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(tex.outputs["Alpha"], mix.inputs["Fac"])
    nt.links.new(trans.outputs["BSDF"], mix.inputs[1])
    nt.links.new(emit.outputs["Emission"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    return mat


def make_dome_floor_material():
    """Glossy cel-painted riveted metal deck with real raytraced reflections."""
    mat = bpy.data.materials.new("M_DomeFloor")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    texcoord = nt.nodes.new("ShaderNodeTexCoord")

    brick = nt.nodes.new("ShaderNodeTexBrick")
    brick.inputs["Scale"].default_value = 0.28
    brick.inputs["Mortar Size"].default_value = 0.015
    brick.inputs["Mortar Smooth"].default_value = 0.05
    brick.inputs["Color1"].default_value = (0.14, 0.21, 0.34, 1.0)
    brick.inputs["Color2"].default_value = (0.11, 0.17, 0.29, 1.0)
    brick.inputs["Mortar"].default_value = (0.015, 0.02, 0.035, 1.0)
    nt.links.new(texcoord.outputs["Object"], brick.inputs["Vector"])

    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 1.6
    noise.inputs["Detail"].default_value = 7.0
    noise.inputs["Roughness"].default_value = 0.65
    nt.links.new(texcoord.outputs["Object"], noise.inputs["Vector"])

    rough_ramp = nt.nodes.new("ShaderNodeValToRGB")
    rough_ramp.color_ramp.elements[0].position = 0.25
    rough_ramp.color_ramp.elements[0].color = (0.10, 0.10, 0.10, 1.0)
    rough_ramp.color_ramp.elements[1].position = 0.78
    rough_ramp.color_ramp.elements[1].color = (0.34, 0.34, 0.34, 1.0)
    nt.links.new(noise.outputs["Fac"], rough_ramp.inputs["Fac"])

    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Metallic"].default_value = 0.35
    nt.links.new(brick.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(rough_ramp.outputs["Color"], bsdf.inputs["Roughness"])

    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


# ---------------------------------------------------------------------------
# 3. Geometry Builders
# ---------------------------------------------------------------------------

def smooth_shade(obj):
    if obj.type != "MESH":
        return
    for p in obj.data.polygons:
        p.use_smooth = True


def add_curved_face_decal(name, parent, radius, mat, offset_deg_x=0.0, offset_deg_z=0.0, size=0.30):
    mesh = bpy.data.meshes.new(name)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)

    bm = bmesh.new()
    segs = 12
    uv_layer = bm.loops.layers.uv.new("UVMap")
    r = radius + 0.004
    verts = []
    for iy in range(segs + 1):
        v = iy / segs
        lat = (v - 0.5) * size * 2.2 + math.radians(offset_deg_x)
        row = []
        for ix in range(segs + 1):
            u = ix / segs
            lon = (u - 0.5) * size * 2.2 + math.radians(offset_deg_z)
            x = r * math.sin(lon) * math.cos(lat)
            y = -r * math.cos(lon) * math.cos(lat)
            z = r * math.sin(lat)
            row.append(bm.verts.new((x, y, z)))
        verts.append(row)

    for iy in range(segs):
        for ix in range(segs):
            f = bm.faces.new((verts[iy][ix], verts[iy][ix + 1], verts[iy + 1][ix + 1], verts[iy + 1][ix]))
            u0, u1 = ix / segs, (ix + 1) / segs
            v0, v1 = iy / segs, (iy + 1) / segs
            for loop, (u, v) in zip(f.loops, [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]):
                loop[uv_layer].uv = (u, v)

    bm.to_mesh(mesh)
    bm.free()
    obj.data.materials.append(mat)
    smooth_shade(obj)
    obj.parent = parent
    return obj


def build_hero_character(face_paths):
    root = bpy.data.objects.new("Hero_Root", None)
    bpy.context.collection.objects.link(root)
    root.location = (0.0, 0.0, 0.0)

    m_head = make_cel_material("M_HeroHead", (0.94, 0.94, 0.97), (0.64, 0.67, 0.78), rim_rgb=(1.0, 0.36, 0.12), rim_strength=2.1, grunge_amount=0.04)
    m_skin = make_cel_material("M_HeroSkin", (0.94, 0.78, 0.74), (0.66, 0.49, 0.54), rim_rgb=(1.0, 0.48, 0.22), rim_strength=0.95, grunge_amount=0.06)
    m_tank = make_cel_material("M_HeroTank", (0.88, 0.90, 0.95), (0.54, 0.60, 0.72), rim_rgb=(0.95, 0.52, 0.25), rim_strength=0.75, grunge_amount=0.09)
    m_pants = make_cel_material("M_HeroPants", (0.20, 0.23, 0.31), (0.09, 0.11, 0.18), rim_rgb=(0.45, 0.72, 1.0), rim_strength=0.65, grunge_amount=0.12)
    m_boot = make_cel_material("M_HeroBoot", (0.10, 0.11, 0.15), (0.04, 0.05, 0.08), rim_rgb=(0.55, 0.80, 1.0), rim_strength=0.55, grunge_amount=0.08)
    m_sole = make_cel_material("M_HeroSole", (0.92, 0.92, 0.95), (0.65, 0.68, 0.76), rim_rgb=(0.8, 0.9, 1.0), rim_strength=0.4, grunge_amount=0.04)
    m_gold = make_cel_material("M_BrassGold", (0.96, 0.72, 0.24), (0.58, 0.36, 0.10), rim_rgb=(1.0, 0.90, 0.55), rim_strength=1.0, grunge_amount=0.05)

    def make_part(kind, name, loc, scale, rot=(0, 0, 0), mat=m_skin, outline=0.013, parent=root):
        if kind == "sphere":
            bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=20, radius=1.0, location=loc)
        elif kind == "cyl":
            bpy.ops.mesh.primitive_cylinder_add(vertices=20, radius=1.0, depth=2.0, location=loc)
        else:
            bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
        obj = bpy.context.active_object
        obj.name = name
        obj.scale = scale
        obj.rotation_euler = rot
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        obj.data.materials.append(mat)
        smooth_shade(obj)
        if outline > 0:
            add_ink_outline(obj, thickness=outline)
        obj.parent = parent
        return obj

    upper = bpy.data.objects.new("Hero_Upper", None)
    bpy.context.collection.objects.link(upper)
    upper.location = (0.0, 0.0, 0.96)
    upper.parent = root

    for side, sx in [("L", -0.15), ("R", 0.15)]:
        make_part("cyl", f"Hero_Thigh_{side}", (sx, 0.0, 0.70), (0.115, 0.125, 0.24), mat=m_pants, outline=0.013)
        make_part("cyl", f"Hero_Shin_{side}", (sx * 1.06, 0.02, 0.34), (0.095, 0.105, 0.22), mat=m_pants, outline=0.013)
        make_part("cube", f"Hero_BootUpper_{side}", (sx * 1.06, -0.02, 0.12), (0.16, 0.26, 0.14), mat=m_boot, outline=0.011)
        make_part("cube", f"Hero_BootSole_{side}", (sx * 1.06, -0.02, 0.03), (0.18, 0.29, 0.06), mat=m_sole, outline=0.009)

    make_part("cyl", "Hero_Hips", (0.0, 0.0, 0.93), (0.22, 0.15, 0.09), mat=m_pants, outline=0.013)
    make_part("cyl", "Hero_Belt", (0.0, 0.0, 0.99), (0.228, 0.158, 0.032), mat=m_boot, outline=0.009)
    make_part("cube", "Hero_BeltBuckle", (0.0, -0.16, 0.99), (0.075, 0.025, 0.055), mat=m_gold, outline=0.006)

    make_part("cyl", "Hero_Torso", (0.0, 0.0, 0.24), (0.24, 0.16, 0.24), mat=m_tank, outline=0.014, parent=upper)
    make_part("sphere", "Hero_Chest", (0.0, -0.02, 0.38), (0.27, 0.18, 0.18), mat=m_tank, outline=0.014, parent=upper)
    make_part("cyl", "Hero_Neck", (0.0, 0.0, 0.54), (0.075, 0.075, 0.09), mat=m_skin, outline=0.010, parent=upper)

    make_part("cyl", "Hero_PendantCordL", (-0.07, -0.16, 0.37), (0.008, 0.008, 0.14), rot=(0.08, -0.35, 0.0), mat=m_boot, outline=0.0, parent=upper)
    make_part("cyl", "Hero_PendantCordR", (0.07, -0.16, 0.37), (0.008, 0.008, 0.14), rot=(0.08, 0.35, 0.0), mat=m_boot, outline=0.0, parent=upper)
    make_part("cyl", "Hero_Stopwatch", (0.0, -0.185, 0.24), (0.052, 0.052, 0.016), rot=(math.radians(90), 0, 0), mat=m_gold, outline=0.007, parent=upper)

    arms = {}
    for side, sx in [("L", -0.33), ("R", 0.33)]:
        pivot = bpy.data.objects.new(f"Hero_ArmPivot_{side}", None)
        bpy.context.collection.objects.link(pivot)
        pivot.location = (sx, 0.0, 0.42)
        pivot.parent = upper
        arms[side] = pivot
        make_part("sphere", f"Hero_Deltoid_{side}", (0.0, 0.0, 0.0), (0.12, 0.115, 0.12), mat=m_skin, outline=0.012, parent=pivot)
        make_part("cyl", f"Hero_UpperArm_{side}", (sx * 0.08, 0.0, -0.16), (0.088, 0.088, 0.14), mat=m_skin, outline=0.012, parent=pivot)
        make_part("cyl", f"Hero_Forearm_{side}", (sx * 0.12, -0.06, -0.40), (0.078, 0.078, 0.14), rot=(math.radians(24), 0, 0), mat=m_skin, outline=0.012, parent=pivot)
        make_part("sphere", f"Hero_Hand_{side}", (sx * 0.14, -0.13, -0.56), (0.095, 0.085, 0.095), mat=m_skin, outline=0.011, parent=pivot)

    head_pivot = bpy.data.objects.new("Hero_HeadPivot", None)
    bpy.context.collection.objects.link(head_pivot)
    head_pivot.location = (0.0, 0.0, 0.87)
    head_pivot.parent = upper

    head = make_part("sphere", "Hero_HeadSphere", (0.0, 0.0, 0.0), (0.31, 0.30, 0.31), mat=m_head, outline=0.016, parent=head_pivot)

    m_face_focused = make_face_decal_material("M_FaceFocused", face_paths["focused"])
    m_face_smile = make_face_decal_material("M_FaceSmile", face_paths["smile"])
    decal_focused = add_curved_face_decal("Hero_Face_Focused", head, 0.31, m_face_focused, size=0.72)
    decal_smile = add_curved_face_decal("Hero_Face_Smile", head, 0.31, m_face_smile, size=0.72)

    return {
        "root": root,
        "upper": upper,
        "head": head_pivot,
        "arms": arms,
        "face_focused": decal_focused,
        "face_smile": decal_smile,
    }


def build_sentinel_character(name, loc, rot_z, face_paths):
    root = bpy.data.objects.new(name, None)
    bpy.context.collection.objects.link(root)
    root.location = loc
    root.rotation_euler = (0.0, 0.0, rot_z)

    m_armor = make_cel_material("M_SentinelArmor", (0.28, 0.32, 0.40), (0.10, 0.12, 0.18), rim_rgb=(0.35, 0.85, 1.0), rim_strength=0.95, grunge_amount=0.10)
    m_dark = make_cel_material("M_SentinelDark", (0.10, 0.12, 0.17), (0.04, 0.05, 0.08), rim_rgb=(0.35, 0.85, 1.0), rim_strength=0.55, grunge_amount=0.08)
    m_gold = make_cel_material("M_SentinelGold", (0.95, 0.78, 0.22), (0.55, 0.40, 0.08), rim_rgb=(1.0, 0.9, 0.5), rim_strength=0.8)

    def part(kind, pname, ploc, scale, rot=(0, 0, 0), mat=m_armor, outline=0.013):
        if kind == "sphere":
            bpy.ops.mesh.primitive_uv_sphere_add(segments=28, ring_count=18, radius=1.0, location=ploc)
        elif kind == "cyl":
            bpy.ops.mesh.primitive_cylinder_add(vertices=18, radius=1.0, depth=2.0, location=ploc)
        else:
            bpy.ops.mesh.primitive_cube_add(size=1.0, location=ploc)
        o = bpy.context.active_object
        o.name = f"{name}_{pname}"
        o.scale = scale
        o.rotation_euler = rot
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        o.data.materials.append(mat)
        smooth_shade(o)
        if outline > 0:
            add_ink_outline(o, thickness=outline)
        o.parent = root
        return o

    for sx in (-0.15, 0.15):
        part("cyl", f"Leg_{sx}", (sx, 0, 0.48), (0.105, 0.11, 0.42), mat=m_dark)
        part("cube", f"Boot_{sx}", (sx, -0.03, 0.08), (0.15, 0.25, 0.15), mat=m_armor)
    part("cube", "Torso", (0, 0, 1.18), (0.48, 0.30, 0.56), mat=m_armor)
    part("sphere", "PauldronL", (-0.34, 0, 1.38), (0.15, 0.14, 0.13), mat=m_armor)
    part("sphere", "PauldronR", (0.34, 0, 1.38), (0.15, 0.14, 0.13), mat=m_armor)
    part("cyl", "ArmL", (-0.34, -0.18, 1.24), (0.075, 0.075, 0.26), rot=(math.radians(65), 0, 0), mat=m_dark)
    part("cyl", "ArmR", (0.34, -0.18, 1.24), (0.075, 0.075, 0.26), rot=(math.radians(65), 0, 0), mat=m_dark)
    helmet = part("sphere", "Helmet", (0, 0, 1.72), (0.27, 0.27, 0.27), mat=m_dark, outline=0.016)
    part("cyl", "EarPodL", (-0.27, 0, 1.72), (0.055, 0.055, 0.04), rot=(0, math.radians(90), 0), mat=m_gold, outline=0.008)
    part("cyl", "EarPodR", (0.27, 0, 1.72), (0.055, 0.055, 0.04), rot=(0, math.radians(90), 0), mat=m_gold, outline=0.008)

    m_visor = make_face_decal_material(f"M_Visor_{name}", face_paths["sentinel"], is_emissive=True, emit_strength=2.6)
    add_curved_face_decal(f"{name}_VisorFace", helmet, 0.27, m_visor, size=0.58)
    return root


def build_abyssal_dome():
    dome_col = bpy.data.collections.new("Environment")
    bpy.context.scene.collection.children.link(dome_col)

    bpy.ops.mesh.primitive_cylinder_add(vertices=64, radius=26.0, depth=0.2, location=(0, 0, -0.1))
    floor = bpy.context.active_object
    floor.name = "Dome_Floor"
    floor.data.materials.append(make_dome_floor_material())
    smooth_shade(floor)

    m_cyan = make_emissive_material("M_FloorRingCyan", (0.32, 0.86, 1.0), strength=5.5)
    for idx, r in enumerate([2.0, 3.8, 5.8, 8.0, 10.4, 13.0, 16.0, 19.2]):
        bpy.ops.mesh.primitive_torus_add(
            major_radius=r,
            minor_radius=0.045 if idx < 4 else 0.055,
            major_segments=72,
            minor_segments=10,
            location=(0, 0, 0.01),
        )
        ring = bpy.context.active_object
        ring.name = f"FloorRing_{idx}"
        ring.scale = (1.0, 1.0, 0.25)
        ring.data.materials.append(m_cyan)

    m_rib = make_cel_material("M_DomeRib", (0.14, 0.22, 0.38), (0.04, 0.07, 0.14), rim_rgb=(0.35, 0.72, 1.0), rim_strength=0.65, grunge_amount=0.14)
    dome_r = 22.0
    num_meridians = 24
    for i in range(num_meridians):
        ang = (2.0 * math.pi * i) / num_meridians
        curve_data = bpy.data.curves.new(f"Rib_{i}", type="CURVE")
        curve_data.dimensions = "3D"
        curve_data.bevel_depth = 0.18
        curve_data.bevel_resolution = 2
        spline = curve_data.splines.new("POLY")
        pts = 12
        spline.points.add(pts - 1)
        for p in range(pts):
            elev = (p / (pts - 1)) * (math.pi * 0.46)
            rr = dome_r * math.cos(elev)
            zz = dome_r * math.sin(elev)
            spline.points[p].co = (rr * math.cos(ang), rr * math.sin(ang), zz, 1.0)
        rib_obj = bpy.data.objects.new(f"Dome_Rib_{i}", curve_data)
        bpy.context.collection.objects.link(rib_obj)
        rib_obj.data.materials.append(m_rib)

    for elev_deg in [14, 28, 44, 62, 78]:
        elev = math.radians(elev_deg)
        rr = dome_r * math.cos(elev)
        zz = dome_r * math.sin(elev)
        bpy.ops.mesh.primitive_torus_add(major_radius=rr, minor_radius=0.13, major_segments=48, minor_segments=8, location=(0, 0, zz))
        lat = bpy.context.active_object
        lat.name = f"Dome_Lat_{elev_deg}"
        lat.data.materials.append(m_rib)

    bpy.ops.mesh.primitive_uv_sphere_add(segments=36, ring_count=20, radius=23.2, location=(0, 0, 0))
    shell = bpy.context.active_object
    shell.name = "Dome_OuterShell"
    m_shell = make_cel_material("M_DomeShell", (0.04, 0.08, 0.16), (0.02, 0.04, 0.09), rim_rgb=(0.15, 0.35, 0.65), rim_strength=0.25, grunge_amount=0.22, grunge_scale=2.5, glossy_mix=0.0)
    shell.data.materials.append(m_shell)
    smooth_shade(shell)

    bpy.ops.mesh.primitive_circle_add(vertices=32, radius=2.6, fill_type="NGON", location=(0, 0, 21.6))
    oculus = bpy.context.active_object
    oculus.name = "Dome_Oculus"
    oculus.data.materials.append(make_emissive_material("M_OculusGlow", (0.65, 0.88, 1.0), strength=9.0))

    m_wall = make_cel_material("M_BoothWall", (0.24, 0.27, 0.32), (0.11, 0.13, 0.18), rim_rgb=(0.85, 0.55, 0.30), rim_strength=0.45, grunge_amount=0.16)
    m_clock = make_cel_material("M_ClockFace", (0.94, 0.91, 0.84), (0.72, 0.68, 0.62), rim_rgb=(1.0, 0.85, 0.6), rim_strength=0.25, grunge_amount=0.04)
    m_hazard = make_cel_material("M_HazardYellow", (0.94, 0.72, 0.14), (0.55, 0.38, 0.06), rim_rgb=(1.0, 0.85, 0.4), rim_strength=0.5)

    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(-6.5, 8.5, 2.4))
    booth = bpy.context.active_object
    booth.name = "ControlBooth"
    booth.scale = (5.4, 2.2, 4.8)
    bpy.ops.object.transform_apply(scale=True)
    booth.data.materials.append(m_wall)
    add_ink_outline(booth, thickness=0.03)

    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(-4.9, 7.35, 3.1))
    hstrip = bpy.context.active_object
    hstrip.name = "Booth_HazardBar"
    hstrip.scale = (1.8, 0.12, 0.28)
    bpy.ops.object.transform_apply(scale=True)
    hstrip.data.materials.append(m_hazard)
    add_ink_outline(hstrip, thickness=0.015)

    bpy.ops.mesh.primitive_cylinder_add(vertices=32, radius=0.95, depth=0.16, location=(-7.2, 7.32, 3.4), rotation=(math.radians(90), 0, 0))
    clock_rim = bpy.context.active_object
    clock_rim.name = "WallClock_Face"
    clock_rim.data.materials.append(m_clock)
    add_ink_outline(clock_rim, thickness=0.035)

    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(-7.2, 7.22, 3.68))
    hand_min = bpy.context.active_object
    hand_min.name = "WallClock_MinHand"
    hand_min.scale = (0.07, 0.05, 0.65)
    bpy.ops.object.transform_apply(scale=True)
    hand_min.data.materials.append(make_emissive_material("M_ClockHand", (0.04, 0.05, 0.08), strength=1.0))

    return floor


def build_diegetic_floor_counter():
    digits = list("315360000")
    objs = []
    spacing = 1.65
    start_x = -((len(digits) - 1) * spacing) * 0.5
    for i, ch in enumerate(digits):
        bpy.ops.object.text_add(location=(start_x + i * spacing, -2.8, 0.03))
        t = bpy.context.active_object
        t.name = f"DiegeticDigit_{i}"
        t.data.body = ch
        t.data.align_x = "CENTER"
        t.data.align_y = "CENTER"
        t.data.size = 2.45
        t.data.extrude = 0.04
        t.data.bevel_depth = 0.015

        mat = bpy.data.materials.new(f"M_Digit_{i}")
        mat.use_nodes = True
        nt = mat.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        emit = nt.nodes.new("ShaderNodeEmission")
        emit.inputs["Color"].default_value = (0.55, 0.92, 1.0, 1.0)
        emit.inputs["Strength"].default_value = 0.25
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])
        t.data.materials.append(mat)
        objs.append((t, emit))
    return objs


def build_frozen_debris_and_core():
    m_debris = make_cel_material("M_Debris", (0.34, 0.39, 0.48), (0.12, 0.15, 0.22), rim_rgb=(1.0, 0.52, 0.18), rim_strength=1.0, grunge_amount=0.18)
    m_spark = make_emissive_material("M_GoldSpark", (1.0, 0.68, 0.18), strength=14.0)
    m_laser = make_emissive_material("M_RedLaser", (1.0, 0.12, 0.18), strength=16.0)
    m_shock = make_emissive_material("M_Shockwave", (0.45, 0.92, 1.0), strength=12.0)

    bpy.ops.mesh.primitive_torus_add(major_radius=1.0, minor_radius=0.06, major_segments=64, minor_segments=10, location=(0, 0, 0.08))
    shock = bpy.context.active_object
    shock.name = "Breath_Shockwave"
    shock.data.materials.append(m_shock)

    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=3, radius=0.15, location=(0.0, -0.52, 1.18))
    core = bpy.context.active_object
    core.name = "Chrono_Core"
    core.data.materials.append(make_emissive_material("M_ChronoCore", (1.0, 0.72, 0.22), strength=18.0))

    gyro_rings = []
    m_gyro = make_cel_material("M_GyroRing", (0.20, 0.24, 0.32), (0.08, 0.10, 0.16), rim_rgb=(1.0, 0.75, 0.25), rim_strength=1.1)
    for i, rot in enumerate([(0.4, 0.2, 0), (-0.5, 0.8, 0.3)]):
        bpy.ops.mesh.primitive_torus_add(major_radius=0.24 + i * 0.06, minor_radius=0.022, major_segments=36, minor_segments=8, location=(0, 0, 0))
        g = bpy.context.active_object
        g.name = f"Core_Gyro_{i}"
        g.rotation_euler = rot
        g.data.materials.append(m_gyro)
        add_ink_outline(g, thickness=0.008)
        g.parent = core
        gyro_rings.append(g)

    debris_coords = [
        (-1.45, -0.60, 0.65, 0.34, (0.4, 0.8, 0.2)),
        (-1.95, 0.50, 1.55, 0.42, (1.1, 0.2, 0.7)),
        (-1.10, 1.25, 2.25, 0.28, (0.2, 1.3, 0.5)),
        (1.35, -0.45, 0.85, 0.32, (0.9, 0.5, 1.1)),
        (1.85, 0.80, 1.90, 0.46, (0.3, 0.7, 0.9)),
        (0.95, 1.50, 2.55, 0.26, (1.4, 0.4, 0.2)),
        (-0.75, -1.35, 1.15, 0.20, (0.6, 1.1, 0.4)),
        (0.85, -1.20, 1.75, 0.22, (1.2, 0.3, 0.8)),
        (-2.60, -0.90, 1.30, 0.52, (0.5, 0.4, 1.2)),
        (2.45, -0.85, 1.45, 0.48, (0.8, 1.0, 0.3)),
        (-1.60, 2.10, 0.95, 0.38, (0.2, 0.6, 0.9)),
        (1.65, 2.20, 1.10, 0.35, (1.0, 0.2, 0.5)),
    ]
    debris_objs = []
    for idx, (x, y, z, sc, rot) in enumerate(debris_coords):
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=1, radius=sc, location=(x, y, z))
        d = bpy.context.active_object
        d.name = f"FrozenDebris_{idx}"
        d.scale = (1.35, 0.42, 0.95)
        d.rotation_euler = rot
        bpy.ops.object.transform_apply(scale=True)
        d.data.materials.append(m_debris)
        add_ink_outline(d, thickness=0.015)
        debris_objs.append(d)

    sparks = []
    for idx in range(28):
        ang = idx * 0.78
        rad = 0.85 + (idx % 5) * 0.62
        zz = 0.35 + (idx % 7) * 0.38
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=1, radius=0.032 + (idx % 3) * 0.012, location=(rad * math.cos(ang), rad * math.sin(ang), zz))
        sp = bpy.context.active_object
        sp.name = f"TimeSpark_{idx}"
        sp.data.materials.append(m_spark)
        sparks.append(sp)

    lasers = []
    for idx, sx in enumerate([-3.2, -1.6, 1.6, 3.2]):
        p0 = Vector((sx, 4.2, 1.22))
        p1 = Vector((0.0, 0.0, 1.26))
        mid = (p0 + p1) * 0.5
        vec = p1 - p0
        bpy.ops.mesh.primitive_cylinder_add(vertices=8, radius=0.014, depth=vec.length, location=mid)
        lz = bpy.context.active_object
        lz.name = f"LaserBeam_{idx}"
        lz.rotation_euler = vec.to_track_quat("Z", "Y").to_euler()
        lz.data.materials.append(m_laser)
        lasers.append(lz)

    bpy.ops.object.text_add(location=(0.0, 0.65, 2.42), rotation=(math.radians(90), 0, 0))
    title = bpy.context.active_object
    title.name = "Title_3D"
    title.data.body = "THE LAST BREATH"
    title.data.align_x = "CENTER"
    title.data.align_y = "CENTER"
    title.data.size = 0.28
    title.data.extrude = 0.035
    title.data.bevel_depth = 0.008
    title.data.materials.append(make_emissive_material("M_TitleGlow", (0.95, 0.97, 1.0), strength=6.5))

    return {
        "shock": shock,
        "core": core,
        "gyros": gyro_rings,
        "debris": debris_objs,
        "sparks": sparks,
        "lasers": lasers,
        "title": title,
    }


# ---------------------------------------------------------------------------
# 4. Lighting, Camera & 4-Act Choreography
# ---------------------------------------------------------------------------

def setup_lighting_and_world(scene):
    world = bpy.data.worlds.new("AbyssalWorld")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = (0.025, 0.048, 0.10, 1.0)
    bg.inputs["Strength"].default_value = 0.85
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    bpy.ops.object.light_add(type="AREA", location=(-4.0, -5.0, 9.0))
    fill = bpy.context.active_object
    fill.name = "Key_CoolBlue"
    fill.data.energy = 1800.0
    fill.data.size = 6.0
    fill.data.color = (0.45, 0.72, 1.0)
    fill.rotation_euler = (math.radians(32), math.radians(-22), 0)

    bpy.ops.object.light_add(type="AREA", location=(4.2, -1.8, 3.6))
    rim = bpy.context.active_object
    rim.name = "Rim_WarmOrange"
    rim.data.energy = 1400.0
    rim.data.size = 3.0
    rim.data.color = (1.0, 0.46, 0.16)
    rim.rotation_euler = (math.radians(58), 0, math.radians(65))

    bpy.ops.object.light_add(type="POINT", location=(0.0, -0.6, 1.3))
    core_l = bpy.context.active_object
    core_l.name = "Core_PointLight"
    core_l.data.energy = 450.0
    core_l.data.color = (1.0, 0.68, 0.22)
    core_l.data.shadow_soft_size = 0.35
    return core_l


def setup_compositor(scene):
    if BLENDER_MAJOR >= 5:
        ng = bpy.data.node_groups.new("CompTree", "CompositorNodeTree")
        scene.compositing_node_group = ng
        ng.interface.new_socket(name="Image", in_out="OUTPUT", socket_type="NodeSocketColor")
        rl = ng.nodes.new("CompositorNodeRLayers")
        glare = ng.nodes.new("CompositorNodeGlare")
        glare.glare_type = "FOG_GLOW"
        glare.threshold = 1.2
        glare.mix = -0.35
        glare.size = 7
        out = ng.nodes.new("NodeGroupOutput")
        ng.links.new(rl.outputs["Image"], glare.inputs["Image"])
        ng.links.new(glare.outputs["Image"], out.inputs["Image"])
    else:
        scene.use_nodes = True
        nt = scene.node_tree
        nt.nodes.clear()
        rl = nt.nodes.new("CompositorNodeRLayers")
        glare = nt.nodes.new("CompositorNodeGlare")
        glare.glare_type = "FOG_GLOW"
        glare.threshold = 1.15
        glare.mix = -0.35
        glare.size = 7
        comp = nt.nodes.new("CompositorNodeComposite")
        nt.links.new(rl.outputs["Image"], glare.inputs["Image"])
        nt.links.new(glare.outputs["Image"], comp.inputs["Image"])


def set_const_key(obj, data_path, frame, val):
    targets = [obj] + list(obj.children_recursive) if data_path in ("hide_render", "hide_viewport") else [obj]
    for t in targets:
        setattr(t, data_path, val)
        t.keyframe_insert(data_path=data_path, frame=frame)
        if t.animation_data and t.animation_data.action:
            for fc in t.animation_data.action.fcurves:
                if fc.data_path == data_path:
                    for kp in fc.keyframe_points:
                        if int(round(kp.co.x)) == frame:
                            kp.interpolation = "CONSTANT"


def animate_story(scene, hero, sentinels, digits, fx, core_light):
    scene.frame_start = 1
    scene.frame_end = 384
    scene.render.fps = 24

    target = bpy.data.objects.new("Cam_Target", None)
    bpy.context.collection.objects.link(target)
    target.location = (0.0, 0.0, 1.35)

    bpy.ops.object.camera_add(location=(0.0, -4.6, 1.25))
    cam = bpy.context.active_object
    cam.name = "MainCamera"
    cam.data.lens = 35.0
    cam.data.clip_end = 150.0
    cam.data.dof.use_dof = True
    cam.data.dof.focus_object = target
    cam.data.dof.aperture_fstop = 2.8
    cam.data.dof.aperture_blades = 7
    con = cam.constraints.new("TRACK_TO")
    con.target = target
    con.track_axis = "TRACK_NEGATIVE_Z"
    con.up_axis = "UP_Y"
    scene.camera = cam

    def key_cam(frame, loc, tgt, lens=35.0, fstop=2.8, cut=False):
        cam.location = loc
        cam.keyframe_insert("location", frame=frame)
        target.location = tgt
        target.keyframe_insert("location", frame=frame)
        cam.data.lens = lens
        cam.data.keyframe_insert("lens", frame=frame)
        cam.data.dof.aperture_fstop = fstop
        cam.data.keyframe_insert("dof.aperture_fstop", frame=frame)
        if cut:
            for obj_k, dp in [(cam, "location"), (target, "location"), (cam.data, "lens"), (cam.data, "dof.aperture_fstop")]:
                if obj_k.animation_data and obj_k.animation_data.action:
                    for fc in obj_k.animation_data.action.fcurves:
                        if fc.data_path == dp:
                            for kp in fc.keyframe_points:
                                if int(round(kp.co.x)) == frame:
                                    kp.interpolation = "CONSTANT"

    # ACT 1 (f=1..96): Hero Inhale & Shockwave Freeze
    key_cam(1, (0.95, -4.8, 1.15), (0.0, 0.0, 1.32), lens=32.0, fstop=3.2)
    key_cam(48, (0.55, -3.8, 1.28), (0.0, 0.0, 1.32), lens=36.0, fstop=2.6)
    key_cam(96, (-0.25, -2.8, 1.45), (0.0, 0.0, 1.52), lens=45.0, fstop=2.2, cut=True)

    # ACT 2 (f=97..192): Diegetic 3D Counter Overhead Pull-Back
    key_cam(97, (-4.2, -5.8, 8.8), (-2.0, -2.0, 0.1), lens=28.0, fstop=8.0)
    key_cam(148, (0.0, -6.5, 13.5), (0.0, -1.8, 0.1), lens=26.0, fstop=8.0)
    key_cam(192, (0.0, -7.2, 16.5), (0.0, -1.6, 0.1), lens=24.0, fstop=8.0, cut=True)

    # ACT 3 (f=193..288): Climax — Hero Catches Core Amid Frozen Debris & Sentinels
    key_cam(193, (-2.6, -3.5, 1.35), (0.0, 0.2, 1.35), lens=35.0, fstop=2.4)
    key_cam(240, (-0.75, -3.6, 1.25), (0.0, 0.2, 1.38), lens=38.0, fstop=2.2)
    key_cam(288, (1.85, -3.2, 1.50), (0.0, 0.0, 1.38), lens=40.0, fstop=2.0, cut=True)

    # ACT 4 (f=289..384): Exhale Close-Up & Title Reveal
    key_cam(289, (0.42, -1.95, 1.62), (0.0, -0.15, 1.58), lens=65.0, fstop=1.8)
    key_cam(345, (0.15, -3.75, 1.68), (0.0, 0.0, 1.72), lens=44.0, fstop=2.2)
    key_cam(384, (0.0, -5.4, 1.85), (0.0, 0.4, 1.85), lens=38.0, fstop=2.8)

    for f, show_smile in [(1, False), (312, True)]:
        set_const_key(hero["face_focused"], "hide_render", f, show_smile)
        set_const_key(hero["face_focused"], "hide_viewport", f, show_smile)
        set_const_key(hero["face_smile"], "hide_render", f, not show_smile)
        set_const_key(hero["face_smile"], "hide_viewport", f, not show_smile)

    for f, z_off, rx_arm in [
        (1, 0.96, 0.08),
        (28, 1.00, 0.22),
        (96, 1.00, 0.22),
        (193, 0.98, 1.05),
        (288, 0.98, 1.12),
        (330, 0.97, 0.92),
        (384, 0.96, 0.85),
    ]:
        hero["upper"].location.z = z_off
        hero["upper"].keyframe_insert("location", index=2, frame=f)
        for side, sgn in [("L", 1.0), ("R", -1.0)]:
            hero["arms"][side].rotation_euler = (-rx_arm, 0.0, -sgn * (0.24 if rx_arm > 0.5 else 0.05))
            hero["arms"][side].keyframe_insert("rotation_euler", frame=f)

    for f, sc, hide in [(1, 0.1, True), (28, 0.25, False), (62, 7.5, False), (95, 16.0, True)]:
        fx["shock"].scale = (sc, sc, 1.0)
        fx["shock"].keyframe_insert("scale", frame=f)
        set_const_key(fx["shock"], "hide_render", f, hide)

    for i, (t_obj, emit_node) in enumerate(digits):
        set_const_key(t_obj, "hide_render", 1, True)
        set_const_key(t_obj, "hide_render", 97, False)
        set_const_key(t_obj, "hide_render", 193, True)
        f_on = 104 + i * 7
        emit_node.inputs["Strength"].default_value = 0.25
        emit_node.inputs["Strength"].keyframe_insert("default_value", frame=f_on - 2)
        emit_node.inputs["Strength"].default_value = 12.0
        emit_node.inputs["Strength"].keyframe_insert("default_value", frame=f_on + 3)

    for d in fx["debris"]:
        set_const_key(d, "hide_render", 1, True)
        set_const_key(d, "hide_render", 193, False)
        set_const_key(d, "hide_render", 350, True)

    for lz in fx["lasers"]:
        set_const_key(lz, "hide_render", 1, True)
        set_const_key(lz, "hide_render", 193, False)
        set_const_key(lz, "hide_render", 289, True)

    for s in sentinels:
        set_const_key(s, "hide_render", 1, True)
        set_const_key(s, "hide_render", 193, False)
        set_const_key(s, "hide_render", 289, True)

    set_const_key(fx["core"], "hide_render", 1, True)
    set_const_key(fx["core"], "hide_render", 193, False)
    for g in fx["gyros"]:
        set_const_key(g, "hide_render", 1, True)
        set_const_key(g, "hide_render", 193, False)
        g.rotation_euler = (0.4, 0.2, 0.0)
        g.keyframe_insert("rotation_euler", frame=193)
        g.rotation_euler = (2.8, 3.6, 4.2)
        g.keyframe_insert("rotation_euler", frame=384)

    for f, energy in [(1, 0.0), (192, 0.0), (195, 580.0), (345, 720.0), (384, 520.0)]:
        core_light.data.energy = energy
        core_light.data.keyframe_insert("energy", frame=f)

    set_const_key(fx["title"], "hide_render", 1, True)
    set_const_key(fx["title"], "hide_render", 332, False)


# ---------------------------------------------------------------------------
# 5. Main Entry Point
# ---------------------------------------------------------------------------

def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--start", type=int, default=1)
    p.add_argument("--end", type=int, default=384)
    p.add_argument("--frames", type=str, default="")
    p.add_argument("--out", type=str, default="/tmp/last_breath/frame_")
    p.add_argument("--samples", type=int, default=48)
    p.add_argument("--res", type=str, default="1920x1080")
    return p.parse_args(argv)


def main():
    args = parse_args()
    w, h = [int(x) for x in args.res.lower().split("x")]

    clear_scene()
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = args.samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.03
    scene.cycles.use_denoising = (BLENDER_MAJOR >= 4)
    if scene.cycles.use_denoising:
        scene.cycles.denoiser = 'OPENIMAGEDENOISE'
        try:
            scene.cycles.denoising_input_passes = 'RGB_ALBEDO_NORMAL'
            scene.cycles.denoising_prefilter = 'ACCURATE'
        except Exception:
            pass
    scene.cycles.max_bounces = 4
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 2
    scene.cycles.transparent_max_bounces = 4
    if BLENDER_MAJOR >= 5:
        scene.render.use_persistent_data = True
    else:
        scene.cycles.use_persistent_data = True

    scene.render.resolution_x = w
    scene.render.resolution_y = h
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    set_color_management(scene)

    out_dir = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(out_dir, exist_ok=True)
    face_paths = generate_face_textures(os.path.join(out_dir, "_face_tex"))

    build_abyssal_dome()
    hero = build_hero_character(face_paths)
    sentinels = [
        build_sentinel_character(f"Sentinel_{i}", (sx, 4.2, 0.0), math.radians(-sx * 8), face_paths)
        for i, sx in enumerate([-3.2, -1.6, 1.6, 3.2])
    ]
    digits = build_diegetic_floor_counter()
    fx = build_frozen_debris_and_core()
    core_light = setup_lighting_and_world(scene)
    setup_compositor(scene)
    animate_story(scene, hero, sentinels, digits, fx, core_light)

    if args.frames:
        frame_list = [int(f.strip()) for f in args.frames.split(",") if f.strip()]
    else:
        frame_list = list(range(args.start, args.end + 1))

    for f in frame_list:
        scene.frame_set(f)
        scene.render.filepath = f"{args.out}{f:04d}.png"
        bpy.ops.render.render(write_still=True)
        print(f"[THE LAST BREATH] Rendered frame {f:04d} -> {scene.render.filepath}", flush=True)


if __name__ == "__main__":
    main()
