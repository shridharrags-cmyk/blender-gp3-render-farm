#!/usr/bin/env python3
"""
NYC Velo — Flagship Aero Carbon Road Bicycle Generator & Studio Renderer
Headless Blender 5.0.1 Cycles (AgX) + glTF 2.0 (.glb) Exporter

CLI usage:
  blender -b --factory-startup --python build_hero_bike.py -- \
    --out ./out --samples 64 --res-x 1920 --res-y 1080 --shot all
"""

import argparse
import json
import math
import os
import sys

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector

# ==============================================================================
# GLOBAL GEOMETRY CONSTANTS (Meters, Blender Z-Up, Forward = -Y)
# glTF export_yup=True maps Blender (X, Y, Z) -> glTF (X, Z, -Y),
# so Blender -Y forward maps to glTF +Z forward.
# Rider's Right (Drivetrain side) = -X; Rider's Left (Brake Rotor side) = +X.
# ==============================================================================
GROUND_Z = 0.0
WHEEL_RADIUS = 0.340
WHEELBASE = 1.000
TIRE_RADIUS = 0.014  # 28 mm road slick
RIM_DEPTH = 0.060    # 60 mm deep-section carbon aero rim
RIM_OUTER_R = 0.315
RIM_INNER_R = RIM_OUTER_R - RIM_DEPTH  # 0.255 m

Y_FRONT = -0.500
Y_REAR = +0.500
Z_AXLE = WHEEL_RADIUS  # 0.340 m -> exact tire ground contact at Z = 0.0

# Authentic 56cm Aero Road Geometry
BB_DROP = 0.070
Z_BB = Z_AXLE - BB_DROP  # 0.270 m
CHAINSTAY_LEN = 0.410
Y_BB = Y_REAR - math.sqrt(CHAINSTAY_LEN ** 2 - BB_DROP ** 2)  # +0.096 m

SEAT_TUBE_ANGLE = math.radians(73.5)
U_ST = Vector((0.0, math.cos(SEAT_TUBE_ANGLE), math.sin(SEAT_TUBE_ANGLE))).normalized()

HEAD_TUBE_ANGLE = math.radians(73.0)
U_HT = Vector((0.0, math.cos(HEAD_TUBE_ANGLE), math.sin(HEAD_TUBE_ANGLE))).normalized()
U_RAKE = Vector((0.0, -math.sin(HEAD_TUBE_ANGLE), math.cos(HEAD_TUBE_ANGLE))).normalized()

P_FRONT_AXLE = Vector((0.0, Y_FRONT, Z_AXLE))
P_REAR_AXLE = Vector((0.0, Y_REAR, Z_AXLE))
P_BB = Vector((0.0, Y_BB, Z_BB))

FORK_RAKE = 0.045
P_STEER_BASE = P_FRONT_AXLE - FORK_RAKE * U_RAKE
P_HT_BOT = P_STEER_BASE + 0.376 * U_HT
P_HT_TOP = P_HT_BOT + 0.155 * U_HT

P_ST_TOP = P_BB + 0.500 * U_ST
P_SS_JOIN = P_BB + 0.365 * U_ST  # Dropped seatstay junction
P_SADDLE_CLAMP = P_BB + 0.675 * U_ST

REAR_OLD = 0.142   # 142 mm thru-axle rear hub spacing
FRONT_OLD = 0.100  # 100 mm thru-axle front hub spacing


# ==============================================================================
# UTILITY HELPERS
# ==============================================================================
def parse_args():
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    else:
        argv = []
    parser = argparse.ArgumentParser(description="Build NYC Velo Hero Aero Road Bike")
    parser.add_argument("--out", type=str, default="./out", help="Output directory")
    parser.add_argument("--samples", type=int, default=64, help="Cycles samples")
    parser.add_argument("--res-x", type=int, default=1920, help="Render width")
    parser.add_argument("--res-y", type=int, default=1080, help="Render height")
    parser.add_argument(
        "--shot",
        type=str,
        default="all",
        choices=["all", "1", "2", "3", "4", "export"],
        help="Shot to render or export",
    )
    return parser.parse_args(argv)


def srgb_to_linear_channel(c: float) -> float:
    if c <= 0.04045:
        return c / 12.92
    return ((c + 0.055) / 1.055) ** 2.4


def hex_to_linear_rgba(hex_str: str, alpha: float = 1.0):
    h = hex_str.lstrip("#")
    r = srgb_to_linear_channel(int(h[0:2], 16) / 255.0)
    g = srgb_to_linear_channel(int(h[2:4], 16) / 255.0)
    b = srgb_to_linear_channel(int(h[4:6], 16) / 255.0)
    return (r, g, b, alpha)


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def set_smooth_shading(mesh: bpy.types.Mesh):
    if len(mesh.polygons) > 0:
        mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    mesh.update()


def create_empty(name: str, location=(0.0, 0.0, 0.0), rotation_euler=(0.0, 0.0, 0.0), collection=None):
    empty = bpy.data.objects.new(name, None)
    empty.empty_display_type = "PLAIN_AXES"
    empty.empty_display_size = 0.08
    empty.location = Vector(location)
    empty.rotation_euler = Euler(rotation_euler, "XYZ")
    target_col = collection if collection is not None else bpy.context.scene.collection
    target_col.objects.link(empty)
    return empty


def finish_bmesh_object(
    name: str,
    bm: bmesh.types.BMesh,
    material: bpy.types.Material,
    parent: bpy.types.Object,
    world_space_baked: bool = True,
    collection=None,
):
    """Finalize a bmesh into a Blender object parented cleanly to `parent`.
    If `world_space_baked` is True, vertices were constructed in world coordinates
    and are transformed into `parent`'s local space so obj transform is identity.
    """
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    if world_space_baked and parent is not None:
        bpy.context.view_layer.update()
        inv_mat = parent.matrix_world.inverted()
        bmesh.ops.transform(bm, matrix=inv_mat, verts=bm.verts)

    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()

    set_smooth_shading(mesh)
    if material is not None:
        mesh.materials.append(material)

    obj = bpy.data.objects.new(name, mesh)
    target_col = collection if collection is not None else bpy.context.scene.collection
    target_col.objects.link(obj)
    if parent is not None:
        obj.parent = parent
    return obj


# ==============================================================================
# PROCEDURAL CARBON WEAVE TEXTURE (NumPy -> Disk PNG -> Reload -> Pack)
# ==============================================================================
def create_carbon_weave_texture(out_dir: str) -> bpy.types.Image:
    tex_dir = os.path.join(out_dir, "textures")
    os.makedirs(tex_dir, exist_ok=True)
    tex_path = os.path.abspath(os.path.join(tex_dir, "carbon_weave_3k.png"))

    size = 256
    tiles = 8
    y_idx, x_idx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = (x_idx / size) * tiles * 4.0
    v = (y_idx / size) * tiles * 4.0

    cell_u = np.floor(u).astype(np.int32)
    cell_v = np.floor(v).astype(np.int32)
    fu = u - cell_u
    fv = v - cell_v

    # 2x2 twill weave pattern
    twill = ((cell_u + cell_v) % 4) < 2
    warp_profile = np.sin(fu * np.pi) * (0.72 + 0.28 * np.sin(fv * np.pi))
    weft_profile = np.sin(fv * np.pi) * (0.72 + 0.28 * np.sin(fu * np.pi))

    height = np.where(twill, 0.56 + 0.40 * warp_profile, 0.24 + 0.36 * weft_profile)
    # Fine filament micro-striations along fiber direction
    micro = np.where(
        twill,
        0.04 * np.sin(fu * 18.0 * np.pi),
        0.04 * np.sin(fv * 18.0 * np.pi),
    )
    val = np.clip(height + micro, 0.05, 0.98).astype(np.float32)

    rgba = np.ones((size, size, 4), dtype=np.float32)
    rgba[:, :, 0] = val
    rgba[:, :, 1] = val
    rgba[:, :, 2] = val
    rgba[:, :, 3] = 1.0

    temp_img = bpy.data.images.new("CarbonWeave_Temp", width=size, height=size, alpha=True)
    temp_img.pixels.foreach_set(rgba.ravel())
    temp_img.filepath_raw = tex_path
    temp_img.file_format = "PNG"
    temp_img.save()
    bpy.data.images.remove(temp_img)

    img = bpy.data.images.load(tex_path)
    img.name = "TEX_CarbonWeave3K"
    img.colorspace_settings.name = "Non-Color"
    img.pack()
    return img


# ==============================================================================
# MATERIALS
# ==============================================================================
def build_materials(out_dir: str):
    mats = {}
    carbon_img = create_carbon_weave_texture(out_dir)

    # 1. MAT_FramePaint (Required exact name & specs: #0E7C7B, M=0.65, R=0.22, Coat=0.85)
    m_paint = bpy.data.materials.new("MAT_FramePaint")
    m_paint.use_nodes = True
    nt = m_paint.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = hex_to_linear_rgba("#0E7C7B")
    bsdf.inputs["Metallic"].default_value = 0.65
    bsdf.inputs["Roughness"].default_value = 0.22
    bsdf.inputs["Coat Weight"].default_value = 0.85
    bsdf.inputs["Coat Roughness"].default_value = 0.05
    bsdf.inputs["Specular IOR Level"].default_value = 0.55
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    mats["frame_paint"] = m_paint

    # 2. MAT_CarbonWeave (Exposed raw UD / 3K weave carbon)
    m_carb = bpy.data.materials.new("MAT_CarbonWeave")
    m_carb.use_nodes = True
    nt = m_carb.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (14.0, 14.0, 14.0)
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = carbon_img

    # Configure ColorRamp.elements[0..1] before any .new()
    ramp_col = nt.nodes.new("ShaderNodeValToRGB")
    ramp_col.color_ramp.elements[0].position = 0.15
    ramp_col.color_ramp.elements[0].color = hex_to_linear_rgba("#121418")
    ramp_col.color_ramp.elements[1].position = 0.85
    ramp_col.color_ramp.elements[1].color = hex_to_linear_rgba("#272B31")

    ramp_rough = nt.nodes.new("ShaderNodeValToRGB")
    ramp_rough.color_ramp.elements[0].position = 0.2
    ramp_rough.color_ramp.elements[0].color = (0.34, 0.34, 0.34, 1.0)
    ramp_rough.color_ramp.elements[1].position = 0.85
    ramp_rough.color_ramp.elements[1].color = (0.18, 0.18, 0.18, 1.0)

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.06
    bump.inputs["Distance"].default_value = 0.001

    bsdf.inputs["Metallic"].default_value = 0.15
    bsdf.inputs["Coat Weight"].default_value = 0.65
    bsdf.inputs["Coat Roughness"].default_value = 0.09

    nt.links.new(tc.outputs["UV"], mp.inputs["Vector"])
    nt.links.new(mp.outputs["Vector"], tex.inputs["Vector"])
    nt.links.new(tex.outputs["Color"], ramp_col.inputs["Fac"])
    nt.links.new(tex.outputs["Color"], ramp_rough.inputs["Fac"])
    nt.links.new(tex.outputs["Color"], bump.inputs["Height"])
    nt.links.new(ramp_col.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(ramp_rough.outputs["Color"], bsdf.inputs["Roughness"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    mats["carbon"] = m_carb

    # 3. MAT_TireRubber (Road slicks, Roughness 0.58)
    m_tire = bpy.data.materials.new("MAT_TireRubber")
    m_tire.use_nodes = True
    nt = m_tire.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = hex_to_linear_rgba("#121316")
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Roughness"].default_value = 0.58
    bsdf.inputs["Specular IOR Level"].default_value = 0.42
    tc = nt.nodes.new("ShaderNodeTexCoord")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 260.0
    noise.inputs["Detail"].default_value = 4.0
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.04
    bump.inputs["Distance"].default_value = 0.0005
    nt.links.new(tc.outputs["Object"], noise.inputs["Vector"])
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    mats["tire"] = m_tire

    # 4. MAT_BarTape (Wrapped matte black bar tape)
    m_tape = bpy.data.materials.new("MAT_BarTape")
    m_tape.use_nodes = True
    nt = m_tape.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = hex_to_linear_rgba("#151619")
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Roughness"].default_value = 0.84
    bsdf.inputs["Specular IOR Level"].default_value = 0.25
    tc = nt.nodes.new("ShaderNodeTexCoord")
    wave = nt.nodes.new("ShaderNodeTexWave")
    wave.wave_type = "BANDS"
    wave.bands_direction = "DIAGONAL"
    wave.inputs["Scale"].default_value = 42.0
    wave.inputs["Distortion"].default_value = 0.3
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.14
    bump.inputs["Distance"].default_value = 0.0012
    nt.links.new(tc.outputs["UV"], wave.inputs["Vector"])
    nt.links.new(wave.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    mats["bar_tape"] = m_tape

    # 5. MAT_GripRubber (STI hoods, saddle padding)
    m_grip = bpy.data.materials.new("MAT_GripRubber")
    m_grip.use_nodes = True
    nt = m_grip.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = hex_to_linear_rgba("#1A1C20")
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Roughness"].default_value = 0.72
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    mats["grip_rubber"] = m_grip

    # 6. MAT_DarkTitanium (Anodized dark titanium hardware, hubs, calipers, rails)
    m_ti = bpy.data.materials.new("MAT_DarkTitanium")
    m_ti.use_nodes = True
    nt = m_ti.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = hex_to_linear_rgba("#2B3038")
    bsdf.inputs["Metallic"].default_value = 0.88
    bsdf.inputs["Roughness"].default_value = 0.28
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    mats["dark_ti"] = m_ti

    # 7. MAT_AlloyMachined (Stainless spokes, rotors, machined sidewall, cassette, chain)
    m_steel = bpy.data.materials.new("MAT_AlloyMachined")
    m_steel.use_nodes = True
    nt = m_steel.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = hex_to_linear_rgba("#CFD4DA")
    bsdf.inputs["Metallic"].default_value = 0.96
    bsdf.inputs["Roughness"].default_value = 0.19
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    mats["steel"] = m_steel

    # 8. MAT_Bottle (Smoked satin aero water bottle)
    m_bot = bpy.data.materials.new("MAT_Bottle")
    m_bot.use_nodes = True
    nt = m_bot.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = hex_to_linear_rgba("#1C272C")
    bsdf.inputs["Metallic"].default_value = 0.05
    bsdf.inputs["Roughness"].default_value = 0.32
    bsdf.inputs["Coat Weight"].default_value = 0.35
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    mats["bottle"] = m_bot

    # 9. MAT_Headlight_LED (Crisp white LED projector)
    m_hl = bpy.data.materials.new("MAT_Headlight_LED")
    m_hl.use_nodes = True
    nt = m_hl.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (0.96, 0.98, 1.0, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.10
    bsdf.inputs["Emission Color"].default_value = (0.92, 0.97, 1.0, 1.0)
    bsdf.inputs["Emission Strength"].default_value = 18.0
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    mats["headlight_led"] = m_hl

    # 10. MAT_Taillight_LED (Ruby aero LED blade)
    m_tl = bpy.data.materials.new("MAT_Taillight_LED")
    m_tl.use_nodes = True
    nt = m_tl.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = hex_to_linear_rgba("#FF0C1C")
    bsdf.inputs["Roughness"].default_value = 0.12
    bsdf.inputs["Emission Color"].default_value = (1.0, 0.025, 0.04, 1.0)
    bsdf.inputs["Emission Strength"].default_value = 16.0
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    mats["taillight_led"] = m_tl

    return mats


# ==============================================================================
# PROCEDURAL BMESH MODELING PRIMITIVES
# ==============================================================================
def profile_2d_points(profile_type: str, rx: float, ry: float, segs: int):
    """Return list of (px, py) 2D cross-section points.
    Convention: +py is leading edge (forward), -py is trailing edge (rear),
    +px is right/side width.
    """
    pts = []
    for i in range(segs):
        ang = (2.0 * math.pi * i) / segs
        ca = math.cos(ang)
        sa = math.sin(ang)
        if profile_type == "ellipse":
            pts.append((rx * ca, ry * sa))
        elif profile_type == "kamm":
            # Smooth aero teardrop leading edge (+py), flat truncated Kamm-tail (-py)
            if sa >= 0.0:
                x = rx * ca
                y = ry * sa
            else:
                # Taper width smoothly then truncate trailing edge at -0.68 * ry
                taper = 1.0 - 0.22 * (-sa)
                x = rx * ca * taper
                y = max(-0.68 * ry, ry * sa * 0.85)
            pts.append((x, y))
        elif profile_type == "d_shape":
            # Aero D-shaped seatpost: rounded front (+py), flat back (-py)
            x = rx * ca
            y = ry * sa if sa >= -0.55 else -0.55 * ry
            pts.append((x, y))
        elif profile_type == "rect_bevel":
            # Superellipse rounded rectangle
            sx = math.copysign(abs(ca) ** 0.45, ca)
            sy = math.copysign(abs(sa) ** 0.45, sa)
            pts.append((rx * sx, ry * sy))
        else:
            pts.append((rx * ca, ry * sa))
    return pts


def add_loft_tube(
    bm: bmesh.types.BMesh,
    centers,
    radii_xy,
    profile_type: str = "kamm",
    segs: int = 16,
    cap_start: bool = True,
    cap_end: bool = True,
    fwd_hint=None,
    uv_scale: float = 4.0,
):
    """Loft a smooth 3D tube along `centers` with cross-section radii `(rx, ry)`.
    `rx` aligns with local right (X-like), `ry` aligns with leading/trailing aero axis.
    """
    uv_layer = bm.loops.layers.uv.verify()
    n = len(centers)
    rings = []
    arc_len = 0.0
    arc_lengths = [0.0]
    for i in range(1, n):
        arc_len += (centers[i] - centers[i - 1]).length
        arc_lengths.append(arc_len)

    for i in range(n):
        c = centers[i]
        if i == 0:
            tangent = (centers[1] - centers[0]).normalized()
        elif i == n - 1:
            tangent = (centers[-1] - centers[-2]).normalized()
        else:
            tangent = (centers[i + 1] - centers[i - 1]).normalized()

        # Construct orthonormal frame (e_right, e_fwd, tangent)
        hint = fwd_hint[i] if isinstance(fwd_hint, list) else (fwd_hint or Vector((0.0, -1.0, 0.0)))
        # Project hint perpendicular to tangent
        e_fwd = hint - tangent * hint.dot(tangent)
        if e_fwd.length < 1e-5:
            alt = Vector((0.0, 0.0, 1.0))
            e_fwd = alt - tangent * alt.dot(tangent)
        e_fwd.normalize()
        e_right = e_fwd.cross(tangent).normalized()

        rx, ry = radii_xy[i]
        pts2d = profile_2d_points(profile_type, rx, ry, segs)
        ring = []
        for px, py in pts2d:
            pos = c + e_right * px + e_fwd * py
            ring.append(bm.verts.new(pos))
        rings.append(ring)

    # Connect rings
    for i in range(n - 1):
        r0 = rings[i]
        r1 = rings[i + 1]
        v0 = arc_lengths[i] * uv_scale
        v1 = arc_lengths[i + 1] * uv_scale
        for j in range(segs):
            jn = (j + 1) % segs
            u0 = (j / segs) * 2.0
            u1 = ((j + 1) / segs) * 2.0
            try:
                f = bm.faces.new((r0[j], r0[jn], r1[jn], r1[j]))
                f.smooth = True
                uvs = [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
                for loop, uv in zip(f.loops, uvs):
                    loop[uv_layer].uv = uv
            except ValueError:
                pass

    if cap_start:
        try:
            f = bm.faces.new(list(reversed(rings[0])))
            f.smooth = False
        except ValueError:
            pass
    if cap_end:
        try:
            f = bm.faces.new(rings[-1])
            f.smooth = False
        except ValueError:
            pass


def add_cylinder_between(bm, p0: Vector, p1: Vector, r0: float, r1: float, segs: int = 12, cap=True):
    add_loft_tube(
        bm,
        [p0, p1],
        [(r0, r0), (r1, r1)],
        profile_type="ellipse",
        segs=segs,
        cap_start=cap,
        cap_end=cap,
    )


def add_revolved_profile_x(bm, center: Vector, profile_rx, segs: int = 48, uv_scale: float = 4.0):
    """Revolve a 2D closed profile of (x_offset, radius) around the X-axis passing through `center`.
    Guarantees theta = -pi/2 (bottom Z) is an exact vertex when segs is a multiple of 4.
    """
    uv_layer = bm.loops.layers.uv.verify()
    m = len(profile_rx)
    rings = []
    for i in range(segs):
        theta = (2.0 * math.pi * i) / segs
        ct = math.cos(theta)
        st = math.sin(theta)
        ring = []
        for x_off, rad in profile_rx:
            v = bm.verts.new(Vector((center.x + x_off, center.y + rad * ct, center.z + rad * st)))
            ring.append(v)
        rings.append(ring)

    for i in range(segs):
        r0 = rings[i]
        r1 = rings[(i + 1) % segs]
        u0 = (i / segs) * uv_scale
        u1 = ((i + 1) / segs) * uv_scale
        for j in range(m):
            jn = (j + 1) % m
            v0 = j / m
            v1 = (j + 1) / m
            try:
                f = bm.faces.new((r0[j], r0[jn], r1[jn], r1[j]))
                f.smooth = True
                for loop, uv in zip(f.loops, [(u0, v0), (u0, v1), (u1, v1), (u1, v0)]):
                    loop[uv_layer].uv = uv
            except ValueError:
                pass


def add_gear_ring_x(bm, center: Vector, outer_r: float, inner_r: float, teeth: int, thickness: float):
    """Create a toothed sprocket/chainring centered at `center`, normal along X."""
    n = teeth * 2
    half_t = thickness * 0.5
    valley_r = max(inner_r + 0.0025, outer_r - 0.0038)
    front_out, back_out = [], []
    front_in, back_in = [], []

    for i in range(n):
        ang = (2.0 * math.pi * i) / n
        r = outer_r if (i % 2 == 0) else valley_r
        cy, cz = math.cos(ang), math.sin(ang)
        front_out.append(bm.verts.new(Vector((center.x - half_t, center.y + r * cy, center.z + r * cz))))
        back_out.append(bm.verts.new(Vector((center.x + half_t, center.y + r * cy, center.z + r * cz))))
        front_in.append(bm.verts.new(Vector((center.x - half_t, center.y + inner_r * cy, center.z + inner_r * cz))))
        back_in.append(bm.verts.new(Vector((center.x + half_t, center.y + inner_r * cy, center.z + inner_r * cz))))

    for i in range(n):
        inext = (i + 1) % n
        try:
            bm.faces.new((front_out[i], front_out[inext], back_out[inext], back_out[i]))
            bm.faces.new((back_in[i], back_in[inext], front_in[inext], front_in[i]))
            bm.faces.new((front_in[i], front_in[inext], front_out[inext], front_out[i]))
            bm.faces.new((back_out[i], back_out[inext], back_in[inext], back_in[i]))
        except ValueError:
            pass


def add_box_oriented(bm, center: Vector, size_xyz, rot_euler=(0.0, 0.0, 0.0)):
    sx, sy, sz = size_xyz
    mat = Matrix.Translation(center) @ Euler(rot_euler, "XYZ").to_matrix().to_4x4() @ Matrix.Diagonal((sx, sy, sz, 1.0))
    bmesh.ops.create_cube(bm, size=1.0, matrix=mat)


# ==============================================================================
# WHEEL BUILDER (Wheel_F_Group & Wheel_R_Group)
# ==============================================================================
def build_wheel(name_prefix: str, parent_empty: bpy.types.Object, is_rear: bool, mats: dict):
    """Build 60mm aero carbon rim, 28mm slick tire, 24 bladed spokes, hub, and cross-drilled rotor.
    Constructed in local coordinates around (0, 0, 0) since parent_empty is at the axle center.
    """
    origin = Vector((0.0, 0.0, 0.0))

    # 1. Smooth 28mm Road Slick Tire (48 major x 16 minor -> exact bottom vertex at -0.340)
    bm_tire = bmesh.new()
    tire_major_r = WHEEL_RADIUS - TIRE_RADIUS  # 0.326 m
    tire_profile = []
    minor_segs = 16
    for j in range(minor_segs):
        phi = (2.0 * math.pi * j) / minor_segs
        # Slightly narrower aero road profile (28mm wide, 28mm tall)
        x_off = TIRE_RADIUS * math.sin(phi)
        rad = tire_major_r + TIRE_RADIUS * math.cos(phi)
        tire_profile.append((x_off, rad))
    add_revolved_profile_x(bm_tire, origin, tire_profile, segs=48, uv_scale=8.0)
    finish_bmesh_object(f"{name_prefix}_Tire", bm_tire, mats["tire"], parent_empty, world_space_baked=False)

    # 2. 60mm Deep-Section Carbon Aero Rim (U-shaped aero profile + beveled rim bed)
    bm_rim = bmesh.new()
    # Profile points (x_off, radius) going around cross-section
    rim_profile = [
        (0.0110, 0.316),  # Left bead hook
        (0.0138, 0.306),  # Left upper brake/aero track
        (0.0142, 0.292),  # Max aero width
        (0.0118, 0.274),  # Mid aero taper
        (0.0068, 0.259),  # Aero nose shoulder
        (0.0000, 0.255),  # Inner aero spoke bed apex (60mm deep!)
        (-0.0068, 0.259),
        (-0.0118, 0.274),
        (-0.0142, 0.292),
        (-0.0138, 0.306),
        (-0.0110, 0.316),
        (-0.0085, 0.312),  # Inner rim bed bevel
        (0.0085, 0.312),
    ]
    add_revolved_profile_x(bm_rim, origin, rim_profile, segs=48, uv_scale=12.0)
    finish_bmesh_object(f"{name_prefix}_AeroRim60mm", bm_rim, mats["carbon"], parent_empty, world_space_baked=False)

    # 3. Machined Sidewall Accent Strip & Presta Valve Stem
    bm_accent = bmesh.new()
    for side in (-1.0, 1.0):
        strip_profile = [
            (side * 0.0142, 0.307),
            (side * 0.0146, 0.305),
            (side * 0.0146, 0.301),
            (side * 0.0142, 0.299),
        ]
        add_revolved_profile_x(bm_accent, origin, strip_profile, segs=48, uv_scale=6.0)
    # Presta valve at top (+Z)
    add_cylinder_between(bm_accent, Vector((0.0, 0.0, 0.255)), Vector((0.0, 0.0, 0.215)), 0.0032, 0.0028, segs=8)
    finish_bmesh_object(f"{name_prefix}_RimAccentValve", bm_accent, mats["steel"], parent_empty, world_space_baked=False)

    # 4. Anodized Hub Shell + Flanges + End Caps + Centerlock Ring
    bm_hub = bmesh.new()
    hub_half = (REAR_OLD if is_rear else FRONT_OLD) * 0.5
    flange_l = +0.032 if is_rear else +0.029
    flange_r = -0.020 if is_rear else -0.029
    hub_profile = [
        (-hub_half, 0.008),
        (-hub_half, 0.012),
        (flange_r - 0.004, 0.014),
        (flange_r - 0.002, 0.028),
        (flange_r + 0.003, 0.028),
        (flange_r + 0.006, 0.016),
        (flange_l - 0.006, 0.016),
        (flange_l - 0.003, 0.028),
        (flange_l + 0.002, 0.028),
        (flange_l + 0.004, 0.018),
        (+hub_half - 0.010, 0.018),
        (+hub_half, 0.012),
        (+hub_half, 0.008),
    ]
    add_revolved_profile_x(bm_hub, origin, hub_profile, segs=24, uv_scale=2.0)
    finish_bmesh_object(f"{name_prefix}_Hub", bm_hub, mats["dark_ti"], parent_empty, world_space_baked=False)

    # 5. 24 Crisp Bladed 2-Cross Stainless Spokes
    bm_spokes = bmesh.new()
    num_spokes = 24
    flange_r_rad = 0.025
    rim_bed_r = RIM_INNER_R + 0.002
    for i in range(num_spokes):
        is_left = (i % 2 == 0)
        fx = flange_l if is_left else flange_r
        ang_rim = (2.0 * math.pi * i) / num_spokes
        # Alternate leading/trailing tangential lacing (2-cross feel)
        cross_sign = 1.0 if ((i // 2) % 2 == 0) else -1.0
        ang_hub = ang_rim + cross_sign * math.radians(38.0)

        p_hub = Vector((fx, flange_r_rad * math.cos(ang_hub), flange_r_rad * math.sin(ang_hub)))
        p_rim = Vector((0.0, rim_bed_r * math.cos(ang_rim), rim_bed_r * math.sin(ang_rim)))

        # Aero bladed spoke (thin in X, wider in wheel plane)
        add_loft_tube(
            bm_spokes,
            [p_hub, p_rim],
            [(0.0006, 0.0014), (0.0006, 0.0014)],
            profile_type="ellipse",
            segs=4,
            cap_start=True,
            cap_end=True,
            fwd_hint=Vector((0.0, -math.sin(ang_rim), math.cos(ang_rim))),
        )
    finish_bmesh_object(f"{name_prefix}_Spokes24", bm_spokes, mats["steel"], parent_empty, world_space_baked=False)

    # 6. Centerlock Cross-Drilled Steel Brake Rotor (on +X left side)
    rotor_x = (+0.056 if is_rear else +0.036)
    rotor_outer_r = 0.072 if is_rear else 0.080  # 144mm rear / 160mm front
    rotor_inner_track = rotor_outer_r - 0.015
    rotor_t = 0.0020

    bm_rotor = bmesh.new()
    # Outer braking track built as 24 segments with 12 physical cooling slots/windows
    segs_r = 24
    r_mid1 = rotor_inner_track + 0.004
    r_mid2 = rotor_outer_r - 0.004
    ring_radii = [rotor_inner_track, r_mid1, r_mid2, rotor_outer_r]
    verts_f = [[None] * segs_r for _ in range(4)]
    verts_b = [[None] * segs_r for _ in range(4)]
    for ri, rad in enumerate(ring_radii):
        for si in range(segs_r):
            ang = (2.0 * math.pi * si) / segs_r
            cy, cz = math.cos(ang), math.sin(ang)
            verts_f[ri][si] = bm_rotor.verts.new(Vector((rotor_x - rotor_t * 0.5, rad * cy, rad * cz)))
            verts_b[ri][si] = bm_rotor.verts.new(Vector((rotor_x + rotor_t * 0.5, rad * cy, rad * cz)))

    for si in range(segs_r):
        sn = (si + 1) % segs_r
        # Inner solid ring (0->1) and outer solid ring (2->3) always filled
        for ri in (0, 2):
            bm_rotor.faces.new((verts_f[ri][si], verts_f[ri][sn], verts_f[ri + 1][sn], verts_f[ri + 1][si]))
            bm_rotor.faces.new((verts_b[ri + 1][si], verts_b[ri + 1][sn], verts_b[ri][sn], verts_b[ri][si]))
        # Outer rim edge and inner rim edge
        bm_rotor.faces.new((verts_f[3][si], verts_f[3][sn], verts_b[3][sn], verts_b[3][si]))
        bm_rotor.faces.new((verts_b[0][si], verts_b[0][sn], verts_f[0][sn], verts_f[0][si]))
        # Middle band (1->2): alternate solid bridges and open cross-drilled cooling slots
        if si % 2 == 0:
            bm_rotor.faces.new((verts_f[1][si], verts_f[1][sn], verts_f[2][sn], verts_f[2][si]))
            bm_rotor.faces.new((verts_b[2][si], verts_b[2][sn], verts_b[1][sn], verts_b[1][si]))
        else:
            # Close slot side walls for watertight look
            bm_rotor.faces.new((verts_f[1][si], verts_b[1][si], verts_b[2][si], verts_f[2][si]))
            bm_rotor.faces.new((verts_f[2][sn], verts_b[2][sn], verts_b[1][sn], verts_f[1][sn]))
            bm_rotor.faces.new((verts_f[1][si], verts_f[1][sn], verts_b[1][sn], verts_b[1][si]))
            bm_rotor.faces.new((verts_b[2][si], verts_b[2][sn], verts_f[2][sn], verts_f[2][si]))

    finish_bmesh_object(f"{name_prefix}_BrakeRotor", bm_rotor, mats["steel"], parent_empty, world_space_baked=False)

    # Dark anodized rotor spider (6 swept arms + centerlock ring)
    bm_spider = bmesh.new()
    spider_hub = [
        (rotor_x - 0.003, 0.017),
        (rotor_x + 0.003, 0.017),
        (rotor_x + 0.003, 0.025),
        (rotor_x - 0.003, 0.025),
    ]
    add_revolved_profile_x(bm_spider, origin, spider_hub, segs=18)
    for k in range(6):
        a0 = (2.0 * math.pi * k) / 6.0
        a1 = a0 + math.radians(22.0)
        p0 = Vector((rotor_x, 0.022 * math.cos(a0), 0.022 * math.sin(a0)))
        p1 = Vector((rotor_x, (rotor_inner_track + 0.002) * math.cos(a1), (rotor_inner_track + 0.002) * math.sin(a1)))
        add_loft_tube(
            bm_spider,
            [p0, p1],
            [(0.0022, 0.0045), (0.0018, 0.0035)],
            profile_type="rect_bevel",
            segs=6,
            fwd_hint=Vector((0.0, -math.sin(a0), math.cos(a0))),
        )
    finish_bmesh_object(f"{name_prefix}_RotorSpider", bm_spider, mats["dark_ti"], parent_empty, world_space_baked=False)


# ==============================================================================
# FRAME GROUP (Frame_Group)
# ==============================================================================
def build_frame_group(frame_empty: bpy.types.Object, mats: dict):
    # 1. Main Aero Carbon Diamond Frame (MAT_FramePaint)
    bm_frame = bmesh.new()

    # Head tube (aero Kamm-tail hourglass profile)
    ht_pts = [P_HT_BOT.lerp(P_HT_TOP, t / 5.0) for t in range(6)]
    ht_rad = [
        (0.024, 0.036),
        (0.021, 0.033),
        (0.020, 0.031),
        (0.020, 0.031),
        (0.021, 0.033),
        (0.023, 0.035),
    ]
    add_loft_tube(bm_frame, ht_pts, ht_rad, profile_type="kamm", segs=18)

    # Tapered Aero Down Tube (from lower head tube to BB shell)
    dt_start = P_HT_BOT + 0.025 * U_HT
    dt_end = P_BB + Vector((0.0, -0.015, 0.010))
    dt_pts = []
    dt_rad = []
    for i in range(12):
        t = i / 11.0
        p = dt_start.lerp(dt_end, t)
        # Subtle lower-edge aerodynamic sweep near head tube to hug front wheel
        p.z += 0.010 * math.sin(t * math.pi)
        dt_pts.append(p)
        rx = 0.021 + 0.014 * (t ** 1.3)  # widens smoothly into BB86 shell
        ry = 0.036 + 0.006 * math.sin(t * math.pi)
        dt_rad.append((rx, ry))
    add_loft_tube(bm_frame, dt_pts, dt_rad, profile_type="kamm", segs=18)

    # Aero Top Tube (horizontal aero flattened profile tapering toward seat tube)
    tt_start = P_HT_TOP - 0.022 * U_HT
    tt_end = P_ST_TOP - 0.018 * U_ST
    tt_pts = []
    tt_rad = []
    for i in range(10):
        t = i / 9.0
        p = tt_start.lerp(tt_end, t)
        p.z += 0.006 * math.sin(t * math.pi)
        tt_pts.append(p)
        rx = 0.022 * (1.0 - t) + 0.016 * t
        ry = 0.026 * (1.0 - t) + 0.015 * t
        tt_rad.append((rx, ry))
    add_loft_tube(bm_frame, tt_pts, tt_rad, profile_type="kamm", segs=16, fwd_hint=Vector((0.0, 0.0, 1.0)))

    # Aero Seat Tube (with deep Kamm-tail rear wheel fairing)
    st_pts = []
    st_rad = []
    for i in range(12):
        t = i / 11.0
        p = P_BB.lerp(P_ST_TOP, t)
        st_pts.append(p)
        rx = 0.026 * (1.0 - 0.45 * t) + 0.013 * t
        ry = 0.028 + 0.006 * math.sin(t * math.pi)
        st_rad.append((rx, ry))
    add_loft_tube(bm_frame, st_pts, st_rad, profile_type="kamm", segs=18)

    # Integrated BB86 Bottom Bracket Shell
    bb_profile = [
        (-0.044, 0.023),
        (-0.044, 0.030),
        (-0.028, 0.034),
        (+0.028, 0.034),
        (+0.044, 0.030),
        (+0.044, 0.023),
    ]
    add_revolved_profile_x(bm_frame, P_BB, bb_profile, segs=24)

    # Sculpted Asymmetric Chainstays (left +X and right -X)
    for side in (-1.0, 1.0):
        cs_pts = []
        cs_rad = []
        for i in range(10):
            t = i / 9.0
            # S-curve outward to clear tire (28mm) and chainrings
            x = side * (0.034 + 0.037 * (t ** 0.75) + 0.006 * math.sin(t * math.pi))
            y = P_BB.y + (P_REAR_AXLE.y - P_BB.y) * t
            z = P_BB.z + (P_REAR_AXLE.z - P_BB.z) * (t ** 1.35) - 0.012 * math.sin(t * math.pi)
            cs_pts.append(Vector((x, y, z)))
            rx = 0.011 * (1.0 - 0.35 * t)
            ry = 0.022 * (1.0 - 0.48 * t)
            cs_rad.append((rx, ry))
        add_loft_tube(bm_frame, cs_pts, cs_rad, profile_type="rect_bevel", segs=12, fwd_hint=Vector((0.0, 0.0, 1.0)))

    # Dropped Aero Seatstays (join seat tube low at P_SS_JOIN for aero compliance)
    for side in (-1.0, 1.0):
        ss_pts = []
        ss_rad = []
        for i in range(10):
            t = i / 9.0
            x = side * (0.013 + 0.058 * (t ** 0.70))
            y = P_SS_JOIN.y + (P_REAR_AXLE.y - P_SS_JOIN.y) * t
            z = P_SS_JOIN.z + (P_REAR_AXLE.z - P_SS_JOIN.z) * t + 0.008 * math.sin(t * math.pi)
            ss_pts.append(Vector((x, y, z)))
            rx = 0.0065 * (1.0 - 0.15 * t)
            ry = 0.0115 * (1.0 - 0.20 * t)
            ss_rad.append((rx, ry))
        add_loft_tube(bm_frame, ss_pts, ss_rad, profile_type="kamm", segs=10)

    # Rear Dropouts (flat sculpted aero plates at rear axle)
    for side in (-1.0, 1.0):
        add_box_oriented(bm_frame, Vector((side * 0.072, P_REAR_AXLE.y, P_REAR_AXLE.z)), (0.009, 0.032, 0.034))

    finish_bmesh_object("Frame_CarbonAero", bm_frame, mats["frame_paint"], frame_empty)

    # 2. Aero D-Shaped Carbon Seatpost + Saddle Shell
    bm_post = bmesh.new()
    sp_pts = [(P_ST_TOP - 0.020 * U_ST).lerp(P_SADDLE_CLAMP, i / 5.0) for i in range(6)]
    sp_rad = [(0.011, 0.020)] * 6
    add_loft_tube(bm_post, sp_pts, sp_rad, profile_type="d_shape", segs=14)
    finish_bmesh_object("Seatpost_AeroCarbon", bm_post, mats["carbon"], frame_empty)

    # 3. Slim Cutout Aero Racing Saddle (carbon base + sculpted split nose/wings)
    bm_saddle = bmesh.new()
    s_center = P_SADDLE_CLAMP + Vector((0.0, 0.005, 0.028))
    # Build left and right halves around central ergonomic cutout channel
    for side in (-1.0, 1.0):
        wing_pts = []
        wing_rad = []
        # From nose (-Y) to tail (+Y)
        stations = [
            (-0.135, 0.009, 0.008, 0.009, 0.006),
            (-0.085, 0.014, 0.003, 0.012, 0.007),
            (-0.020, 0.026, 0.000, 0.019, 0.007),
            (+0.045, 0.044, 0.003, 0.026, 0.008),
            (+0.105, 0.042, 0.010, 0.024, 0.007),
            (+0.130, 0.028, 0.014, 0.016, 0.005),
        ]
        for dy, dx_off, dz, rx, rz in stations:
            wing_pts.append(s_center + Vector((side * dx_off, dy, dz)))
            wing_rad.append((rx, rz))
        add_loft_tube(bm_saddle, wing_pts, wing_rad, profile_type="ellipse", segs=12, fwd_hint=Vector((0.0, 0.0, 1.0)))
    # Nose bridge connecting left/right wings
    add_box_oriented(bm_saddle, s_center + Vector((0.0, -0.118, 0.006)), (0.024, 0.042, 0.011))
    # Tail bridge
    add_box_oriented(bm_saddle, s_center + Vector((0.0, +0.116, 0.012)), (0.056, 0.026, 0.010))
    finish_bmesh_object("Saddle_AeroCutout", bm_saddle, mats["grip_rubber"], frame_empty)

    # 4. Anodized Dark Titanium Hardware (Saddle Rails, Clamp, Thru-Axles, Bolts, Rear Caliper)
    bm_hw = bmesh.new()
    # Twin saddle rails
    for side in (-1.0, 1.0):
        rail_pts = [
            s_center + Vector((side * 0.016, -0.095, -0.002)),
            s_center + Vector((side * 0.021, -0.045, -0.024)),
            s_center + Vector((side * 0.021, +0.050, -0.024)),
            s_center + Vector((side * 0.036, +0.105, +0.004)),
        ]
        add_loft_tube(bm_hw, rail_pts, [(0.0036, 0.0036)] * 4, profile_type="ellipse", segs=8)
    # Seatpost rail clamp head
    add_box_oriented(bm_hw, P_SADDLE_CLAMP + Vector((0.0, 0.002, 0.002)), (0.046, 0.036, 0.022))
    # Rear & front thru-axle end nuts
    add_cylinder_between(bm_hw, Vector((-0.078, P_REAR_AXLE.y, P_REAR_AXLE.z)), Vector((+0.078, P_REAR_AXLE.y, P_REAR_AXLE.z)), 0.008, 0.008, segs=12)
    # Rear flat-mount hydraulic brake caliper (+X left chainstay)
    cal_r_pos = Vector((+0.062, P_REAR_AXLE.y - 0.068, P_REAR_AXLE.z + 0.016))
    add_box_oriented(bm_hw, cal_r_pos, (0.024, 0.052, 0.026), rot_euler=(math.radians(15), 0.0, 0.0))
    # Front derailleur braze-on mount & cage
    fd_pos = P_BB + 0.140 * U_ST + Vector((-0.030, -0.015, 0.0))
    add_box_oriented(bm_hw, fd_pos, (0.022, 0.048, 0.038), rot_euler=(math.radians(-16), 0.0, 0.0))
    finish_bmesh_object("Frame_TitaniumHardware", bm_hw, mats["dark_ti"], frame_empty)

    # 5. Aero Water Bottle & Sculpted Carbon Cage (mounted on down tube)
    dt_dir = (dt_end - dt_start).normalized()
    dt_up = Vector((0.0, dt_dir.z, -dt_dir.y)).normalized()  # perpendicular upward into frame triangle
    if dt_up.z < 0:
        dt_up = -dt_up
    bot_base = dt_start.lerp(dt_end, 0.66) + dt_up * 0.052
    bot_top = bot_base - dt_dir * 0.215

    bm_bot = bmesh.new()
    bot_stations = [
        (0.00, 0.024, 0.030),
        (0.08, 0.027, 0.035),
        (0.65, 0.027, 0.035),
        (0.76, 0.023, 0.028),  # grip waist
        (0.84, 0.026, 0.032),  # cap shoulder
        (0.92, 0.022, 0.025),
        (1.00, 0.009, 0.009),  # bite valve
    ]
    b_pts = [bot_base.lerp(bot_top, t) for t, _, _ in bot_stations]
    b_rad = [(rx, ry) for _, rx, ry in bot_stations]
    add_loft_tube(bm_bot, b_pts, b_rad, profile_type="kamm", segs=16, fwd_hint=dt_up)
    finish_bmesh_object("AeroBottle", bm_bot, mats["bottle"], frame_empty)

    bm_cage = bmesh.new()
    # Spine + side aero retention wings
    spine_p0 = dt_start.lerp(dt_end, 0.68) + dt_up * 0.024
    spine_p1 = dt_start.lerp(dt_end, 0.42) + dt_up * 0.024
    add_loft_tube(bm_cage, [spine_p0, spine_p1], [(0.012, 0.004), (0.012, 0.004)], profile_type="rect_bevel", segs=8, fwd_hint=dt_up)
    for side in (-1.0, 1.0):
        wing_pts = [
            bot_base + Vector((side * 0.012, 0.0, 0.0)) - dt_up * 0.026,
            bot_base.lerp(bot_top, 0.25) + Vector((side * 0.030, 0.0, 0.0)) - dt_up * 0.005,
            bot_base.lerp(bot_top, 0.58) + Vector((side * 0.028, 0.0, 0.0)) + dt_up * 0.018,
            bot_base.lerp(bot_top, 0.70) + Vector((side * 0.012, 0.0, 0.0)) + dt_up * 0.026,
        ]
        add_loft_tube(bm_cage, wing_pts, [(0.0035, 0.007)] * 4, profile_type="rect_bevel", segs=6, fwd_hint=dt_up)
    finish_bmesh_object("AeroBottleCage", bm_cage, mats["carbon"], frame_empty)

    # 6. Rear 12-Speed Cassette (on -X drive side of rear axle)
    bm_cass = bmesh.new()
    cog_teeth = [11, 12, 13, 14, 15, 17, 19, 21, 24, 27, 30, 34]
    for idx, t_count in enumerate(cog_teeth):
        # Smallest cog outermost (-0.056), largest cog closest to spokes (-0.019)
        cx = -0.056 + idx * 0.0033
        r_out = 0.020 + (t_count - 11) * 0.00195
        r_in = max(0.014, r_out - 0.009)
        # Keep tooth count visually crisp while respecting triangle budget
        vis_teeth = max(12, min(26, t_count))
        add_gear_ring_x(bm_cass, Vector((cx, P_REAR_AXLE.y, P_REAR_AXLE.z)), r_out, r_in, vis_teeth, 0.0018)
    finish_bmesh_object("RearCassette_12spd", bm_cass, mats["steel"], frame_empty)

    # 7. Rear Derailleur (Hanger, Parallelogram Body, Cage, Twin Jockey Pulleys)
    bm_rd = bmesh.new()
    p_rd_top = Vector((-0.068, P_REAR_AXLE.y + 0.006, P_REAR_AXLE.z - 0.032))
    p_jockey_u = Vector((-0.044, P_REAR_AXLE.y + 0.018, P_REAR_AXLE.z - 0.062))
    p_jockey_l = Vector((-0.044, P_REAR_AXLE.y - 0.014, P_REAR_AXLE.z - 0.122))
    add_box_oriented(bm_rd, p_rd_top, (0.016, 0.034, 0.038), rot_euler=(math.radians(22), 0.0, 0.0))
    # Parallelogram arm
    add_loft_tube(bm_rd, [p_rd_top, p_jockey_u + Vector((-0.010, 0.0, 0.008))], [(0.007, 0.010), (0.007, 0.009)], profile_type="rect_bevel", segs=8)
    # Inner & outer cage plates
    for plate_dx in (-0.006, +0.006):
        add_loft_tube(
            bm_rd,
            [p_jockey_u + Vector((plate_dx, 0.0, 0.0)), p_jockey_l + Vector((plate_dx, 0.0, 0.0))],
            [(0.0018, 0.012), (0.0018, 0.010)],
            profile_type="rect_bevel",
            segs=6,
        )
    # Upper and lower jockey wheels
    add_gear_ring_x(bm_rd, p_jockey_u, 0.022, 0.008, 12, 0.004)
    add_gear_ring_x(bm_rd, p_jockey_l, 0.022, 0.008, 12, 0.004)
    finish_bmesh_object("RearDerailleur", bm_rd, mats["dark_ti"], frame_empty)

    # 8. Sleek Chain Loop (connecting 52T chainring -> cassette -> derailleur pulleys)
    bm_chain = bmesh.new()
    chain_x = -0.046
    r_crank = 0.105
    r_cog = 0.036
    chain_path = []
    # Top wrap around 52T chainring (from bottom-front to top)
    for k in range(11):
        ang = math.radians(-105.0 + k * 21.0)
        chain_path.append(Vector((chain_x, P_BB.y - r_crank * math.cos(ang), P_BB.z + r_crank * math.sin(ang))))
    # Top straight run to rear cassette
    chain_path.append(Vector((chain_x, P_REAR_AXLE.y, P_REAR_AXLE.z + r_cog)))
    # Wrap around back of cassette
    for k in range(5):
        ang = math.radians(90.0 - k * 38.0)
        chain_path.append(Vector((chain_x, P_REAR_AXLE.y + r_cog * math.cos(ang), P_REAR_AXLE.z + r_cog * math.sin(ang))))
    # S-route through upper and lower jockey pulleys
    chain_path.append(Vector((chain_x, p_jockey_u.y - 0.018, p_jockey_u.z + 0.006)))
    chain_path.append(Vector((chain_x, p_jockey_u.y + 0.018, p_jockey_u.z - 0.010)))
    chain_path.append(Vector((chain_x, p_jockey_l.y + 0.018, p_jockey_l.z - 0.008)))
    chain_path.append(Vector((chain_x, p_jockey_l.y - 0.012, p_jockey_l.z - 0.020)))
    # Close loop back to bottom of 52T chainring
    chain_path.append(chain_path[0])

    add_loft_tube(
        bm_chain,
        chain_path,
        [(0.0034, 0.0052)] * len(chain_path),
        profile_type="rect_bevel",
        segs=6,
        cap_start=False,
        cap_end=False,
        fwd_hint=Vector((0.0, 0.0, 1.0)),
    )
    finish_bmesh_object("DrivetrainChain", bm_chain, mats["steel"], frame_empty)

    # 9. Rear Seatpost Ruby LED Taillight Blade (inside Frame_Group)
    tl_center = P_ST_TOP + 0.085 * U_ST + Vector((0.0, 0.017, -0.005))
    bm_tl_housing = bmesh.new()
    tl_p0 = tl_center - 0.036 * U_ST
    tl_p1 = tl_center + 0.036 * U_ST
    add_loft_tube(bm_tl_housing, [tl_p0, tl_p1], [(0.0075, 0.010), (0.0075, 0.010)], profile_type="d_shape", segs=10)
    finish_bmesh_object("Taillight_Housing", bm_tl_housing, mats["dark_ti"], frame_empty)

    bm_tl_lens = bmesh.new()
    tl_l0 = tl_center - 0.031 * U_ST + Vector((0.0, 0.0075, -0.002))
    tl_l1 = tl_center + 0.031 * U_ST + Vector((0.0, 0.0075, -0.002))
    add_loft_tube(bm_tl_lens, [tl_l0, tl_l1], [(0.0048, 0.0042), (0.0048, 0.0042)], profile_type="rect_bevel", segs=8)
    finish_bmesh_object("Taillight_RubyLED", bm_tl_lens, mats["taillight_led"], frame_empty)


# ==============================================================================
# FORK & COCKPIT GROUP (Fork_Steer_Group)
# ==============================================================================
def build_fork_steer_group(fork_empty: bpy.types.Object, mats: dict):
    """Build swept aero carbon fork blades, front brake caliper, integrated aero stem,
    spacer stack, drop handlebars with wrapped matte tape, STI hoods/levers, and white LED headlight.
    """
    # 1. Swept Aero Carbon Fork Blades + Crown (MAT_FramePaint)
    bm_fork = bmesh.new()
    crown_center = P_HT_BOT - 0.010 * U_HT
    add_loft_tube(
        bm_fork,
        [crown_center - 0.022 * U_HT, crown_center + 0.016 * U_HT],
        [(0.024, 0.032), (0.024, 0.035)],
        profile_type="kamm",
        segs=16,
    )
    for side in (-1.0, 1.0):
        blade_pts = []
        blade_rad = []
        for i in range(11):
            t = i / 10.0
            # Wide aero stance clearing 28mm tire + rotor, sweeping forward to front axle
            p_top = crown_center + Vector((side * 0.024, 0.0, -0.010))
            p_bot = Vector((side * 0.052, P_FRONT_AXLE.y, P_FRONT_AXLE.z))
            p = p_top.lerp(p_bot, t)
            # Subtle lateral aero bow + slight forward J-rake near axle
            p.x += side * 0.014 * math.sin(t * math.pi)
            p.y -= 0.008 * math.sin(t * math.pi)
            blade_pts.append(p)
            rx = 0.0085 * (1.0 - 0.25 * t)
            ry = 0.026 * (1.0 - 0.42 * t)
            blade_rad.append((rx, ry))
        add_loft_tube(bm_fork, blade_pts, blade_rad, profile_type="kamm", segs=14)
    finish_bmesh_object("Fork_AeroCarbon", bm_fork, mats["frame_paint"], fork_empty)

    # 2. Front Flat-Mount Brake Caliper + Front Thru-Axle
    bm_fcal = bmesh.new()
    add_cylinder_between(bm_fcal, Vector((-0.056, P_FRONT_AXLE.y, P_FRONT_AXLE.z)), Vector((+0.056, P_FRONT_AXLE.y, P_FRONT_AXLE.z)), 0.008, 0.008, segs=12)
    fcal_pos = Vector((+0.044, P_FRONT_AXLE.y + 0.042, P_FRONT_AXLE.z + 0.064))
    add_box_oriented(bm_fcal, fcal_pos, (0.024, 0.032, 0.054), rot_euler=(math.radians(-17), 0.0, 0.0))
    finish_bmesh_object("FrontCaliper_Hardware", bm_fcal, mats["dark_ti"], fork_empty)

    # 3. Integrated Aero Spacer Stack + Sculpted Aero Stem
    bm_stem = bmesh.new()
    # Spacer stack above head tube
    sp_base = P_HT_TOP
    sp_top = P_HT_TOP + 0.030 * U_HT
    add_loft_tube(bm_stem, [sp_base, sp_top], [(0.020, 0.030), (0.019, 0.028)], profile_type="kamm", segs=14)
    # Integrated aero stem extending forward (-Y) 110mm at -6 deg
    stem_back = sp_top + 0.016 * U_HT
    stem_clamp = stem_back + Vector((0.0, -0.112, 0.008))
    stem_pts = [stem_back.lerp(stem_clamp, i / 5.0) for i in range(6)]
    stem_rad = [
        (0.019, 0.022),
        (0.017, 0.019),
        (0.016, 0.017),
        (0.016, 0.017),
        (0.019, 0.018),
        (0.022, 0.019),
    ]
    add_loft_tube(bm_stem, stem_pts, stem_rad, profile_type="rect_bevel", segs=14, fwd_hint=Vector((0.0, 0.0, 1.0)))
    finish_bmesh_object("Cockpit_AeroStem", bm_stem, mats["carbon"], fork_empty)

    # 4. Sculpted Aero Drop Handlebars (Center Aero Flat Tops = Carbon, Drops = Wrapped Tape)
    # Build smooth symmetric bar curve from left bar-end -> left drop -> left hood -> center -> right hood -> right drop -> right bar-end
    half_w = 0.200  # 400mm wide aero drop bar
    bar_center = stem_clamp

    def drop_curve_side(side: float):
        """Return (points, radii) from center outward through aero tops, bend, and drops."""
        raw = [
            # (x, dy_from_clamp, dz_from_clamp, rx_vert, ry_fore_aft)
            (0.000,  0.000,  0.000, 0.016, 0.017),
            (0.045, -0.004,  0.001, 0.012, 0.023),  # aero flat wing top
            (0.115, -0.010,  0.002, 0.011, 0.024),
            (0.168, -0.022,  0.000, 0.012, 0.019),
            (0.196, -0.056, -0.006, 0.0125, 0.0125),  # start of forward reach
            (0.200, -0.095, -0.022, 0.0125, 0.0125),  # hood mount zone
            (0.201, -0.114, -0.058, 0.0125, 0.0125),  # front hook
            (0.202, -0.102, -0.102, 0.0125, 0.0125),  # lower hook
            (0.203, -0.064, -0.126, 0.0125, 0.0125),  # drop curve
            (0.204, -0.010, -0.132, 0.0125, 0.0125),  # straight lower drop
            (0.204, +0.042, -0.134, 0.0125, 0.0125),  # bar end
        ]
        pts = [bar_center + Vector((side * x, dy, dz)) for x, dy, dz, _, _ in raw]
        rads = [(rx, ry) for _, _, _, rx, ry in raw]
        return pts, rads

    bm_bar = bmesh.new()
    bm_tape = bmesh.new()
    for side in (-1.0, 1.0):
        pts, rads = drop_curve_side(side)
        # Exposed aero carbon top section (indices 0..4)
        add_loft_tube(bm_bar, pts[:5], rads[:5], profile_type="kamm", segs=14, cap_start=False, cap_end=False, fwd_hint=Vector((0.0, -1.0, 0.0)))
        # Wrapped black matte bar tape section (indices 3..10, slightly thicker +2.2mm with subtle wrap swell)
        tape_pts = pts[3:]
        tape_rads = []
        for idx, (rx, ry) in enumerate(rads[3:]):
            swell = 0.0022 + (0.0004 if idx % 2 == 0 else 0.0)
            tape_rads.append((rx + swell, ry + swell))
        add_loft_tube(bm_tape, tape_pts, tape_rads, profile_type="ellipse", segs=14, cap_start=True, cap_end=True, uv_scale=10.0)

    finish_bmesh_object("Handlebar_AeroCarbon", bm_bar, mats["carbon"], fork_empty)
    finish_bmesh_object("Handlebar_BarTape", bm_tape, mats["bar_tape"], fork_empty)

    # 5. Left & Right STI Brake-Shift Hoods + Curved Brake Levers
    bm_hoods = bmesh.new()
    bm_levers = bmesh.new()
    for side in (-1.0, 1.0):
        # Ergonomic STI rubber hood perched at the forward bend
        h_base = bar_center + Vector((side * 0.200, -0.095, -0.015))
        hood_pts = [
            h_base + Vector((0.0, +0.015, -0.008)),
            h_base + Vector((0.0, -0.025, +0.004)),
            h_base + Vector((0.0, -0.064, +0.016)),
            h_base + Vector((0.0, -0.080, +0.042)),  # raised ergonomic horn
            h_base + Vector((0.0, -0.072, +0.056)),
        ]
        hood_rads = [
            (0.015, 0.017),
            (0.017, 0.020),
            (0.016, 0.022),
            (0.014, 0.018),
            (0.010, 0.011),
        ]
        add_loft_tube(bm_hoods, hood_pts, hood_rads, profile_type="rect_bevel", segs=12, fwd_hint=Vector((0.0, 0.0, 1.0)))

        # Sculpted curved carbon/alloy brake-shift lever blade sweeping down in front of drops
        lev_pts = [
            h_base + Vector((0.0, -0.078, +0.014)),
            h_base + Vector((side * 0.003, -0.104, -0.025)),
            h_base + Vector((side * 0.006, -0.112, -0.068)),
            h_base + Vector((side * 0.008, -0.100, -0.106)),
        ]
        lev_rads = [
            (0.007, 0.010),
            (0.006, 0.009),
            (0.005, 0.008),
            (0.004, 0.006),
        ]
        add_loft_tube(bm_levers, lev_pts, lev_rads, profile_type="rect_bevel", segs=8, fwd_hint=Vector((0.0, -1.0, 0.0)))

    finish_bmesh_object("STI_Hoods", bm_hoods, mats["grip_rubber"], fork_empty)
    finish_bmesh_object("STI_BrakeLevers", bm_levers, mats["carbon"], fork_empty)

    # 6. Sleek Front White LED Projector Headlight Housing + Out-Front Mount
    hl_center = stem_clamp + Vector((0.0, -0.058, -0.028))
    bm_hl_body = bmesh.new()
    # Out-front aero mount arm from stem underside
    add_box_oriented(bm_hl_body, stem_clamp + Vector((0.0, -0.028, -0.015)), (0.016, 0.056, 0.008))
    # Sleek cylindrical-aero aluminum headlight housing
    hl_pts = [
        hl_center + Vector((0.0, +0.042, 0.0)),
        hl_center + Vector((0.0, +0.010, 0.0)),
        hl_center + Vector((0.0, -0.036, 0.0)),
        hl_center + Vector((0.0, -0.046, 0.0)),
    ]
    hl_rads = [
        (0.012, 0.011),
        (0.018, 0.015),
        (0.018, 0.015),
        (0.016, 0.013),
    ]
    add_loft_tube(bm_hl_body, hl_pts, hl_rads, profile_type="rect_bevel", segs=14, fwd_hint=Vector((0.0, 0.0, 1.0)))
    finish_bmesh_object("Headlight_Housing", bm_hl_body, mats["dark_ti"], fork_empty)

    # Glowing white projector LED lens
    bm_hl_lens = bmesh.new()
    add_loft_tube(
        bm_hl_lens,
        [hl_center + Vector((0.0, -0.044, 0.0)), hl_center + Vector((0.0, -0.049, 0.0))],
        [(0.014, 0.011), (0.011, 0.009)],
        profile_type="ellipse",
        segs=14,
        fwd_hint=Vector((0.0, 0.0, 1.0)),
    )
    finish_bmesh_object("Headlight_WhiteLED", bm_hl_lens, mats["headlight_led"], fork_empty)


# ==============================================================================
# CRANK GROUP (Crank_Group)
# ==============================================================================
def build_crank_group(crank_empty: bpy.types.Object, mats: dict):
    """Build twin aero crank arms, 4-arm spider, 52T/36T dual chainrings, and clipless pedals.
    Constructed in local coordinates around (0, 0, 0) since crank_empty is at the bottom bracket.
    """
    crank_len = 0.1725
    crank_ang = math.radians(-22.0)  # Drive arm angled forward-down dynamically

    # 1. Sculpted Twin Aero Crank Arms + 4-Arm Spider
    bm_crank = bmesh.new()
    # Spindle core
    add_cylinder_between(bm_crank, Vector((-0.056, 0.0, 0.0)), Vector((+0.056, 0.0, 0.0)), 0.013, 0.013, segs=16)

    # Drive-side (-X) and Non-Drive-side (+X) sculpted aero arms (180 deg opposed)
    for side, ang_offset in ((-1.0, 0.0), (+1.0, math.pi)):
        ang = crank_ang + ang_offset
        dy = -math.cos(ang)  # -Y is forward
        dz = math.sin(ang)
        dir_vec = Vector((0.0, dy, dz)).normalized()
        perp_vec = Vector((0.0, -dz, dy)).normalized()
        arm_pts = []
        arm_rads = []
        for i in range(7):
            t = i / 6.0
            # Q-factor flare outward from BB to pedal spindle
            x = side * (0.056 + 0.018 * (t ** 0.85))
            p = Vector((x, 0.0, 0.0)) + dir_vec * (crank_len * t)
            arm_pts.append(p)
            rx = 0.0085 * (1.0 - 0.18 * t)
            ry = 0.020 * (1.0 - 0.30 * t)
            arm_rads.append((rx, ry))
        add_loft_tube(bm_crank, arm_pts, arm_rads, profile_type="rect_bevel", segs=10, fwd_hint=perp_vec)

    # 4-Arm Asymmetric Aero Spider (on -X drive side)
    spider_x = -0.049
    spider_angles = [crank_ang + math.radians(a) for a in (35, 125, 215, 305)]
    for a in spider_angles:
        p0 = Vector((spider_x - 0.004, 0.018 * math.cos(a), 0.018 * math.sin(a)))
        p1 = Vector((spider_x + 0.003, 0.088 * math.cos(a), 0.088 * math.sin(a)))
        add_loft_tube(
            bm_crank,
            [p0, p1],
            [(0.0045, 0.013), (0.0035, 0.010)],
            profile_type="rect_bevel",
            segs=8,
            fwd_hint=Vector((0.0, -math.sin(a), math.cos(a))),
        )
    finish_bmesh_object("Crank_AeroArmsSpider", bm_crank, mats["carbon"], crank_empty, world_space_baked=False)

    # 2. 52T Outer + 36T Inner Dual Chainrings
    bm_rings = bmesh.new()
    # 52T outer chainring (r = 0.106 m)
    add_gear_ring_x(bm_rings, Vector((-0.047, 0.0, 0.0)), 0.106, 0.082, 52, 0.0032)
    # 36T inner chainring (r = 0.074 m)
    add_gear_ring_x(bm_rings, Vector((-0.040, 0.0, 0.0)), 0.074, 0.058, 36, 0.0028)
    finish_bmesh_object("Crank_Chainrings_52_36T", bm_rings, mats["steel"], crank_empty, world_space_baked=False)

    # 3. Clipless Aero Road Pedals (kept level horizontally)
    bm_pedals = bmesh.new()
    for side, ang_offset in ((-1.0, 0.0), (+1.0, math.pi)):
        ang = crank_ang + ang_offset
        p_end = Vector((side * 0.074, -crank_len * math.cos(ang), crank_len * math.sin(ang)))
        p_outer = p_end + Vector((side * 0.058, 0.0, 0.0))
        # Titanium spindle
        add_cylinder_between(bm_pedals, p_end, p_outer, 0.0055, 0.0045, segs=10)
        # Sculpted triangular aero clipless body
        body_c = p_end + Vector((side * 0.040, 0.0, 0.0))
        ped_pts = [
            body_c + Vector((0.0, -0.046, 0.002)),
            body_c + Vector((0.0, -0.010, 0.000)),
            body_c + Vector((0.0, +0.036, 0.001)),
            body_c + Vector((0.0, +0.046, 0.004)),
        ]
        ped_rads = [
            (0.014, 0.006),
            (0.026, 0.007),
            (0.030, 0.007),
            (0.024, 0.008),
        ]
        add_loft_tube(bm_pedals, ped_pts, ped_rads, profile_type="rect_bevel", segs=8, fwd_hint=Vector((0.0, 0.0, 1.0)))
    finish_bmesh_object("Crank_CliplessPedals", bm_pedals, mats["dark_ti"], crank_empty, world_space_baked=False)


# ==============================================================================
# STUDIO DUSK ENVIRONMENT, LIGHTS & CAMERAS
# ==============================================================================
def build_studio_environment():
    studio_col = bpy.data.collections.new("Studio_Rig")
    bpy.context.scene.collection.children.link(studio_col)

    # Seamless dark slate studio floor at Z = 0.0
    bm_floor = bmesh.new()
    bmesh.ops.create_grid(bm_floor, x_segments=1, y_segments=1, size=14.0)
    # Curve back backdrop upward smoothly along +X and +Y for clean studio framing
    mesh_fl = bpy.data.meshes.new("Studio_Floor")
    bm_floor.to_mesh(mesh_fl)
    bm_floor.free()
    floor_obj = bpy.data.objects.new("Studio_Floor", mesh_fl)
    floor_obj.location = (0.0, 0.0, GROUND_Z)
    studio_col.objects.link(floor_obj)

    m_floor = bpy.data.materials.new("MAT_StudioFloor")
    m_floor.use_nodes = True
    nt = m_floor.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = hex_to_linear_rgba("#090C11")
    bsdf.inputs["Roughness"].default_value = 0.36
    bsdf.inputs["Specular IOR Level"].default_value = 0.48
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    mesh_fl.materials.append(m_floor)

    # Subtle NYC Dusk World Gradient
    world = bpy.data.worlds.new("NYC_Dusk_World")
    bpy.context.scene.world = world
    world.use_nodes = True
    wnt = world.node_tree
    wnt.nodes.clear()
    w_out = wnt.nodes.new("ShaderNodeOutputWorld")
    bg = wnt.nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = hex_to_linear_rgba("#0C1322")
    bg.inputs["Strength"].default_value = 0.22
    wnt.links.new(bg.outputs["Background"], w_out.inputs["Surface"])

    def add_area_light(name, loc, target, energy, color_hex, size_x, size_y, visible_glossy=True):
        ldata = bpy.data.lights.new(name=name, type="AREA")
        ldata.energy = energy
        ldata.color = hex_to_linear_rgba(color_hex)[:3]
        ldata.shape = "RECTANGLE"
        ldata.size = size_x
        ldata.size_y = size_y
        lobj = bpy.data.objects.new(name, ldata)
        lobj.location = Vector(loc)
        direction = Vector(target) - Vector(loc)
        lobj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        lobj.visible_glossy = visible_glossy
        studio_col.objects.link(lobj)
        return lobj

    # Key Softbox (crisp overhead/front-right studio key)
    add_area_light("Light_Key", (-2.2, -1.8, 2.5), (0.0, 0.0, 0.50), 260.0, "#F5F7FF", 1.8, 1.0, visible_glossy=True)
    # Cool Cyan-Blue NYC Dusk Rim Light (carves aero carbon edges & deep rims)
    add_area_light("Light_Rim_Cool", (2.4, 1.2, 1.5), (0.0, 0.0, 0.50), 340.0, "#5CC8FF", 0.6, 2.4, visible_glossy=True)
    # Warm Dusk Streetlamp Rim Accent (rear-right subtle gold)
    add_area_light("Light_Rim_Warm", (-1.8, 2.4, 1.4), (0.0, 0.15, 0.45), 180.0, "#FFB067", 0.8, 1.6, visible_glossy=True)
    # Helper Fill Light (visible_glossy=False per contract!)
    add_area_light("Light_Helper_Fill", (-2.6, 0.2, 0.9), (0.0, 0.0, 0.50), 65.0, "#B8D0E8", 3.0, 1.8, visible_glossy=False)

    return studio_col


def configure_cycles(samples: int, res_x: int, res_y: int):
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.02
    scene.cycles.max_bounces = 8
    scene.cycles.diffuse_bounces = 3
    scene.cycles.glossy_bounces = 4
    scene.cycles.transmission_bounces = 4
    try:
        scene.cycles.use_denoising = True
        scene.cycles.denoiser = "OPENIMAGEDENOISE"
    except Exception:
        pass

    scene.render.resolution_x = res_x
    scene.render.resolution_y = res_y
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"

    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.15


def create_camera(name: str, loc, target, lens_mm: float, studio_col):
    cam_data = bpy.data.cameras.new(name)
    cam_data.lens = lens_mm
    cam_data.clip_start = 0.02
    cam_data.clip_end = 100.0
    cam_obj = bpy.data.objects.new(name, cam_data)
    cam_obj.location = Vector(loc)
    direction = Vector(target) - Vector(loc)
    cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    studio_col.objects.link(cam_obj)
    return cam_obj


def render_shot(shot_id: str, out_dir: str, studio_col):
    shots = {
        "1": {
            "filename": "shot_1_hero_34.png",
            "loc": (-1.42, -1.68, 0.46),
            "target": (0.0, -0.02, 0.48),
            "lens": 54.0,
        },
        "2": {
            "filename": "shot_2_side_profile.png",
            "loc": (-2.65, 0.0, 0.53),
            "target": (0.0, 0.0, 0.53),
            "lens": 74.0,
        },
        "3": {
            "filename": "shot_3_cockpit_closeup.png",
            "loc": (-0.42, -0.96, 0.96),
            "target": (0.0, -0.44, 0.84),
            "lens": 56.0,
        },
        "4": {
            "filename": "shot_4_rear_34.png",
            "loc": (0.86, 1.44, 0.60),
            "target": (0.0, 0.32, 0.46),
            "lens": 54.0,
        },
    }
    cfg = shots[shot_id]
    cam = create_camera(f"Cam_Shot_{shot_id}", cfg["loc"], cfg["target"], cfg["lens"], studio_col)
    bpy.context.scene.camera = cam
    out_path = os.path.abspath(os.path.join(out_dir, cfg["filename"]))
    bpy.context.scene.render.filepath = out_path
    bpy.ops.render.render(write_still=True)
    print(f"[NYC Velo] Rendered Shot {shot_id} -> {out_path}")


# ==============================================================================
# METRICS & GLB EXPORT
# ==============================================================================
def collect_bike_objects(bike_groups):
    objs = []
    for grp in bike_groups:
        objs.append(grp)
        for child in grp.children_recursive:
            objs.append(child)
    return objs


def compute_metrics(bike_groups):
    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    total_tris = 0
    min_co = Vector((1e9, 1e9, 1e9))
    max_co = Vector((-1e9, -1e9, -1e9))

    for obj in collect_bike_objects(bike_groups):
        if obj.type != "MESH":
            continue
        eval_obj = obj.evaluated_get(depsgraph)
        mesh = eval_obj.to_mesh()
        mesh.calc_loop_triangles()
        total_tris += len(mesh.loop_triangles)
        mw = eval_obj.matrix_world
        for v in mesh.vertices:
            wco = mw @ v.co
            min_co.x = min(min_co.x, wco.x)
            min_co.y = min(min_co.y, wco.y)
            min_co.z = min(min_co.z, wco.z)
            max_co.x = max(max_co.x, wco.x)
            max_co.y = max(max_co.y, wco.y)
            max_co.z = max(max_co.z, wco.z)
        eval_obj.to_mesh_clear()

    dims = max_co - min_co
    return {
        "tris": int(total_tris),
        "dimensions_xyz_m": [round(dims.x, 4), round(dims.y, 4), round(dims.z, 4)],
        "wheelbase_m": round(WHEELBASE, 4),
        "wheel_radius_m": round(WHEEL_RADIUS, 4),
        "min_z_m": round(float(min_co.z), 6),
        "forward_axis": "+Z",
        "blender_forward_axis": "-Y",
        "gltf_export_yup": True,
        "groups": [g.name for g in bike_groups],
        "paint_material": "MAT_FramePaint",
    }


def export_glb_and_metrics(bike_groups, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    metrics = compute_metrics(bike_groups)

    metrics_path = os.path.abspath(os.path.join(out_dir, "hero_bike_metrics.json"))
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"[NYC Velo] Metrics -> {metrics_path} ({metrics['tris']} tris, min_z={metrics['min_z_m']})")

    # Select ONLY bike hierarchy for clean GLB export (excluding studio floor/lights/cameras)
    bpy.ops.object.select_all(action="DESELECT")
    bike_objs = collect_bike_objects(bike_groups)
    for obj in bike_objs:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = bike_groups[0]

    glb_path = os.path.abspath(os.path.join(out_dir, "hero_bike.glb"))
    bpy.ops.export_scene.gltf(
        filepath=glb_path,
        export_format="GLB",
        use_selection=True,
        export_yup=True,
        export_apply=True,
        export_materials="EXPORT",
        export_cameras=False,
        export_lights=False,
    )
    print(f"[NYC Velo] Exported GLB -> {glb_path}")
    return metrics


# ==============================================================================
# MAIN ASSEMBLY
# ==============================================================================
def build_hero_bike(out_dir: str):
    bike_col = bpy.data.collections.new("Hero_Bike")
    bpy.context.scene.collection.children.link(bike_col)
    mats = build_materials(out_dir)

    # Named parent empties for live Three.js animation & Bike Shop customization
    frame_group = create_empty("Frame_Group", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), bike_col)
    wheel_f_group = create_empty("Wheel_F_Group", P_FRONT_AXLE, (0.0, 0.0, 0.0), bike_col)
    wheel_r_group = create_empty("Wheel_R_Group", P_REAR_AXLE, (0.0, 0.0, 0.0), bike_col)
    # Fork_Steer_Group local +Z aligned exactly with 73 deg head tube steerer axis
    steer_tilt_x = -(math.pi * 0.5 - HEAD_TUBE_ANGLE)  # -17 deg around X
    fork_steer_group = create_empty("Fork_Steer_Group", P_HT_BOT, (steer_tilt_x, 0.0, 0.0), bike_col)
    crank_group = create_empty("Crank_Group", P_BB, (0.0, 0.0, 0.0), bike_col)

    build_wheel("Wheel_F", wheel_f_group, is_rear=False, mats=mats)
    build_wheel("Wheel_R", wheel_r_group, is_rear=True, mats=mats)
    build_frame_group(frame_group, mats=mats)
    build_fork_steer_group(fork_steer_group, mats=mats)
    build_crank_group(crank_group, mats=mats)

    return [frame_group, wheel_f_group, wheel_r_group, fork_steer_group, crank_group]


def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)

    clear_scene()
    bike_groups = build_hero_bike(args.out)

    if args.shot == "export":
        export_glb_and_metrics(bike_groups, args.out)
        return

    studio_col = build_studio_environment()
    configure_cycles(args.samples, args.res_x, args.res_y)

    if args.shot == "all":
        for sid in ("1", "2", "3", "4"):
            render_shot(sid, args.out, studio_col)
        export_glb_and_metrics(bike_groups, args.out)
    else:
        render_shot(args.shot, args.out, studio_col)


if __name__ == "__main__":
    main()
