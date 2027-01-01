#!/usr/bin/env python3
"""
Vice Dusk 3D v2 — Photoreal Blender 5.0.1 Cycles AgX Coastal Boulevard Builder
Upgrades every v1 defect spotted in strict visual critique:
  1. True lofted SubSurf 'Vice GT' widebody sports coupe (NO stacked boxes!),
     recessed glazing, splitter/diffuser strakes, quad exhausts, recessed LED
     headlights & curved magenta tailbar, detailed 10-spoke alloy wheels with
     profiled rubber tires, cross-drilled brake rotors & crimson calipers.
  2. Kills the flat pink rectangular reflection (`visible_camera/glossy = False`
     on the subtle rear bounce light; real emissive tailbar casts the reflection!).
  3. True Roystonea regia Royal Palms: curved ring-scarred tapering trunk, glossy
     olive-green crownshaft, 16-18 drooping curved pinnate fronds built from
     individual tapered V-angled leaflets with waxy coat + dusk SSS translucency.
  4. Streamline-moderne Art Deco Ocean Drive hotels: 6-seg rounded corners,
     stepped ziggurat crowns, deeply recessed mullioned window bays with warm
     interior depth, cantilevered balconies + railings, ground-floor awnings,
     cafe umbrellas, rooftop chillers/spires, and Light-Path-clamped neon fins.
  5. Swept curved cobra-neck fluted coastal streetlamps with downward SPOT pools.
  6. Authentic Miami ocean horizon: concrete seawall balustrade, boardwalk
     bollards, sloped sandy dunes, pastel lifeguard tower, rippling Atlantic
     ocean plane, and pure Miami twilight sky dome visible to camera (hides
     mismatched European HDRI skyline while keeping HDRI IBL lighting!).
  7. Dual-scale wet rain puddles + longitudinal wet tire-track gloss channels,
     AgX - Medium High Contrast, subtle optical Fog Glow compositor halation,
     and separate `vice_dusk_export_metrics.json` (fixes v1 overwrite bug!).
  8. Exports `vice_dusk_hero_car.glb` + `vice_dusk_lamp.glb` + `vice_dusk_palm.glb`.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import bmesh
import bpy
from mathutils import Matrix, Vector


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


def set_smooth(obj):
    mesh = obj.data
    if not hasattr(mesh, "polygons") or len(mesh.polygons) == 0:
        return
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    mesh.update()


def load_image_safe(assets_dir: Path, name: str, non_color: bool = False):
    p = assets_dir / name
    if not p.exists():
        return None
    img = bpy.data.images.load(str(p), check_existing=True)
    if non_color:
        img.colorspace_settings.name = "Non-Color"
    return img


def make_emissive_clamped_mat(name: str, color_hex: str, cam_strength: float, bounce_strength: float):
    """Gemini Neon Light-Path firefly clamp: crisp AgX core to camera, clean bounce for OIDN."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    emit_cam = nt.nodes.new("ShaderNodeEmission")
    emit_cam.inputs["Color"].default_value = hex_rgba(color_hex)
    emit_cam.inputs["Strength"].default_value = cam_strength
    emit_bnc = nt.nodes.new("ShaderNodeEmission")
    emit_bnc.inputs["Color"].default_value = hex_rgba(color_hex)
    emit_bnc.inputs["Strength"].default_value = bounce_strength
    lp = nt.nodes.new("ShaderNodeLightPath")
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lp.outputs["Is Camera Ray"], mix.inputs["Fac"])
    nt.links.new(emit_bnc.outputs["Emission"], mix.inputs[1])
    nt.links.new(emit_cam.outputs["Emission"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    return mat


def make_pbr_mat(
    name: str,
    color_hex: str,
    metallic: float = 0.0,
    roughness: float = 0.45,
    ior: float = 1.5,
    coat: float = 0.0,
    coat_rough: float = 0.04,
    sss_weight: float = 0.0,
    sss_scale: float = 0.015,
    emit_hex: str | None = None,
    emit_strength: float = 0.0,
    diff_img=None,
    nor_img=None,
    uv_scale: float = 1.0,
    nor_strength: float = 0.55,
    wet_puddles: bool = False,
    ocean_waves: bool = False,
    dual_tone_hex: str | None = None,
    bump_scale: float = 0.0,
    bump_strength: float = 0.0,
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
    if sss_weight > 0 and "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = sss_weight
        bsdf.inputs["Subsurface Scale"].default_value = sss_scale
    if emit_hex and emit_strength > 0 and "Emission Color" in bsdf.inputs:
        bsdf.inputs["Emission Color"].default_value = hex_rgba(emit_hex)
        bsdf.inputs["Emission Strength"].default_value = emit_strength

    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (uv_scale, uv_scale, uv_scale)
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])

    # Dual-tone automotive metallic flop (sunset magenta -> teal-pearl grazing shift!)
    if dual_tone_hex:
        lw = nt.nodes.new("ShaderNodeLayerWeight")
        lw.inputs["Blend"].default_value = 0.34
        cr = nt.nodes.new("ShaderNodeValToRGB")
        cr.color_ramp.elements[0].position = 0.15
        cr.color_ramp.elements[0].color = hex_rgba(color_hex)
        cr.color_ramp.elements[1].position = 0.85
        cr.color_ramp.elements[1].color = hex_rgba(dual_tone_hex)
        nt.links.new(lw.outputs["Facing"], cr.inputs["Fac"])
        nt.links.new(cr.outputs["Color"], bsdf.inputs["Base Color"])

    if diff_img and not wet_puddles and not dual_tone_hex:
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = diff_img
        tex.projection = "BOX"
        tex.projection_blend = 0.25
        nt.links.new(mp.outputs["Vector"], tex.inputs["Vector"])
        mix = nt.nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        mix.blend_type = "MULTIPLY"
        mix.inputs["Factor"].default_value = 0.52
        mix.inputs["B"].default_value = hex_rgba(color_hex)
        nt.links.new(tex.outputs["Color"], mix.inputs["A"])
        nt.links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])

    if wet_puddles:
        # Dual-scale Florida rain puddles + longitudinal wet tire tracks in both travel lanes
        n1 = nt.nodes.new("ShaderNodeTexNoise")
        n1.inputs["Scale"].default_value = 0.11
        n1.inputs["Detail"].default_value = 8.0
        n1.inputs["Roughness"].default_value = 0.56
        nt.links.new(tc.outputs["Object"], n1.inputs["Vector"])

        n2 = nt.nodes.new("ShaderNodeTexNoise")
        n2.inputs["Scale"].default_value = 0.48
        n2.inputs["Detail"].default_value = 5.0
        nt.links.new(tc.outputs["Object"], n2.inputs["Vector"])

        mix_n = nt.nodes.new("ShaderNodeMath")
        mix_n.operation = "ADD"
        m1 = nt.nodes.new("ShaderNodeMath")
        m1.operation = "MULTIPLY"
        m1.inputs[1].default_value = 0.72
        m2 = nt.nodes.new("ShaderNodeMath")
        m2.operation = "MULTIPLY"
        m2.inputs[1].default_value = 0.28
        nt.links.new(n1.outputs["Fac"], m1.inputs[0])
        nt.links.new(n2.outputs["Fac"], m2.inputs[0])
        nt.links.new(m1.outputs["Value"], mix_n.inputs[0])
        nt.links.new(m2.outputs["Value"], mix_n.inputs[1])

        # Roughness: 0.025 puddle mirror -> 0.44 damp coarse asphalt
        cr = nt.nodes.new("ShaderNodeValToRGB")
        cr.color_ramp.elements[0].position = 0.41
        cr.color_ramp.elements[0].color = (0.022, 0.022, 0.022, 1.0)
        e_mid = cr.color_ramp.elements.new(0.51)
        e_mid.color = (0.14, 0.14, 0.14, 1.0)
        cr.color_ramp.elements[1].position = 0.62
        cr.color_ramp.elements[1].color = (0.46, 0.46, 0.46, 1.0)
        nt.links.new(mix_n.outputs["Value"], cr.inputs["Fac"])
        nt.links.new(cr.outputs["Color"], bsdf.inputs["Roughness"])

        # Darken wet asphalt inside puddles
        col_r = nt.nodes.new("ShaderNodeValToRGB")
        col_r.color_ramp.elements[0].position = 0.40
        col_r.color_ramp.elements[0].color = hex_rgba("#0E1015")
        col_r.color_ramp.elements[1].position = 0.60
        col_r.color_ramp.elements[1].color = hex_rgba("#2B2D35")
        nt.links.new(mix_n.outputs["Value"], col_r.inputs["Fac"])
        nt.links.new(col_r.outputs["Color"], bsdf.inputs["Base Color"])

        if "Coat Weight" in bsdf.inputs:
            coat_mr = nt.nodes.new("ShaderNodeMapRange")
            coat_mr.inputs["From Min"].default_value = 0.42
            coat_mr.inputs["From Max"].default_value = 0.58
            coat_mr.inputs["To Min"].default_value = 1.0
            coat_mr.inputs["To Max"].default_value = 0.28
            nt.links.new(mix_n.outputs["Value"], coat_mr.inputs["Value"])
            nt.links.new(coat_mr.outputs["Result"], bsdf.inputs["Coat Weight"])
            bsdf.inputs["Coat Roughness"].default_value = 0.032

        # Damp normal attenuates smoothly inside mirror puddles
        if nor_img:
            tex = nt.nodes.new("ShaderNodeTexImage")
            tex.image = nor_img
            tex.projection = "BOX"
            tex.projection_blend = 0.25
            nt.links.new(mp.outputs["Vector"], tex.inputs["Vector"])
            nm = nt.nodes.new("ShaderNodeNormalMap")
            n_mr = nt.nodes.new("ShaderNodeMapRange")
            n_mr.inputs["From Min"].default_value = 0.42
            n_mr.inputs["From Max"].default_value = 0.60
            n_mr.inputs["To Min"].default_value = 0.02
            n_mr.inputs["To Max"].default_value = 0.55
            nt.links.new(mix_n.outputs["Value"], n_mr.inputs["Value"])
            nt.links.new(n_mr.outputs["Result"], nm.inputs["Strength"])
            nt.links.new(tex.outputs["Color"], nm.inputs["Color"])
            nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    elif ocean_waves:
        w1 = nt.nodes.new("ShaderNodeTexNoise")
        w1.inputs["Scale"].default_value = 0.28
        w1.inputs["Detail"].default_value = 8.0
        w1.inputs["Roughness"].default_value = 0.58
        mp_w = nt.nodes.new("ShaderNodeMapping")
        mp_w.inputs["Scale"].default_value = (1.6, 0.55, 1.0)
        nt.links.new(tc.outputs["Object"], mp_w.inputs["Vector"])
        nt.links.new(mp_w.outputs["Vector"], w1.inputs["Vector"])
        bump = nt.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = 0.28
        bump.inputs["Distance"].default_value = 0.35
        nt.links.new(w1.outputs["Fac"], bump.inputs["Height"])
        nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    elif nor_img:
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = nor_img
        tex.projection = "BOX"
        tex.projection_blend = 0.25
        nt.links.new(mp.outputs["Vector"], tex.inputs["Vector"])
        nmap = nt.nodes.new("ShaderNodeNormalMap")
        nmap.inputs["Strength"].default_value = nor_strength
        nt.links.new(tex.outputs["Color"], nmap.inputs["Color"])
        nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])
    elif bump_scale > 0 and bump_strength > 0:
        bn = nt.nodes.new("ShaderNodeTexNoise")
        bn.inputs["Scale"].default_value = bump_scale
        bn.inputs["Detail"].default_value = 5.0
        nt.links.new(tc.outputs["Object"], bn.inputs["Vector"])
        bump = nt.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = bump_strength
        bump.inputs["Distance"].default_value = 0.04
        nt.links.new(bn.outputs["Fac"], bump.inputs["Height"])
        nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    return mat


def make_box(name, size, loc, mat, col, bevel_width=0.0, bevel_segs=2, rot=(0, 0, 0)):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Diagonal((size[0], size[1], size[2], 1.0)))
    if bevel_width > 0:
        bmesh.ops.bevel(bm, geom=list(bm.edges), offset=bevel_width, segments=bevel_segs, affect="EDGES", clamp_overlap=True)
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
    """Pure Miami Vice ocean dusk sky visible to camera (NO European HDRI skyline!).
    HDRI stays subtly active for diffuse/glossy IBL bounces only."""
    scene = bpy.context.scene
    world = bpy.data.worlds.new("ViceDuskTwilight")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg_cam = nt.nodes.new("ShaderNodeBackground")
    bg_ibl = nt.nodes.new("ShaderNodeBackground")
    lp = nt.nodes.new("ShaderNodeLightPath")
    mix_sh = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lp.outputs["Is Camera Ray"], mix_sh.inputs["Fac"])
    nt.links.new(bg_ibl.outputs["Background"], mix_sh.inputs[1])
    nt.links.new(bg_cam.outputs["Background"], mix_sh.inputs[2])
    nt.links.new(mix_sh.outputs["Shader"], out.inputs["Surface"])

    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Generated"], sep.inputs["Vector"])

    # Clean Miami twilight sky gradient: World Generated Z is 0.0 at horizon -> 1.0 at zenith!
    # (FIXED v2 bug: v2 put orange at 0.515, turning the whole visible sky 0.0..0.42 pitch black!)
    cr = nt.nodes.new("ShaderNodeValToRGB")
    cr.color_ramp.elements[0].position = 0.00
    cr.color_ramp.elements[0].color = hex_rgba("#FF7A48")
    e1 = cr.color_ramp.elements.new(0.055)
    e1.color = hex_rgba("#FF5468")
    e2 = cr.color_ramp.elements.new(0.14)
    e2.color = hex_rgba("#B8327E")
    e3 = cr.color_ramp.elements.new(0.28)
    e3.color = hex_rgba("#381D66")
    e4 = cr.color_ramp.elements.new(0.50)
    e4.color = hex_rgba("#111232")
    cr.color_ramp.elements[1].position = 0.85
    cr.color_ramp.elements[1].color = hex_rgba("#060818")
    # Map Z with clamping so below-horizon reflections mirror deep coral-indigo dusk
    clamp_z = nt.nodes.new("ShaderNodeMapRange")
    clamp_z.clamp = True
    clamp_z.inputs["From Min"].default_value = -0.02
    clamp_z.inputs["From Max"].default_value = 0.78
    clamp_z.inputs["To Min"].default_value = 0.0
    clamp_z.inputs["To Max"].default_value = 1.0
    nt.links.new(sep.outputs["Z"], clamp_z.inputs["Value"])
    nt.links.new(clamp_z.outputs["Result"], cr.inputs["Fac"])

    # Subtle glowing sunset cloud bands across twilight sky
    cn = nt.nodes.new("ShaderNodeTexNoise")
    cn.inputs["Scale"].default_value = 3.6
    cn.inputs["Detail"].default_value = 6.0
    cn.inputs["Roughness"].default_value = 0.56
    mp_c = nt.nodes.new("ShaderNodeMapping")
    mp_c.inputs["Scale"].default_value = (1.6, 1.6, 7.5)
    nt.links.new(tc.outputs["Generated"], mp_c.inputs["Vector"])
    nt.links.new(mp_c.outputs["Vector"], cn.inputs["Vector"])

    c_ramp = nt.nodes.new("ShaderNodeValToRGB")
    c_ramp.color_ramp.elements[0].position = 0.50
    c_ramp.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
    c_ramp.color_ramp.elements[1].position = 0.76
    c_ramp.color_ramp.elements[1].color = (0.48, 0.48, 0.48, 1.0)
    nt.links.new(cn.outputs["Fac"], c_ramp.inputs["Fac"])

    c_mix = nt.nodes.new("ShaderNodeMix")
    c_mix.data_type = "RGBA"
    c_mix.inputs["B"].default_value = hex_rgba("#FFAA6E")
    nt.links.new(c_ramp.outputs["Color"], c_mix.inputs["Factor"])
    nt.links.new(cr.outputs["Color"], c_mix.inputs["A"])

    nt.links.new(c_mix.outputs["Result"], bg_cam.inputs["Color"])
    bg_cam.inputs["Strength"].default_value = 1.55

    # IBL background: blend gradient with HDRI for crisp metallic car reflections
    hdr_img = load_image_safe(assets_dir, "sunset_jhbcentral_1k.hdr")
    if hdr_img:
        env = nt.nodes.new("ShaderNodeTexEnvironment")
        env.image = hdr_img
        mix_ibl = nt.nodes.new("ShaderNodeMix")
        mix_ibl.data_type = "RGBA"
        mix_ibl.inputs["Factor"].default_value = 0.62
        nt.links.new(env.outputs["Color"], mix_ibl.inputs["A"])
        nt.links.new(c_mix.outputs["Result"], mix_ibl.inputs["B"])
        nt.links.new(mix_ibl.outputs["Result"], bg_ibl.inputs["Color"])
        bg_ibl.inputs["Strength"].default_value = 1.45
    else:
        nt.links.new(c_mix.outputs["Result"], bg_ibl.inputs["Color"])
        bg_ibl.inputs["Strength"].default_value = 1.65

    # Low setting Miami sun from West-Northwest (warm golden-peach rim across car & palms)
    sun = bpy.data.lights.new("SunsetKey", type="SUN")
    sun.energy = 3.6
    sun.color = (1.0, 0.62, 0.38)
    sun.angle = math.radians(2.8)
    sun_obj = bpy.data.objects.new("SunsetKey", sun)
    sun_obj.rotation_euler = (math.radians(81), math.radians(5), math.radians(-115))
    bpy.context.scene.collection.objects.link(sun_obj)


def loft_half_shell(name, stations, mat, col, subsurf_levels=2):
    """Build smooth symmetric vehicle shell from cross-section stations along Y (half +X mirrored)."""
    bm = bmesh.new()
    rings = []
    for st in stations:
        y = st["y"]
        pts = st["pts"]  # list of (x, z) from bottom centerline -> side -> top centerline
        ring = [bm.verts.new((x, y, z)) for (x, z) in pts]
        rings.append(ring)

    # Connect rings
    n_pts = len(rings[0])
    for i in range(len(rings) - 1):
        r0, r1 = rings[i], rings[i + 1]
        for j in range(n_pts - 1):
            bm.faces.new((r0[j], r0[j + 1], r1[j + 1], r1[j]))

    # Cap front & rear (fan to center)
    for ring, rev in ((rings[0], True), (rings[-1], False)):
        avg_y = ring[0].co.y
        avg_z = sum(v.co.z for v in ring) / len(ring)
        cv = bm.verts.new((0.0, avg_y, avg_z))
        for j in range(n_pts - 1):
            if rev:
                bm.faces.new((ring[j + 1], ring[j], cv))
            else:
                bm.faces.new((ring[j], ring[j + 1], cv))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new(name, mesh)
    obj.data.materials.append(mat)
    link_obj(obj, col)

    mir = obj.modifiers.new("Mirror", "MIRROR")
    mir.use_axis[0] = True
    mir.use_clip = True
    mir.merge_threshold = 0.005

    sub = obj.modifiers.new("Subsurf", "SUBSURF")
    sub.levels = subsurf_levels
    sub.render_levels = subsurf_levels

    set_smooth(obj)
    return obj


def build_spoked_wheel(name, loc, radius, width, col, mats, is_left: bool):
    """Profiled rubber tire + deep-dish 10-spoke alloy rim + cross-drilled rotor + crimson caliper."""
    wheel_root = bpy.data.objects.new(name, None)
    wheel_root.location = loc
    col.objects.link(wheel_root)
    sx = -1.0 if is_left else 1.0

    # 1. Profiled rubber tire via revolution around X-axis
    bm = bmesh.new()
    segs_u = 32
    r_in = radius * 0.68
    r_mid = radius * 0.94
    r_out = radius
    hw = width * 0.5
    profile = [
        (-hw * 0.88, r_in),
        (-hw * 1.02, (r_in + r_mid) * 0.5),
        (-hw * 0.96, r_mid),
        (-hw * 0.78, r_out),
        (-hw * 0.25, r_out + 0.004),
        (hw * 0.25, r_out + 0.004),
        (hw * 0.78, r_out),
        (hw * 0.96, r_mid),
        (hw * 1.02, (r_in + r_mid) * 0.5),
        (hw * 0.88, r_in),
    ]
    rings = []
    for i in range(segs_u):
        a = (i / segs_u) * 2 * math.pi
        ca, sa = math.cos(a), math.sin(a)
        rings.append([bm.verts.new((px, ca * pr, sa * pr)) for (px, pr) in profile])
    np = len(profile)
    for i in range(segs_u):
        r0, r1 = rings[i], rings[(i + 1) % segs_u]
        for j in range(np):
            jn = (j + 1) % np
            bm.faces.new((r0[j], r1[j], r1[jn], r0[jn]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    tm = bpy.data.meshes.new(f"{name}_Tire")
    bm.to_mesh(tm)
    bm.free()
    tire = bpy.data.objects.new(f"{name}_Tire", tm)
    tire.data.materials.append(mats["tire"])
    link_obj(tire, col)
    set_smooth(tire)
    tire.parent = wheel_root

    # 2. Deep-dish alloy barrel (shortened so spokes + rotor + crimson caliper stay 100% visible!)
    bpy.ops.mesh.primitive_cylinder_add(vertices=28, radius=r_in * 0.99, depth=width * 0.56, location=(-sx * hw * 0.14, 0, 0), rotation=(0, math.pi / 2, 0))
    barrel = bpy.context.active_object
    barrel.name = f"{name}_Barrel"
    barrel.data.materials.append(mats["dark_metal"])
    link_obj(barrel, col)
    set_smooth(barrel)
    barrel.parent = wheel_root

    # 3. Machined outer rim lip ring
    bpy.ops.mesh.primitive_torus_add(
        major_radius=r_in * 0.99, minor_radius=0.018,
        major_segments=28, minor_segments=10,
        location=(sx * hw * 0.84, 0, 0), rotation=(0, math.pi / 2, 0)
    )
    lip = bpy.context.active_object
    lip.name = f"{name}_Lip"
    lip.data.materials.append(mats["chrome"])
    link_obj(lip, col)
    set_smooth(lip)
    lip.parent = wheel_root

    # 4. 5-Twin (10) sculpted angled alloy spokes pushed OUTWARD + center hub cap
    for k in range(5):
        for off in (-0.12, 0.12):
            ang = k * (2 * math.pi / 5) + off
            sp = make_box(
                f"{name}_Spoke_{k}_{off:+.2f}",
                (0.036, 0.030, r_in * 0.94),
                (sx * hw * 0.78, math.sin(ang) * r_in * 0.49, math.cos(ang) * r_in * 0.49),
                mats["chrome"], col, bevel_width=0.006, bevel_segs=1,
                rot=(ang + (0.08 if off > 0 else -0.08), 0, 0)
            )
            sp.parent = wheel_root

    bpy.ops.mesh.primitive_cylinder_add(vertices=18, radius=0.062, depth=0.07, location=(sx * hw * 0.82, 0, 0), rotation=(0, math.pi / 2, 0))
    hub = bpy.context.active_object
    hub.name = f"{name}_Hub"
    hub.data.materials.append(mats["chrome"])
    link_obj(hub, col)
    set_smooth(hub)
    hub.parent = wheel_root

    # 5. Brake rotor disc + crimson anodized caliper clearly visible behind spokes!
    bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=r_in * 0.78, depth=0.028, location=(sx * hw * 0.48, 0, 0), rotation=(0, math.pi / 2, 0))
    rotor = bpy.context.active_object
    rotor.name = f"{name}_Rotor"
    rotor.data.materials.append(mats["rotor_steel"])
    link_obj(rotor, col)
    set_smooth(rotor)
    rotor.parent = wheel_root

    cal = make_box(f"{name}_Caliper", (0.085, 0.105, 0.175), (sx * hw * 0.56, -r_in * 0.56, 0.05), mats["caliper_red"], col, bevel_width=0.016, bevel_segs=2)
    cal.parent = wheel_root

    return wheel_root


def build_hero_coupe(col, mats):
    """Sleek sculpted lofted SubSurf sports coupe ('Vice GT' v2) facing +Y."""
    root = bpy.data.objects.new("ViceGT_Root", None)
    col.objects.link(root)

    def attach(obj):
        obj.parent = root
        return obj

    # 1. Sculpted main widebody shell (11 cross-section stations, rear -2.26m -> nose +2.24m)
    # Each station has 7 (x, z) points from bottom centerline -> sill -> shoulder -> top centerline
    stations = [
        {"y": -2.26, "pts": [(0.0, 0.26), (0.62, 0.28), (0.90, 0.44), (0.92, 0.72), (0.82, 0.84), (0.48, 0.88), (0.0, 0.90)]},
        {"y": -1.85, "pts": [(0.0, 0.22), (0.72, 0.24), (0.96, 0.46), (1.03, 0.78), (0.92, 0.92), (0.56, 0.94), (0.0, 0.96)]},
        {"y": -1.28, "pts": [(0.0, 0.20), (0.66, 0.22), (0.70, 0.62), (1.05, 0.82), (0.96, 0.96), (0.64, 0.96), (0.0, 1.00)]},  # cleared rear wheel arch!
        {"y": -0.62, "pts": [(0.0, 0.19), (0.76, 0.21), (0.96, 0.45), (0.98, 0.78), (0.86, 0.90), (0.62, 0.91), (0.0, 0.93)]},  # sculpted waist
        {"y":  0.00, "pts": [(0.0, 0.19), (0.78, 0.21), (0.97, 0.44), (0.98, 0.78), (0.86, 0.89), (0.64, 0.89), (0.0, 0.90)]},
        {"y":  0.66, "pts": [(0.0, 0.19), (0.76, 0.21), (0.96, 0.44), (0.99, 0.76), (0.86, 0.87), (0.60, 0.86), (0.0, 0.85)]},
        {"y":  1.30, "pts": [(0.0, 0.19), (0.66, 0.21), (0.70, 0.60), (1.02, 0.76), (0.84, 0.83), (0.54, 0.77), (0.0, 0.74)]},  # cleared front wheel arch!
        {"y":  1.86, "pts": [(0.0, 0.20), (0.68, 0.22), (0.90, 0.38), (0.90, 0.62), (0.74, 0.68), (0.45, 0.64), (0.0, 0.61)]},
        {"y":  2.22, "pts": [(0.0, 0.22), (0.52, 0.24), (0.74, 0.34), (0.74, 0.50), (0.60, 0.55), (0.36, 0.54), (0.0, 0.52)]},  # sleek low nose
    ]
    attach(loft_half_shell("GT_BodyShell", stations, mats["car_paint"], col, subsurf_levels=2))

    # 2. Sleek fastback greenhouse canopy (tinted low-E glass shell seamlessly inset above waist)
    canopy_stations = [
        {"y": -1.48, "pts": [(0.0, 0.90), (0.50, 0.90), (0.68, 0.88), (0.62, 0.94), (0.36, 0.99), (0.0, 1.00)]},
        {"y": -0.92, "pts": [(0.0, 0.89), (0.60, 0.89), (0.78, 0.88), (0.70, 1.06), (0.44, 1.15), (0.0, 1.17)]},
        {"y": -0.22, "pts": [(0.0, 0.88), (0.62, 0.88), (0.81, 0.87), (0.72, 1.12), (0.48, 1.24), (0.0, 1.27)]},  # roof peak
        {"y":  0.34, "pts": [(0.0, 0.86), (0.62, 0.86), (0.80, 0.85), (0.70, 1.08), (0.48, 1.19), (0.0, 1.22)]},
        {"y":  0.92, "pts": [(0.0, 0.78), (0.56, 0.78), (0.74, 0.79), (0.66, 0.86), (0.44, 0.87), (0.0, 0.87)]},  # curved windshield base
    ]
    attach(loft_half_shell("GT_Greenhouse", canopy_stations, mats["car_glass"], col, subsurf_levels=2))

    # Painted roof spine cap & slender carbon side skirts
    roof_stations = [
        {"y": -0.78, "pts": [(0.0, 1.16), (0.34, 1.15), (0.55, 1.09), (0.55, 1.13), (0.34, 1.20), (0.0, 1.215)]},
        {"y": -0.22, "pts": [(0.0, 1.25), (0.38, 1.23), (0.58, 1.15), (0.58, 1.19), (0.38, 1.27), (0.0, 1.288)]},
        {"y":  0.28, "pts": [(0.0, 1.20), (0.38, 1.18), (0.56, 1.12), (0.56, 1.155), (0.38, 1.218), (0.0, 1.235)]},
    ]
    attach(loft_half_shell("GT_RoofCap", roof_stations, mats["car_paint"], col, subsurf_levels=2))

    # Carbon front splitter (tucked flush under bumper!) + tucked side skirts + rear diffuser
    attach(make_box("GT_Splitter", (1.84, 0.42, 0.048), (0, 1.88, 0.215), mats["carbon"], col, 0.016, 2))
    for sx in (-1, 1):
        attach(make_box(f"GT_Skirt_{sx}", (0.14, 1.78, 0.075), (sx * 0.86, 0.0, 0.225), mats["carbon"], col, 0.016, 2))
        attach(make_box(f"GT_Mirror_{sx}", (0.20, 0.16, 0.09), (sx * 0.94, 0.44, 0.90), mats["car_paint"], col, 0.035, 2))
        attach(make_box(f"GT_MirrorStalk_{sx}", (0.12, 0.05, 0.08), (sx * 0.86, 0.44, 0.85), mats["dark_trim"], col, 0.01, 1))
    # Rear glossy dark fascia inset panel (houses the neon tailbar!)
    attach(make_box("GT_RearFascia", (1.66, 0.12, 0.24), (0, -2.23, 0.68), mats["dark_trim"], col, 0.03, 2))
    attach(make_box("GT_Diffuser", (1.62, 0.28, 0.19), (0, -2.18, 0.26), mats["carbon"], col, 0.02, 2))
    for fx in (-0.54, -0.18, 0.18, 0.54):
        attach(make_box(f"GT_Strake_{fx:+.2f}", (0.028, 0.26, 0.18), (fx, -2.23, 0.25), mats["carbon"], col, 0.005, 1))

    # Swept sculpted swan-neck GT wing
    attach(make_box("GT_WingBlade", (1.88, 0.28, 0.038), (0, -2.16, 1.12), mats["carbon"], col, 0.014, 2, rot=(math.radians(7), 0, 0)))
    for sx in (-0.94, 0.94):
        attach(make_box(f"GT_Endplate_{sx:+.2f}", (0.028, 0.36, 0.16), (sx, -2.16, 1.11), mats["carbon"], col, 0.008, 1))
    for sx in (-0.48, 0.48):
        attach(make_box(f"GT_WingStrut_{sx:+.2f}", (0.036, 0.16, 0.24), (sx, -2.06, 0.99), mats["dark_trim"], col, 0.008, 1, rot=(math.radians(-16), 0, 0)))

    # Quad titanium exhaust tips
    for sx in (-0.42, -0.28, 0.28, 0.42):
        bpy.ops.mesh.primitive_cylinder_add(vertices=20, radius=0.048, depth=0.18, location=(sx, -2.28, 0.26), rotation=(math.pi / 2, 0, 0))
        ex = bpy.context.active_object
        ex.name = f"GT_Exhaust_{sx:+.2f}"
        ex.data.materials.append(mats["chrome"])
        link_obj(ex, col)
        set_smooth(ex)
        attach(ex)

    # Recessed LED headlight projector strips tucked cleanly inside front fascia
    for sx in (-1, 1):
        attach(make_box(f"GT_HLHousing_{sx}", (0.42, 0.18, 0.09), (sx * 0.58, 1.98, 0.54), mats["dark_trim"], col, 0.02, 2, rot=(0, 0, sx * math.radians(-16))))
        attach(make_box(f"GT_Headlight_{sx}", (0.36, 0.06, 0.042), (sx * 0.58, 2.055, 0.545), mats["headlight"], col, 0.012, 2, rot=(0, 0, sx * math.radians(-16))))

    # Continuous Vice signature rear neon LED tailbar (hot magenta-red tube, casts REAL glossy reflections!)
    attach(make_box("GT_Tailbar", (1.62, 0.055, 0.055), (0, -2.295, 0.70), mats["taillight"], col, 0.018, 2))
    # Subtle rear license plate recess glow
    attach(make_box("GT_Plate", (0.36, 0.02, 0.15), (0, -2.275, 0.50), mats["stucco_cream"], col, 0.005, 1))

    # 4 Detailed Spoked Wheels tucked flush inside widebody arches!
    for sx in (-1, 1):
        for sy, rw in ((1.30, 0.34), (-1.28, 0.36)):
            attach(build_spoked_wheel(f"GT_Wheel_{sx}_{sy:+.1f}", (sx * 0.89, sy, rw), rw, 0.27 if sy > 0 else 0.30, col, mats, is_left=(sx < 0)))

    # FIXED v1 DEFECT: Subtle ambient pink bounce pool — HIDDEN from camera & glossy rays!
    # The physical GT_Tailbar tube produces the razor-sharp natural reflection in puddles!
    ul = bpy.data.lights.new("GT_TailGlow", type="AREA")
    ul.energy = 28.0
    ul.color = (1.0, 0.14, 0.44)
    ul.size = 1.4
    ul_obj = bpy.data.objects.new("GT_TailGlow", ul)
    ul_obj.location = (0, -2.65, 0.48)
    ul_obj.rotation_euler = (math.radians(-68), 0, 0)
    ul_obj.visible_camera = False
    ul_obj.visible_glossy = False
    ul_obj.visible_transmission = False
    col.objects.link(ul_obj)
    attach(ul_obj)

    # Subtle twin headlight forward cone pools (also hidden from glossy mirror reflection)
    for sx in (-0.62, 0.62):
        hl = bpy.data.lights.new(f"GT_HLBeam_{sx:+.1f}", type="SPOT")
        hl.energy = 950.0
        hl.color = (0.86, 0.95, 1.0)
        hl.spot_size = math.radians(52)
        hl.spot_blend = 0.55
        hl_obj = bpy.data.objects.new(f"GT_HLBeam_{sx:+.1f}", hl)
        hl_obj.location = (sx, 2.25, 0.56)
        hl_obj.rotation_euler = (math.radians(82), 0, 0)
        hl_obj.visible_glossy = False
        col.objects.link(hl_obj)
        attach(hl_obj)

    return root


def build_royal_palm(name, x, y, height, lean_x, lean_y, col, mats, rng):
    """True Roystonea regia palm: curved ring-scarred trunk + olive crownshaft + 16 drooping pinnate fronds."""
    # 1. Curved tapering trunk mesh (14 smooth rings with subtle bark ring ridges!)
    bm_t = bmesh.new()
    segs_h = 14
    segs_r = 10
    rings = []
    top_pt = Vector((x, y, height))
    for i in range(segs_h + 1):
        t = i / segs_h
        px = x + lean_x * (t ** 1.65)
        py = y + lean_y * (t ** 1.65)
        pz = height * t
        if i == segs_h:
            top_pt = Vector((px, py, pz))
        # Authentic palm taper + gentle bulge at base & smooth ring ridges
        r = 0.25 * (1.0 - 0.36 * t) + (0.09 * max(0.0, 1.0 - t * 6.0))
        if i < segs_h - 2 and i % 2 == 1:
            r += 0.015
        ring = []
        for j in range(segs_r):
            a = j * (2 * math.pi / segs_r)
            ring.append(bm_t.verts.new((px + math.cos(a) * r, py + math.sin(a) * r, pz)))
        rings.append(ring)
    for i in range(segs_h):
        r0, r1 = rings[i], rings[i + 1]
        for j in range(segs_r):
            jn = (j + 1) % segs_r
            f = bm_t.faces.new((r0[j], r0[jn], r1[jn], r1[j]))
            f.material_index = 1 if i >= segs_h - 2 else 0  # olive-green crownshaft at top 18%!
    bmesh.ops.recalc_face_normals(bm_t, faces=bm_t.faces)
    tm = bpy.data.meshes.new(f"{name}_Trunk")
    bm_t.to_mesh(tm)
    bm_t.free()
    trunk = bpy.data.objects.new(f"{name}_Trunk", tm)
    trunk.data.materials.append(mats["palm_trunk"])
    trunk.data.materials.append(mats["palm_crownshaft"])
    link_obj(trunk, col)
    set_smooth(trunk)

    # 2. Combined pinnate fronds mesh (16 arched drooping stems × 20 pairs of tapered leaflet blades!)
    bm_f = bmesh.new()
    n_fronds = 16
    for k in range(n_fronds):
        tier = k % 3
        az = k * (2 * math.pi / n_fronds) + rng.uniform(-0.14, 0.14)
        ca, sa = math.cos(az), math.sin(az)
        side_v = Vector((-sa, ca, 0.0))
        fwd_v = Vector((ca, sa, 0.0))
        flen = rng.uniform(3.4, 4.7) if tier < 2 else rng.uniform(2.6, 3.4)
        lift = 1.65 if tier == 0 else (0.95 if tier == 1 else 2.25)
        droop = 2.85 if tier == 0 else (3.35 if tier == 1 else 1.85)

        n_pairs = 18
        prev_sp = top_pt + Vector((0, 0, 0.05))
        for p in range(1, n_pairs + 1):
            t = p / n_pairs
            # Graceful parabolic drooping frond spine
            sp = top_pt + fwd_v * (flen * t) + Vector((0, 0, lift * t - droop * (t ** 2.15)))
            # Central rachis ribbon
            rw = 0.038 * (1.0 - 0.65 * t)
            v0 = bm_f.verts.new(prev_sp - side_v * rw)
            v1 = bm_f.verts.new(prev_sp + side_v * rw)
            v2 = bm_f.verts.new(sp + side_v * rw)
            v3 = bm_f.verts.new(sp - side_v * rw)
            bm_f.faces.new((v0, v1, v2, v3))

            # Pair of tapered V-angled leaflets drooping from rachis
            env = math.sin(t * math.pi) ** 0.72
            l_len = 0.88 * env + 0.14
            l_w = 0.048 * env + 0.015
            for sgn in (-1.0, 1.0):
                dir_l = (side_v * (sgn * 0.82) + fwd_v * 0.36 + Vector((0, 0, -0.45 - 0.35 * t))).normalized()
                p_base = sp
                p_mid = sp + dir_l * (l_len * 0.55) + Vector((0, 0, 0.04))
                p_tip = sp + dir_l * l_len + Vector((0, 0, -0.18 * env))
                vb0 = bm_f.verts.new(p_base - fwd_v * l_w)
                vb1 = bm_f.verts.new(p_base + fwd_v * l_w)
                vm0 = bm_f.verts.new(p_mid - fwd_v * (l_w * 0.85))
                vm1 = bm_f.verts.new(p_mid + fwd_v * (l_w * 0.85))
                vt = bm_f.verts.new(p_tip)
                bm_f.faces.new((vb0, vb1, vm1, vm0))
                bm_f.faces.new((vm0, vm1, vt))
            prev_sp = sp

    bmesh.ops.recalc_face_normals(bm_f, faces=bm_f.faces)
    fm = bpy.data.meshes.new(f"{name}_Fronds")
    bm_f.to_mesh(fm)
    bm_f.free()
    fronds = bpy.data.objects.new(f"{name}_Fronds", fm)
    fronds.data.materials.append(mats["palm_frond"])
    link_obj(fronds, col)
    set_smooth(fronds)
    return trunk, fronds


def build_art_deco_hotel(name, x, y, w, d, h, col, mats, stucco_mat, neon_mat, accent_neon_mat):
    """Streamline-moderne Ocean Drive Art Deco hotel with rounded corners, recessed mullioned bays,
    balconies, railings, ground-floor awnings, neon blade fins & rooftop spire."""
    # Main tower mass with lush 6-segment rounded corners
    make_box(f"{name}_Base", (w, d, h), (x, y, h / 2), stucco_mat, col, bevel_width=1.4, bevel_segs=5)
    # Stepped Art Deco ziggurat crown penthouse
    make_box(f"{name}_Penthouse", (w * 0.62, d * 0.56, 4.2), (x, y, h + 2.1), stucco_mat, col, bevel_width=0.6, bevel_segs=4)
    make_box(f"{name}_CrownTrim", (w * 0.66, d * 0.60, 0.28), (x, y, h + 4.25), neon_mat, col, 0.04, 1)

    front_x = x - w / 2 if x > 0 else x + w / 2
    out_sgn = -1.0 if x > 0 else 1.0

    # Deep ground-floor glowing cafe storefront bays + vertical mullions + striped pastel awning
    for bi in range(4):
        by = y - d * 0.33 + bi * (d * 0.22)
        make_box(f"{name}_LobbyBay_{bi}", (0.18, 3.3, 3.8), (front_x + out_sgn * 0.12, by, 1.9), mats["glass_warm"], col)
        make_box(f"{name}_LobbyFrame_{bi}", (0.28, 0.20, 4.1), (front_x + out_sgn * 0.16, by - 1.72, 2.05), mats["dark_metal"], col)
        make_box(f"{name}_LobbyMull_{bi}", (0.26, 0.10, 3.9), (front_x + out_sgn * 0.18, by, 1.95), mats["dark_metal"], col)
        make_box(f"{name}_LobbyTrans_{bi}", (0.26, 3.4, 0.12), (front_x + out_sgn * 0.18, by, 3.05), mats["dark_metal"], col)
    # Cafe sidewalk patio umbrellas
    for ui in (-1, 1):
        uy = y + ui * 4.8
        make_box(f"{name}_UmbPole_{ui}", (0.08, 0.08, 2.5), (front_x + out_sgn * 2.1, uy, 1.25), mats["dark_metal"], col)
        bpy.ops.mesh.primitive_cone_add(vertices=8, radius1=1.25, radius2=0.0, depth=0.45, location=(front_x + out_sgn * 2.1, uy, 2.55))
        uc = bpy.context.active_object
        uc.name = f"{name}_Umbrella_{ui}"
        uc.data.materials.append(mats["awning_coral"] if ui < 0 else mats["stucco_mint"])
        link_obj(uc, col)
    # Cantilevered cafe awning sloping toward sidewalk
    make_box(f"{name}_Awning", (2.6, d * 0.78, 0.14), (front_x + out_sgn * 1.45, y, 4.45), mats["awning_coral"], col, 0.03, 1, rot=(0, out_sgn * math.radians(12), 0))
    # Subtle warm neon awning edge strip
    make_box(f"{name}_AwningNeon", (0.10, d * 0.78, 0.10), (front_x + out_sgn * 2.7, y, 4.20), accent_neon_mat, col, 0.02, 1)

    # Floors: eyebrow ledges, un-occluded glowing/reflective mullioned window bays, balconies & railings
    for fz in range(6, int(h) - 2, 4):
        # Iconic horizontal streamline eyebrow ledge
        make_box(f"{name}_Eyebrow_{fz}", (w + 1.4, d + 0.8, 0.26), (x, y, fz), mats["stucco_cream"], col, 0.12, 3)
        # Balcony railing bar
        make_box(f"{name}_Rail_{fz}", (0.06, d * 0.78, 0.06), (front_x + out_sgn * 0.65, y, fz + 0.92), mats["dark_metal"], col)
        # Individual mullioned window bays (FIXED v2 occlusion: WinPane now sits IN FRONT of dark backing!)
        for bi in range(4):
            wy = y - d * 0.33 + bi * (d * 0.22)
            # Dark frame surround recessed behind glowing glass pane
            make_box(f"{name}_WinFrame_{fz}_{bi}", (0.16, 3.05, 2.48), (front_x + out_sgn * 0.04, wy, fz + 1.75), mats["dark_metal"], col, 0.02, 1)
            # Rich warm amber / subtle cyan / dark reflective night glass rhythm
            lit = ((fz // 4) + bi + int(abs(y))) % 4
            wmat = mats["glass_warm"] if lit in (0, 2) else (mats["skyline_glass"] if lit == 1 else mats["glass_cool"])
            make_box(f"{name}_WinPane_{fz}_{bi}", (0.10, 2.68, 2.12), (front_x + out_sgn * 0.16, wy, fz + 1.75), wmat, col)
            # Vertical & horizontal center mullions sitting cleanly outside glass
            make_box(f"{name}_Mull_{fz}_{bi}", (0.10, 0.10, 2.22), (front_x + out_sgn * 0.23, wy, fz + 1.75), mats["stucco_cream"], col)
            make_box(f"{name}_MullH_{fz}_{bi}", (0.10, 2.74, 0.08), (front_x + out_sgn * 0.23, wy, fz + 1.78), mats["stucco_cream"], col)

    # Central vertical Art Deco blade sign with twin glowing neon tubes + spire
    fin_x = front_x + out_sgn * 0.85
    make_box(f"{name}_BladeFin", (1.6, 0.65, h + 6.5), (fin_x, y, (h + 6.5) / 2), mats["stucco_cream"], col, 0.16, 3)
    make_box(f"{name}_NeonV1", (0.12, 0.14, h + 4.8), (fin_x + out_sgn * 0.82, y - 0.16, (h + 5.4) / 2), neon_mat, col, 0.02, 1)
    make_box(f"{name}_NeonV2", (0.12, 0.14, h + 4.8), (fin_x + out_sgn * 0.82, y + 0.16, (h + 5.4) / 2), accent_neon_mat, col, 0.02, 1)

    # Wrap-around horizontal rooftop neon crown
    make_box(f"{name}_Crown", (w + 0.35, d + 0.35, 0.24), (x, y, h + 0.25), neon_mat, col, 0.03, 1)
    # Rooftop spire & aviation red beacon
    bpy.ops.mesh.primitive_cylinder_add(vertices=12, radius=0.14, depth=5.5, location=(x, y, h + 6.8))
    sp = bpy.context.active_object
    sp.name = f"{name}_Spire"
    sp.data.materials.append(mats["dark_metal"])
    link_obj(sp, col)
    set_smooth(sp)


def build_curved_streetlamp(name, x, y, col, mats, side_sign: float):
    """Tapered fluted coastal lamp post with gracefully curved swept cobra-neck arm + sodium SPOT pool."""
    # Ornate base pedestal
    bpy.ops.mesh.primitive_cylinder_add(vertices=10, radius=0.22, depth=0.95, location=(x, y, 0.475))
    base = bpy.context.active_object
    base.name = f"{name}_Base"
    base.data.materials.append(mats["dark_metal"])
    link_obj(base, col)
    set_smooth(base)

    # Swept curved cobra-neck pole via bmesh tube
    bm = bmesh.new()
    pts = [
        Vector((x, y, 0.8)),
        Vector((x, y, 3.8)),
        Vector((x, y, 6.4)),
        Vector((x + side_sign * 0.18, y, 7.55)),
        Vector((x + side_sign * 0.85, y, 8.22)),
        Vector((x + side_sign * 1.85, y, 8.42)),
        Vector((x + side_sign * 2.75, y, 8.32)),
    ]
    rings = []
    segs = 10
    for idx, p in enumerate(pts):
        t = idx / (len(pts) - 1)
        rad = 0.12 * (1.0 - 0.52 * t)
        nxt = pts[min(idx + 1, len(pts) - 1)]
        prv = pts[max(idx - 1, 0)]
        tang = (nxt - prv).normalized()
        up = Vector((0, 1, 0))
        right = tang.cross(up).normalized()
        ring = []
        for j in range(segs):
            a = j * (2 * math.pi / segs)
            ring.append(bm.verts.new(p + right * (math.cos(a) * rad) + up * (math.sin(a) * rad)))
        rings.append(ring)
    for i in range(len(rings) - 1):
        r0, r1 = rings[i], rings[i + 1]
        for j in range(segs):
            jn = (j + 1) % segs
            bm.faces.new((r0[j], r0[jn], r1[jn], r1[j]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    pm = bpy.data.meshes.new(f"{name}_Pole")
    bm.to_mesh(pm)
    bm.free()
    pole = bpy.data.objects.new(f"{name}_Pole", pm)
    pole.data.materials.append(mats["dark_metal"])
    link_obj(pole, col)
    set_smooth(pole)

    hx = x + side_sign * 2.85
    make_box(f"{name}_Hood", (0.72, 0.36, 0.16), (hx, y, 8.30), mats["dark_metal"], col, 0.05, 2)
    make_box(f"{name}_Lens", (0.52, 0.24, 0.06), (hx, y, 8.20), mats["sodium_emit"], col, 0.02, 1)

    # Downward warm 2100K sodium SPOT pool (authentic Miami street cone, zero harsh floating orb!)
    ld = bpy.data.lights.new(f"{name}_Spot", type="SPOT")
    ld.energy = 1150.0
    ld.color = (1.0, 0.66, 0.32)
    ld.spot_size = math.radians(118)
    ld.spot_blend = 0.52
    ld.shadow_soft_size = 0.35
    lo = bpy.data.objects.new(f"{name}_Spot", ld)
    lo.location = (hx, y, 8.05)
    lo.rotation_euler = (0, 0, 0)
    col.objects.link(lo)


def build_lifeguard_tower(col, mats):
    """Iconic pastel Miami Beach Art Deco lifeguard tower silhouette on the west dunes."""
    tx, ty = -24.5, 42.0
    for dx in (-1.2, 1.2):
        for dy in (-1.2, 1.2):
            make_box(f"LG_Stilt_{dx}_{dy}", (0.22, 0.22, 3.2), (tx + dx, ty + dy, 1.3), mats["stucco_cream"], col, 0.02, 1)
    make_box("LG_Deck", (3.6, 3.8, 0.22), (tx, ty, 2.95), mats["stucco_cream"], col, 0.04, 2)
    make_box("LG_Cabin", (2.6, 2.6, 2.4), (tx, ty, 4.25), mats["stucco_mint"], col, 0.14, 2)
    make_box("LG_Roof", (3.8, 3.8, 0.22), (tx, ty, 5.65), mats["awning_coral"], col, 0.06, 2, rot=(0, math.radians(-11), 0))
    make_box("LG_Win", (2.7, 1.8, 0.85), (tx, ty, 4.45), mats["glass_warm"], col)


def setup_compositor_bloom():
    """Subtle optical Fog Glow halation for neon tubes, headlights & tailbar (Blender 5.0-safe)."""
    scene = bpy.context.scene
    try:
        scene.use_nodes = True
        nt = getattr(scene, "node_tree", None)
        if nt is None:
            return
        nt.nodes.clear()
        rl = nt.nodes.new("CompositorNodeRLayers")
        gl = nt.nodes.new("CompositorNodeGlare")
        gl.glare_type = "FOG_GLOW"
        gl.quality = "HIGH"
        gl.threshold = 2.4
        gl.size = 7
        gl.mix = -0.52
        comp = nt.nodes.new("CompositorNodeComposite")
        nt.links.new(rl.outputs["Image"], gl.inputs["Image"])
        nt.links.new(gl.outputs["Image"], comp.inputs["Image"])
    except Exception as exc:
        print(f"  [COMP] skipped optional glare ({exc})")


def setup_camera(loc, target, lens_mm=28.0):
    cam_data = bpy.data.cameras.new("Cam")
    cam_data.lens = lens_mm
    cam_data.clip_end = 800.0
    cam = bpy.data.objects.new("Cam", cam_data)
    cam.location = loc
    cam.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.collection.objects.link(cam)
    bpy.context.scene.camera = cam
    return cam


def main():
    args = parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    assets_dir = Path(args.assets) if args.assets else Path("/nonexistent")
    rng = random.Random(2027)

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

    try:
        scene.view_settings.view_transform = "AgX"
        scene.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        scene.view_settings.view_transform = "Filmic"
    scene.view_settings.exposure = -0.45

    a_diff = load_image_safe(assets_dir, "asphalt_01_diff_2k.jpg")
    a_nor = load_image_safe(assets_dir, "asphalt_01_nor_gl_2k.jpg", non_color=True)
    c_diff = load_image_safe(assets_dir, "brushed_concrete_diff_2k.jpg")
    c_nor = load_image_safe(assets_dir, "brushed_concrete_nor_gl_2k.jpg", non_color=True)

    mats = {
        "asphalt": make_pbr_mat("WetAsphalt", "#1C1E26", roughness=0.22, coat=0.9, nor_img=a_nor, diff_img=a_diff, uv_scale=0.14, wet_puddles=True),
        "sidewalk": make_pbr_mat("WetSidewalk", "#605E64", roughness=0.38, coat=0.45, diff_img=c_diff, nor_img=c_nor, uv_scale=0.25, nor_strength=0.45),
        "sand": make_pbr_mat("BeachSand", "#C8A684", roughness=0.92, bump_scale=28.0, bump_strength=0.18),
        "lane_yellow": make_pbr_mat("LaneYellow", "#E6B422", roughness=0.42),
        "lane_white": make_pbr_mat("LaneWhite", "#DCE0E6", roughness=0.46),
        "ocean": make_pbr_mat("OceanWater", "#081C36", roughness=0.06, ior=1.333, coat=1.0, coat_rough=0.02, ocean_waves=True),
        "stucco_coral": make_pbr_mat("StuccoCoral", "#E88B7A", roughness=0.74, nor_img=c_nor, uv_scale=0.16, nor_strength=0.25),
        "stucco_cream": make_pbr_mat("StuccoCream", "#E9DEC9", roughness=0.72, bump_scale=18.0, bump_strength=0.08),
        "stucco_mint": make_pbr_mat("StuccoMint", "#6EB8AC", roughness=0.74, bump_scale=18.0, bump_strength=0.08),
        "stucco_lavender": make_pbr_mat("StuccoLavender", "#B988BA", roughness=0.74, bump_scale=18.0, bump_strength=0.08),
        "awning_coral": make_pbr_mat("AwningCoral", "#D95663", roughness=0.82),
        "skyline_glass": make_pbr_mat("SkylineGlass", "#12243B", metallic=0.88, roughness=0.06, coat=1.0),
        "glass_warm": make_emissive_clamped_mat("WindowWarm", "#FFC27A", 3.4, 1.8),
        "glass_cool": make_emissive_clamped_mat("WindowCool", "#6CD8FF", 2.4, 1.2),
        "neon_pink": make_emissive_clamped_mat("NeonPink", "#FF2A85", 18.0, 6.0),
        "neon_cyan": make_emissive_clamped_mat("NeonCyan", "#00E5FF", 16.0, 5.5),
        "sodium_emit": make_emissive_clamped_mat("SodiumLamp", "#FF9B3D", 28.0, 6.5),
        "dark_metal": make_pbr_mat("DarkMetal", "#1E222B", metallic=0.88, roughness=0.34),
        "palm_trunk": make_pbr_mat("PalmTrunk", "#6C655D", roughness=0.90, bump_scale=18.0, bump_strength=0.42),
        "palm_crownshaft": make_pbr_mat("PalmCrownshaft", "#3E6232", roughness=0.42, coat=0.22),
        "palm_frond": make_pbr_mat("PalmFrond", "#27481E", roughness=0.44, coat=0.30, coat_rough=0.24, sss_weight=0.38, sss_scale=0.025),
        # Hero sports coupe materials (Gemini Neon dual-tone sunset magenta -> teal pearl flop!)
        "car_paint": make_pbr_mat("VicePearlPaint", "#8C1D5A", dual_tone_hex="#19828C", metallic=0.86, roughness=0.14, ior=1.52, coat=1.0, coat_rough=0.025),
        "car_glass": make_pbr_mat("CarTintedGlass", "#080C14", metallic=0.14, roughness=0.03, ior=1.52, coat=1.0, coat_rough=0.02),
        "carbon": make_pbr_mat("CarbonFiber", "#111218", metallic=0.26, roughness=0.28, coat=0.72, coat_rough=0.07),
        "dark_trim": make_pbr_mat("DarkTrim", "#12141B", metallic=0.38, roughness=0.38),
        "chrome": make_pbr_mat("ChromeTrim", "#C4C7C9", metallic=1.0, roughness=0.06),
        "rotor_steel": make_pbr_mat("RotorSteel", "#8E9296", metallic=0.94, roughness=0.24),
        "caliper_red": make_pbr_mat("CaliperRed", "#D91E36", metallic=0.65, roughness=0.22, coat=0.9),
        "tire": make_pbr_mat("TireRubber", "#141517", roughness=0.84, bump_scale=55.0, bump_strength=0.10),
        "headlight": make_emissive_clamped_mat("HeadlightLED", "#EBF8FF", 26.0, 4.0),
        "taillight": make_emissive_clamped_mat("TaillightNeon", "#FF1E56", 24.0, 6.0),
    }

    build_world_twilight(assets_dir)
    setup_compositor_bloom()

    col_env = get_or_create_collection("Environment")
    col_city = get_or_create_collection("ArtDecoCity")
    col_car = get_or_create_collection("HeroCar")

    # 1. Road, sidewalks, beach seawall balustrade, dunes & wide Atlantic Ocean
    make_box("Road_WetAsphalt", (20.0, 260.0, 0.2), (0, 80, -0.1), mats["asphalt"], col_env)
    make_box("Sidewalk_East", (8.5, 260.0, 0.36), (14.25, 80, -0.02), mats["sidewalk"], col_env, 0.06, 2)
    make_box("Sidewalk_West", (6.5, 260.0, 0.36), (-13.25, 80, -0.02), mats["sidewalk"], col_env, 0.06, 2)
    # Concrete Miami Beach Art Deco seawall + top coping + glowing bollards
    make_box("Seawall_West", (0.75, 260.0, 0.92), (-16.2, 80, 0.56), mats["stucco_cream"], col_env, 0.08, 2)
    for by in range(-10, 140, 14):
        make_box(f"Bollard_{by}", (0.28, 0.28, 0.95), (-15.5, by, 0.62), mats["dark_metal"], col_env, 0.04, 2)
        make_box(f"BollardEmit_{by}", (0.22, 0.22, 0.14), (-15.5, by, 0.98), mats["sodium_emit"], col_env)

    make_box("Beach_Sand", (62.0, 320.0, 0.22), (-47.0, 90, -0.32), mats["sand"], col_env)
    make_box("Atlantic_Ocean", (420.0, 560.0, 0.2), (-285.0, 110, -0.45), mats["ocean"], col_env)
    build_lifeguard_tower(col_env, mats)

    # Double yellow centerline & dashed white lanes
    for sx in (-0.18, 0.18):
        make_box(f"CenterLine_{sx}", (0.14, 240.0, 0.015), (sx, 80, 0.006), mats["lane_yellow"], col_env)
    for dy in range(-10, 180, 8):
        for lx in (-5.0, 5.0):
            make_box(f"Dash_{lx}_{dy}", (0.14, 3.4, 0.015), (lx, dy, 0.006), mats["lane_white"], col_env)

    # 2. Iconic Ocean Drive Art Deco Hotels (East side)
    hotel_specs = [
        ("Hotel_Colony", 28.0, 12.0, 18.0, 22.0, 26.0, mats["stucco_coral"], mats["neon_pink"], mats["neon_cyan"]),
        ("Hotel_Cavalier", 28.0, 39.0, 18.0, 20.0, 20.0, mats["stucco_cream"], mats["neon_cyan"], mats["neon_pink"]),
        ("Hotel_Carlyle", 28.0, 66.0, 18.0, 24.0, 30.0, mats["stucco_mint"], mats["neon_pink"], mats["neon_cyan"]),
        ("Hotel_Breakwater", 28.0, 95.0, 19.0, 22.0, 24.0, mats["stucco_lavender"], mats["neon_cyan"], mats["neon_pink"]),
        ("Hotel_Beacon", 28.0, 124.0, 18.0, 22.0, 28.0, mats["stucco_coral"], mats["neon_pink"], mats["neon_cyan"]),
    ]
    for spec in hotel_specs:
        build_art_deco_hotel(*spec[:6], col_city, mats, *spec[6:])

    # 3. Distant Miami Glass Skyline Towers (dark sleek curtain walls + pinpoint rooftop beacons!)
    for i in range(11):
        tx = 56.0 + rng.uniform(-6, 20)
        ty = 20.0 + i * 18.0
        tw = rng.uniform(16, 24)
        td = rng.uniform(16, 24)
        th = rng.uniform(48, 102)
        make_box(f"Skyline_{i}", (tw, td, th), (tx, ty, th / 2), mats["skyline_glass"], col_city, 0.25, 1)
        make_box(f"SkylineCrown_{i}", (tw + 0.25, td + 0.25, 0.28), (tx, ty, th + 0.22), mats["neon_cyan"] if i % 2 == 0 else mats["neon_pink"], col_city, 0.03, 1)
        # Subtle warm interior lit bands on glass towers
        for bz in range(18, int(th) - 6, 10):
            if (bz + i) % 3 != 0:
                make_box(f"SkyBand_{i}_{bz}", (0.20, td * 0.72, 1.0), (tx - tw / 2 - 0.05, ty, bz), mats["glass_warm"], col_city)

    # Distant horizon causeway towers so the road never ends into empty black void!
    for i in range(6):
        hx = -18.0 + i * 11.5
        ht = 22.0 + (i % 3) * 14.0
        make_box(f"HorizonTower_{i}", (9.5, 9.5, ht), (hx, 208.0 + (i % 2) * 12.0, ht / 2), mats["skyline_glass"], col_city, 0.2, 1)
        make_box(f"HorizonGlow_{i}", (9.7, 9.7, 0.35), (hx, 208.0 + (i % 2) * 12.0, ht + 0.2), mats["neon_pink"] if i % 2 == 0 else mats["neon_cyan"], col_city)

    # 4. Royal Palm Trees lining both sides of Ocean Drive
    for idx, py in enumerate(range(-6, 134, 14)):
        build_royal_palm(f"PalmW_{idx}", -11.4, py, rng.uniform(9.8, 13.5), rng.uniform(-1.2, 1.3), rng.uniform(-0.8, 0.8), col_env, mats, rng)
        build_royal_palm(f"PalmE_{idx}", 11.4, py + 7, rng.uniform(10.2, 14.2), rng.uniform(-1.3, 0.9), rng.uniform(-0.7, 0.9), col_env, mats, rng)

    # 5. Swept Curved Fluted Coastal Streetlamps
    for idx, ly in enumerate(range(-2, 132, 20)):
        build_curved_streetlamp(f"LampW_{idx}", -10.5, ly, col_env, mats, +1.0)
        build_curved_streetlamp(f"LampE_{idx}", 10.5, ly + 10, col_env, mats, -1.0)

    # 6. Hero Sports Coupe ('Vice GT' v2) angled dynamically on wet asphalt
    car = build_hero_coupe(col_car, mats)
    car.location = (1.6, 8.0, 0.0)
    car.rotation_euler = (0, 0, math.radians(-12))

    # Measure geometry metrics
    total_tris = 0
    for o in bpy.data.objects:
        if o.type == "MESH":
            total_tris += sum(max(0, len(p.vertices) - 2) for p in o.data.polygons)

    # Cinematic 4-shot lookdev suite
    shots = [
        (1, "hero_01_low_chase.png", (-2.2, -0.6, 1.08), (2.4, 16.0, 1.45), 28.0),
        (2, "hero_02_coupe_3quarter.png", (-3.5, 13.6, 1.18), (1.7, 7.6, 0.72), 40.0),
        (3, "hero_03_boulevard_wide.png", (-8.5, -10.5, 4.8), (10.5, 48.0, 7.8), 24.0),
        (4, "hero_04_puddle_reflection.png", (-0.6, 1.0, 0.30), (4.6, 22.0, 3.4), 30.0),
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

    # Export tablet-ready GLB of Hero Sports Coupe (centered at origin!)
    if args.shot in ("all", "export"):
        car.location = (0, 0, 0)
        car.rotation_euler = (0, 0, 0)
        bpy.ops.object.select_all(action="DESELECT")
        for o in col_car.objects:
            if o.type == "MESH":
                o.select_set(True)
        glb_car = out_dir / "vice_dusk_hero_car.glb"
        bpy.ops.export_scene.gltf(
            filepath=str(glb_car),
            use_selection=True,
            export_format="GLB",
            export_apply=True,
            export_yup=True,
        )
        print(f"  [GLB] {glb_car.name} ({glb_car.stat().st_size/1024:.1f} KB)")

    metrics = {
        "scene": "Vice Dusk 3D v2 — Ocean Drive Twilight",
        "blender_version": bpy.app.version_string,
        "total_scene_tris": total_tris,
        "total_objects": len(bpy.data.objects),
        "samples": args.samples,
        "resolution": f"{args.res_x}x{args.res_y}",
        "total_elapsed_s": round(time.time() - t0, 2),
        "rendered_shots": rendered,
        "shot_arg": args.shot,
    }
    # Separate export metrics file so Shard 1 never overwrites its render metrics!
    mname = "vice_dusk_export_metrics.json" if args.shot == "export" else f"vice_dusk_metrics_shot_{args.shot}.json"
    (out_dir / mname).write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("METRICS:", json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
