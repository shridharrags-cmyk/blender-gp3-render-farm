#!/usr/bin/env python3
"""
Yamaha Guitars — Flagship Collection 3D Hero Asset Generator (Blender 3.4+ / 5.x compatible)
Generates 5 commercial-grade, metric-scale, Y-up (glTF), body-centered .glb models:
  1. pacifica_612viix.glb      (Yamaha Pacifica 612VIIX — Gloss Teal Green Metallic)
  2. revstar_rss02t.glb        (Yamaha Revstar Standard RSS02T — Gloss Swift Blue + Racing Stripes)
  3. ll16_are.glb              (Yamaha LL16 ARE — Natural Torrefied Engelmann Spruce Dreadnought)
  4. slg200s.glb               (Yamaha SLG200S — Open Hollow Frame Silent Guitar, Crimson Burst)
  5. yamaha_tuning_fork_emblem.glb (Monumental 3D Yamaha Tuning-Fork Emblem w/ Cobalt Emissive Channel)
"""
import os
import sys
import math
import json
import bpy
import bmesh
from mathutils import Vector, Matrix, Euler

# Parse CLI args after '--'
argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
OUT_DIR = argv[0] if len(argv) > 0 else os.path.abspath("output")
TEX_DIR = argv[1] if len(argv) > 1 else os.path.abspath("textures")
os.makedirs(OUT_DIR, exist_ok=True)


def hex_to_linear(h):
    h = h.lstrip("#")
    r, g, b = [int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)]
    def s2l(c):
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    return (s2l(r), s2l(g), s2l(b), 1.0)


def set_bsdf_input(bsdf, names, value):
    for n in names:
        if n in bsdf.inputs:
            bsdf.inputs[n].default_value = value
            return


def make_pbr_mat(
    name,
    color_hex="#FFFFFF",
    metallic=0.0,
    roughness=0.3,
    clearcoat=0.0,
    clearcoat_roughness=0.05,
    albedo_tex=None,
    roughness_tex=None,
    normal_tex=None,
    normal_strength=0.6,
    emission_hex=None,
    emission_strength=0.0,
):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nodes = nt.nodes
    links = nt.links
    bsdf = nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = hex_to_linear(color_hex)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    set_bsdf_input(bsdf, ["Coat Weight", "Clearcoat"], clearcoat)
    set_bsdf_input(bsdf, ["Coat Roughness", "Clearcoat Roughness"], clearcoat_roughness)

    if albedo_tex:
        p = os.path.join(TEX_DIR, albedo_tex)
        if os.path.exists(p):
            img = bpy.data.images.load(p, check_existing=True)
            img.pack()
            tn = nodes.new("ShaderNodeTexImage")
            tn.image = img
            links.new(tn.outputs["Color"], bsdf.inputs["Base Color"])

    if roughness_tex:
        p = os.path.join(TEX_DIR, roughness_tex)
        if os.path.exists(p):
            img = bpy.data.images.load(p, check_existing=True)
            img.colorspace_settings.name = "Non-Color"
            img.pack()
            tn = nodes.new("ShaderNodeTexImage")
            tn.image = img
            links.new(tn.outputs["Color"], bsdf.inputs["Roughness"])

    if normal_tex:
        p = os.path.join(TEX_DIR, normal_tex)
        if os.path.exists(p):
            img = bpy.data.images.load(p, check_existing=True)
            img.colorspace_settings.name = "Non-Color"
            img.pack()
            tn = nodes.new("ShaderNodeTexImage")
            tn.image = img
            nmap = nodes.new("ShaderNodeNormalMap")
            nmap.inputs["Strength"].default_value = normal_strength
            links.new(tn.outputs["Color"], nmap.inputs["Color"])
            links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

    if emission_hex and emission_strength > 0.0:
        set_bsdf_input(bsdf, ["Emission Color", "Emission"], hex_to_linear(emission_hex))
        set_bsdf_input(bsdf, ["Emission Strength"], emission_strength)

    return mat


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def catmull_rom_closed(pts, samples_per_seg=8):
    """Smooth closed 2D Catmull-Rom spline."""
    n = len(pts)
    out = []
    for i in range(n):
        p0 = Vector(pts[(i - 1) % n])
        p1 = Vector(pts[i])
        p2 = Vector(pts[(i + 1) % n])
        p3 = Vector(pts[(i + 2) % n])
        for s in range(samples_per_seg):
            t = s / float(samples_per_seg)
            t2 = t * t
            t3 = t2 * t
            v = 0.5 * (
                (2.0 * p1)
                + (-p0 + p2) * t
                + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
            )
            out.append((v.x, v.y))
    return out


def catmull_rom_open(pts, samples_per_seg=10):
    """Smooth open 2D/3D Catmull-Rom spline."""
    n = len(pts)
    ext = [pts[0]] + list(pts) + [pts[-1]]
    out = []
    for i in range(n - 1):
        p0 = Vector(ext[i])
        p1 = Vector(ext[i + 1])
        p2 = Vector(ext[i + 2])
        p3 = Vector(ext[i + 3])
        steps = samples_per_seg + (1 if i == n - 2 else 0)
        for s in range(steps):
            t = s / float(samples_per_seg)
            t2 = t * t
            t3 = t2 * t
            v = 0.5 * (
                (2.0 * p1)
                + (-p0 + p2) * t
                + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
            )
            out.append(v)
    return out


def set_smooth_and_uv(obj, planar_xz=True):
    mesh = obj.data
    for p in mesh.polygons:
        p.use_smooth = True
    if hasattr(mesh, "use_auto_smooth"):
        mesh.use_auto_smooth = True
        mesh.auto_smooth_angle = math.radians(38.0)
    if planar_xz and len(mesh.vertices) > 0:
        xs = [v.co.x for v in mesh.vertices]
        zs = [v.co.z for v in mesh.vertices]
        xmin, xmax = min(xs), max(xs)
        zmin, zmax = min(zs), max(zs)
        dx = max(1e-5, xmax - xmin)
        dz = max(1e-5, zmax - zmin)
        uv_layer = mesh.uv_layers.active or mesh.uv_layers.new(name="UVMap")
        for poly in mesh.polygons:
            for li in poly.loop_indices:
                v = mesh.vertices[mesh.loops[li].vertex_index].co
                uv_layer.data[li].uv = ((v.x - xmin) / dx, (v.z - zmin) / dz)


def create_extruded_body(
    name,
    contour_2d,
    thickness=0.045,
    bevel_radius=0.009,
    bevel_steps=5,
    forearm_cut=False,
    belly_cut=False,
    arched_top=0.0,
    mat=None,
    uv_bounds=None,
):
    """
    Create a smooth, multi-ring beveled guitar body lying in X-Z plane,
    extruded along Y from -thickness/2 (front) to +thickness/2 (back),
    with optional forearm contour, belly cut, and carved arched top.
    """
    bm = bmesh.new()
    n = len(contour_2d)
    half_t = thickness * 0.5
    # Build perimeter profile rings along Y from front (-half_t) to back (+half_t)
    # Using rounded edge profile (quarter-circle bevel at front & back edges)
    rings = []
    # Front bevel rings
    for i in range(bevel_steps + 1):
        ang = (i / bevel_steps) * (math.pi * 0.5)
        inset = bevel_radius * (1.0 - math.sin(ang))
        y_val = -half_t + bevel_radius * (1.0 - math.cos(ang))
        rings.append((y_val, inset))
    # Back bevel rings
    for i in range(bevel_steps + 1):
        ang = (i / bevel_steps) * (math.pi * 0.5)
        inset = bevel_radius * (1.0 - math.cos(ang))
        y_val = (half_t - bevel_radius) + bevel_radius * math.sin(ang)
        rings.append((y_val, inset))

    # Compute inward normals of 2D contour
    inward_normals = []
    # Check winding area
    area = 0.0
    for i in range(n):
        x1, z1 = contour_2d[i]
        x2, z2 = contour_2d[(i + 1) % n]
        area += (x1 * z2 - x2 * z1)
    sign = 1.0 if area > 0 else -1.0
    for i in range(n):
        x0, z0 = contour_2d[(i - 1) % n]
        x2, z2 = contour_2d[(i + 1) % n]
        tx, tz = x2 - x0, z2 - z0
        ln = math.hypot(tx, tz) + 1e-8
        # inward normal
        nx, nz = (-tz / ln) * sign, (tx / ln) * sign
        inward_normals.append((nx, nz))

    ring_verts = []
    for y_val, inset in rings:
        rv = []
        for i, (x, z) in enumerate(contour_2d):
            nx, nz = inward_normals[i]
            vx = x + nx * inset
            vz = z + nz * inset
            vy = y_val
            # Forearm bevel contour (front lower-bass bout: x < -0.05, z < 0.02, y < 0)
            if forearm_cut and vy < 0.0:
                f_x = max(0.0, (-vx - 0.06) / 0.11)
                f_z = max(0.0, (0.04 - vz) / 0.24) * max(0.0, (vz + 0.22) / 0.16)
                vy += 0.011 * (f_x ** 1.6) * min(1.0, f_z)
            # Belly cut (back upper-bass waist: x < 0.03, z > -0.08, y > 0)
            if belly_cut and vy > 0.0:
                b_x = max(0.0, (0.04 - vx) / 0.18)
                b_z = max(0.0, 1.0 - abs(vz - 0.03) / 0.15)
                vy -= 0.014 * (b_x ** 1.4) * (b_z ** 1.3)
            rv.append(bm.verts.new((vx, vy, vz)))
        ring_verts.append(rv)

    # Connect side strips
    for r in range(len(ring_verts) - 1):
        r0 = ring_verts[r]
        r1 = ring_verts[r + 1]
        for i in range(n):
            j = (i + 1) % n
            bm.faces.new((r0[i], r0[j], r1[j], r1[i]))

    # Cap front & back with concentric inner rings for clean arched top / shading
    def cap_face(outer_ring, y_base, is_front):
        # Compute centroid
        cx = sum(v.co.x for v in outer_ring) / n
        cz = sum(v.co.z for v in outer_ring) / n
        prev = outer_ring
        for frac in (0.65, 0.30):
            inner = []
            for v in outer_ring:
                vx = cx + (v.co.x - cx) * frac
                vz = cz + (v.co.z - cz) * frac
                vy = y_base
                if is_front and arched_top > 0.0:
                    vy -= arched_top * (1.0 - frac * frac)
                if is_front and forearm_cut:
                    f_x = max(0.0, (-vx - 0.06) / 0.11)
                    f_z = max(0.0, (0.04 - vz) / 0.24) * max(0.0, (vz + 0.22) / 0.16)
                    vy += 0.011 * (f_x ** 1.6) * min(1.0, f_z)
                if (not is_front) and belly_cut:
                    b_x = max(0.0, (0.04 - vx) / 0.18)
                    b_z = max(0.0, 1.0 - abs(vz - 0.03) / 0.15)
                    vy -= 0.014 * (b_x ** 1.4) * (b_z ** 1.3)
                inner.append(bm.verts.new((vx, vy, vz)))
            for i in range(n):
                j = (i + 1) % n
                if is_front:
                    bm.faces.new((prev[j], prev[i], inner[i], inner[j]))
                else:
                    bm.faces.new((prev[i], prev[j], inner[j], inner[i]))
            prev = inner
        # Center vertex
        cy = y_base - (arched_top if is_front else 0.0)
        c_vert = bm.verts.new((cx, cy, cz))
        for i in range(n):
            j = (i + 1) % n
            if is_front:
                bm.faces.new((prev[j], prev[i], c_vert))
            else:
                bm.faces.new((prev[i], prev[j], c_vert))

    cap_face(ring_verts[0], -half_t, True)
    cap_face(ring_verts[-1], half_t, False)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    if mat:
        obj.data.materials.append(mat)
    set_smooth_and_uv(obj, planar_xz=True)
    if uv_bounds:
        xmin, xmax, zmin, zmax = uv_bounds
        uv_layer = obj.data.uv_layers.active
        for poly in obj.data.polygons:
            for li in poly.loop_indices:
                v = obj.data.vertices[obj.data.loops[li].vertex_index].co
                uv_layer.data[li].uv = (
                    (v.x - xmin) / (xmax - xmin),
                    (v.z - zmin) / (zmax - zmin),
                )
    return obj


def create_box(name, size, loc, rot=(0, 0, 0), bevel=0.001, mat=None):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=size, verts=bm.verts)
    if bevel > 0.0:
        bmesh.ops.bevel(bm, geom=list(bm.edges), offset=bevel, segments=2, affect="EDGES")
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    obj.location = loc
    obj.rotation_euler = rot
    bpy.context.scene.collection.objects.link(obj)
    if mat:
        obj.data.materials.append(mat)
    set_smooth_and_uv(obj)
    return obj


def create_cylinder(name, radius, depth, loc, rot=(0, 0, 0), segs=24, bevel=0.0, mat=None):
    bm = bmesh.new()
    bmesh.ops.create_cone(
        bm, cap_ends=True, cap_tris=False, segments=segs, radius1=radius, radius2=radius, depth=depth
    )
    if bevel > 0.0:
        cap_edges = [e for e in bm.edges if abs(e.verts[0].co.z - e.verts[1].co.z) < 1e-4]
        bmesh.ops.bevel(bm, geom=cap_edges, offset=bevel, segments=2, affect="EDGES")
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    obj.location = loc
    obj.rotation_euler = rot
    bpy.context.scene.collection.objects.link(obj)
    if mat:
        obj.data.materials.append(mat)
    set_smooth_and_uv(obj)
    return obj


def create_tube_along_points(name, pts, rx, ry, segs=16, mat=None, closed=False):
    """Sweep an elliptical/rounded-rect cross-section smoothly along a 3D polyline."""
    bm = bmesh.new()
    n = len(pts)
    rings = []
    for i, p in enumerate(pts):
        p = Vector(p)
        if i == 0:
            t = (Vector(pts[1]) - p).normalized()
        elif i == n - 1:
            t = (p - Vector(pts[-2])).normalized()
        else:
            t = (Vector(pts[i + 1]) - Vector(pts[i - 1])).normalized()
        up = Vector((0, 1, 0))
        if abs(t.dot(up)) > 0.95:
            up = Vector((1, 0, 0))
        side = t.cross(up).normalized()
        normal = side.cross(t).normalized()
        ring = []
        for s in range(segs):
            ang = (s / segs) * math.tau
            # Slight superellipse for crisp luthiery bentwood feel
            ca = math.cos(ang)
            sa = math.sin(ang)
            cx = math.copysign(abs(ca) ** 0.78, ca) * rx
            cy = math.copysign(abs(sa) ** 0.78, sa) * ry
            v = p + side * cx + normal * cy
            ring.append(bm.verts.new(v))
        rings.append(ring)

    ring_count = len(rings)
    for r in range(ring_count - 1):
        for s in range(segs):
            sn = (s + 1) % segs
            bm.faces.new((rings[r][s], rings[r][sn], rings[r + 1][sn], rings[r + 1][s]))
    if closed:
        for s in range(segs):
            sn = (s + 1) % segs
            bm.faces.new((rings[-1][s], rings[-1][sn], rings[0][sn], rings[0][s]))
    else:
        bm.faces.new(list(reversed(rings[0])))
        bm.faces.new(rings[-1])

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    if mat:
        obj.data.materials.append(mat)
    set_smooth_and_uv(obj)
    return obj


def add_guitar_neck_and_strings(
    prefix,
    z_bridge,
    y_front,
    scale_length,
    num_frets,
    nut_width,
    heel_width,
    bridge_spacing,
    headstock_style,  # "6inline" or "3x3"
    mat_neck,
    mat_board,
    mat_fret,
    mat_inlay,
    mat_nut,
    mat_tuner,
    mat_string,
    inlay_style="dot",  # "dot", "bar", "diamond"
    binding_mat=None,
):
    """
    Build sculpted C-profile neck, radiused fretboard, exact 12-TET frets, inlays,
    nut, headstock, 6 detailed tuners, and 6 tensioned strings nut-to-bridge (zero clipping!).
    """
    z_nut = z_bridge + scale_length
    # Fretboard ends slightly past last fret
    d_last = scale_length * (1.0 - 2.0 ** (-num_frets / 12.0))
    z_board_end = z_nut - d_last - 0.012
    board_len = z_nut - z_board_end
    y_board_back = y_front - 0.004
    y_board_front = y_board_back - 0.0055

    # 1. Sculpted C-profile Neck (lofted from z_board_end to z_nut)
    bm = bmesh.new()
    z_steps = 18
    prof_segs = 14
    rings = []
    for zi in range(z_steps + 1):
        u = zi / z_steps
        z = z_board_end + u * board_len
        w = heel_width * (1.0 - u) + nut_width * u
        depth = 0.023 * (1.0 - u) + 0.018 * u
        ring = []
        # Flat top against fretboard, rounded C back
        for pi in range(prof_segs):
            ang = (pi / (prof_segs - 1)) * math.pi
            px = math.cos(ang) * (w * 0.5)
            py = y_board_back + math.sin(ang) * depth
            ring.append(bm.verts.new((px, py, z)))
        rings.append(ring)
    for r in range(len(rings) - 1):
        for s in range(prof_segs):
            sn = (s + 1) % prof_segs
            bm.faces.new((rings[r][s], rings[r][sn], rings[r + 1][sn], rings[r + 1][s]))
    bm.faces.new(list(reversed(rings[0])))
    bm.faces.new(rings[-1])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    m_neck = bpy.data.meshes.new(f"{prefix}_Neck")
    bm.to_mesh(m_neck); bm.free()
    o_neck = bpy.data.objects.new(f"{prefix}_Neck", m_neck)
    bpy.context.scene.collection.objects.link(o_neck)
    o_neck.data.materials.append(mat_neck)
    set_smooth_and_uv(o_neck)

    # 2. Radiused Fretboard
    bm = bmesh.new()
    fb_rings = []
    fb_segs = 10
    for zi in range(12):
        u = zi / 11.0
        z = z_board_end + u * board_len
        w = heel_width * (1.0 - u) + nut_width * u
        ring = []
        # Front curved arc (slight 1.5mm crown)
        for si in range(fb_segs):
            fu = (si / (fb_segs - 1)) * 2.0 - 1.0
            px = fu * (w * 0.5)
            crown = (1.0 - fu * fu) * 0.0014
            ring.append(bm.verts.new((px, y_board_front - crown, z)))
        # Back flat corners
        ring.append(bm.verts.new((w * 0.5, y_board_back, z)))
        ring.append(bm.verts.new((-w * 0.5, y_board_back, z)))
        fb_rings.append(ring)
    rc = len(fb_rings[0])
    for r in range(len(fb_rings) - 1):
        for s in range(rc):
            sn = (s + 1) % rc
            bm.faces.new((fb_rings[r][s], fb_rings[r][sn], fb_rings[r + 1][sn], fb_rings[r + 1][s]))
    bm.faces.new(list(reversed(fb_rings[0])))
    bm.faces.new(fb_rings[-1])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    m_fb = bpy.data.meshes.new(f"{prefix}_Fretboard")
    bm.to_mesh(m_fb); bm.free()
    o_fb = bpy.data.objects.new(f"{prefix}_Fretboard", m_fb)
    bpy.context.scene.collection.objects.link(o_fb)
    o_fb.data.materials.append(mat_board)
    set_smooth_and_uv(o_fb)

    # Optional fretboard binding rails
    if binding_mat:
        for side_s in (-1.0, 1.0):
            p0 = Vector((side_s * heel_width * 0.5, y_board_front + 0.002, z_board_end))
            p1 = Vector((side_s * nut_width * 0.5, y_board_front + 0.002, z_nut))
            create_tube_along_points(f"{prefix}_FBBind_{side_s}", [p0, p1], 0.0016, 0.0028, segs=8, mat=binding_mat)

    # 3. Nut
    create_box(
        f"{prefix}_Nut",
        (nut_width + 0.001, 0.005, 0.0045),
        (0.0, y_board_front - 0.0018, z_nut + 0.002),
        bevel=0.0006,
        mat=mat_nut,
    )

    # 4. Individual Frets (12-TET spacing) + Inlays
    inlay_frets = {3, 5, 7, 9, 12, 15, 17, 19, 21}
    prev_z = z_nut
    for fn in range(1, num_frets + 1):
        d = scale_length * (1.0 - 2.0 ** (-fn / 12.0))
        zf = z_nut - d
        u = (zf - z_board_end) / board_len
        wf = heel_width * (1.0 - u) + nut_width * u
        create_cylinder(
            f"{prefix}_Fret_{fn}",
            radius=0.0010,
            depth=wf - 0.001,
            loc=(0.0, y_board_front - 0.0013, zf),
            rot=(0.0, math.pi * 0.5, 0.0),
            segs=10,
            mat=mat_fret,
        )
        if fn in inlay_frets:
            zm = 0.5 * (prev_z + zf)
            if inlay_style == "dot":
                xs = [-0.011, 0.011] if fn == 12 else [0.0]
                for ix in xs:
                    create_cylinder(
                        f"{prefix}_Inlay_{fn}_{ix:.3f}",
                        radius=0.0028,
                        depth=0.0008,
                        loc=(ix, y_board_front - 0.00135, zm),
                        rot=(math.pi * 0.5, 0.0, 0.0),
                        segs=14,
                        mat=mat_inlay,
                    )
            elif inlay_style == "bar":
                # Revstar offset racing bar inlays
                create_box(
                    f"{prefix}_Inlay_{fn}",
                    (wf * 0.34, 0.0008, 0.0055),
                    (-wf * 0.12, y_board_front - 0.00135, zm),
                    bevel=0.0004,
                    mat=mat_inlay,
                )
            elif inlay_style == "diamond":
                create_box(
                    f"{prefix}_Inlay_{fn}",
                    (0.0055, 0.0008, 0.0055),
                    (0.0, y_board_front - 0.00135, zm),
                    rot=(0.0, math.pi * 0.25, 0.0),
                    bevel=0.0004,
                    mat=mat_inlay,
                )
        prev_z = zf

    # 5. Headstock & 6 Tuning Machines
    tuner_posts = []
    if headstock_style == "6inline":
        # Classic Pacifica 6-in-line headstock angled back slightly
        hs_pts = catmull_rom_closed([
            (-0.021, z_nut),
            (-0.032, z_nut + 0.022),
            (-0.037, z_nut + 0.145),
            (-0.022, z_nut + 0.188),
            (0.012, z_nut + 0.182),
            (0.026, z_nut + 0.145),
            (0.023, z_nut + 0.055),
            (0.021, z_nut),
        ], samples_per_seg=6)
        hs = create_extruded_body(
            f"{prefix}_Headstock", hs_pts, thickness=0.015, bevel_radius=0.002, bevel_steps=3, mat=mat_neck
        )
        hs.location.y = y_board_back + 0.006
        for i in range(6):
            tx = -0.022 + i * 0.0032
            tz = z_nut + 0.038 + i * 0.025
            tuner_posts.append((tx, y_board_back - 0.006, tz))
            # Post + bushing + chrome Grover button on bass edge (-X)
            create_cylinder(f"{prefix}_Post_{i}", 0.0032, 0.020, (tx, y_board_back - 0.003, tz), (math.pi * 0.5, 0, 0), 14, mat=mat_tuner)
            create_cylinder(f"{prefix}_Bush_{i}", 0.0055, 0.003, (tx, y_board_back - 0.002, tz), (math.pi * 0.5, 0, 0), 14, mat=mat_tuner)
            create_cylinder(f"{prefix}_Shaft_{i}", 0.0024, 0.022, (tx - 0.016, y_board_back + 0.014, tz), (0, math.pi * 0.5, 0), 10, mat=mat_tuner)
            create_box(f"{prefix}_Key_{i}", (0.014, 0.005, 0.015), (tx - 0.028, y_board_back + 0.014, tz), bevel=0.0018, mat=mat_tuner)
    else:
        # Classic 3+3 symmetrical Yamaha headstock (Revstar / LL16 / SLG200S)
        hs_pts = catmull_rom_closed([
            (-0.022, z_nut),
            (-0.037, z_nut + 0.035),
            (-0.043, z_nut + 0.145),
            (-0.028, z_nut + 0.168),
            (0.0, z_nut + 0.160),
            (0.028, z_nut + 0.168),
            (0.043, z_nut + 0.145),
            (0.037, z_nut + 0.035),
            (0.022, z_nut),
        ], samples_per_seg=6)
        hs = create_extruded_body(
            f"{prefix}_Headstock", hs_pts, thickness=0.015, bevel_radius=0.002, bevel_steps=3, mat=mat_board
        )
        hs.location.y = y_board_back + 0.006
        # Left 3 (low E, A, D) then Right 3 (G, B, high E)
        for i in range(3):
            tx = -0.025
            tz = z_nut + 0.045 + i * 0.038
            tuner_posts.append((tx, y_board_back - 0.006, tz))
            create_cylinder(f"{prefix}_PostL_{i}", 0.0032, 0.020, (tx, y_board_back - 0.003, tz), (math.pi * 0.5, 0, 0), 14, mat=mat_tuner)
            create_cylinder(f"{prefix}_BushL_{i}", 0.0055, 0.003, (tx, y_board_back - 0.002, tz), (math.pi * 0.5, 0, 0), 14, mat=mat_tuner)
            create_cylinder(f"{prefix}_ShaftL_{i}", 0.0024, 0.024, (tx - 0.018, y_board_back + 0.012, tz), (0, math.pi * 0.5, 0), 10, mat=mat_tuner)
            create_box(f"{prefix}_KeyL_{i}", (0.014, 0.005, 0.015), (tx - 0.031, y_board_back + 0.012, tz), bevel=0.0018, mat=mat_tuner)
        for i in range(3):
            tx = 0.025
            tz = z_nut + 0.121 - i * 0.038
            tuner_posts.append((tx, y_board_back - 0.006, tz))
            create_cylinder(f"{prefix}_PostR_{i}", 0.0032, 0.020, (tx, y_board_back - 0.003, tz), (math.pi * 0.5, 0, 0), 14, mat=mat_tuner)
            create_cylinder(f"{prefix}_BushR_{i}", 0.0055, 0.003, (tx, y_board_back - 0.002, tz), (math.pi * 0.5, 0, 0), 14, mat=mat_tuner)
            create_cylinder(f"{prefix}_ShaftR_{i}", 0.0024, 0.024, (tx + 0.018, y_board_back + 0.012, tz), (0, math.pi * 0.5, 0), 10, mat=mat_tuner)
            create_box(f"{prefix}_KeyR_{i}", (0.014, 0.005, 0.015), (tx + 0.031, y_board_back + 0.012, tz), bevel=0.0018, mat=mat_tuner)

    # 6. Six Tensioned Strings (bridge saddle -> nut -> tuner post)
    nut_span = nut_width * 0.80
    bridge_span = bridge_spacing * 5.0
    # Slight visual gauge boost so 1080p Cycles catches crisp specular highlights on all 6 strings
    radii = [0.00085, 0.00072, 0.00060, 0.00050, 0.00042, 0.00036]
    y_str_bridge = y_board_front - 0.0052
    y_str_nut = y_board_front - 0.0038
    for i in range(6):
        u = i / 5.0 - 0.5
        xb = u * bridge_span
        xn = u * nut_span
        p_bridge = Vector((xb, y_str_bridge, z_bridge))
        p_nut = Vector((xn, y_str_nut, z_nut + 0.002))
        p_post = Vector(tuner_posts[i])
        create_tube_along_points(
            f"{prefix}_String_{i + 1}",
            [p_bridge, p_nut, p_post],
            radii[i],
            radii[i],
            segs=8,
            mat=mat_string,
        )


def export_glb_and_stats(filename):
    """Export current scene to Y-up GLB and return exact mesh stats."""
    out_path = os.path.join(OUT_DIR, filename)
    bpy.ops.export_scene.gltf(
        filepath=out_path,
        export_format="GLB",
        export_yup=True,
        export_materials="EXPORT",
        export_texcoords=True,
        export_normals=True,
    )
    total_verts = 0
    total_tris = 0
    mins = Vector((1e9, 1e9, 1e9))
    maxs = Vector((-1e9, -1e9, -1e9))
    for obj in bpy.context.scene.objects:
        if obj.type == "MESH":
            mesh = obj.data
            total_verts += len(mesh.vertices)
            for p in mesh.polygons:
                total_tris += max(1, len(p.vertices) - 2)
            for corner in obj.bound_box:
                wc = obj.matrix_world @ Vector(corner)
                mins.x = min(mins.x, wc.x); mins.y = min(mins.y, wc.y); mins.z = min(mins.z, wc.z)
                maxs.x = max(maxs.x, wc.x); maxs.y = max(maxs.y, wc.y); maxs.z = max(maxs.z, wc.z)
    # In glTF Y-up: width=X, height=Z_blender, depth=Y_blender
    bbox_m = {
        "width_x_m": round(maxs.x - mins.x, 4),
        "height_y_m": round(maxs.z - mins.z, 4),
        "depth_z_m": round(maxs.y - mins.y, 4),
    }
    size_kb = round(os.path.getsize(out_path) / 1024.0, 1)
    print(f"[EXPORTED] {filename}: {total_tris:,} tris, {total_verts:,} verts, {size_kb} KB, bbox={bbox_m}", flush=True)
    return {
        "file": filename,
        "path": out_path,
        "triangles": total_tris,
        "vertices": total_verts,
        "size_kb": size_kb,
        "bounding_box_m": bbox_m,
    }


# ==============================================================================
# 1. YAMAHA PACIFICA 612VIIX (Electric)
# ==============================================================================
def build_pacifica_612viix():
    clear_scene()
    mat_body = make_pbr_mat("Pacifica_TealMetallic", "#1C5D73", metallic=0.72, roughness=0.14, clearcoat=1.0, clearcoat_roughness=0.04)
    mat_pg = make_pbr_mat("Pacifica_TortoisePG", "#4A1E1B", metallic=0.0, roughness=0.16, clearcoat=0.8, albedo_tex="tortoiseshell_albedo.png")
    mat_chrome = make_pbr_mat("Hardware_Chrome", "#D8E1E8", metallic=1.0, roughness=0.18)
    mat_ivory = make_pbr_mat("Pickup_Ivory", "#F0E9D8", metallic=0.0, roughness=0.28)
    mat_black = make_pbr_mat("Hardware_Black", "#121316", metallic=0.05, roughness=0.35)
    mat_maple = make_pbr_mat("Neck_Maple", "#DFBA86", metallic=0.0, roughness=0.26, clearcoat=0.45)
    mat_rose = make_pbr_mat("Board_Rosewood", "#2D1812", metallic=0.0, roughness=0.42, albedo_tex="rosewood_albedo.png")
    mat_inlay = make_pbr_mat("Inlay_Pearloid", "#F4F2EC", metallic=0.15, roughness=0.18)
    mat_string = make_pbr_mat("String_NickelSteel", "#DCE2E8", metallic=1.0, roughness=0.15)

    # Offset double-cutaway alder S-style contour (body centered at Z=0, width ~0.322m, length ~0.455m)
    ctrl = [
        (0.000, -0.225),
        (-0.088, -0.218),
        (-0.150, -0.168),
        (-0.162, -0.092),
        (-0.130, -0.015),  # Bass waist
        (-0.115, 0.048),
        (-0.140, 0.145),   # Upper bass horn outer
        (-0.112, 0.232),   # Upper horn tip (longer offset)
        (-0.078, 0.215),
        (-0.054, 0.145),   # Upper cutaway pocket
        (-0.028, 0.128),   # Neck pocket bass
        (0.028, 0.128),    # Neck pocket treble
        (0.052, 0.138),    # Deep treble cutaway
        (0.082, 0.182),    # Lower treble horn tip
        (0.118, 0.155),
        (0.122, 0.068),
        (0.110, 0.005),    # Treble waist (offset slightly higher)
        (0.152, -0.075),
        (0.156, -0.160),
        (0.092, -0.215),
    ]
    contour = catmull_rom_closed(ctrl, samples_per_seg=7)
    create_extruded_body(
        "Pacifica_Body", contour, thickness=0.045, bevel_radius=0.009, bevel_steps=5,
        forearm_cut=True, belly_cut=True, mat=mat_body,
    )

    y_front = -0.0225
    # Sculpted Tortoise-Shell Pickguard (flush on top, zero z-fighting)
    pg_ctrl = [
        (-0.025, 0.128), (-0.055, 0.110), (-0.085, 0.065), (-0.072, -0.030),
        (-0.048, -0.095), (0.042, -0.128), (0.112, -0.102), (0.118, -0.015),
        (0.098, 0.072), (0.062, 0.112), (0.025, 0.128),
    ]
    pg_pts = catmull_rom_closed(pg_ctrl, samples_per_seg=6)
    pg = create_extruded_body("Pacifica_Pickguard", pg_pts, thickness=0.0028, bevel_radius=0.0007, bevel_steps=2, mat=mat_pg)
    pg.location.y = y_front - 0.0014

    # HSS Pickups: Neck SSL-1, Middle SSL-1, Bridge TB-14 Covered Humbucker
    for idx, (pz, angle) in enumerate([(0.072, 0.0), (0.015, 0.0)]):
        create_box(f"Pacifica_SC_{idx}", (0.070, 0.010, 0.018), (0.0, y_front - 0.006, pz), (0, angle, 0), bevel=0.0025, mat=mat_ivory)
        for p in range(6):
            px = (p / 5.0 - 0.5) * 0.052
            create_cylinder(f"Pacifica_SCPole_{idx}_{p}", 0.0023, 0.004, (px, y_front - 0.011, pz), (math.pi * 0.5, 0, 0), 12, mat=mat_chrome)
    # Bridge Humbucker + Mounting Ring
    create_box("Pacifica_HBRing", (0.086, 0.006, 0.044), (0.0, y_front - 0.004, -0.046), bevel=0.001, mat=mat_black)
    create_box("Pacifica_HB", (0.072, 0.012, 0.036), (0.0, y_front - 0.007, -0.046), bevel=0.0025, mat=mat_chrome)
    for row_z in (-0.055, -0.037):
        for p in range(6):
            px = (p / 5.0 - 0.5) * 0.054
            create_cylinder(f"Pacifica_HBPole_{row_z:.3f}_{p}", 0.0022, 0.003, (px, y_front - 0.0135, row_z), (math.pi * 0.5, 0, 0), 10, mat=mat_chrome)

    # Wilkinson VS50-6 Chrome Vibrato Tremolo Bridge + 6 Saddles + Whammy Bar
    z_bridge = -0.105
    create_box("Pacifica_WilkinsonBase", (0.084, 0.005, 0.042), (0.0, y_front - 0.0045, z_bridge - 0.004), bevel=0.0012, mat=mat_chrome)
    for s in range(6):
        sx = (s / 5.0 - 0.5) * 0.054
        create_box(f"Pacifica_Saddle_{s}", (0.0085, 0.007, 0.018), (sx, y_front - 0.008, z_bridge), bevel=0.001, mat=mat_chrome)
    # Slot-in Chrome Tremolo Arm
    arm_pts = [
        (0.036, y_front - 0.006, z_bridge - 0.014),
        (0.040, y_front - 0.030, z_bridge - 0.016),
        (0.068, y_front - 0.042, z_bridge - 0.062),
        (0.092, y_front - 0.046, z_bridge - 0.118),
    ]
    create_tube_along_points("Pacifica_TremArm", catmull_rom_open(arm_pts, 6), 0.0026, 0.0026, segs=12, mat=mat_chrome)

    # Knurled Chrome Dome Knobs (Volume + Tone) + 5-Way Blade Switch
    for kname, kx, kz in [("VolKnob", 0.072, -0.068), ("ToneKnob", 0.088, -0.114)]:
        create_cylinder(f"Pacifica_{kname}", 0.0095, 0.017, (kx, y_front - 0.011, kz), (math.pi * 0.5, 0, 0), 24, bevel=0.0015, mat=mat_chrome)
    create_box("Pacifica_SwitchSlot", (0.008, 0.003, 0.036), (0.094, y_front - 0.003, -0.028), (0, math.radians(-12), 0), bevel=0.0005, mat=mat_chrome)
    create_box("Pacifica_SwitchTip", (0.006, 0.016, 0.012), (0.095, y_front - 0.012, -0.020), (math.radians(22), math.radians(-12), 0), bevel=0.0015, mat=mat_black)

    # Neck, 22 Frets, 6-in-Line Headstock, Grover Tuners, 6 Tensioned Strings
    add_guitar_neck_and_strings(
        "Pacifica", z_bridge=z_bridge, y_front=y_front, scale_length=0.648,
        num_frets=22, nut_width=0.041, heel_width=0.056, bridge_spacing=0.0108,
        headstock_style="6inline", mat_neck=mat_maple, mat_board=mat_rose,
        mat_fret=mat_chrome, mat_inlay=mat_inlay, mat_nut=mat_ivory,
        mat_tuner=mat_chrome, mat_string=mat_string, inlay_style="dot",
    )
    return export_glb_and_stats("pacifica_612viix.glb")


# ==============================================================================
# 2. YAMAHA REVSTAR STANDARD RSS02T (Double-Cutaway Electric)
# ==============================================================================
def build_revstar_rss02t():
    clear_scene()
    mat_body = make_pbr_mat(
        "Revstar_SwiftBlueStripes", "#2B5B84", metallic=0.25, roughness=0.12,
        clearcoat=1.0, clearcoat_roughness=0.04,
        albedo_tex="revstar_swift_blue_albedo.png",
        roughness_tex="revstar_swift_blue_roughness.png",
    )
    mat_cream = make_pbr_mat("Revstar_Cream", "#EDE4D0", metallic=0.0, roughness=0.26)
    mat_chrome = make_pbr_mat("Revstar_Chrome", "#D8E1E8", metallic=1.0, roughness=0.16)
    mat_alum = make_pbr_mat("Revstar_BrushedAlum", "#C8D0D8", metallic=1.0, roughness=0.24, roughness_tex="brushed_metal_roughness.png")
    mat_black = make_pbr_mat("Revstar_Black", "#14161A", metallic=0.05, roughness=0.32)
    mat_mahog = make_pbr_mat("Revstar_MahoganyNeck", "#4B261A", metallic=0.0, roughness=0.34)
    mat_rose = make_pbr_mat("Revstar_DarkRosewood", "#22120E", metallic=0.0, roughness=0.38, albedo_tex="rosewood_albedo.png")
    mat_string = make_pbr_mat("Revstar_Strings", "#DCE2E8", metallic=1.0, roughness=0.15)

    # Sculpted Cafe-Racer Double-Cutaway Revstar Contour (width ~0.345m, length ~0.440m)
    ctrl = [
        (0.000, -0.220),
        (-0.098, -0.214),
        (-0.162, -0.160),
        (-0.172, -0.082),
        (-0.126, 0.005),   # Deep cafe-racer waist
        (-0.146, 0.095),
        (-0.132, 0.192),   # Broad sculpted upper horn
        (-0.092, 0.212),
        (-0.055, 0.158),
        (-0.028, 0.128),
        (0.028, 0.128),
        (0.055, 0.158),
        (0.092, 0.210),    # Nearly symmetrical treble horn
        (0.132, 0.188),
        (0.146, 0.092),
        (0.126, 0.002),
        (0.172, -0.082),
        (0.162, -0.160),
        (0.098, -0.214),
    ]
    contour = catmull_rom_closed(ctrl, samples_per_seg=7)
    create_extruded_body(
        "Revstar_Body", contour, thickness=0.048, bevel_radius=0.008, bevel_steps=5,
        forearm_cut=True, belly_cut=True, arched_top=0.007, mat=mat_body,
        uv_bounds=(-0.175, 0.175, -0.225, 0.220),
    )

    y_front = -0.0295  # accounts for 7mm carved maple arch at center
    # 3-ply Cream Pickguard (treble wing)
    pg_ctrl = [
        (0.036, 0.124), (0.046, 0.015), (0.068, -0.045),
        (0.118, -0.035), (0.115, 0.062), (0.078, 0.122),
    ]
    pg = create_extruded_body("Revstar_Pickguard", catmull_rom_closed(pg_ctrl, 6), thickness=0.0026, bevel_radius=0.0006, bevel_steps=2, mat=mat_cream)
    pg.location.y = y_front + 0.002

    # Dual Chrome-Covered VP5 P90 Soapbar Pickups with Cream/Black Surrounds
    for idx, pz in enumerate([0.062, -0.042]):
        create_box(f"Revstar_P90Ring_{idx}", (0.092, 0.007, 0.042), (0.0, y_front - 0.002, pz), bevel=0.0018, mat=mat_cream)
        create_box(f"Revstar_P90Cover_{idx}", (0.084, 0.013, 0.034), (0.0, y_front - 0.006, pz), bevel=0.0025, mat=mat_chrome)
        for p in range(6):
            px = (p / 5.0 - 0.5) * 0.052
            create_cylinder(f"Revstar_P90Pole_{idx}_{p}", 0.0022, 0.003, (px, y_front - 0.013, pz), (math.pi * 0.5, 0, 0), 10, mat=mat_chrome)

    # Tune-O-Matic Bridge + Iconic Custom Aluminum Racing Tailpiece
    z_bridge = -0.102
    create_box("Revstar_TOM", (0.084, 0.010, 0.014), (0.0, y_front - 0.006, z_bridge), bevel=0.0015, mat=mat_chrome)
    for post_x in (-0.037, 0.037):
        create_cylinder(f"Revstar_TOMPost_{post_x:.2f}", 0.0045, 0.014, (post_x, y_front - 0.005, z_bridge), (math.pi * 0.5, 0, 0), 14, mat=mat_chrome)
    for s in range(6):
        sx = (s / 5.0 - 0.5) * 0.0525
        create_box(f"Revstar_Saddle_{s}", (0.005, 0.006, 0.008), (sx, y_front - 0.010, z_bridge), bevel=0.0006, mat=mat_chrome)

    # Custom Aluminum Racing Tailpiece (slotted/ribbed angled cafe-racer bar)
    z_tail = -0.168
    create_box("Revstar_TailAnchor", (0.086, 0.009, 0.016), (0.0, y_front - 0.004, z_tail), bevel=0.002, mat=mat_alum)
    for rib_x in (-0.034, -0.017, 0.0, 0.017, 0.034):
        create_box(f"Revstar_TailRib_{rib_x:.3f}", (0.006, 0.006, 0.044), (rib_x, y_front - 0.005, z_tail + 0.022), bevel=0.001, mat=mat_alum)
    create_box("Revstar_TailBar", (0.082, 0.008, 0.010), (0.0, y_front - 0.006, z_tail + 0.042), bevel=0.0015, mat=mat_alum)

    # Controls: Master Volume, Master Tone (Focus Switch), 5-way Lever
    for kname, kx, kz in [("Vol", 0.072, -0.085), ("Tone", 0.095, -0.132)]:
        create_cylinder(f"Revstar_{kname}", 0.0105, 0.016, (kx, y_front - 0.008, kz), (math.pi * 0.5, 0, 0), 24, bevel=0.0018, mat=mat_chrome)
    create_box("Revstar_Switch", (0.007, 0.015, 0.014), (0.062, y_front - 0.008, -0.052), (math.radians(20), 0, 0), bevel=0.0015, mat=mat_black)

    # Neck, Bound Rosewood Board, 22 Jumbo Frets, Offset Bar Inlays, 3+3 Headstock, 6 Strings
    add_guitar_neck_and_strings(
        "Revstar", z_bridge=z_bridge, y_front=y_front, scale_length=0.6286,
        num_frets=22, nut_width=0.0419, heel_width=0.056, bridge_spacing=0.0105,
        headstock_style="3x3", mat_neck=mat_mahog, mat_board=mat_rose,
        mat_fret=mat_chrome, mat_inlay=mat_cream, mat_nut=mat_cream,
        mat_tuner=mat_chrome, mat_string=mat_string, inlay_style="bar",
        binding_mat=mat_cream,
    )
    return export_glb_and_stats("revstar_rss02t.glb")


# ==============================================================================
# 3. YAMAHA LL16 ARE (Acoustic Dreadnought)
# ==============================================================================
def build_ll16_are():
    clear_scene()
    mat_spruce = make_pbr_mat(
        "LL16_EngelmannSpruce", "#D49B54", metallic=0.0, roughness=0.28,
        clearcoat=0.75, clearcoat_roughness=0.08,
        albedo_tex="ll16_spruce_albedo.png",
        roughness_tex="ll16_spruce_roughness.png",
        normal_tex="ll16_spruce_normal.png", normal_strength=0.45,
    )
    mat_rose = make_pbr_mat("LL16_RosewoodBackSides", "#2E150F", metallic=0.0, roughness=0.22, clearcoat=0.85, albedo_tex="rosewood_albedo.png")
    mat_ebony = make_pbr_mat("LL16_Ebony", "#110F0E", metallic=0.0, roughness=0.32)
    mat_bind = make_pbr_mat("LL16_MapleBinding", "#EFE4CC", metallic=0.0, roughness=0.25)
    mat_pg = make_pbr_mat("LL16_TortoisePG", "#4A1E1B", metallic=0.0, roughness=0.14, clearcoat=0.85, albedo_tex="tortoiseshell_albedo.png")
    mat_abalone = make_pbr_mat("LL16_AbaloneRosette", "#5AE0C8", metallic=0.65, roughness=0.16, clearcoat=1.0)
    mat_gold = make_pbr_mat("LL16_GoldTuners", "#D9B24C", metallic=1.0, roughness=0.18)
    mat_bone = make_pbr_mat("LL16_BoneIvory", "#F4EFE2", metallic=0.0, roughness=0.22)
    mat_interior = make_pbr_mat("LL16_DarkCavity", "#0D0906", metallic=0.0, roughness=0.85)
    mat_brace = make_pbr_mat("LL16_InnerXBrace", "#9B7344", metallic=0.0, roughness=0.55)
    mat_bronze = make_pbr_mat("LL16_PhosphorBronze", "#D9A462", metallic=0.95, roughness=0.18)
    mat_mahog = make_pbr_mat("LL16_NeckMahogany", "#5E301D", metallic=0.0, roughness=0.32)

    # Round-Shoulder Original Jumbo/Dreadnought Contour (513mm long x 415mm wide, depth 112mm)
    ctrl = [
        (0.000, -0.256),
        (-0.115, -0.250),
        (-0.198, -0.192),
        (-0.207, -0.095),
        (-0.148, 0.025),   # Acoustic waist
        (-0.158, 0.125),
        (-0.145, 0.212),   # Round upper shoulder
        (-0.075, 0.252),
        (0.000, 0.257),    # Neck heel join
        (0.075, 0.252),
        (0.145, 0.212),
        (0.158, 0.125),
        (0.148, 0.025),
        (0.207, -0.095),
        (0.198, -0.192),
        (0.115, -0.250),
    ]
    contour = catmull_rom_closed(ctrl, samples_per_seg=8)
    body_depth = 0.112
    y_front = -body_depth * 0.5

    # 1. Rosewood Back + Sides Shell
    create_extruded_body(
        "LL16_RosewoodBody", contour, thickness=body_depth, bevel_radius=0.005, bevel_steps=3, mat=mat_rose
    )

    # 2. Solid Engelmann Spruce Top Plate WITH TRUE CIRCULAR SOUNDHOLE CUTOUT!
    # Build annular mesh from outer contour to circular soundhole (center Z=+0.088, R=0.050m)
    z_hole = 0.088
    r_hole = 0.050
    n = len(contour)
    bm = bmesh.new()
    outer_f = []
    outer_b = []
    inner_f = []
    inner_b = []
    for i, (x, z) in enumerate(contour):
        # Slightly inset inside binding
        outer_f.append(bm.verts.new((x * 0.992, y_front - 0.0018, z * 0.992)))
        outer_b.append(bm.verts.new((x * 0.992, y_front + 0.0022, z * 0.992)))
        # Match angle from soundhole center so radial quads never twist!
        ang = math.atan2(z - z_hole, x)
        hx = math.cos(ang) * r_hole
        hz = z_hole + math.sin(ang) * r_hole
        inner_f.append(bm.verts.new((hx, y_front - 0.0018, hz)))
        inner_b.append(bm.verts.new((hx, y_front + 0.0022, hz)))

    for i in range(n):
        j = (i + 1) % n
        # Front spruce top ring
        bm.faces.new((outer_f[j], outer_f[i], inner_f[i], inner_f[j]))
        # Soundhole inner wood rim wall
        bm.faces.new((inner_f[j], inner_f[i], inner_b[i], inner_b[j]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    m_top = bpy.data.meshes.new("LL16_SpruceTop")
    bm.to_mesh(m_top); bm.free()
    o_top = bpy.data.objects.new("LL16_SpruceTop", m_top)
    bpy.context.scene.collection.objects.link(o_top)
    o_top.data.materials.append(mat_spruce)
    set_smooth_and_uv(o_top, planar_xz=True)

    # 3. Recessed Dark Acoustic Cavity + Visible Inner X-Bracing Struts!
    create_cylinder("LL16_InteriorCavity", r_hole * 1.45, 0.082, (0.0, y_front + 0.045, z_hole), (math.pi * 0.5, 0, 0), 32, mat=mat_interior)
    # Two X-bracing wooden tone bars clearly visible inside the dark soundhole cavity
    create_box("LL16_XBrace_A", (0.008, 0.014, 0.140), (0.0, y_front + 0.022, z_hole - 0.010), (0, math.radians(36), 0), bevel=0.001, mat=mat_brace)
    create_box("LL16_XBrace_B", (0.008, 0.014, 0.140), (0.0, y_front + 0.022, z_hole - 0.010), (0, math.radians(-36), 0), bevel=0.001, mat=mat_brace)
    create_box("LL16_UpperToneBar", (0.120, 0.012, 0.010), (0.0, y_front + 0.016, z_hole + 0.032), bevel=0.001, mat=mat_brace)

    # 4. Crisp Maple + Black Perimeter Binding (Top & Back)
    bind_pts_f = [Vector((x * 0.996, y_front - 0.001, z * 0.996)) for x, z in contour]
    bind_pts_b = [Vector((x * 0.996, -y_front + 0.001, z * 0.996)) for x, z in contour]
    create_tube_along_points("LL16_TopBinding", bind_pts_f, 0.0028, 0.0028, segs=8, mat=mat_bind, closed=True)
    create_tube_along_points("LL16_BackBinding", bind_pts_b, 0.0028, 0.0028, segs=8, mat=mat_bind, closed=True)

    # 5. Abalone / Pearloid Multi-Ring Rosette around Soundhole
    for r_ring, r_tube, r_mat in [
        (r_hole + 0.0045, 0.0010, mat_ebony),
        (r_hole + 0.0085, 0.0022, mat_abalone),
        (r_hole + 0.0125, 0.0010, mat_ebony),
        (r_hole + 0.0155, 0.0012, mat_bind),
    ]:
        rpts = [Vector((math.cos(a) * r_ring, y_front - 0.0022, z_hole + math.sin(a) * r_ring))
                for a in [k * math.tau / 48.0 for k in range(48)]]
        create_tube_along_points(f"LL16_Rosette_{r_ring:.4f}", rpts, r_tube, 0.0008, segs=8, mat=r_mat, closed=True)

    # 6. Curved Tortoiseshell Acoustic Teardrop Pickguard
    pg_ctrl = [
        (0.056, z_hole + 0.032), (0.068, z_hole - 0.008), (0.052, z_hole - 0.055),
        (0.072, z_hole - 0.125), (0.142, z_hole - 0.112), (0.148, z_hole - 0.042),
        (0.108, z_hole + 0.020),
    ]
    pg = create_extruded_body("LL16_Pickguard", catmull_rom_closed(pg_ctrl, 6), thickness=0.0014, bevel_radius=0.0003, bevel_steps=2, mat=mat_pg)
    pg.location.y = y_front - 0.0025

    # 7. Sculpted Ebony Belly Bridge + Compensated Bone Saddle + 6 Ivory Bridge Pins
    z_bridge = -0.090
    br_ctrl = [
        (-0.078, z_bridge + 0.014), (0.078, z_bridge + 0.014),
        (0.076, z_bridge - 0.010), (0.042, z_bridge - 0.022),
        (0.000, z_bridge - 0.026), (-0.042, z_bridge - 0.022),
        (-0.076, z_bridge - 0.010),
    ]
    br = create_extruded_body("LL16_EbonyBridge", catmull_rom_closed(br_ctrl, 5), thickness=0.009, bevel_radius=0.0018, bevel_steps=2, mat=mat_ebony)
    br.location.y = y_front - 0.006
    create_box("LL16_BoneSaddle", (0.074, 0.005, 0.0032), (0.0, y_front - 0.011, z_bridge + 0.002), (0, math.radians(-2.5), 0), bevel=0.0006, mat=mat_bone)
    for p in range(6):
        px = (p / 5.0 - 0.5) * 0.055
        create_cylinder(f"LL16_BridgePin_{p}", 0.0026, 0.005, (px, y_front - 0.0115, z_bridge - 0.010), (math.pi * 0.5, 0, 0), 12, bevel=0.0008, mat=mat_bone)

    # Neck Heel Cap
    create_cylinder("LL16_HeelBlock", 0.024, 0.088, (0.0, y_front + 0.056, 0.268), (math.pi * 0.5, 0, 0), 16, mat=mat_mahog)

    # Neck, 20 Frets, Diamond Inlays, Gold Die-Cast Tuners, Phosphor-Bronze Strings
    add_guitar_neck_and_strings(
        "LL16", z_bridge=z_bridge, y_front=y_front - 0.002, scale_length=0.650,
        num_frets=20, nut_width=0.044, heel_width=0.057, bridge_spacing=0.011,
        headstock_style="3x3", mat_neck=mat_mahog, mat_board=mat_ebony,
        mat_fret=mat_gold, mat_inlay=mat_bone, mat_nut=mat_bone,
        mat_tuner=mat_gold, mat_string=mat_bronze, inlay_style="diamond",
        binding_mat=mat_bind,
    )
    return export_glb_and_stats("ll16_are.glb")


# ==============================================================================
# 4. YAMAHA SLG200S (Silent Guitar — Open Hollow Frame!)
# ==============================================================================
def build_slg200s():
    clear_scene()
    mat_frame = make_pbr_mat(
        "SLG_CrimsonBurstFrame", "#3A121C", metallic=0.05, roughness=0.22,
        clearcoat=0.65, clearcoat_roughness=0.08,
        albedo_tex="slg200s_crimson_burst_albedo.png",
    )
    mat_core = make_pbr_mat("SLG_TranslucentBlackCore", "#14161A", metallic=0.08, roughness=0.20, clearcoat=0.70, clearcoat_roughness=0.06)
    mat_rose = make_pbr_mat("SLG_Rosewood", "#2D1812", metallic=0.0, roughness=0.38, albedo_tex="rosewood_albedo.png")
    mat_chrome = make_pbr_mat("SLG_Chrome", "#D8E1E8", metallic=1.0, roughness=0.18)
    mat_knob = make_pbr_mat("SLG_BlackKnob", "#101216", metallic=0.35, roughness=0.22)
    mat_bone = make_pbr_mat("SLG_Bone", "#EFEAE0", metallic=0.0, roughness=0.22)
    mat_bronze = make_pbr_mat("SLG_PhosphorBronze", "#D9A462", metallic=0.95, roughness=0.18)
    mat_led = make_pbr_mat("SLG_TunerLED", "#A855F7", emission_hex="#A855F7", emission_strength=6.0)

    # 1. Slim Mahogany Center Spine / Core Block (ZERO solid acoustic wings!)
    core_ctrl = [
        (0.000, -0.225),
        (-0.052, -0.215),
        (-0.058, -0.110),
        (-0.052, 0.025),
        (-0.042, 0.145),
        (-0.028, 0.210),
        (0.028, 0.210),
        (0.042, 0.145),
        (0.052, 0.025),
        (0.058, -0.110),
        (0.052, -0.215),
    ]
    core_pts = catmull_rom_closed(core_ctrl, samples_per_seg=6)
    create_extruded_body(
        "SLG_CenterCore", core_pts, thickness=0.044, bevel_radius=0.007, bevel_steps=4, mat=mat_core
    )

    y_front = -0.022
    # 2. ICONIC DETACHABLE HOLLOW BENTWOOD OUTER PERIMETER FRAME RIBS (OPEN AIR INSIDE!)
    # Bass-side outer sweeping rib (upper bout -> waist -> lower bout -> tail)
    bass_rib_ctrl = [
        (-0.030, 0.0, 0.195),
        (-0.118, 0.0, 0.182),
        (-0.156, 0.0, 0.105),
        (-0.128, 0.0, 0.015),
        (-0.178, 0.0, -0.088),
        (-0.165, 0.0, -0.178),
        (-0.095, 0.0, -0.222),
        (-0.035, 0.0, -0.218),
    ]
    create_tube_along_points(
        "SLG_BassHollowFrameRib", catmull_rom_open(bass_rib_ctrl, 12),
        rx=0.0095, ry=0.020, segs=18, mat=mat_frame, closed=False,
    )
    # Treble-side outer sweeping rib (with graceful modern cutaway sweep -> lower bout -> tail)
    treble_rib_ctrl = [
        (0.032, 0.0, 0.128),
        (0.102, 0.0, 0.118),
        (0.132, 0.0, 0.055),
        (0.120, 0.0, -0.008),
        (0.178, 0.0, -0.092),
        (0.165, 0.0, -0.178),
        (0.095, 0.0, -0.222),
        (0.035, 0.0, -0.218),
    ]
    create_tube_along_points(
        "SLG_TrebleHollowFrameRib", catmull_rom_open(treble_rib_ctrl, 12),
        rx=0.0095, ry=0.020, segs=18, mat=mat_frame, closed=False,
    )
    # Chrome frame attachment thumb-screws & brackets at core joints
    for jx, jz in [(-0.042, 0.190), (-0.042, -0.212), (0.042, 0.122), (0.042, -0.212)]:
        create_cylinder(f"SLG_FrameScrew_{jx:.2f}_{jz:.2f}", 0.0055, 0.012, (jx, y_front - 0.003, jz), (math.pi * 0.5, 0, 0), 14, mat=mat_chrome)

    # 3. 4 Minimalist Rotary SRT Preamp Controls (Volume / Bass / Treble / Blend) on Bass Edge of Core
    for idx, kz in enumerate([0.078, 0.048, 0.018, -0.012]):
        create_cylinder(f"SLG_Knob_{idx}", 0.0072, 0.013, (-0.040, y_front - 0.007, kz), (math.pi * 0.5, 0, 0), 20, bevel=0.0012, mat=mat_knob)
        create_cylinder(f"SLG_KnobRing_{idx}", 0.0076, 0.0015, (-0.040, y_front - 0.0135, kz), (math.pi * 0.5, 0, 0), 20, mat=mat_chrome)
    # Subtle SRT status LED dot
    create_cylinder("SLG_StatusLED", 0.0022, 0.002, (-0.040, y_front - 0.002, 0.102), (math.pi * 0.5, 0, 0), 12, mat=mat_led)

    # 4. SRT-Powered Rosewood Under-Saddle Piezo Bridge + Bone Saddle
    z_bridge = -0.105
    create_box("SLG_RosewoodBridge", (0.096, 0.009, 0.026), (0.0, y_front - 0.0045, z_bridge), bevel=0.002, mat=mat_rose)
    create_box("SLG_PiezoSaddle", (0.068, 0.005, 0.0032), (0.0, y_front - 0.0095, z_bridge + 0.002), bevel=0.0005, mat=mat_bone)

    # 5. Neck, 22 Frets, Sleek Compact 3+3 Headstock, 6 Phosphor-Bronze Strings
    add_guitar_neck_and_strings(
        "SLG", z_bridge=z_bridge, y_front=y_front, scale_length=0.634,
        num_frets=22, nut_width=0.043, heel_width=0.056, bridge_spacing=0.011,
        headstock_style="3x3", mat_neck=mat_core, mat_board=mat_rose,
        mat_fret=mat_chrome, mat_inlay=mat_bone, mat_nut=mat_bone,
        mat_tuner=mat_chrome, mat_string=mat_bronze, inlay_style="dot",
    )
    return export_glb_and_stats("slg200s.glb")


# ==============================================================================
# 5. MONUMENTAL 3D YAMAHA TUNING-FORK EMBLEM
# ==============================================================================
def build_yamaha_emblem():
    clear_scene()
    mat_metal = make_pbr_mat(
        "Yamaha_BrushedAerospaceAlum", "#D8E1E8", metallic=1.0, roughness=0.20,
        clearcoat=0.35, clearcoat_roughness=0.06,
        roughness_tex="brushed_metal_roughness.png",
    )
    mat_cobalt = make_pbr_mat(
        "Yamaha_CobaltEmissive", "#0055FF", metallic=0.1, roughness=0.15,
        emission_hex="#0055FF", emission_strength=14.0,
    )

    # 1. Precision-Beveled Outer Circular Ring (diameter 0.60m, depth 0.054m)
    # Constructed by revolving a chamfered octagonal cross-section 96 times around Y axis
    r_outer = 0.300
    r_inner = 0.254
    half_d = 0.027
    cham = 0.0055
    profile = [
        (r_inner + cham, -half_d),
        (r_outer - cham, -half_d),
        (r_outer, -half_d + cham),
        (r_outer, half_d - cham),
        (r_outer - cham, half_d),
        (r_inner + cham, half_d),
        (r_inner, half_d - cham),
        (r_inner, -half_d + cham),
    ]
    bm = bmesh.new()
    segs = 96
    rings = []
    for s in range(segs):
        ang = (s / segs) * math.tau
        ca, sa = math.cos(ang), math.sin(ang)
        ring = [bm.verts.new((r * ca, y, r * sa)) for (r, y) in profile]
        rings.append(ring)
    np_ = len(profile)
    for s in range(segs):
        sn = (s + 1) % segs
        for p in range(np_):
            pn = (p + 1) % np_
            bm.faces.new((rings[s][p], rings[sn][p], rings[sn][pn], rings[s][pn]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    m_ring = bpy.data.meshes.new("Yamaha_OuterRing")
    bm.to_mesh(m_ring); bm.free()
    o_ring = bpy.data.objects.new("Yamaha_OuterRing", m_ring)
    bpy.context.scene.collection.objects.link(o_ring)
    o_ring.data.materials.append(mat_metal)
    set_smooth_and_uv(o_ring)

    # 2. Recessed Cobalt-Blue Emissive Channel (#0055FF) along Inner Bevel Edge of Ring
    c_pts = [Vector((math.cos(a) * (r_inner + 0.001), -half_d + 0.004, math.sin(a) * (r_inner + 0.001)))
             for a in [k * math.tau / 96.0 for k in range(96)]]
    create_tube_along_points("Yamaha_CobaltChannelFront", c_pts, 0.0032, 0.0032, segs=12, mat=mat_cobalt, closed=True)
    c_pts_b = [Vector((math.cos(a) * (r_inner + 0.001), half_d - 0.004, math.sin(a) * (r_inner + 0.001)))
               for a in [k * math.tau / 96.0 for k in range(96)]]
    create_tube_along_points("Yamaha_CobaltChannelBack", c_pts_b, 0.0032, 0.0032, segs=12, mat=mat_cobalt, closed=True)

    # 3. Three Symmetrically Crossed Metallic Tuning Forks (120 deg spacing)
    for k in range(3):
        rot_y = math.radians(k * 120.0)
        y_off = (k - 1) * 0.0065
        rot_m = Matrix.Rotation(rot_y, 4, "Y")

        def add_fork_part(name, obj_mesh_fn):
            obj = obj_mesh_fn()
            obj.location.y += y_off
            obj.matrix_world = rot_m @ obj.matrix_world
            return obj

        handle_pts = [
            Vector((0.0, 0.0, -0.258)),
            Vector((0.0, 0.0, -0.150)),
            Vector((0.0, 0.0, -0.020)),
            Vector((0.0, 0.0, 0.025)),
        ]
        add_fork_part(
            f"ForkHandle_{k}",
            lambda k=k: create_tube_along_points(f"Yamaha_ForkHandle_{k}", handle_pts, 0.0115, 0.0095, segs=14, mat=mat_metal),
        )
        for side_s, sname in [(-1.0, "L"), (1.0, "R")]:
            prong_ctrl = [
                Vector((0.0, 0.0, 0.012)),
                Vector((side_s * 0.028, 0.0, 0.032)),
                Vector((side_s * 0.036, 0.0, 0.072)),
                Vector((side_s * 0.035, 0.0, 0.165)),
                Vector((side_s * 0.032, 0.0, 0.264)),
            ]
            add_fork_part(
                f"ForkProng_{k}_{sname}",
                lambda k=k, sname=sname, pc=prong_ctrl: create_tube_along_points(
                    f"Yamaha_ForkProng_{k}_{sname}", catmull_rom_open(pc, 8), 0.0105, 0.0090, segs=14, mat=mat_metal
                ),
            )
        collar_pts = [
            Vector((math.cos(a) * 0.014, math.sin(a) * 0.012, 0.008))
            for a in [m * math.tau / 24.0 for m in range(24)]
        ]
        add_fork_part(
            f"ForkCollar_{k}",
            lambda k=k, cp=collar_pts: create_tube_along_points(f"Yamaha_ForkCollar_{k}", cp, 0.0022, 0.0022, segs=8, mat=mat_cobalt, closed=True),
        )

    create_cylinder("Yamaha_CenterHub", 0.024, 0.030, (0.0, 0.0, 0.0), (math.pi * 0.5, 0, 0), 32, bevel=0.004, mat=mat_metal)
    return export_glb_and_stats("yamaha_tuning_fork_emblem.glb")


if __name__ == "__main__":
    stats = [
        build_pacifica_612viix(),
        build_revstar_rss02t(),
        build_ll16_are(),
        build_slg200s(),
        build_yamaha_emblem(),
    ]
    stats_path = os.path.join(OUT_DIR, "_glb_stats.json")
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print(f"ALL 5 GLB MODELS BUILT AND EXPORTED -> {stats_path}", flush=True)
