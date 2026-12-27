import bpy, bmesh, math, random, sys

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
start_f, end_f, out_prefix = 1, 192, "/tmp/frames/frame_"
for i, a in enumerate(argv):
    if a == "--start" and i + 1 < len(argv):
        start_f = int(argv[i + 1])
    elif a == "--end" and i + 1 < len(argv):
        end_f = int(argv[i + 1])
    elif a == "--out" and i + 1 < len(argv):
        out_prefix = argv[i + 1]

def catmull_rom(pts, steps=8, closed=False):
    n = len(pts)
    if n < 3:
        return pts
    out = []
    count = n if closed else n - 1
    for i in range(count):
        p0 = pts[(i - 1) % n] if closed else pts[max(0, i - 1)]
        p1 = pts[i % n]
        p2 = pts[(i + 1) % n]
        p3 = pts[(i + 2) % n] if closed else pts[min(n - 1, i + 2)]
        for s in range(steps):
            t = s / float(steps)
            t2, t3 = t * t, t * t * t
            c = []
            for k in range(len(p1)):
                v = 0.5 * (
                    (2 * p1[k])
                    + (-p0[k] + p2[k]) * t
                    + (2 * p0[k] - 5 * p1[k] + 4 * p2[k] - p3[k]) * t2
                    + (-p0[k] + 3 * p1[k] - 3 * p2[k] + p3[k]) * t3
                )
                c.append(v)
            out.append(tuple(c))
    if not closed:
        out.append(pts[-1])
    return out

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene

# Fast Studio Cycles CPU: 14 adaptive samples + OpenImageDenoise + Persistent Data
scene.render.engine = 'CYCLES'
scene.cycles.device = 'CPU'
scene.cycles.samples = 14
scene.cycles.use_denoising = True
scene.cycles.use_adaptive_sampling = True
scene.cycles.adaptive_threshold = 0.04
scene.cycles.max_bounces = 4
scene.cycles.diffuse_bounces = 2
scene.cycles.glossy_bounces = 2
scene.cycles.volume_bounces = 0
scene.render.use_persistent_data = True

scene.render.resolution_x = 1280
scene.render.resolution_y = 960
scene.render.resolution_percentage = 100
scene.render.fps = 24
scene.frame_start = start_f
scene.frame_end = end_f
scene.render.image_settings.file_format = 'PNG'
scene.render.filepath = out_prefix

# AgX Medium High Contrast (Drive 3D Corpus)
scene.view_settings.view_transform = 'AgX'
try:
    scene.view_settings.look = 'AgX - Medium High Contrast'
except Exception:
    pass
scene.view_settings.exposure = 0.35

# Rich Golden-Hour-to-Twilight World Sky Gradient (visible behind skyline!)
world = bpy.data.worlds.new("DuskWorldGH_V2")
scene.world = world
world.use_nodes = True
wn = world.node_tree.nodes; wl = world.node_tree.links; wn.clear()
w_out = wn.new("ShaderNodeOutputWorld")
w_bg = wn.new("ShaderNodeBackground")
w_bg.inputs["Strength"].default_value = 1.45
tc = wn.new("ShaderNodeTexCoord")
sep = wn.new("ShaderNodeSeparateXYZ")
ramp = wn.new("ShaderNodeValToRGB")
ramp.color_ramp.elements[0].position = 0.0
ramp.color_ramp.elements[0].color = (0.95, 0.42, 0.14, 1.0)  # warm amber-orange dusk horizon
e1 = ramp.color_ramp.elements.new(0.14)
e1.color = (0.62, 0.28, 0.24, 1.0)                           # rose-coral dusk band
e2 = ramp.color_ramp.elements.new(0.32)
e2.color = (0.18, 0.17, 0.30, 1.0)                           # muted lavender-indigo mid-sky
ramp.color_ramp.elements[1].position = 0.62
ramp.color_ramp.elements[1].color = (0.04, 0.07, 0.16, 1.0)  # deep twilight zenith
wl.new(tc.outputs["Generated"], sep.inputs["Vector"])
wl.new(sep.outputs["Z"], ramp.inputs["Fac"])
wl.new(ramp.outputs["Color"], w_bg.inputs["Color"])
wl.new(w_bg.outputs["Background"], w_out.inputs["Surface"])

rng = random.Random(5022)

# Architectural Concrete Shader (slightly reflective for warm dusk sky bounce)
mat_bldg = bpy.data.materials.new("CityConcreteV2")
mat_bldg.use_nodes = True
bsdf = mat_bldg.node_tree.nodes.get("Principled BSDF")
bsdf.inputs["Base Color"].default_value = (0.06, 0.07, 0.10, 1.0)
bsdf.inputs["Roughness"].default_value = 0.48
bsdf.inputs["Metallic"].default_value = 0.22

# FIXED XZ Window Grid Shader: map Object (X, Z, Y) into Brick so windows form real 2D grids on vertical facades!
mat_win = bpy.data.materials.new("CityWindowsV2")
mat_win.use_nodes = True
wn2 = mat_win.node_tree.nodes; wl2 = mat_win.node_tree.links; wn2.clear()
mo = wn2.new("ShaderNodeOutputMaterial")
em = wn2.new("ShaderNodeEmission")
tc2 = wn2.new("ShaderNodeTexCoord")
sep_w = wn2.new("ShaderNodeSeparateXYZ")
comb_w = wn2.new("ShaderNodeCombineXYZ")
wl2.new(tc2.outputs["Object"], sep_w.inputs["Vector"])
wl2.new(sep_w.outputs["X"], comb_w.inputs["X"])
wl2.new(sep_w.outputs["Z"], comb_w.inputs["Y"])  # Z -> Y so Brick rows stack vertically!
wl2.new(sep_w.outputs["Y"], comb_w.inputs["Z"])

brick = wn2.new("ShaderNodeTexBrick")
brick.offset = 0.0
brick.inputs["Scale"].default_value = 2.6
brick.inputs["Brick Width"].default_value = 0.45
brick.inputs["Row Height"].default_value = 0.28
brick.inputs["Mortar Size"].default_value = 0.09
brick.inputs["Mortar Smooth"].default_value = 0.01
brick.inputs["Color1"].default_value = (1.0, 0.58, 0.20, 1.0)
brick.inputs["Color2"].default_value = (1.0, 0.84, 0.52, 1.0)
brick.inputs["Mortar"].default_value = (0.0, 0.0, 0.0, 1.0)

# Lived-in occupancy noise mask (some apartments lit, some dark)
noise = wn2.new("ShaderNodeTexNoise")
noise.inputs["Scale"].default_value = 1.65
noise.inputs["Detail"].default_value = 1.0
nramp = wn2.new("ShaderNodeValToRGB")
nramp.color_ramp.elements[0].position = 0.42
nramp.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
nramp.color_ramp.elements[1].position = 0.56
nramp.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)

mix_mul = wn2.new("ShaderNodeMix")
mix_mul.data_type = 'RGBA'
mix_mul.blend_type = 'MULTIPLY'
mix_mul.inputs["Factor"].default_value = 1.0

wl2.new(comb_w.outputs["Vector"], brick.inputs["Vector"])
wl2.new(comb_w.outputs["Vector"], noise.inputs["Vector"])
wl2.new(noise.outputs["Fac"], nramp.inputs["Fac"])
wl2.new(brick.outputs["Color"], mix_mul.inputs["A"])
wl2.new(nramp.outputs["Color"], mix_mul.inputs["B"])
wl2.new(mix_mul.outputs["Result"], em.inputs["Color"])
em.inputs["Strength"].default_value = 7.5
wl2.new(em.outputs["Emission"], mo.inputs["Surface"])

mat_beacon = bpy.data.materials.new("RoofBeaconV2")
mat_beacon.use_nodes = True
bn2 = mat_beacon.node_tree.nodes; bl2 = mat_beacon.node_tree.links; bn2.clear()
bo2 = bn2.new("ShaderNodeOutputMaterial")
be2 = bn2.new("ShaderNodeEmission")
be2.inputs["Color"].default_value = (1.0, 0.24, 0.09, 1.0)
be2.inputs["Strength"].default_value = 16.0
bl2.new(be2.outputs["Emission"], bo2.inputs["Surface"])

# === PROCEDURAL SETBACK CITY SKYLINE (Properly scaled to show full skyline & twilight sky!) ===
city_col = bpy.data.collections.new("ProceduralCityV2")
scene.collection.children.link(city_col)

for i in range(60):
    row = i // 15
    col_idx = i % 15
    bx = (col_idx - 7.0) * 2.55 + rng.uniform(-0.6, 0.6)
    by = 16.0 + row * 5.2 + rng.uniform(-1.0, 1.0)
    # Iconic asymmetric skyline silhouette: taller clusters left & right, slightly open dusk sky behind portrait head!
    edge_boost = min(1.0, abs(bx) / 7.0) * 4.5
    bh = 2.6 + rng.uniform(1.2, 5.4) + edge_boost
    bw = rng.uniform(1.3, 2.2)
    bd = rng.uniform(1.3, 2.2)
    base_z = -4.2

    mesh = bpy.data.meshes.new(f"Tower_{i}")
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=(bw, bd, bh), verts=bm.verts)
    bmesh.ops.bevel(bm, geom=list(bm.edges), offset=0.04, segments=2, affect='EDGES')
    bm.to_mesh(mesh); bm.free()
    obj = bpy.data.objects.new(f"Tower_{i}", mesh)
    obj.location = (bx, by, base_z + bh * 0.5)
    obj.data.materials.append(mat_bldg)
    city_col.objects.link(obj)

    top_z = base_z + bh
    if rng.random() < 0.55:
        sh = rng.uniform(0.9, 2.1)
        sm = bpy.data.meshes.new(f"Setback_{i}")
        bm_s = bmesh.new()
        bmesh.ops.create_cube(bm_s, size=1.0)
        bmesh.ops.scale(bm_s, vec=(bw * 0.64, bd * 0.64, sh), verts=bm_s.verts)
        bmesh.ops.bevel(bm_s, geom=list(bm_s.edges), offset=0.03, segments=2, affect='EDGES')
        bm_s.to_mesh(sm); bm_s.free()
        so = bpy.data.objects.new(f"Setback_{i}", sm)
        so.location = (bx, by, top_z + sh * 0.5)
        so.data.materials.append(mat_bldg)
        city_col.objects.link(so)
        top_z += sh

    wmesh = bpy.data.meshes.new(f"Win_{i}")
    bm2 = bmesh.new()
    bmesh.ops.create_cube(bm2, size=1.0)
    bmesh.ops.scale(bm2, vec=(bw * 0.88, 0.04, bh * 0.86), verts=bm2.verts)
    bm2.to_mesh(wmesh); bm2.free()
    wobj = bpy.data.objects.new(f"Win_{i}", wmesh)
    wobj.location = (bx, by - bd * 0.5 - 0.015, base_z + bh * 0.5)
    wobj.data.materials.append(mat_win)
    city_col.objects.link(wobj)

    if top_z > 1.5 and rng.random() < 0.5:
        sp_h = rng.uniform(1.0, 2.2)
        sm3 = bpy.data.meshes.new(f"Spire_{i}")
        bm3 = bmesh.new()
        bmesh.ops.create_cone(bm3, cap_ends=True, segments=6, radius1=0.05, radius2=0.008, depth=sp_h)
        bm3.to_mesh(sm3); bm3.free()
        so3 = bpy.data.objects.new(f"Spire_{i}", sm3)
        so3.location = (bx, by, top_z + sp_h * 0.5)
        so3.data.materials.append(mat_bldg)
        city_col.objects.link(so3)

        bpy.ops.mesh.primitive_uv_sphere_add(segments=8, ring_count=6, radius=0.075, location=(bx, by, top_z + sp_h))
        bcn = bpy.context.active_object
        bcn.data.materials.append(mat_beacon)

# === 3D CHIAROSCURO LIGHTING ===
def add_area_light(name, loc, rot_deg, energy, color, size):
    ld = bpy.data.lights.new(name, type='AREA')
    ld.energy = energy; ld.color = color; ld.size = size
    lo = bpy.data.objects.new(name, ld)
    lo.location = loc
    lo.rotation_euler = tuple(math.radians(a) for a in rot_deg)
    scene.collection.objects.link(lo)
    return lo

add_area_light("WarmKey", (-4.5, -4.0, 3.4), (62, 0, -42), 340, (1.0, 0.74, 0.46), 3.0)
add_area_light("CoolFill", (5.0, -3.0, 2.4), (70, 0, 48), 95, (0.56, 0.76, 1.0), 4.5)
add_area_light("RimLight", (1.2, 4.5, 4.0), (115, 0, 165), 420, (1.0, 0.54, 0.22), 2.8)

# === BLENDER 5.0.1 GREASE PENCIL v3 (SMOOTH CATMULL-ROM CURVES + 65 FINE HAIR STRANDS) ===
gp_data = bpy.data.grease_pencils.new("CharcoalPortraitGP3_V2")
gp_obj = bpy.data.objects.new("CharcoalPortraitGP3_V2", gp_data)
scene.collection.objects.link(gp_obj)

def make_gp_mat(name, stroke_rgba, fill_rgba=None, show_stroke=True):
    mat = bpy.data.materials.new(name)
    bpy.data.materials.create_gpencil_data(mat)
    st = mat.grease_pencil
    st.show_stroke = show_stroke
    st.color = stroke_rgba
    if fill_rgba is not None:
        st.show_fill = True
        st.fill_color = fill_rgba
    else:
        st.show_fill = False
    gp_data.materials.append(mat)
    return len(gp_data.materials) - 1

idx_ink = make_gp_mat("GP_CharcoalInk", (0.032, 0.025, 0.022, 1.0))
idx_paper_fill = make_gp_mat("GP_CreamSilhouette", (0.04, 0.032, 0.028, 0.0), (0.94, 0.89, 0.81, 0.98), show_stroke=False)
idx_hair_dark = make_gp_mat("GP_HairDark", (0.045, 0.036, 0.030, 0.92))
idx_hair_mid = make_gp_mat("GP_HairMid", (0.11, 0.085, 0.068, 0.82))
idx_hair_warm = make_gp_mat("GP_HairWarm", (0.24, 0.14, 0.08, 0.78))
idx_poppy = make_gp_mat("GP_PoppyVermilion", (0.15, 0.05, 0.025, 0.90), (0.96, 0.34, 0.12, 0.88))
idx_poppy_center = make_gp_mat("GP_PoppyCenter", (0.04, 0.03, 0.02, 1.0), (0.06, 0.04, 0.03, 1.0))

def write_gp_frame(layer, frame_num, strokes_spec):
    frame = layer.frames.new(frame_num)
    drawing = frame.drawing
    sizes = [len(s["pts"]) for s in strokes_spec]
    drawing.add_strokes(sizes)
    attrs = drawing.attributes
    if "radius" not in attrs:
        attrs.new("radius", 'FLOAT', 'POINT')
    if "opacity" not in attrs:
        attrs.new("opacity", 'FLOAT', 'POINT')
    if "material_index" not in attrs:
        attrs.new("material_index", 'INT', 'CURVE')
    if "cyclic" not in attrs:
        attrs.new("cyclic", 'BOOLEAN', 'CURVE')

    pos_attr = attrs["position"]
    rad_attr = attrs["radius"]
    op_attr = attrs["opacity"]
    mat_attr = attrs["material_index"]
    cyc_attr = attrs["cyclic"]

    p_cursor = 0
    for s_idx, spec in enumerate(strokes_spec):
        pts = spec["pts"]
        r_base = spec.get("radius", 0.012)
        op_val = spec.get("opacity", 0.95)
        taper = spec.get("taper", True)
        mat_attr.data[s_idx].value = spec.get("mat", 0)
        cyc_attr.data[s_idx].value = spec.get("cyclic", False)
        n = len(pts)
        for j, (x, y, z) in enumerate(pts):
            u = j / max(1, n - 1)
            tap = (math.sin(math.pi * max(0.04, min(0.96, u))) ** 0.45) if taper else 1.0
            pos_attr.data[p_cursor].vector = (x, y, z)
            rad_attr.data[p_cursor].value = r_base * tap
            op_attr.data[p_cursor].value = op_val
            p_cursor += 1

def p2d(px, py, depth_y=0.0):
    return ((px - 640.0) / 250.0, depth_y, (480.0 - py) / 250.0 + 0.55)

# Layer 1: Silky Catmull-Rom Cream Paper Silhouette Backing (no stroke border—clean organic form!)
layer_base = gp_data.layers.new("PortraitBase")
layer_base.use_lights = True
sil_ctrl = [
    (590, 315), (566, 360), (562, 396), (566, 415), (544, 464), (567, 477),
    (564, 492), (574, 498), (567, 507), (574, 535), (588, 554), (608, 608),
    (612, 654), (540, 708), (445, 765), (390, 960), (930, 960), (885, 775),
    (790, 700), (728, 646), (748, 560), (788, 465), (792, 345), (735, 260), (645, 262)
]
sil_smooth = [p2d(x, y, 0.05) for x, y in catmull_rom(sil_ctrl, steps=6, closed=True)]
write_gp_frame(layer_base, 1, [{"pts": sil_smooth, "radius": 0.008, "mat": idx_paper_fill, "cyclic": True, "taper": False}])

# Layer 2: Smooth Subdivided Charcoal Linework + 65 Fine Billowing Hair Strands (Behind Ear/Temple!)
layer_anim = gp_data.layers.new("AnimatedCharcoal")
layer_anim.use_lights = True

face_ctrl = [
    (592, 316), (572, 355), (563, 392), (567, 414), (553, 444), (544, 464), (554, 474),
    (567, 477), (564, 492), (574, 498), (567, 506), (576, 518), (573, 535), (588, 554),
    (628, 560), (674, 538), (694, 490)
]
face_smooth = [p2d(x, y, -0.02) for x, y in catmull_rom(face_ctrl, steps=5)]
brow_smooth = [p2d(x, y, -0.02) for x, y in catmull_rom([(574, 398), (596, 390), (620, 394), (636, 401)], steps=5)]
eye_open_top = [p2d(x, y, -0.02) for x, y in catmull_rom([(582, 421), (596, 415), (612, 417), (622, 423)], steps=5)]
eye_closed = [p2d(x, y, -0.02) for x, y in catmull_rom([(581, 423), (596, 427), (612, 426), (622, 423)], steps=5)]
mouth_smooth = [p2d(x, y, -0.02) for x, y in catmull_rom([(571, 498), (586, 499), (598, 495)], steps=4)]
neck_l = [p2d(x, y, -0.02) for x, y in catmull_rom([(604, 558), (612, 608), (612, 654)], steps=5)]
sh_l = [p2d(x, y, -0.02) for x, y in catmull_rom([(612, 654), (550, 702), (455, 760), (402, 850), (382, 960)], steps=6)]
sh_r = [p2d(x, y, -0.02) for x, y in catmull_rom([(728, 646), (792, 704), (874, 772), (918, 870), (940, 960)], steps=6)]
collar_1 = [p2d(x, y, -0.02) for x, y in catmull_rom([(605, 656), (648, 694), (705, 688), (736, 650)], steps=5)]
collar_2 = [p2d(x, y, -0.02) for x, y in catmull_rom([(598, 668), (648, 708), (708, 701), (744, 662)], steps=5)]
crown_outline = [p2d(x, y, -0.02) for x, y in catmull_rom([(592, 316), (632, 268), (700, 254), (762, 278), (795, 345), (812, 455)], steps=6)]

for fnum in range(1, 193, 3):  # 64 hand-drawn frames at 8fps
    t = (fnum - 1) / 191.0
    wind = 0.2 + 0.8 * (0.5 - 0.5 * math.cos(t * math.pi * 1.35))
    is_blink = (72 <= fnum <= 81) or (150 <= fnum <= 156)

    strokes = [
        {"pts": face_smooth, "radius": 0.012, "mat": idx_ink},
        {"pts": brow_smooth, "radius": 0.011, "mat": idx_ink},
        {"pts": mouth_smooth, "radius": 0.008, "mat": idx_ink},
        {"pts": neck_l, "radius": 0.010, "mat": idx_ink},
        {"pts": sh_l, "radius": 0.014, "mat": idx_ink},
        {"pts": sh_r, "radius": 0.014, "mat": idx_ink},
        {"pts": collar_1, "radius": 0.010, "mat": idx_ink},
        {"pts": collar_2, "radius": 0.008, "mat": idx_ink},
        {"pts": crown_outline, "radius": 0.012, "mat": idx_ink},
    ]
    if is_blink:
        strokes.append({"pts": eye_closed, "radius": 0.011, "mat": idx_ink})
    else:
        strokes.append({"pts": eye_open_top, "radius": 0.010, "mat": idx_ink})
        # Smooth pupil dot
        p_pts = [p2d(592 + math.cos(a) * 5.5, 422 + math.sin(a) * 4.5, -0.025) for a in [k * math.tau / 10 for k in range(11)]]
        strokes.append({"pts": p_pts, "radius": 0.010, "mat": idx_ink, "cyclic": True, "taper": False})

    # 65 fine organic charcoal hair strands sweeping gracefully BEHIND temple/ear!
    for i in range(65):
        f = i / 64.0
        # Start along crown from temple (648, 308) arching back to nape (775, 340) — leaves cheek & profile 100% clean!
        sx = 636 + f * 142
        sy = 316 - math.sin(f * math.pi) * 56 + (f * f) * 26
        dy_strand = -0.015 + f * 0.14
        phase = f * 3.1 + (i % 7) * 0.25
        sway1 = math.sin(t * math.tau * 1.1 + phase) * (8.0 + 16.0 * wind)
        sway2 = math.sin(t * math.tau * 1.1 + phase - 0.8) * (20.0 + 36.0 * wind)
        lift = wind * (12.0 + 28.0 * f)
        ctrl = [
            (sx, sy),
            (sx + 26 + f * 22 + sway1 * 0.35, sy + 95 + f * 20 - lift * 0.2),
            (sx + 56 + f * 48 + sway1, sy + 215 + f * 28 - lift * 0.6),
            (sx + 88 + f * 78 + sway2, sy + 340 + f * 42 - lift),
        ]
        smooth_h = [p2d(x, y, dy_strand + (k / 24.0) * 0.08) for k, (x, y) in enumerate(catmull_rom(ctrl, steps=6))]
        if t > 0.55 and i % 4 == 0:
            m_idx = idx_hair_warm
        elif i % 3 == 0:
            m_idx = idx_hair_mid
        else:
            m_idx = idx_hair_dark
        r_strand = 0.0055 + (i % 4) * 0.0014
        strokes.append({"pts": smooth_h, "radius": r_strand, "mat": m_idx, "opacity": 0.82})

    write_gp_frame(layer_anim, fnum, strokes)

# Layer 3: Foreground 2.5D Botanical Poppies (Framed cleanly on lower-left and lower-right!)
layer_poppies = gp_data.layers.new("ForegroundPoppies")
layer_poppies.use_lights = True
floral_strokes = []
poppy_specs = [
    (1010, 680, 1.15, -1.2), (1120, 610, 1.30, -1.45), (920, 745, 0.90, -1.05),
    (210, 690, 1.20, -1.25), (105, 605, 1.05, -1.50), (310, 755, 0.88, -1.08),
]
for fx, fy, sc, depth in poppy_specs:
    stem = [p2d(x, y, depth) for x, y in catmull_rom([(fx - 8, fy + 320 * sc), (fx + 14, fy + 150 * sc), (fx, fy)], steps=6)]
    floral_strokes.append({"pts": stem, "radius": 0.011 * sc, "mat": idx_ink})
    for p in range(5):
        ang = (p / 5.0) * math.tau + 0.3
        r_p = 46 * sc
        ppts = []
        for k in range(11):
            u = (k / 10.0) * math.pi
            rl = math.sin(u) * r_p
            sp = (k / 10.0 - 0.5) * 0.92
            ppts.append(p2d(fx + math.cos(ang + sp) * rl, fy + math.sin(ang + sp) * rl, depth - 0.02))
        floral_strokes.append({"pts": ppts, "radius": 0.009 * sc, "mat": idx_poppy, "cyclic": True})
    c_pts = [p2d(fx + math.cos(a) * 10 * sc, fy + math.sin(a) * 10 * sc, depth - 0.04) for a in [k * math.tau / 10 for k in range(11)]]
    floral_strokes.append({"pts": c_pts, "radius": 0.008 * sc, "mat": idx_poppy_center, "cyclic": True, "taper": False})

write_gp_frame(layer_poppies, 1, floral_strokes)

# Subtle 8fps GP3 Charcoal Boil
try:
    mod_noise = gp_obj.modifiers.new("CharcoalBoil", 'GREASE_PENCIL_NOISE')
    mod_noise.factor = 0.018
    mod_noise.factor_thickness = 0.16
    mod_noise.use_random = True
    mod_noise.step = 3
except Exception as e:
    print(f"[WARN] GP_NOISE note: {e}", flush=True)

# === FOREGROUND 3D EMISSIVE BOKEH ORBS (Out of focus at Y = -3.6 to -4.8m for lush warm optical bokeh!) ===
bokeh_mats = []
for col in [(1.0, 0.48, 0.14, 1.0), (0.98, 0.24, 0.10, 1.0), (1.0, 0.76, 0.30, 1.0)]:
    m = bpy.data.materials.new("BokehOrbV2")
    m.use_nodes = True
    mn = m.node_tree.nodes; ml = m.node_tree.links; mn.clear()
    mo = mn.new("ShaderNodeOutputMaterial")
    em = mn.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = col
    em.inputs["Strength"].default_value = 6.5
    ml.new(em.outputs["Emission"], mo.inputs["Surface"])
    bokeh_mats.append(m)

for i in range(28):
    bx = rng.uniform(-3.6, 3.6)
    if abs(bx) < 0.9:
        bx += 1.4 if bx >= 0 else -1.4
    bz = rng.uniform(-0.8, 2.8)
    by = rng.uniform(-4.8, -3.1)
    bpy.ops.mesh.primitive_uv_sphere_add(segments=12, ring_count=8, radius=rng.uniform(0.035, 0.08), location=(bx, by, bz))
    orb = bpy.context.active_object
    orb.data.materials.append(bokeh_mats[i % len(bokeh_mats)])
    orb.keyframe_insert(data_path="location", frame=1)
    orb.location.z += rng.uniform(0.45, 0.95)
    orb.location.x += rng.uniform(-0.35, 0.35)
    orb.keyframe_insert(data_path="location", frame=192)

# === CINEMATIC 42mm MEDIUM-WIDE CAMERA (Full Portrait + Poppies + Dusk City Skyline + Twilight Sky!) ===
cam_data = bpy.data.cameras.new("CinemaCamV2")
cam_data.lens = 42.0
cam_data.dof.use_dof = True
cam_data.dof.focus_distance = 7.8
cam_data.dof.aperture_fstop = 1.6
cam_obj = bpy.data.objects.new("CinemaCamV2", cam_data)
scene.collection.objects.link(cam_obj)
scene.camera = cam_obj

cam_obj.location = (-0.55, -7.8, 0.55)
cam_obj.rotation_euler = (math.radians(89.2), 0.0, math.radians(-3.8))
cam_obj.keyframe_insert(data_path="location", frame=1)
cam_obj.keyframe_insert(data_path="rotation_euler", frame=1)
cam_data.dof.keyframe_insert(data_path="focus_distance", frame=1)

cam_obj.location = (0.48, -6.7, 0.68)
cam_obj.rotation_euler = (math.radians(90.0), 0.0, math.radians(3.4))
cam_data.dof.focus_distance = 6.7
cam_obj.keyframe_insert(data_path="location", frame=192)
cam_obj.keyframe_insert(data_path="rotation_euler", frame=192)
cam_data.dof.keyframe_insert(data_path="focus_distance", frame=192)

print(f"[BLENDER GH V2 SHARD] Rendering frames {start_f}..{end_f} -> {out_prefix}", flush=True)
bpy.ops.render.render(animation=True)
print(f"[BLENDER GH V2 SHARD] Done frames {start_f}..{end_f}!", flush=True)
