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

# Fast Studio Cycles CPU: 16 adaptive samples + OpenImageDenoise + Persistent Data
scene.render.engine = 'CYCLES'
scene.cycles.device = 'CPU'
scene.cycles.samples = 16
scene.cycles.use_denoising = True
scene.cycles.use_adaptive_sampling = True
scene.cycles.adaptive_threshold = 0.035
scene.cycles.max_bounces = 4
scene.cycles.diffuse_bounces = 2
scene.cycles.glossy_bounces = 2
scene.cycles.transparent_max_bounces = 8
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
scene.view_settings.exposure = 0.12

# === TRUE GOLDEN-HOUR-TO-TWILIGHT SKY GRADIENT ===
world = bpy.data.worlds.new("DuskWorldGH_V3")
scene.world = world
world.use_nodes = True
wn = world.node_tree.nodes; wl = world.node_tree.links; wn.clear()
w_out = wn.new("ShaderNodeOutputWorld")
w_bg = wn.new("ShaderNodeBackground")
w_bg.inputs["Strength"].default_value = 0.95
tc = wn.new("ShaderNodeTexCoord")
sep = wn.new("ShaderNodeSeparateXYZ")
map_r = wn.new("ShaderNodeMapRange")
map_r.clamp = True
map_r.inputs["From Min"].default_value = -0.04
map_r.inputs["From Max"].default_value = 0.36
map_r.inputs["To Min"].default_value = 0.0
map_r.inputs["To Max"].default_value = 1.0

ramp = wn.new("ShaderNodeValToRGB")
ramp.color_ramp.elements[0].position = 0.00
ramp.color_ramp.elements[0].color = (0.04, 0.05, 0.10, 1.0)
e1 = ramp.color_ramp.elements.new(0.14)
e1.color = (0.78, 0.30, 0.11, 1.0)
e2 = ramp.color_ramp.elements.new(0.32)
e2.color = (0.48, 0.21, 0.24, 1.0)
e3 = ramp.color_ramp.elements.new(0.56)
e3.color = (0.14, 0.14, 0.28, 1.0)
ramp.color_ramp.elements[1].position = 0.88
ramp.color_ramp.elements[1].color = (0.025, 0.04, 0.11, 1.0)

wl.new(tc.outputs["Generated"], sep.inputs["Vector"])
wl.new(sep.outputs["Z"], map_r.inputs["Value"])
wl.new(map_r.outputs["Result"], ramp.inputs["Fac"])
wl.new(ramp.outputs["Color"], w_bg.inputs["Color"])
wl.new(w_bg.outputs["Background"], w_out.inputs["Surface"])

rng = random.Random(5033)

mat_bldg = bpy.data.materials.new("CityConcreteV3")
mat_bldg.use_nodes = True
bsdf = mat_bldg.node_tree.nodes.get("Principled BSDF")
bsdf.inputs["Base Color"].default_value = (0.045, 0.050, 0.075, 1.0)
bsdf.inputs["Roughness"].default_value = 0.44
bsdf.inputs["Metallic"].default_value = 0.25

# === DISCRETE PER-WINDOW LIGHT SHADER (ZERO COW-SPOTS, WARM MUTED AMBER, DARK GLASS UNLIT CELLS) ===
mat_win = bpy.data.materials.new("CityWindowsV3")
mat_win.use_nodes = True
wn2 = mat_win.node_tree.nodes; wl2 = mat_win.node_tree.links; wn2.clear()
mo = wn2.new("ShaderNodeOutputMaterial")
mix_sh = wn2.new("ShaderNodeMixShader")
dark_glass = wn2.new("ShaderNodeBsdfPrincipled")
dark_glass.inputs["Base Color"].default_value = (0.025, 0.032, 0.055, 1.0)
dark_glass.inputs["Roughness"].default_value = 0.16
dark_glass.inputs["Metallic"].default_value = 0.40

em = wn2.new("ShaderNodeEmission")
em.inputs["Strength"].default_value = 1.95

tc2 = wn2.new("ShaderNodeTexCoord")
sep_w = wn2.new("ShaderNodeSeparateXYZ")
comb_w = wn2.new("ShaderNodeCombineXYZ")
wl2.new(tc2.outputs["Object"], sep_w.inputs["Vector"])
wl2.new(sep_w.outputs["X"], comb_w.inputs["X"])
wl2.new(sep_w.outputs["Z"], comb_w.inputs["Y"])
wl2.new(sep_w.outputs["Y"], comb_w.inputs["Z"])

brick = wn2.new("ShaderNodeTexBrick")
brick.offset = 0.0
brick.inputs["Scale"].default_value = 2.8
brick.inputs["Brick Width"].default_value = 0.42
brick.inputs["Row Height"].default_value = 0.26
brick.inputs["Mortar Size"].default_value = 0.08
brick.inputs["Mortar Smooth"].default_value = 0.01
brick.inputs["Color1"].default_value = (1.0, 0.56, 0.20, 1.0)
brick.inputs["Color2"].default_value = (1.0, 0.78, 0.46, 1.0)
brick.inputs["Mortar"].default_value = (0.0, 0.0, 0.0, 1.0)

mapping_v = wn2.new("ShaderNodeMapping")
mapping_v.inputs["Scale"].default_value = (6.67, 10.77, 1.0)
vor = wn2.new("ShaderNodeTexVoronoi")
vor.feature = 'F1'
vor.inputs["Scale"].default_value = 1.0
vor.inputs["Randomness"].default_value = 0.0
sep_c = wn2.new("ShaderNodeSeparateColor")
vramp = wn2.new("ShaderNodeValToRGB")
vramp.color_ramp.interpolation = 'CONSTANT'
vramp.color_ramp.elements[0].position = 0.0
vramp.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
vramp.color_ramp.elements[1].position = 0.72
vramp.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)

inv_mortar = wn2.new("ShaderNodeMath")
inv_mortar.operation = 'SUBTRACT'
inv_mortar.inputs[0].default_value = 1.0
mul_lit = wn2.new("ShaderNodeMath")
mul_lit.operation = 'MULTIPLY'

wl2.new(comb_w.outputs["Vector"], brick.inputs["Vector"])
wl2.new(comb_w.outputs["Vector"], mapping_v.inputs["Vector"])
wl2.new(mapping_v.outputs["Vector"], vor.inputs["Vector"])
wl2.new(vor.outputs["Color"], sep_c.inputs["Color"])
wl2.new(sep_c.outputs["Red"], vramp.inputs["Fac"])
wl2.new(brick.outputs["Fac"], inv_mortar.inputs[1])
wl2.new(inv_mortar.outputs["Value"], mul_lit.inputs[0])
wl2.new(vramp.outputs["Color"], mul_lit.inputs[1])

wl2.new(brick.outputs["Color"], em.inputs["Color"])
wl2.new(mul_lit.outputs["Value"], mix_sh.inputs["Fac"])
wl2.new(dark_glass.outputs["BSDF"], mix_sh.inputs[1])
wl2.new(em.outputs["Emission"], mix_sh.inputs[2])
wl2.new(mix_sh.outputs["Shader"], mo.inputs["Surface"])

mat_beacon = bpy.data.materials.new("RoofBeaconV3")
mat_beacon.use_nodes = True
bn2 = mat_beacon.node_tree.nodes; bl2 = mat_beacon.node_tree.links; bn2.clear()
bo2 = bn2.new("ShaderNodeOutputMaterial")
be2 = bn2.new("ShaderNodeEmission")
be2.inputs["Color"].default_value = (1.0, 0.22, 0.08, 1.0)
be2.inputs["Strength"].default_value = 8.0
bl2.new(be2.outputs["Emission"], bo2.inputs["Surface"])

# === GROUNDED CITY FLOOR + FOREGROUND ROOFTOP PARAPET ===
mat_ground = bpy.data.materials.new("TwilightGroundV3")
mat_ground.use_nodes = True
gbsdf = mat_ground.node_tree.nodes.get("Principled BSDF")
gbsdf.inputs["Base Color"].default_value = (0.025, 0.030, 0.048, 1.0)
gbsdf.inputs["Roughness"].default_value = 0.65

bpy.ops.mesh.primitive_plane_add(size=120.0, location=(0.0, 22.0, -4.2))
ground = bpy.context.active_object
ground.data.materials.append(mat_ground)

mat_parapet = bpy.data.materials.new("ParapetStoneV3")
mat_parapet.use_nodes = True
pbsdf = mat_parapet.node_tree.nodes.get("Principled BSDF")
pbsdf.inputs["Base Color"].default_value = (0.055, 0.048, 0.052, 1.0)
pbsdf.inputs["Roughness"].default_value = 0.72
bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 3.2, -2.55))
parapet = bpy.context.active_object
parapet.scale = (16.0, 0.6, 2.2)
parapet.data.materials.append(mat_parapet)

# === PROCEDURAL SETBACK CITY SKYLINE ===
city_col = bpy.data.collections.new("ProceduralCityV3")
scene.collection.children.link(city_col)

for i in range(60):
    row = i // 15
    col_idx = i % 15
    bx = (col_idx - 7.0) * 2.55 + rng.uniform(-0.55, 0.55)
    by = 16.5 + row * 5.2 + rng.uniform(-1.0, 1.0)
    edge_boost = min(1.0, abs(bx) / 6.5) * 4.8
    bh = 2.4 + rng.uniform(1.0, 4.6) + edge_boost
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
    if rng.random() < 0.58:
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

    if top_z > 1.2 and rng.random() < 0.5:
        sp_h = rng.uniform(1.0, 2.2)
        sm3 = bpy.data.meshes.new(f"Spire_{i}")
        bm3 = bmesh.new()
        bmesh.ops.create_cone(bm3, cap_ends=True, segments=6, radius1=0.045, radius2=0.008, depth=sp_h)
        bm3.to_mesh(sm3); bm3.free()
        so3 = bpy.data.objects.new(f"Spire_{i}", sm3)
        so3.location = (bx, by, top_z + sp_h * 0.5)
        so3.data.materials.append(mat_bldg)
        city_col.objects.link(so3)

        bpy.ops.mesh.primitive_uv_sphere_add(segments=8, ring_count=6, radius=0.065, location=(bx, by, top_z + sp_h))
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

add_area_light("WarmKey", (-4.5, -4.2, 3.2), (64, 0, -42), 290, (1.0, 0.72, 0.44), 3.2)
add_area_light("CoolFill", (5.2, -3.2, 2.4), (70, 0, 48), 85, (0.50, 0.72, 1.0), 4.5)
add_area_light("RimLight", (1.2, 4.2, 3.8), (115, 0, 165), 360, (1.0, 0.48, 0.18), 2.8)

# === BLENDER 5.0.1 GREASE PENCIL v3 ===
gp_data = bpy.data.grease_pencils.new("CharcoalPortraitGP3_V3")
gp_obj = bpy.data.objects.new("CharcoalPortraitGP3_V3", gp_data)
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

idx_ink = make_gp_mat("GP_CharcoalInk", (0.025, 0.020, 0.018, 1.0))
idx_skin_fill = make_gp_mat("GP_CreamSkinOpaque", (0.0, 0.0, 0.0, 0.0), (0.94, 0.87, 0.77, 1.0), show_stroke=False)
idx_sweater_fill = make_gp_mat("GP_SweaterCharcoal", (0.025, 0.020, 0.018, 1.0), (0.14, 0.125, 0.135, 1.0), show_stroke=True)
idx_hair_mass = make_gp_mat("GP_HairCrownMass", (0.03, 0.022, 0.018, 0.0), (0.065, 0.050, 0.044, 1.0), show_stroke=False)
idx_hair_dark = make_gp_mat("GP_HairDark", (0.035, 0.026, 0.022, 0.96))
idx_hair_mid = make_gp_mat("GP_HairMid", (0.10, 0.072, 0.055, 0.88))
idx_hair_warm = make_gp_mat("GP_HairWarm", (0.34, 0.17, 0.08, 0.85))
idx_poppy_outer = make_gp_mat("GP_PoppyVermilion", (0.12, 0.035, 0.02, 0.95), (0.90, 0.25, 0.08, 0.96))
idx_poppy_inner = make_gp_mat("GP_PoppyTangerine", (0.14, 0.045, 0.02, 0.90), (0.98, 0.42, 0.13, 0.94))
idx_poppy_center = make_gp_mat("GP_PoppyCenter", (0.03, 0.02, 0.015, 1.0), (0.05, 0.035, 0.025, 1.0))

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
        op_val = spec.get("opacity", 1.0)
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

layer_base = gp_data.layers.new("PortraitBase")
layer_base.use_lights = True

skin_ctrl = [
    (592, 322), (568, 362), (563, 396), (567, 415), (546, 462), (568, 476),
    (565, 491), (575, 497), (568, 506), (575, 534), (590, 552), (612, 598),
    (616, 650), (656, 692), (710, 686), (734, 642), (748, 558), (784, 465),
    (788, 348), (734, 266), (644, 268)
]
skin_smooth = [p2d(x, y, 0.05) for x, y in catmull_rom(skin_ctrl, steps=6, closed=True)]

sweater_ctrl = [
    (614, 646), (546, 698), (442, 760), (378, 865), (345, 1180),
    (965, 1180), (930, 860), (870, 762), (790, 694), (732, 642),
    (706, 686), (656, 692)
]
sweater_smooth = [p2d(x, y, 0.02) for x, y in catmull_rom(sweater_ctrl, steps=6, closed=True)]

hair_mass_ctrl = [
    (586, 336), (602, 294), (642, 264), (702, 256), (758, 276), (794, 336),
    (808, 424), (798, 518), (756, 568), (718, 528), (694, 462), (674, 392),
    (646, 346), (610, 334)
]
hair_mass_smooth = [p2d(x, y, 0.01) for x, y in catmull_rom(hair_mass_ctrl, steps=6, closed=True)]

write_gp_frame(layer_base, 1, [
    {"pts": skin_smooth, "radius": 0.008, "mat": idx_skin_fill, "cyclic": True, "taper": False, "opacity": 1.0},
    {"pts": sweater_smooth, "radius": 0.014, "mat": idx_sweater_fill, "cyclic": True, "taper": False, "opacity": 1.0},
    {"pts": hair_mass_smooth, "radius": 0.008, "mat": idx_hair_mass, "cyclic": True, "taper": False, "opacity": 1.0},
])

layer_anim = gp_data.layers.new("AnimatedCharcoal")
layer_anim.use_lights = True

face_ctrl = [
    (592, 322), (572, 358), (563, 394), (567, 415), (554, 444), (546, 462), (555, 472),
    (568, 476), (565, 491), (575, 497), (568, 506), (576, 518), (574, 534), (590, 552),
    (630, 558), (674, 536), (694, 488)
]
face_smooth = [p2d(x, y, -0.02) for x, y in catmull_rom(face_ctrl, steps=5)]
brow_smooth = [p2d(x, y, -0.02) for x, y in catmull_rom([(575, 400), (596, 392), (620, 396), (636, 403)], steps=5)]
eye_open_top = [p2d(x, y, -0.02) for x, y in catmull_rom([(583, 422), (597, 416), (612, 418), (622, 424)], steps=5)]
eye_closed = [p2d(x, y, -0.02) for x, y in catmull_rom([(582, 424), (597, 428), (612, 427), (622, 424)], steps=5)]
mouth_smooth = [p2d(x, y, -0.02) for x, y in catmull_rom([(572, 497), (586, 498), (598, 494)], steps=4)]
neck_l = [p2d(x, y, -0.02) for x, y in catmull_rom([(606, 556), (614, 602), (614, 646)], steps=5)]
collar_1 = [p2d(x, y, -0.025) for x, y in catmull_rom([(606, 650), (654, 694), (710, 688), (738, 646)], steps=5)]
collar_2 = [p2d(x, y, -0.025) for x, y in catmull_rom([(598, 664), (654, 710), (714, 703), (746, 658)], steps=5)]
hairline_front = [p2d(x, y, -0.02) for x, y in catmull_rom([(586, 336), (614, 334), (648, 352), (674, 396), (692, 456)], steps=5)]

for fnum in range(1, 193, 3):
    t = (fnum - 1) / 191.0
    wind = 0.22 + 0.78 * (0.5 - 0.5 * math.cos(t * math.pi * 1.35))
    is_blink = (72 <= fnum <= 81) or (150 <= fnum <= 156)

    strokes = [
        {"pts": face_smooth, "radius": 0.012, "mat": idx_ink, "opacity": 1.0},
        {"pts": brow_smooth, "radius": 0.011, "mat": idx_ink, "opacity": 1.0},
        {"pts": mouth_smooth, "radius": 0.008, "mat": idx_ink, "opacity": 1.0},
        {"pts": neck_l, "radius": 0.010, "mat": idx_ink, "opacity": 1.0},
        {"pts": collar_1, "radius": 0.010, "mat": idx_ink, "opacity": 1.0},
        {"pts": collar_2, "radius": 0.008, "mat": idx_ink, "opacity": 1.0},
        {"pts": hairline_front, "radius": 0.011, "mat": idx_hair_dark, "opacity": 0.95},
    ]
    if is_blink:
        strokes.append({"pts": eye_closed, "radius": 0.011, "mat": idx_ink, "opacity": 1.0})
    else:
        strokes.append({"pts": eye_open_top, "radius": 0.010, "mat": idx_ink, "opacity": 1.0})
        p_pts = [p2d(593 + math.cos(a) * 5.2, 423 + math.sin(a) * 4.4, -0.025) for a in [k * math.tau / 10 for k in range(11)]]
        strokes.append({"pts": p_pts, "radius": 0.010, "mat": idx_ink, "cyclic": True, "taper": False, "opacity": 1.0})

    for i in range(75):
        f = i / 74.0
        sx = 602 + f * 182
        sy = 330 - math.sin(f * math.pi) * 68 + (f * f) * 18
        dy_strand = -0.02 + f * 0.10
        phase = f * 3.4 + (i % 7) * 0.28
        sway1 = math.sin(t * math.tau * 1.1 + phase) * (9.0 + 18.0 * wind)
        sway2 = math.sin(t * math.tau * 1.1 + phase - 0.8) * (22.0 + 40.0 * wind)
        lift = wind * (14.0 + 32.0 * f)
        ctrl = [
            (sx, sy),
            (sx + 32 + f * 26 + sway1 * 0.35, sy + 92 + f * 22 - lift * 0.2),
            (sx + 68 + f * 52 + sway1, sy + 210 + f * 30 - lift * 0.6),
            (sx + 106 + f * 84 + sway2, sy + 335 + f * 44 - lift),
        ]
        smooth_h = [p2d(x, y, dy_strand + (k / 24.0) * 0.08) for k, (x, y) in enumerate(catmull_rom(ctrl, steps=6))]
        if i % 5 == 0:
            m_idx = idx_hair_warm
        elif i % 3 == 0:
            m_idx = idx_hair_mid
        else:
            m_idx = idx_hair_dark
        r_strand = 0.0055 + (i % 4) * 0.0015
        strokes.append({"pts": smooth_h, "radius": r_strand, "mat": m_idx, "opacity": 0.90})

    write_gp_frame(layer_anim, fnum, strokes)

layer_poppies = gp_data.layers.new("ForegroundPoppies")
layer_poppies.use_lights = True
poppy_specs = [
    (1025, 695, 1.25, -1.20), (1145, 620, 1.38, -1.48), (930, 765, 0.95, -1.05),
    (200, 705, 1.28, -1.25), (95, 615, 1.15, -1.52), (305, 775, 0.92, -1.08),
]
for fnum in range(1, 193, 6):
    t = (fnum - 1) / 191.0
    floral_strokes = []
    for idx_p, (fx, fy, sc, depth) in enumerate(poppy_specs):
        sway = math.sin(t * math.tau * 1.0 + idx_p * 1.1) * 14.0 * sc
        hx, hy = fx + sway, fy + abs(sway) * 0.15
        stem = [p2d(x, y, depth) for x, y in catmull_rom([(fx - 6, fy + 380 * sc), (fx + 10 + sway * 0.45, fy + 180 * sc), (hx, hy)], steps=6)]
        floral_strokes.append({"pts": stem, "radius": 0.011 * sc, "mat": idx_ink, "opacity": 0.95})
        for p in range(5):
            ang = (p / 5.0) * math.tau + 0.25 + idx_p * 0.4
            r_p = 54 * sc
            ppts = []
            for k in range(13):
                u = (k / 12.0) * math.pi
                rl = (math.sin(u) ** 0.72) * r_p
                sp = (k / 12.0 - 0.5) * 1.38
                ppts.append(p2d(hx + math.cos(ang + sp) * rl, hy + math.sin(ang + sp) * rl, depth - 0.02))
            mat_p = idx_poppy_outer if p % 2 == 0 else idx_poppy_inner
            floral_strokes.append({"pts": ppts, "radius": 0.008 * sc, "mat": mat_p, "cyclic": True, "opacity": 0.96})
        c_pts = [p2d(hx + math.cos(a) * 13 * sc, hy + math.sin(a) * 13 * sc, depth - 0.04) for a in [k * math.tau / 10 for k in range(11)]]
        floral_strokes.append({"pts": c_pts, "radius": 0.008 * sc, "mat": idx_poppy_center, "cyclic": True, "taper": False, "opacity": 1.0})
    write_gp_frame(layer_poppies, fnum, floral_strokes)

try:
    mod_noise = gp_obj.modifiers.new("CharcoalBoil", 'GREASE_PENCIL_NOISE')
    mod_noise.factor = 0.015
    mod_noise.factor_thickness = 0.14
    mod_noise.use_random = True
    mod_noise.step = 3
except Exception as e:
    print(f"[WARN] GP_NOISE note: {e}", flush=True)

bokeh_mats = []
for col in [(1.0, 0.34, 0.09, 1.0), (1.0, 0.56, 0.16, 1.0), (1.0, 0.76, 0.30, 1.0)]:
    m = bpy.data.materials.new("BokehOrbV3")
    m.use_nodes = True
    mn = m.node_tree.nodes; ml = m.node_tree.links; mn.clear()
    mo = mn.new("ShaderNodeOutputMaterial")
    mix_b = mn.new("ShaderNodeMixShader")
    mix_b.inputs["Fac"].default_value = 0.38
    tr = mn.new("ShaderNodeBsdfTransparent")
    em = mn.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = col
    em.inputs["Strength"].default_value = 2.6
    ml.new(tr.outputs["BSDF"], mix_b.inputs[1])
    ml.new(em.outputs["Emission"], mix_b.inputs[2])
    ml.new(mix_b.outputs["Shader"], mo.inputs["Surface"])
    bokeh_mats.append(m)

for i in range(26):
    bx = rng.uniform(-2.6, 2.6)
    if abs(bx) < 0.75:
        bx += 1.05 if bx >= 0 else -1.05
    bz = rng.uniform(-0.7, 2.3)
    by = rng.uniform(-5.5, -4.3)
    bpy.ops.mesh.primitive_uv_sphere_add(segments=10, ring_count=6, radius=rng.uniform(0.022, 0.048), location=(bx, by, bz))
    orb = bpy.context.active_object
    orb.data.materials.append(bokeh_mats[i % len(bokeh_mats)])
    orb.keyframe_insert(data_path="location", frame=1)
    orb.location.z += rng.uniform(0.35, 0.75)
    orb.location.x += rng.uniform(-0.25, 0.25)
    orb.keyframe_insert(data_path="location", frame=192)

cam_data = bpy.data.cameras.new("CinemaCamV3")
cam_data.lens = 42.0
cam_data.dof.use_dof = True
cam_data.dof.focus_distance = 7.8
cam_data.dof.aperture_fstop = 0.75
cam_data.dof.aperture_blades = 7
cam_obj = bpy.data.objects.new("CinemaCamV3", cam_data)
scene.collection.objects.link(cam_obj)
scene.camera = cam_obj

cam_obj.location = (-0.52, -7.8, 0.52)
cam_obj.rotation_euler = (math.radians(89.5), 0.0, math.radians(-3.5))
cam_obj.keyframe_insert(data_path="location", frame=1)
cam_obj.keyframe_insert(data_path="rotation_euler", frame=1)
cam_data.dof.keyframe_insert(data_path="focus_distance", frame=1)

cam_obj.location = (0.45, -6.7, 0.65)
cam_obj.rotation_euler = (math.radians(90.2), 0.0, math.radians(3.1))
cam_data.dof.focus_distance = 6.7
cam_obj.keyframe_insert(data_path="location", frame=192)
cam_obj.keyframe_insert(data_path="rotation_euler", frame=192)
cam_data.dof.keyframe_insert(data_path="focus_distance", frame=192)

print(f"[BLENDER GH V3 SHARD] Rendering frames {start_f}..{end_f} -> {out_prefix}", flush=True)
bpy.ops.render.render(animation=True)
print(f"[BLENDER GH V3 SHARD] Done frames {start_f}..{end_f}!", flush=True)
