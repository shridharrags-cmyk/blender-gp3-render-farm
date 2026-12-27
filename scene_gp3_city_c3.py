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

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene

scene.render.engine = 'CYCLES'
scene.cycles.device = 'CPU'
scene.cycles.samples = 20
scene.cycles.use_denoising = True
scene.cycles.use_adaptive_sampling = True
scene.cycles.adaptive_threshold = 0.035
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

scene.view_settings.view_transform = 'AgX'
try:
    scene.view_settings.look = 'AgX - Medium High Contrast'
except Exception:
    pass
scene.view_settings.exposure = 0.25

view_layer = scene.view_layers[0]
view_layer.use_pass_mist = True
world = bpy.data.worlds.new("DuskWorldGH")
scene.world = world
world.mist_settings.start = 10.0
world.mist_settings.depth = 32.0
world.mist_settings.falloff = 'QUADRATIC'

world.use_nodes = True
wn = world.node_tree.nodes; wl = world.node_tree.links; wn.clear()
w_out = wn.new("ShaderNodeOutputWorld")
w_bg = wn.new("ShaderNodeBackground")
w_bg.inputs["Strength"].default_value = 0.90
tc = wn.new("ShaderNodeTexCoord")
sep = wn.new("ShaderNodeSeparateXYZ")
ramp = wn.new("ShaderNodeValToRGB")
ramp.color_ramp.elements[0].position = 0.0
ramp.color_ramp.elements[0].color = (0.58, 0.22, 0.09, 1.0)
e1 = ramp.color_ramp.elements.new(0.24)
e1.color = (0.20, 0.14, 0.22, 1.0)
ramp.color_ramp.elements[1].position = 0.68
ramp.color_ramp.elements[1].color = (0.04, 0.06, 0.13, 1.0)
wl.new(tc.outputs["Generated"], sep.inputs["Vector"])
wl.new(sep.outputs["Z"], ramp.inputs["Fac"])
wl.new(ramp.outputs["Color"], w_bg.inputs["Color"])
wl.new(w_bg.outputs["Background"], w_out.inputs["Surface"])

rng = random.Random(5013)

mat_bldg = bpy.data.materials.new("CityConcreteGH")
mat_bldg.use_nodes = True
bsdf = mat_bldg.node_tree.nodes.get("Principled BSDF")
bsdf.inputs["Base Color"].default_value = (0.055, 0.062, 0.085, 1.0)
bsdf.inputs["Roughness"].default_value = 0.65
bsdf.inputs["Metallic"].default_value = 0.12

mat_win = bpy.data.materials.new("CityWindowsGH")
mat_win.use_nodes = True
wn2 = mat_win.node_tree.nodes; wl2 = mat_win.node_tree.links; wn2.clear()
mo = wn2.new("ShaderNodeOutputMaterial")
em = wn2.new("ShaderNodeEmission")
tc2 = wn2.new("ShaderNodeTexCoord")
brick = wn2.new("ShaderNodeTexBrick")
brick.offset = 0.0
brick.inputs["Scale"].default_value = 1.85
brick.inputs["Mortar Size"].default_value = 0.26
brick.inputs["Mortar Smooth"].default_value = 0.02
brick.inputs["Color1"].default_value = (1.0, 0.56, 0.18, 1.0)
brick.inputs["Color2"].default_value = (1.0, 0.78, 0.44, 1.0)
brick.inputs["Mortar"].default_value = (0.0, 0.0, 0.0, 1.0)

noise = wn2.new("ShaderNodeTexNoise")
noise.inputs["Scale"].default_value = 0.9
noise.inputs["Detail"].default_value = 2.0
nramp = wn2.new("ShaderNodeValToRGB")
nramp.color_ramp.elements[0].position = 0.44
nramp.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
nramp.color_ramp.elements[1].position = 0.58
nramp.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)

mix_mul = wn2.new("ShaderNodeMix")
mix_mul.data_type = 'RGBA'
mix_mul.blend_type = 'MULTIPLY'
mix_mul.inputs["Factor"].default_value = 1.0

wl2.new(tc2.outputs["Object"], brick.inputs["Vector"])
wl2.new(tc2.outputs["Object"], noise.inputs["Vector"])
wl2.new(noise.outputs["Fac"], nramp.inputs["Fac"])
wl2.new(brick.outputs["Color"], mix_mul.inputs["A"])
wl2.new(nramp.outputs["Color"], mix_mul.inputs["B"])
wl2.new(mix_mul.outputs["Result"], em.inputs["Color"])
em.inputs["Strength"].default_value = 10.5
wl2.new(em.outputs["Emission"], mo.inputs["Surface"])

mat_beacon = bpy.data.materials.new("RoofBeaconGH")
mat_beacon.use_nodes = True
bn2 = mat_beacon.node_tree.nodes; bl2 = mat_beacon.node_tree.links; bn2.clear()
bo2 = bn2.new("ShaderNodeOutputMaterial")
be2 = bn2.new("ShaderNodeEmission")
be2.inputs["Color"].default_value = (1.0, 0.22, 0.08, 1.0)
be2.inputs["Strength"].default_value = 20.0
bl2.new(be2.outputs["Emission"], bo2.inputs["Surface"])

city_col = bpy.data.collections.new("ProceduralCityGH")
scene.collection.children.link(city_col)

for i in range(56):
    row = i // 14
    col_idx = i % 14
    bx = (col_idx - 6.5) * 2.85 + rng.uniform(-0.7, 0.7)
    by = 11.5 + row * 4.8 + rng.uniform(-1.0, 1.0)
    center_boost = max(0.0, 1.0 - abs(bx - 1.5) / 14.0)
    bh = 4.2 + rng.uniform(2.0, 9.8) + center_boost * 7.2
    bw = rng.uniform(1.4, 2.5)
    bd = rng.uniform(1.4, 2.4)

    mesh = bpy.data.meshes.new(f"Tower_{i}")
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=(bw, bd, bh), verts=bm.verts)
    bmesh.ops.bevel(bm, geom=list(bm.edges), offset=0.05, segments=2, affect='EDGES')
    bm.to_mesh(mesh); bm.free()
    obj = bpy.data.objects.new(f"Tower_{i}", mesh)
    obj.location = (bx, by, bh * 0.5 - 4.2)
    obj.data.materials.append(mat_bldg)
    city_col.objects.link(obj)

    top_z = bh - 4.2
    if rng.random() < 0.55:
        sh = rng.uniform(1.4, 3.4)
        sm = bpy.data.meshes.new(f"Setback_{i}")
        bm_s = bmesh.new()
        bmesh.ops.create_cube(bm_s, size=1.0)
        bmesh.ops.scale(bm_s, vec=(bw * 0.66, bd * 0.66, sh), verts=bm_s.verts)
        bmesh.ops.bevel(bm_s, geom=list(bm_s.edges), offset=0.04, segments=2, affect='EDGES')
        bm_s.to_mesh(sm); bm_s.free()
        so = bpy.data.objects.new(f"Setback_{i}", sm)
        so.location = (bx, by, top_z + sh * 0.5)
        so.data.materials.append(mat_bldg)
        city_col.objects.link(so)
        top_z += sh

    wmesh = bpy.data.meshes.new(f"Win_{i}")
    bm2 = bmesh.new()
    bmesh.ops.create_cube(bm2, size=1.0)
    bmesh.ops.scale(bm2, vec=(bw * 0.88, 0.05, bh * 0.86), verts=bm2.verts)
    bm2.to_mesh(wmesh); bm2.free()
    wobj = bpy.data.objects.new(f"Win_{i}", wmesh)
    wobj.location = (bx, by - bd * 0.5 - 0.015, bh * 0.5 - 4.0)
    wobj.data.materials.append(mat_win)
    city_col.objects.link(wobj)

    if bh > 10.0 and rng.random() < 0.55:
        sp_h = rng.uniform(1.8, 3.8)
        sm3 = bpy.data.meshes.new(f"Spire_{i}")
        bm3 = bmesh.new()
        bmesh.ops.create_cone(bm3, cap_ends=True, segments=6, radius1=0.07, radius2=0.01, depth=sp_h)
        bm3.to_mesh(sm3); bm3.free()
        so3 = bpy.data.objects.new(f"Spire_{i}", sm3)
        so3.location = (bx, by, top_z + sp_h * 0.5)
        so3.data.materials.append(mat_bldg)
        city_col.objects.link(so3)

        bpy.ops.mesh.primitive_uv_sphere_add(segments=8, ring_count=6, radius=0.09, location=(bx, by, top_z + sp_h))
        bcn = bpy.context.active_object
        bcn.data.materials.append(mat_beacon)

def add_area_light(name, loc, rot_deg, energy, color, size):
    ld = bpy.data.lights.new(name, type='AREA')
    ld.energy = energy; ld.color = color; ld.size = size
    lo = bpy.data.objects.new(name, ld)
    lo.location = loc
    lo.rotation_euler = tuple(math.radians(a) for a in rot_deg)
    scene.collection.objects.link(lo)
    return lo

add_area_light("WarmKey", (-4.2, -3.5, 3.4), (62, 0, -42), 320, (1.0, 0.72, 0.44), 2.8)
add_area_light("CoolFill", (4.8, -2.5, 2.2), (70, 0, 48), 80, (0.54, 0.74, 1.0), 4.5)
add_area_light("RimLight", (1.2, 4.5, 4.2), (115, 0, 165), 400, (1.0, 0.52, 0.22), 2.4)

gp_data = bpy.data.grease_pencils.new("CharcoalPortraitGP3_GH")
gp_obj = bpy.data.objects.new("CharcoalPortraitGP3_GH", gp_data)
scene.collection.objects.link(gp_obj)

def make_gp_mat(name, stroke_rgba, fill_rgba=None):
    mat = bpy.data.materials.new(name)
    bpy.data.materials.create_gpencil_data(mat)
    st = mat.grease_pencil
    st.show_stroke = True
    st.color = stroke_rgba
    if fill_rgba is not None:
        st.show_fill = True
        st.fill_color = fill_rgba
    else:
        st.show_fill = False
    gp_data.materials.append(mat)
    return len(gp_data.materials) - 1

idx_ink = make_gp_mat("GP_CharcoalInk", (0.035, 0.028, 0.024, 1.0))
idx_paper_fill = make_gp_mat("GP_CreamSilhouette", (0.04, 0.032, 0.028, 1.0), (0.94, 0.88, 0.79, 0.97))
idx_hair = make_gp_mat("GP_HairCharcoal", (0.055, 0.045, 0.038, 0.94))
idx_hair_warm = make_gp_mat("GP_HairWarm", (0.14, 0.09, 0.06, 0.85))
idx_poppy = make_gp_mat("GP_PoppyVermilion", (0.12, 0.04, 0.025, 0.95), (0.94, 0.34, 0.13, 0.90))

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
        r_base = spec.get("radius", 0.024)
        op_val = spec.get("opacity", 0.95)
        taper = spec.get("taper", True)
        mat_attr.data[s_idx].value = spec.get("mat", 0)
        cyc_attr.data[s_idx].value = spec.get("cyclic", False)
        n = len(pts)
        for j, (x, y, z) in enumerate(pts):
            u = j / max(1, n - 1)
            tap = (math.sin(math.pi * max(0.05, min(0.95, u))) ** 0.42) if taper else 1.0
            pos_attr.data[p_cursor].vector = (x, y, z)
            rad_attr.data[p_cursor].value = r_base * tap
            op_attr.data[p_cursor].value = op_val
            p_cursor += 1

def p2d(px, py, depth_y=0.0):
    return ((px - 640.0) / 260.0, depth_y, (480.0 - py) / 260.0 + 0.65)

layer_base = gp_data.layers.new("PortraitBase")
layer_base.use_lights = True
portrait_fill_pts = [
    p2d(584, 326, 0.04), p2d(564, 364, 0.04), p2d(561, 396, 0.04), p2d(567, 412, 0.04),
    p2d(544, 464, 0.04), p2d(567, 477, 0.04), p2d(564, 492, 0.04), p2d(574, 498, 0.04),
    p2d(567, 505, 0.04), p2d(573, 534, 0.04), p2d(584, 551, 0.04), p2d(615, 650, 0.04),
    p2d(472, 748, 0.04), p2d(390, 960, 0.04), p2d(930, 960, 0.04), p2d(872, 765, 0.04),
    p2d(735, 645, 0.04), p2d(790, 480, 0.04), p2d(805, 340, 0.04), p2d(740, 255, 0.04),
    p2d(640, 255, 0.04),
]
write_gp_frame(layer_base, 1, [{"pts": portrait_fill_pts, "radius": 0.018, "mat": idx_paper_fill, "cyclic": True, "taper": False}])

layer_anim = gp_data.layers.new("AnimatedCharcoal")
layer_anim.use_lights = True

face_profile = [
    (584, 326), (564, 364), (561, 396), (567, 412), (554, 444), (544, 464), (553, 474),
    (567, 477), (564, 492), (574, 498), (567, 505), (576, 517), (573, 534), (584, 551),
    (626, 560), (672, 540), (688, 498)
]

for fnum in range(1, 193, 3):
    t = (fnum - 1) / 191.0
    wind = 0.25 + 0.75 * (0.5 - 0.5 * math.cos(t * math.pi * 1.4))
    is_blink = (72 <= fnum <= 81) or (150 <= fnum <= 156)

    strokes = []
    strokes.append({"pts": [p2d(x, y, -0.02) for x, y in face_profile], "radius": 0.022, "mat": idx_ink})
    strokes.append({"pts": [p2d(x, y, -0.02) for x, y in [(572, 398), (596, 391), (622, 395), (634, 401)]], "radius": 0.020, "mat": idx_ink})
    if is_blink:
        strokes.append({"pts": [p2d(x, y, -0.02) for x, y in [(581, 424), (596, 427), (612, 426), (621, 424)]], "radius": 0.019, "mat": idx_ink})
    else:
        strokes.append({"pts": [p2d(x, y, -0.02) for x, y in [(582, 421), (596, 416), (612, 418), (621, 424)]], "radius": 0.018, "mat": idx_ink})
        strokes.append({"pts": [p2d(x, y, -0.02) for x, y in [(588, 422), (595, 422), (592, 426), (588, 422)]], "radius": 0.022, "mat": idx_ink})
    strokes.append({"pts": [p2d(x, y, -0.02) for x, y in [(571, 498), (588, 499), (597, 496)]], "radius": 0.014, "mat": idx_ink})
    strokes.append({"pts": [p2d(x, y, -0.02) for x, y in [(615, 650), (568, 695), (472, 748), (412, 835), (385, 960)]], "radius": 0.026, "mat": idx_ink})
    strokes.append({"pts": [p2d(x, y, -0.02) for x, y in [(728, 642), (790, 700), (872, 765), (918, 868), (945, 960)]], "radius": 0.026, "mat": idx_ink})
    strokes.append({"pts": [p2d(x, y, -0.02) for x, y in [(605, 652), (648, 692), (705, 686), (738, 646)]], "radius": 0.018, "mat": idx_ink})

    for i in range(22):
        f = i / 21.0
        sx = 584 + f * 182
        sy = 314 - math.sin(f * math.pi) * 64
        dy_strand = -0.05 + f * 0.18
        sway1 = math.sin(t * math.tau * 1.1 + f * 2.2) * (12.0 + 18.0 * wind)
        sway2 = math.sin(t * math.tau * 1.1 + f * 2.2 - 0.7) * (28.0 + 38.0 * wind)
        lift = wind * (14.0 + 22.0 * f)
        pts = [
            p2d(sx, sy, dy_strand),
            p2d(sx + 34 + f * 28 + sway1 * 0.4, sy + 108 + f * 22 - lift * 0.25, dy_strand + 0.04),
            p2d(sx + 68 + f * 52 + sway1, sy + 232 + f * 32 - lift * 0.65, dy_strand + 0.09),
            p2d(sx + 96 + f * 76 + sway2, sy + 358 + f * 44 - lift, dy_strand + 0.14),
        ]
        m_idx = idx_hair_warm if (t > 0.55 and i % 3 == 0) else idx_hair
        strokes.append({"pts": pts, "radius": 0.024 - f * 0.008, "mat": m_idx, "opacity": 0.89})

    write_gp_frame(layer_anim, fnum, strokes)

layer_poppies = gp_data.layers.new("ForegroundPoppies")
layer_poppies.use_lights = True
floral_strokes = []
for fx, fy, sc, depth in [(995, 685, 1.15, -1.05), (1110, 605, 1.30, -1.25), (205, 690, 1.18, -1.08), (115, 595, 1.05, -1.30)]:
    floral_strokes.append({"pts": [p2d(fx, fy + 290 * sc, depth), p2d(fx + 14, fy + 135 * sc, depth), p2d(fx, fy, depth)], "radius": 0.020 * sc, "mat": idx_ink})
    for p in range(5):
        ang = (p / 5.0) * math.tau + 0.3
        r_p = 46 * sc
        ppts = []
        for k in range(7):
            u = (k / 6.0) * math.pi
            rl = math.sin(u) * r_p
            sp = (k / 6.0 - 0.5) * 0.85
            ppts.append(p2d(fx + math.cos(ang + sp) * rl, fy + math.sin(ang + sp) * rl, depth - 0.02))
        floral_strokes.append({"pts": ppts, "radius": 0.016 * sc, "mat": idx_poppy, "cyclic": True})
write_gp_frame(layer_poppies, 1, floral_strokes)

try:
    mod_noise = gp_obj.modifiers.new("CharcoalBoil", 'GREASE_PENCIL_NOISE')
    mod_noise.factor = 0.038
    mod_noise.factor_thickness = 0.20
    mod_noise.use_random = True
    mod_noise.step = 3
except Exception as e:
    print(f"[WARN] GP_NOISE note: {e}", flush=True)

bokeh_mats = []
for col in [(1.0, 0.48, 0.14, 1.0), (0.98, 0.24, 0.10, 1.0), (1.0, 0.74, 0.28, 1.0)]:
    m = bpy.data.materials.new("BokehOrbGH")
    m.use_nodes = True
    mn = m.node_tree.nodes; ml = m.node_tree.links; mn.clear()
    mo = mn.new("ShaderNodeOutputMaterial")
    em = mn.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = col
    em.inputs["Strength"].default_value = 5.5
    ml.new(em.outputs["Emission"], mo.inputs["Surface"])
    bokeh_mats.append(m)

for i in range(22):
    bx = rng.uniform(-2.7, 2.7)
    if abs(bx) < 0.72:
        bx += 1.25 if bx >= 0 else -1.25
    bz = rng.uniform(-0.4, 2.3)
    by = rng.uniform(-2.7, -1.65)
    bpy.ops.mesh.primitive_uv_sphere_add(segments=12, ring_count=8, radius=rng.uniform(0.032, 0.072), location=(bx, by, bz))
    orb = bpy.context.active_object
    orb.data.materials.append(bokeh_mats[i % len(bokeh_mats)])
    orb.keyframe_insert(data_path="location", frame=1)
    orb.location.z += rng.uniform(0.35, 0.80)
    orb.location.x += rng.uniform(-0.28, 0.28)
    orb.keyframe_insert(data_path="location", frame=192)

cam_data = bpy.data.cameras.new("CinemaCamGH")
cam_data.lens = 75.0
cam_data.dof.use_dof = True
cam_data.dof.focus_distance = 5.55
cam_data.dof.aperture_fstop = 1.8
cam_obj = bpy.data.objects.new("CinemaCamGH", cam_data)
scene.collection.objects.link(cam_obj)
scene.camera = cam_obj

cam_obj.location = (-0.34, -5.65, 0.76)
cam_obj.rotation_euler = (math.radians(88.5), 0.0, math.radians(-3.4))
cam_obj.keyframe_insert(data_path="location", frame=1)
cam_obj.keyframe_insert(data_path="rotation_euler", frame=1)
cam_data.dof.keyframe_insert(data_path="focus_distance", frame=1)

cam_obj.location = (0.30, -4.85, 0.88)
cam_obj.rotation_euler = (math.radians(89.5), 0.0, math.radians(2.8))
cam_data.dof.focus_distance = 4.85
cam_obj.keyframe_insert(data_path="location", frame=192)
cam_obj.keyframe_insert(data_path="rotation_euler", frame=192)
cam_data.dof.keyframe_insert(data_path="focus_distance", frame=192)

try:
    scene.use_nodes = True
    ct = scene.node_tree
    cn = ct.nodes; cl = ct.links; cn.clear()
    rl = cn.new("CompositorNodeRLayers")
    mix_mist = cn.new("CompositorNodeMixRGB")
    mix_mist.blend_type = 'MIX'
    mix_mist.inputs[2].default_value = (0.45, 0.24, 0.16, 1.0)
    mul_mist = cn.new("CompositorNodeMath")
    mul_mist.operation = 'MULTIPLY'
    mul_mist.inputs[1].default_value = 0.42
    cl.new(rl.outputs["Mist"], mul_mist.inputs[0])
    cl.new(mul_mist.outputs["Value"], mix_mist.inputs["Fac"])
    cl.new(rl.outputs["Image"], mix_mist.inputs[1])

    glare = cn.new("CompositorNodeGlare")
    glare.glare_type = 'FOG_GLOW'
    glare.quality = 'HIGH'
    glare.threshold = 1.2
    glare.size = 7
    cl.new(mix_mist.outputs["Image"], glare.inputs["Image"])

    comp = cn.new("CompositorNodeComposite")
    cl.new(glare.outputs["Image"], comp.inputs["Image"])
except Exception as e:
    print(f"[WARN] Compositor note: {e}", flush=True)

print(f"[BLENDER GH SHARD] Rendering frames {start_f}..{end_f} -> {out_prefix}", flush=True)
bpy.ops.render.render(animation=True)
print(f"[BLENDER GH SHARD] Done frames {start_f}..{end_f}!", flush=True)
