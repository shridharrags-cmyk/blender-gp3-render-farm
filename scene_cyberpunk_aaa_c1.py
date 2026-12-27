import bpy, bmesh, math, random, os, sys
from mathutils import Vector, Matrix

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
start_f, end_f, out_prefix, asset_dir = 1, 96, "/tmp/frames/frame_", "/tmp/cc0_assets"
for i, a in enumerate(argv):
    if a == "--start" and i + 1 < len(argv):
        start_f = int(argv[i + 1])
    elif a == "--end" and i + 1 < len(argv):
        end_f = int(argv[i + 1])
    elif a == "--out" and i + 1 < len(argv):
        out_prefix = argv[i + 1]
    elif a == "--assets" and i + 1 < len(argv):
        asset_dir = argv[i + 1]

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene

# === CYCLES 5.0.1 CPU STUDIO SETTINGS (8-SHARD GITHUB ACTIONS OPTIMIZED) ===
scene.render.engine = 'CYCLES'
scene.cycles.device = 'CPU'
scene.render.threads_mode = 'AUTO'
scene.cycles.samples = 42
scene.cycles.use_adaptive_sampling = True
scene.cycles.adaptive_threshold = 0.022
scene.cycles.adaptive_min_samples = 20
scene.cycles.use_denoising = True
scene.cycles.denoiser = 'OPENIMAGEDENOISE'
scene.cycles.denoising_input_passes = 'RGB_ALBEDO_NORMAL'
scene.cycles.denoising_prefilter = 'ACCURATE'
scene.cycles.use_light_tree = True
scene.cycles.max_bounces = 6
scene.cycles.diffuse_bounces = 2
scene.cycles.glossy_bounces = 3
scene.cycles.transmission_bounces = 4
scene.cycles.transparent_max_bounces = 8
scene.cycles.volume_bounces = 0
scene.cycles.volume_step_rate = 3.5
scene.cycles.volume_max_steps = 56
scene.cycles.sample_clamp_direct = 0.0
scene.cycles.sample_clamp_indirect = 7.5
scene.cycles.blur_glossy = 0.45
scene.cycles.caustics_reflective = False
scene.cycles.caustics_refractive = False
scene.render.use_persistent_data = True
scene.render.use_motion_blur = (start_f != end_f)
scene.render.motion_blur_shutter = 0.45

scene.render.resolution_x = 1280
scene.render.resolution_y = 720
scene.render.resolution_percentage = 100
scene.render.fps = 24
scene.frame_start = start_f
scene.frame_end = end_f
scene.render.image_settings.file_format = 'PNG'
scene.render.filepath = out_prefix

# AgX High Contrast Deep Neo-Noir Blacks (Calibrated to Ref 1 & Ref 2!)
scene.view_settings.view_transform = 'AgX'
try:
    scene.view_settings.look = 'AgX - High Contrast'
except Exception:
    try:
        scene.view_settings.look = 'AgX - Medium High Contrast'
    except Exception:
        pass
scene.view_settings.exposure = -0.35
scene.view_settings.gamma = 1.0

rng = random.Random(207702)

def load_img(rel_path, colorspace='sRGB'):
    full = os.path.join(asset_dir, rel_path)
    if not os.path.exists(full):
        return None
    img = bpy.data.images.load(full, check_existing=True)
    try:
        img.colorspace_settings.name = colorspace
    except Exception:
        pass
    return img

# === 1. DEEP EMERALD-INDIGO NIGHT HDRI ===
world = bpy.data.worlds.new("CyberpunkNightHDRI_C2")
scene.world = world
world.use_nodes = True
wn = world.node_tree.nodes; wl = world.node_tree.links; wn.clear()
w_out = wn.new("ShaderNodeOutputWorld")
w_bg = wn.new("ShaderNodeBackground")
hdri_img = load_img("modern_buildings_night_2k.hdr", 'Linear Rec.709') or load_img("modern_buildings_night_2k.hdr", 'Non-Color')
if hdri_img is not None:
    env = wn.new("ShaderNodeTexEnvironment")
    env.image = hdri_img
    w_bg.inputs["Strength"].default_value = 0.18  # Deep velvety night sky, no milky wash!
    wl.new(env.outputs["Color"], w_bg.inputs["Color"])
else:
    w_bg.inputs["Color"].default_value = (0.008, 0.018, 0.025, 1.0)
    w_bg.inputs["Strength"].default_value = 0.25
wl.new(w_bg.outputs["Background"], w_out.inputs["Surface"])

# === 2. PBR MATERIALS ===
def make_emissive(name, rgba, cam_strength, bounce_strength=None):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    n = m.node_tree.nodes; l = m.node_tree.links; n.clear()
    o = n.new("ShaderNodeOutputMaterial")
    if bounce_strength is None:
        e = n.new("ShaderNodeEmission")
        e.inputs["Color"].default_value = rgba
        e.inputs["Strength"].default_value = cam_strength
        l.new(e.outputs["Emission"], o.inputs["Surface"])
    else:
        lp = n.new("ShaderNodeLightPath")
        ms = n.new("ShaderNodeMixShader")
        e_cam = n.new("ShaderNodeEmission")
        e_cam.inputs["Color"].default_value = rgba
        e_cam.inputs["Strength"].default_value = cam_strength
        e_bnc = n.new("ShaderNodeEmission")
        e_bnc.inputs["Color"].default_value = rgba
        e_bnc.inputs["Strength"].default_value = bounce_strength
        l.new(lp.outputs["Is Camera Ray"], ms.inputs["Fac"])
        l.new(e_bnc.outputs["Emission"], ms.inputs[1])
        l.new(e_cam.outputs["Emission"], ms.inputs[2])
        l.new(ms.outputs["Shader"], o.inputs["Surface"])
    return m

# 2A. AAA Wet Rain-Slicked Asphalt (Refined mirror puddles + damp aggregate)
mat_asphalt = bpy.data.materials.new("AAA_WetAsphalt_C2")
mat_asphalt.use_nodes = True
an = mat_asphalt.node_tree.nodes; al = mat_asphalt.node_tree.links; an.clear()
a_out = an.new("ShaderNodeOutputMaterial")
a_bsdf = an.new("ShaderNodeBsdfPrincipled")
a_bsdf.inputs["Specular IOR Level"].default_value = 0.70
a_bsdf.inputs["Coat IOR"].default_value = 1.333

a_tc = an.new("ShaderNodeTexCoord")
a_map = an.new("ShaderNodeMapping")
a_map.inputs["Scale"].default_value = (0.35, 0.35, 0.35)
al.new(a_tc.outputs["Object"], a_map.inputs["Vector"])

pud1 = an.new("ShaderNodeTexNoise")
pud1.inputs["Scale"].default_value = 0.18
pud1.inputs["Detail"].default_value = 4.5
pud1.inputs["Roughness"].default_value = 0.56
pud1.inputs["Distortion"].default_value = 0.25
pud2 = an.new("ShaderNodeTexNoise")
pud2.inputs["Scale"].default_value = 1.05
pud2.inputs["Detail"].default_value = 7.0
pud2.inputs["Roughness"].default_value = 0.65
pud_mix = an.new("ShaderNodeMix")
pud_mix.data_type = 'FLOAT'; pud_mix.inputs["Factor"].default_value = 0.25
pud_mr = an.new("ShaderNodeMapRange")
pud_mr.clamp = True
pud_mr.inputs["From Min"].default_value = 0.42
pud_mr.inputs["From Max"].default_value = 0.53
al.new(a_tc.outputs["Object"], pud1.inputs["Vector"])
al.new(a_tc.outputs["Object"], pud2.inputs["Vector"])
al.new(pud1.outputs["Fac"], pud_mix.inputs["A"])
al.new(pud2.outputs["Fac"], pud_mix.inputs["B"])
al.new(pud_mix.outputs["Result"], pud_mr.inputs["Value"])

asp_diff = load_img("asphalt_01_diff_2k.jpg", 'sRGB')
dark_mr = an.new("ShaderNodeMapRange")
dark_mr.clamp = True
dark_mr.inputs["To Min"].default_value = 0.42
dark_mr.inputs["To Max"].default_value = 0.18
al.new(pud_mr.outputs["Result"], dark_mr.inputs["Value"])

if asp_diff is not None:
    t_diff = an.new("ShaderNodeTexImage")
    t_diff.image = asp_diff; t_diff.projection = 'BOX'
    al.new(a_map.outputs["Vector"], t_diff.inputs["Vector"])
    mul_c = an.new("ShaderNodeMix")
    mul_c.data_type = 'RGBA'; mul_c.blend_type = 'MULTIPLY'; mul_c.inputs["Factor"].default_value = 1.0
    al.new(t_diff.outputs["Color"], mul_c.inputs["A"])
    al.new(dark_mr.outputs["Result"], mul_c.inputs["B"])
    al.new(mul_c.outputs["Result"], a_bsdf.inputs["Base Color"])
else:
    a_bsdf.inputs["Base Color"].default_value = (0.018, 0.020, 0.024, 1.0)

rough_mix = an.new("ShaderNodeMapRange")
rough_mix.clamp = True
rough_mix.inputs["To Min"].default_value = 0.38
rough_mix.inputs["To Max"].default_value = 0.016
al.new(pud_mr.outputs["Result"], rough_mix.inputs["Value"])
al.new(rough_mix.outputs["Result"], a_bsdf.inputs["Roughness"])

coat_mr = an.new("ShaderNodeMapRange")
coat_mr.clamp = True
coat_mr.inputs["To Min"].default_value = 0.42
coat_mr.inputs["To Max"].default_value = 1.0
al.new(pud_mr.outputs["Result"], coat_mr.inputs["Value"])
al.new(coat_mr.outputs["Result"], a_bsdf.inputs["Coat Weight"])

coat_rmr = an.new("ShaderNodeMapRange")
coat_rmr.clamp = True
coat_rmr.inputs["To Min"].default_value = 0.10
coat_rmr.inputs["To Max"].default_value = 0.014
al.new(pud_mr.outputs["Result"], coat_rmr.inputs["Value"])
al.new(coat_rmr.outputs["Result"], a_bsdf.inputs["Coat Roughness"])

asp_nor = load_img("asphalt_01_nor_gl_2k.jpg", 'Non-Color')
nor_str = an.new("ShaderNodeMapRange")
nor_str.clamp = True
nor_str.inputs["To Min"].default_value = 1.10
nor_str.inputs["To Max"].default_value = 0.05
al.new(pud_mr.outputs["Result"], nor_str.inputs["Value"])
if asp_nor is not None:
    t_nor = an.new("ShaderNodeTexImage")
    t_nor.image = asp_nor; t_nor.projection = 'BOX'
    al.new(a_map.outputs["Vector"], t_nor.inputs["Vector"])
    nmap = an.new("ShaderNodeNormalMap")
    al.new(nor_str.outputs["Result"], nmap.inputs["Strength"])
    al.new(t_nor.outputs["Color"], nmap.inputs["Color"])
    al.new(nmap.outputs["Normal"], a_bsdf.inputs["Normal"])

vor_rip = an.new("ShaderNodeTexVoronoi")
vor_rip.feature = 'DISTANCE_TO_EDGE'
vor_rip.inputs["Scale"].default_value = 16.0
rip_bump = an.new("ShaderNodeBump")
rip_bump.inputs["Strength"].default_value = 0.035
rip_bump.inputs["Distance"].default_value = 0.005
al.new(a_tc.outputs["Object"], vor_rip.inputs["Vector"])
al.new(vor_rip.outputs["Distance"], rip_bump.inputs["Height"])
al.new(rip_bump.outputs["Normal"], a_bsdf.inputs["Coat Normal"])
al.new(a_bsdf.outputs["BSDF"], a_out.inputs["Surface"])

# 2B. Rich Dark Weathered Neo-Noir Stone / Concrete (Deep shadows so neon & storefronts POP!)
def make_facade_mat(name, diff_file, rough_file, nor_file, tint=(0.14, 0.18, 0.18, 1.0), scale=0.28):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    n = m.node_tree.nodes; l = m.node_tree.links; n.clear()
    o = n.new("ShaderNodeOutputMaterial")
    b = n.new("ShaderNodeBsdfPrincipled")
    b.inputs["Metallic"].default_value = 0.12

    tc_f = n.new("ShaderNodeTexCoord")
    mp = n.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (scale, scale, scale)
    l.new(tc_f.outputs["Object"], mp.inputs["Vector"])

    mp_st = n.new("ShaderNodeMapping")
    mp_st.inputs["Scale"].default_value = (2.8, 2.8, 0.18)
    ns_st = n.new("ShaderNodeTexNoise")
    ns_st.inputs["Scale"].default_value = 1.5; ns_st.inputs["Detail"].default_value = 6.0; ns_st.inputs["Roughness"].default_value = 0.65
    cr_st = n.new("ShaderNodeValToRGB")
    cr_st.color_ramp.elements[0].position = 0.36; cr_st.color_ramp.elements[0].color = (0.42, 0.45, 0.48, 1.0)
    cr_st.color_ramp.elements[1].position = 0.66; cr_st.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)
    l.new(tc_f.outputs["Object"], mp_st.inputs["Vector"])
    l.new(mp_st.outputs["Vector"], ns_st.inputs["Vector"])
    l.new(ns_st.outputs["Fac"], cr_st.inputs["Fac"])

    ao = n.new("ShaderNodeAmbientOcclusion")
    ao.samples = 2; ao.inputs["Distance"].default_value = 1.2
    ao_cr = n.new("ShaderNodeValToRGB")
    ao_cr.color_ramp.elements[0].position = 0.22; ao_cr.color_ramp.elements[0].color = (0.22, 0.25, 0.27, 1.0)
    ao_cr.color_ramp.elements[1].position = 0.82; ao_cr.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)
    l.new(ao.outputs["AO"], ao_cr.inputs["Fac"])

    img_d = load_img(diff_file, 'sRGB')
    mix1 = n.new("ShaderNodeMix")
    mix1.data_type = 'RGBA'; mix1.blend_type = 'MULTIPLY'; mix1.inputs["Factor"].default_value = 1.0
    mix1.inputs["B"].default_value = tint
    if img_d is not None:
        td = n.new("ShaderNodeTexImage")
        td.image = img_d; td.projection = 'BOX'; td.projection_blend = 0.2
        l.new(mp.outputs["Vector"], td.inputs["Vector"])
        l.new(td.outputs["Color"], mix1.inputs["A"])
    else:
        mix1.inputs["A"].default_value = (0.12, 0.13, 0.13, 1.0)

    mix2 = n.new("ShaderNodeMix")
    mix2.data_type = 'RGBA'; mix2.blend_type = 'MULTIPLY'; mix2.inputs["Factor"].default_value = 1.0
    l.new(mix1.outputs["Result"], mix2.inputs["A"]); l.new(cr_st.outputs["Color"], mix2.inputs["B"])

    mix3 = n.new("ShaderNodeMix")
    mix3.data_type = 'RGBA'; mix3.blend_type = 'MULTIPLY'; mix3.inputs["Factor"].default_value = 1.0
    l.new(mix2.outputs["Result"], mix3.inputs["A"]); l.new(ao_cr.outputs["Color"], mix3.inputs["B"])
    l.new(mix3.outputs["Result"], b.inputs["Base Color"])

    img_r = load_img(rough_file, 'Non-Color')
    if img_r is not None:
        tr = n.new("ShaderNodeTexImage")
        tr.image = img_r; tr.projection = 'BOX'; tr.projection_blend = 0.2
        l.new(mp.outputs["Vector"], tr.inputs["Vector"])
        rmul = n.new("ShaderNodeMath"); rmul.operation = 'MULTIPLY'; rmul.inputs[1].default_value = 0.65
        l.new(tr.outputs["Color"], rmul.inputs[0]); l.new(rmul.outputs["Value"], b.inputs["Roughness"])
    else:
        b.inputs["Roughness"].default_value = 0.42

    img_n = load_img(nor_file, 'Non-Color')
    if img_n is not None:
        tn = n.new("ShaderNodeTexImage")
        tn.image = img_n; tn.projection = 'BOX'; tn.projection_blend = 0.2
        l.new(mp.outputs["Vector"], tn.inputs["Vector"])
        nm = n.new("ShaderNodeNormalMap"); nm.inputs["Strength"].default_value = 1.0
        l.new(tn.outputs["Color"], nm.inputs["Color"]); l.new(nm.outputs["Normal"], b.inputs["Normal"])

    l.new(b.outputs["BSDF"], o.inputs["Surface"])
    return m

mat_stone_dark = make_facade_mat("DecoStoneDark", "brushed_concrete_diff_2k.jpg", "brushed_concrete_rough_2k.jpg", "brushed_concrete_nor_gl_2k.jpg", (0.14, 0.19, 0.19, 1.0), 0.26)
mat_stone_warm = make_facade_mat("DecoStoneWarm", "concrete_wall_006_diff_2k.jpg", "concrete_wall_006_rough_2k.jpg", "concrete_wall_006_nor_gl_2k.jpg", (0.20, 0.18, 0.15, 1.0), 0.24)
mat_sidewalk = make_facade_mat("WetSidewalk", "brushed_concrete_diff_2k.jpg", "brushed_concrete_rough_2k.jpg", "brushed_concrete_nor_gl_2k.jpg", (0.12, 0.14, 0.15, 1.0), 0.35)
mat_steel = make_facade_mat("WeatheredSteel", "metal_plate_02_diff_2k.jpg", "metal_plate_02_rough_2k.jpg", "metal_plate_02_nor_gl_2k.jpg", (0.09, 0.11, 0.13, 1.0), 0.45)
mat_steel.node_tree.nodes["Principled BSDF"].inputs["Metallic"].default_value = 0.88

mat_glass = bpy.data.materials.new("StorefrontGlass")
mat_glass.use_nodes = True
gn = mat_glass.node_tree.nodes; gl = mat_glass.node_tree.links; gn.clear()
go = gn.new("ShaderNodeOutputMaterial")
gm = gn.new("ShaderNodeMixShader"); gm.inputs["Fac"].default_value = 0.20
gtr = gn.new("ShaderNodeBsdfTransparent")
ggl = gn.new("ShaderNodeBsdfGlossy")
ggl.inputs["Color"].default_value = (0.70, 0.92, 0.90, 1.0); ggl.inputs["Roughness"].default_value = 0.04
gl.new(gtr.outputs["BSDF"], gm.inputs[1]); gl.new(ggl.outputs["BSDF"], gm.inputs[2]); gl.new(gm.outputs["Shader"], go.inputs["Surface"])

# Balanced Storefront, Clock & Neon Emissives (Rich color saturation, zero blown-out white clipping!)
mat_shop_amber = make_emissive("ShopAmber", (1.0, 0.58, 0.18, 1.0), 6.2, 3.2)
mat_shop_teal = make_emissive("ShopTeal", (0.08, 0.92, 0.74, 1.0), 5.8, 3.0)
mat_win_amber = make_emissive("WinAmber", (1.0, 0.62, 0.22, 1.0), 4.5, 1.8)
mat_win_warm = make_emissive("WinWarm", (1.0, 0.78, 0.44, 1.0), 3.4, 1.5)
mat_win_cyan = make_emissive("WinCyan", (0.20, 0.76, 1.0, 1.0), 3.8, 1.6)
mat_clock_gold = make_emissive("ClockRoseGold", (1.0, 0.54, 0.14, 1.0), 3.4, 1.4)
mat_portal_glow = make_emissive("PortalCyanGold", (0.28, 0.72, 0.88, 1.0), 2.4, 1.1)

mat_win_dark = bpy.data.materials.new("WinDarkGlass")
mat_win_dark.use_nodes = True
wdb = mat_win_dark.node_tree.nodes.get("Principled BSDF")
wdb.inputs["Base Color"].default_value = (0.010, 0.015, 0.022, 1.0)
wdb.inputs["Metallic"].default_value = 0.60; wdb.inputs["Roughness"].default_value = 0.05

mat_neon_emerald = make_emissive("NeonEmerald", (0.08, 1.0, 0.68, 1.0), 11.0, 4.0)
mat_neon_coral = make_emissive("NeonCoral", (1.0, 0.20, 0.10, 1.0), 12.0, 4.0)
mat_neon_cyan = make_emissive("NeonCyan", (0.16, 0.84, 1.0, 1.0), 13.0, 4.5)
mat_neon_gold = make_emissive("NeonGold", (1.0, 0.68, 0.20, 1.0), 11.0, 4.0)
mat_lamp_globe = make_emissive("StreetLampGlobe", (1.0, 0.76, 0.36, 1.0), 14.0, 3.0)
mat_headlight = make_emissive("CarHeadlight", (0.86, 0.95, 1.0, 1.0), 18.0, 3.0)
mat_taillight = make_emissive("CarTaillight", (1.0, 0.06, 0.03, 1.0), 10.5, 2.8)

def make_car_paint(name, rgba):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes.get("Principled BSDF")
    b.inputs["Base Color"].default_value = rgba
    b.inputs["Metallic"].default_value = 0.85
    b.inputs["Roughness"].default_value = 0.16
    b.inputs["Coat Weight"].default_value = 1.0
    b.inputs["Coat Roughness"].default_value = 0.022
    b.inputs["Coat IOR"].default_value = 1.5
    return m

mat_car_emerald = make_car_paint("CarEmerald", (0.018, 0.11, 0.055, 1.0))
mat_car_midnight = make_car_paint("CarMidnight", (0.014, 0.028, 0.082, 1.0))
mat_car_obsidian = make_car_paint("CarObsidian", (0.014, 0.015, 0.018, 1.0))
mat_car_burgundy = make_car_paint("CarBurgundy", (0.13, 0.016, 0.022, 1.0))

mat_rubber = bpy.data.materials.new("TireRubber")
mat_rubber.use_nodes = True
mat_rubber.node_tree.nodes.get("Principled BSDF").inputs["Base Color"].default_value = (0.018, 0.018, 0.022, 1.0)
mat_rubber.node_tree.nodes.get("Principled BSDF").inputs["Roughness"].default_value = 0.72

mat_chrome = bpy.data.materials.new("ChromeTrim")
mat_chrome.use_nodes = True
mat_chrome.node_tree.nodes.get("Principled BSDF").inputs["Base Color"].default_value = (0.86, 0.88, 0.92, 1.0)
mat_chrome.node_tree.nodes.get("Principled BSDF").inputs["Metallic"].default_value = 1.0
mat_chrome.node_tree.nodes.get("Principled BSDF").inputs["Roughness"].default_value = 0.07

mat_coat = bpy.data.materials.new("WetWoolCoat")
mat_coat.use_nodes = True
cb = mat_coat.node_tree.nodes.get("Principled BSDF")
cb.inputs["Base Color"].default_value = (0.014, 0.016, 0.020, 1.0)
cb.inputs["Roughness"].default_value = 0.76
cb.inputs["Sheen Weight"].default_value = 0.45
cb.inputs["Coat Weight"].default_value = 0.15
cb.inputs["Coat Roughness"].default_value = 0.25

# === 3. BMESH HELPERS ===
def apply_box_uv(bm, tile_m=2.5):
    uv_layer = bm.loops.layers.uv.verify()
    for f in bm.faces:
        n = f.normal; ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
        for loop in f.loops:
            co = loop.vert.co
            if az >= ax and az >= ay:
                loop[uv_layer].uv = (co.x / tile_m, co.y / tile_m)
            elif ax >= ay:
                loop[uv_layer].uv = (co.y / tile_m, co.z / tile_m)
            else:
                loop[uv_layer].uv = (co.x / tile_m, co.z / tile_m)

def add_box(col, name, loc, size, mat, bevel=0.02):
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=size, verts=bm.verts)
    if bevel > 0.0 and min(size) > 0.05:
        off = min(bevel, min(size) * 0.16)
        bmesh.ops.bevel(bm, geom=list(bm.edges), offset=off, segments=2, profile=0.5, affect='EDGES', clamp_overlap=True)
    apply_box_uv(bm)
    bm.to_mesh(mesh); bm.free()
    obj = bpy.data.objects.new(name, mesh)
    obj.location = loc
    obj.data.materials.append(mat)
    col.objects.link(obj)
    return obj

def add_cyl(col, name, loc, rad, depth, mat, rot=(0,0,0), segs=16):
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, segments=segs, radius1=rad, radius2=rad, depth=depth)
    for f in bm.faces:
        f.smooth = True
    apply_box_uv(bm)
    bm.to_mesh(mesh); bm.free()
    obj = bpy.data.objects.new(name, mesh)
    obj.location = loc
    obj.rotation_euler = rot
    obj.data.materials.append(mat)
    col.objects.link(obj)
    return obj

def add_light(col, name, ltype, loc, energy, color, size=1.0, rot=(0,0,0), spot_size=1.2):
    ld = bpy.data.lights.new(name, type=ltype)
    ld.energy = energy; ld.color = color
    if ltype == 'AREA':
        ld.size = size
    elif ltype == 'POINT':
        ld.shadow_soft_size = size
    elif ltype == 'SPOT':
        ld.shadow_soft_size = size; ld.spot_size = spot_size; ld.spot_blend = 0.45
    lo = bpy.data.objects.new(name, ld)
    lo.location = loc; lo.rotation_euler = rot
    col.objects.link(lo)
    return lo

def add_3d_neon_text(col, name, text_str, loc, rot_deg, size, mat):
    fc = bpy.data.curves.new(name, type='FONT')
    fc.body = text_str; fc.size = size; fc.extrude = 0.045; fc.bevel_depth = 0.010; fc.bevel_resolution = 2
    fc.align_x = 'CENTER'; fc.align_y = 'CENTER'
    fo = bpy.data.objects.new(name, fc)
    fo.location = loc; fo.rotation_euler = tuple(math.radians(a) for a in rot_deg)
    fo.data.materials.append(mat)
    col.objects.link(fo)
    return fo

def add_catenary_cable(col, name, p0, p1, sag, mat, radius=0.016):
    cd = bpy.data.curves.new(name, type='CURVE')
    cd.dimensions = '3D'; cd.bevel_depth = radius; cd.bevel_resolution = 1
    sp = cd.splines.new('POLY'); n_pts = 14; sp.points.add(n_pts - 1)
    v0, v1 = Vector(p0), Vector(p1)
    for k in range(n_pts):
        u = k / float(n_pts - 1)
        pt = v0.lerp(v1, u)
        x_norm = (u - 0.5) * 2.0
        pt.z -= sag * (1.0 - (math.cosh(x_norm * 1.35) - 1.0) / (math.cosh(1.35) - 1.0))
        sp.points[k].co = (pt.x, pt.y, pt.z, 1.0)
    co = bpy.data.objects.new(name, cd); co.data.materials.append(mat); col.objects.link(co)
    return co

def add_uv_quad(col, name, loc, width, height, rot_deg, mat):
    """Single-quad UV-mapped [0,1]x[0,1] billboard face (zero tiling!)."""
    me = bpy.data.meshes.new(name)
    hw, hh = width * 0.5, height * 0.5
    verts = [(-hw, 0.0, -hh), (hw, 0.0, -hh), (hw, 0.0, hh), (-hw, 0.0, hh)]
    me.from_pydata(verts, [], [(0, 1, 2, 3)])
    uv_layer = me.uv_layers.new(name="UVMap")
    uvs = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    for loop_i, uv in enumerate(uvs):
        uv_layer.data[loop_i].uv = uv
    obj = bpy.data.objects.new(name, me)
    obj.location = loc
    obj.rotation_euler = tuple(math.radians(a) for a in rot_deg)
    obj.data.materials.append(mat)
    col.objects.link(obj)
    return obj

# === 4. PIL CYBERPUNK BILLBOARDS (BOLD VERTICAL MARQUEE TYPOGRAPHY & ART-DECO GRAPHICS) ===
billboard_mats = []
try:
    from PIL import Image, ImageDraw, ImageFilter, ImageFont
    font_paths = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ]
    font_big = None
    font_sm = None
    for fp in font_paths:
        if os.path.exists(fp):
            font_big = ImageFont.truetype(fp, 128)
            font_sm = ImageFont.truetype(fp, 44)
            break
    if font_big is None:
        font_big = ImageFont.load_default()
        font_sm = ImageFont.load_default()

    specs = [
        ((150, 22, 16), (255, 225, 165), (255, 95, 50), "HOTEL", "GRAND NOIR"),
        ((10, 42, 38),  (80, 255, 205),  (255, 195, 85), "BLISS", "24H LOUNGE"),
        ((12, 26, 52),  (110, 225, 255), (255, 85, 65),  "CYBER", "NEON CORP"),
        ((42, 26, 10),  (255, 200, 90),  (80, 235, 255), "METRO", "ARCADE 99"),
    ]
    os.makedirs("/tmp/billboards", exist_ok=True)
    for idx_b, (bg, c1, c2, vword, sub) in enumerate(specs):
        W, H = 512, 1280
        im = Image.new("RGB", (W, H), bg)
        dr = ImageDraw.Draw(im)
        # Art Deco outer frame + corner notches
        dr.rectangle([18, 18, W-18, H-18], outline=c1, width=14)
        dr.rectangle([40, 40, W-40, H-40], outline=c2, width=5)
        # Subtle scanlines
        for yy in range(48, H-48, 16):
            dr.line([(48, yy), (W-48, yy)], fill=(min(255, bg[0]+12), min(255, bg[1]+14), min(255, bg[2]+16)), width=2)
        # Top Art Deco emblem
        dr.ellipse([156, 72, 356, 272], outline=c1, width=10)
        dr.polygon([(256, 92), (336, 172), (256, 252), (176, 172)], outline=c2, width=7)
        # Vertical bold stacked letters
        y_let = 310
        step_y = 152
        for ch in vword:
            bbox = dr.textbbox((0, 0), ch, font=font_big)
            cw = bbox[2] - bbox[0]
            dr.text(((W - cw) // 2 + 4, y_let + 4), ch, fill=(10, 10, 15), font=font_big)
            dr.text(((W - cw) // 2, y_let), ch, fill=c1, font=font_big)
            y_let += step_y
        # Bottom subtitle plate
        dr.rectangle([58, H-155, W-58, H-72], fill=c2)
        sb = dr.textbbox((0, 0), sub, font=font_sm)
        sw = sb[2] - sb[0]
        dr.text(((W - sw) // 2, H-138), sub, fill=(12, 12, 16), font=font_sm)
        glow = im.filter(ImageFilter.GaussianBlur(8))
        im = Image.blend(im, glow, 0.28)
        fpath = f"/tmp/billboards/bb_c3_{idx_b}.png"
        im.save(fpath)
        m = bpy.data.materials.new(f"BillboardMat_C3_{idx_b}")
        m.use_nodes = True
        bn = m.node_tree.nodes; bl = m.node_tree.links; bn.clear()
        bo = bn.new("ShaderNodeOutputMaterial")
        be = bn.new("ShaderNodeEmission"); be.inputs["Strength"].default_value = 3.8
        ti = bn.new("ShaderNodeTexImage"); ti.image = bpy.data.images.load(fpath)
        bl.new(ti.outputs["Color"], be.inputs["Color"]); bl.new(be.outputs["Emission"], bo.inputs["Surface"])
        billboard_mats.append(m)
except Exception as e:
    print("[WARN] PIL billboard:", e)
    billboard_mats = [mat_neon_coral, mat_neon_emerald, mat_neon_cyan, mat_neon_gold]

street_col = bpy.data.collections.new("AAA_CyberpunkBoulevard_C2")
scene.collection.children.link(street_col)


# === 4B. REAL 3D-SCANNED CC0 GLB IMPORTER (AUTO-GROUNDING + NOIR WET-SHADER GRADE) ===
GLB_DIR = os.path.join(ASSET_DIR, "glb")

def import_glb_asset(col, name, filename, loc, target_height, yaw_deg=0.0, darken=1.0, coat_weight=0.20):
    fpath = os.path.join(GLB_DIR, filename)
    if not os.path.exists(fpath):
        print(f"[WARN] GLB not found: {fpath}", flush=True)
        return None
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=fpath)
    imported = [o for o in bpy.data.objects if o not in before]
    if not imported:
        return None

    root = bpy.data.objects.new(name, None)
    col.objects.link(root)

    for o in imported:
        for c in list(o.users_collection):
            c.objects.unlink(o)
        col.objects.link(o)
        if o.parent is None:
            o.parent = root

    bpy.context.view_layer.update()
    from mathutils import Vector as _Vec
    min_x = min_y = min_z = 1e9
    max_x = max_y = max_z = -1e9
    meshes = [o for o in imported if o.type == 'MESH']
    for m in meshes:
        for corner in m.bound_box:
            wc = m.matrix_world @ _Vec(corner)
            min_x = min(min_x, wc.x); max_x = max(max_x, wc.x)
            min_y = min(min_y, wc.y); max_y = max(max_y, wc.y)
            min_z = min(min_z, wc.z); max_z = max(max_z, wc.z)

        if m.data and m.data.materials:
            for slot_i, mat in enumerate(m.data.materials):
                if mat and mat.use_nodes:
                    mat_copy = mat.copy()
                    m.data.materials[slot_i] = mat_copy
                    nt = mat_copy.node_tree
                    for nd in nt.nodes:
                        if nd.type == 'BSDF_PRINCIPLED':
                            if "Coat Weight" in nd.inputs:
                                nd.inputs["Coat Weight"].default_value = coat_weight
                            if "Coat Roughness" in nd.inputs:
                                nd.inputs["Coat Roughness"].default_value = 0.14
                            if darken < 0.99:
                                bc = nd.inputs["Base Color"]
                                if bc.is_linked:
                                    src_sock = bc.links[0].from_socket
                                    nt.links.remove(bc.links[0])
                                    hsv = nt.nodes.new("ShaderNodeHueSaturation")
                                    hsv.inputs["Value"].default_value = darken
                                    hsv.inputs["Saturation"].default_value = 0.85
                                    nt.links.new(src_sock, hsv.inputs["Color"])
                                    nt.links.new(hsv.outputs["Color"], bc)
                                else:
                                    c = bc.default_value
                                    bc.default_value = (c[0]*darken, c[1]*darken, c[2]*darken, c[3])

    raw_h = max(1e-4, max_z - min_z)
    scale_f = target_height / raw_h
    cx = (min_x + max_x) * 0.5
    cy = (min_y + max_y) * 0.5

    for o in imported:
        if o.parent == root:
            o.location.x -= cx
            o.location.y -= cy
            o.location.z -= min_z

    root.scale = (scale_f, scale_f, scale_f)
    root.rotation_euler = (0.0, 0.0, math.radians(yaw_deg))
    root.location = loc
    bpy.context.view_layer.update()
    print(f"[GLB OK] {name} ({filename}) h={target_height:.2f}m @ {loc}", flush=True)
    return root

# === 5. WET BOULEVARD, SIDEWALKS & FLUSH MANHOLES ===
add_box(street_col, "WetBoulevard", (0.0, 38.0, -0.15), (12.4, 104.0, 0.30), mat_asphalt, bevel=0.0)
for side in (-1, 1):
    add_box(street_col, f"Sidewalk_{side}", (side * 8.4, 38.0, 0.0), (4.8, 104.0, 0.36), mat_sidewalk, bevel=0.04)
    for by in range(3, 62, 6):
        add_cyl(street_col, f"Bollard_{side}_{by}", (side * 6.1, by, 0.56), 0.075, 0.76, mat_steel, segs=10)

# Clean uninterrupted wet asphalt puddle reflections (no floating dark disc)

# === 6. MULTI-DEPTH NEO-NOIR / CYBERPUNK CANYON WITH GLOWING GLASS ARCADES ===
neon_palette = [
    (mat_neon_emerald, (0.10, 1.0, 0.70), "BLISS SHOP"),
    (mat_neon_coral,   (1.0, 0.22, 0.12), "NOIR HOTEL"),
    (mat_neon_cyan,    (0.18, 0.85, 1.0), "CYBERPUNK"),
    (mat_neon_gold,    (1.0, 0.68, 0.20), "ARCADE 24H"),
]

for side in (-1, 1):
    y_cursor = -2.0
    for b_idx in range(7):
        b_len = rng.uniform(8.4, 10.0)
        b_h = rng.uniform(25.0, 38.0)
        b_depth = 8.0
        xc_front = side * 9.8
        xc_center = xc_front + side * (b_depth * 0.5)
        yc = y_cursor + b_len * 0.5
        stone_m = mat_stone_dark if (b_idx + (0 if side < 0 else 1)) % 2 == 0 else mat_stone_warm

        add_box(street_col, f"BldgCore_{side}_{b_idx}",
                (xc_center + side * 0.95, yc, b_h * 0.5),
                (b_depth, b_len - 0.15, b_h), stone_m, bevel=0.05)

        n_bays = 3
        bay_w = b_len / n_bays
        for k in range(n_bays + 1):
            py = y_cursor + k * bay_w
            add_box(street_col, f"Pilaster_{side}_{b_idx}_{k}",
                    (xc_front + side * 0.22, py, b_h * 0.5),
                    (0.95, 0.58, b_h), stone_m, bevel=0.04)
            add_box(street_col, f"Flute_{side}_{b_idx}_{k}",
                    (xc_front - side * 0.24, py, b_h * 0.5),
                    (0.10, 0.18, b_h - 1.0), mat_steel, bevel=0.015)

        for cz, ov in ((4.8, 1.35), (5.35, 1.10), (14.4, 1.25), (b_h - 0.6, 1.50)):
            if cz < b_h:
                add_box(street_col, f"Cornice_{side}_{b_idx}_{int(cz)}",
                        (xc_front + side * 0.10, yc, cz),
                        (ov, b_len + 0.15, 0.44), stone_m, bevel=0.04)

        # Ground floor: Luminous glowing glass arcades with visible interior shelving & mullions!
        for k in range(n_bays):
            by_c = y_cursor + (k + 0.5) * bay_w
            is_emerald_shop = (side == -1 and b_idx in (0, 1))
            int_mat = mat_shop_teal if is_emerald_shop else mat_shop_amber
            # Warm glowing interior room back wall
            add_box(street_col, f"ShopInt_{side}_{b_idx}_{k}",
                    (xc_front + side * 0.80, by_c, 2.40),
                    (0.12, bay_w - 0.62, 4.15), int_mat, bevel=0.0)
            # Interior backlit display shelves/counter silhouettes
            add_box(street_col, f"ShopCounter_{side}_{b_idx}_{k}",
                    (xc_front + side * 0.52, by_c, 0.95),
                    (0.36, bay_w - 0.85, 0.95), mat_steel, bevel=0.02)
            add_box(street_col, f"ShopShelf_{side}_{b_idx}_{k}",
                    (xc_front + side * 0.58, by_c, 2.25),
                    (0.24, bay_w - 0.95, 0.08), mat_steel, bevel=0.01)
            # Art Deco arched header spandrels + fine steel mullion grid
            for sp_dir in (-1, 1):
                sp = add_box(street_col, f"ArchSpandrel_{side}_{b_idx}_{k}_{sp_dir}",
                             (xc_front + side * 0.20, by_c + sp_dir * (bay_w * 0.32), 4.18),
                             (0.24, bay_w * 0.32, 0.52), stone_m, bevel=0.02)
                sp.rotation_euler = (math.radians(sp_dir * 26.0), 0.0, 0.0)
            add_box(street_col, f"ShopTransom_{side}_{b_idx}_{k}",
                    (xc_front + side * 0.24, by_c, 3.45),
                    (0.10, bay_w - 0.56, 0.10), mat_steel, bevel=0.01)
            for m_off in (-0.28, 0.0, 0.28):
                add_box(street_col, f"Mullion_{side}_{b_idx}_{k}_{m_off:.1f}",
                        (xc_front + side * 0.24, by_c + m_off * bay_w, 2.40),
                        (0.08, 0.06, 4.30), mat_steel, bevel=0.0)
            add_box(street_col, f"Glass_{side}_{b_idx}_{k}",
                    (xc_front + side * 0.27, by_c, 2.40),
                    (0.03, bay_w - 0.60, 4.25), mat_glass, bevel=0.0)

        if b_idx < 5:
            sp_col = (0.12, 0.96, 0.74) if (side == -1 and b_idx in (0, 1)) else (1.0, 0.64, 0.28)
            add_light(street_col, f"ShopSpill_{side}_{b_idx}", 'AREA',
                      (xc_front - side * 0.35, yc, 2.7),
                      energy=460.0, color=sp_col, size=2.8,
                      rot=(math.radians(78), 0, math.radians(-90 if side > 0 else 90)))

        # Upper-story recessed windows
        n_floors = int((b_h - 6.2) // 3.3)
        for fl in range(n_floors):
            fz = 6.9 + fl * 3.3
            for k in range(n_bays):
                by_c = y_cursor + (k + 0.5) * bay_w
                add_box(street_col, f"Sill_{side}_{b_idx}_{fl}_{k}",
                        (xc_front + side * 0.22, by_c, fz - 1.08),
                        (0.58, bay_w - 0.66, 0.16), stone_m, bevel=0.02)
                r_lit = rng.random()
                wm = mat_win_amber if r_lit < 0.26 else (mat_win_warm if r_lit < 0.38 else (mat_win_cyan if r_lit < 0.44 else mat_win_dark))
                add_box(street_col, f"UpWin_{side}_{b_idx}_{fl}_{k}",
                        (xc_front + side * 0.60, by_c, fz),
                        (0.10, bay_w - 0.80, 2.05), wm, bevel=0.0)
                add_box(street_col, f"UpMul_{side}_{b_idx}_{fl}_{k}",
                        (xc_front + side * 0.45, by_c, fz),
                        (0.08, 0.06, 2.05), mat_steel, bevel=0.0)

        # 3D Extruded Neon Signs + PIL Cyberpunk Vertical Blade Billboards
        if b_idx in (0, 1, 2, 3, 4):
            n_mat, n_col, n_text = neon_palette[(b_idx + (0 if side < 0 else 2)) % len(neon_palette)]
            add_3d_neon_text(
                street_col, f"NeonText_{side}_{b_idx}", n_text,
                (xc_front - side * 0.42, yc, 5.20),
                (90.0, 0.0, 90.0 if side < 0 else -90.0),
                0.72, n_mat
            )
            if b_idx in (1, 2, 3):
                bb_mat = billboard_mats[(b_idx + (0 if side < 0 else 1)) % len(billboard_mats)]
                sv_y = y_cursor + b_len * 0.72
                sv_z = 10.4 + (b_idx % 2) * 2.4
                sv_h = 5.2
                for bz_off in (-1.8, 1.8):
                    add_box(street_col, f"SignBrk_{side}_{b_idx}_{int(bz_off)}",
                            (xc_front - side * 0.55, sv_y, sv_z + bz_off),
                            (1.25, 0.10, 0.10), mat_steel, bevel=0.01)
                add_box(street_col, f"BladeBox_{side}_{b_idx}",
                        (xc_front - side * 1.35, sv_y, sv_z),
                        (1.45, 0.28, sv_h), mat_steel, bevel=0.03)
                # Front & back UV-mapped [0,1]x[0,1] faces directly facing the camera (-Y)!
                add_uv_quad(street_col, f"BladeFaceF_{side}_{b_idx}",
                            (xc_front - side * 1.35, sv_y - 0.16, sv_z),
                            1.30, sv_h - 0.24, (0.0, 0.0, 0.0), bb_mat)
                add_uv_quad(street_col, f"BladeFaceB_{side}_{b_idx}",
                            (xc_front - side * 1.35, sv_y + 0.16, sv_z),
                            1.30, sv_h - 0.24, (0.0, 0.0, 180.0), bb_mat)
                add_light(street_col, f"NeonPt_{side}_{b_idx}", 'POINT',
                          (xc_front - side * 1.7, sv_y, sv_z),
                          energy=420.0, color=n_col, size=0.85)

        if (b_idx + (0 if side < 0 else 1)) % 2 == 1 and b_idx < 5:
            fe_y = y_cursor + b_len * 0.32
            for fl_fe in range(4):
                fz_fe = 6.2 + fl_fe * 3.3
                add_box(street_col, f"FireDeck_{side}_{b_idx}_{fl_fe}",
                        (xc_front - side * 0.55, fe_y, fz_fe),
                        (1.15, 2.9, 0.08), mat_steel, bevel=0.01)
                add_box(street_col, f"FireRail_{side}_{b_idx}_{fl_fe}",
                        (xc_front - side * 1.10, fe_y, fz_fe + 0.96),
                        (0.06, 2.9, 0.06), mat_steel, bevel=0.0)
                for py_off in (-1.35, 0.0, 1.35):
                    add_box(street_col, f"FirePost_{side}_{b_idx}_{fl_fe}_{py_off:.1f}",
                            (xc_front - side * 1.10, fe_y + py_off, fz_fe + 0.48),
                            (0.05, 0.05, 0.96), mat_steel, bevel=0.0)
            add_box(street_col, f"ACUnit_{side}_{b_idx}",
                    (xc_front - side * 0.32, y_cursor + b_len * 0.85, 6.4),
                    (0.55, 0.95, 0.68), mat_steel, bevel=0.03)
            add_cyl(street_col, f"Pipe_{side}_{b_idx}",
                    (xc_front - side * 0.14, y_cursor + 0.55, b_h * 0.45),
                    0.09, b_h * 0.88, mat_steel, segs=8)

        y_cursor += b_len + 0.35

for cy, cz in ((12.0, 11.5), (21.0, 14.2), (29.0, 13.0), (44.0, 15.5)):
    add_catenary_cable(street_col, f"Cable_{int(cy)}", (-9.6, cy, cz), (9.6, cy + 2.5, cz - 0.6), 1.4, mat_steel, 0.018)

# === 7. ARCHED SKYBRIDGE + MULTI-WINDOW MONORAIL + DEEP RIBBED TUNNEL + CIRCULAR STAINED-GLASS ROSE CLOCK ===
bridge_y, bridge_z = 38.0, 18.2
add_box(street_col, "SkybridgeDeck", (0.0, bridge_y, bridge_z), (21.0, 4.2, 1.0), mat_steel, bevel=0.05)
add_box(street_col, "SkybridgeRoof", (0.0, bridge_y, bridge_z + 3.2), (21.0, 4.4, 0.60), mat_steel, bevel=0.05)
add_box(street_col, "SkybridgeGlass", (0.0, bridge_y - 2.05, bridge_z + 1.65), (19.0, 0.12, 1.9), mat_win_cyan, bevel=0.0)
for tx in range(-9, 10, 2):
    add_box(street_col, f"BridgeRib_{tx}", (tx, bridge_y - 2.14, bridge_z + 1.65), (0.30, 0.28, 3.4), mat_steel, bevel=0.02)
# Arched truss braces under skybridge (echoes reference Gothic arch!)
for side_a in (-1, 1):
    brace = add_box(street_col, f"BridgeArchBrace_{side_a}", (side_a * 7.8, bridge_y - 1.6, bridge_z - 2.1), (4.6, 0.65, 0.65), mat_steel, bevel=0.03)
    brace.rotation_euler = (0.0, math.radians(side_a * 38.0), 0.0)

# REAL 3D-SCANNED 2-CAR ARTICULATED ELEVATED CYBERPUNK METRO TRAIN!
add_box(street_col, "ViaductBeam", (0.0, 33.5, 11.8), (22.0, 2.5, 0.76), mat_steel, bevel=0.04)
add_box(street_col, "ViaductRail", (0.0, 32.30, 12.28), (22.0, 0.12, 0.24), mat_steel, bevel=0.01)

train_root = bpy.data.objects.new("CyberMetroConsist", None)
train_root.location = (-16.0, 33.5, 12.18)
street_col.objects.link(train_root)

car1 = import_glb_asset(street_col, "MetroCar_Lead", "commuter-electric-train.glb", (3.65, 0.0, 0.0), target_height=2.65, yaw_deg=90.0, darken=0.72, coat_weight=0.45)
car2 = import_glb_asset(street_col, "MetroCar_Rear", "silver-subway-train-car.glb", (-3.75, 0.0, 0.0), target_height=2.65, yaw_deg=90.0, darken=0.68, coat_weight=0.50)

if car1 is not None:
    car1.parent = train_root
if car2 is not None:
    car2.parent = train_root
coupler = add_box(street_col, "MetroCoupler", (-0.05, 0.0, 1.32), (0.65, 1.85, 2.05), mat_steel, bevel=0.04)
coupler.parent = train_root
for cx_off in (-3.75, 3.65):
    for wx_off in (-2.2, -0.75, 0.75, 2.2):
        tw = add_box(street_col, f"MetroWinGlow_{cx_off:.1f}_{wx_off:.1f}", (cx_off + wx_off, -1.04, 1.56), (1.02, 0.05, 0.62), mat_win_cyan, bevel=0.0)
        tw.parent = train_root
    tl = add_light(street_col, f"MetroCabinLight_{cx_off:.1f}", 'AREA', (cx_off, -1.35, 1.55), energy=280.0, color=(0.55, 0.88, 1.0), size=2.4, rot=(math.radians(90), 0, 0))
    tl.parent = train_root
for hz in (-0.42, 0.42):
    hl = add_box(street_col, f"MetroHeadlight_{hz:.1f}", (7.12, hz, 0.85), (0.08, 0.24, 0.16), mat_win_warm, bevel=0.0)
    hl.parent = train_root

train_root.location.x = -16.5
train_root.keyframe_insert(data_path="location", frame=1)
train_root.location.x = 15.5
train_root.keyframe_insert(data_path="location", frame=96)

# Art Deco Clock Megastructure with DEEP RECESSED RIBBED TUNNEL (ZERO flat white box!)
ct_y = 66.0
# Left and right solid tower piers framing an open 6.2m wide x 6.8m tall tunnel mouth
for s_t in (-1, 1):
    add_box(street_col, f"ClockTowerPier_{s_t}", (s_t * 5.65, ct_y, 3.5), (5.1, 14.0, 7.0), mat_stone_dark, bevel=0.06)
# Upper tower shaft above tunnel (z=7.0 to 39.0) + setback crown
add_box(street_col, "ClockTowerUpper", (0.0, ct_y, 23.0), (16.4, 14.0, 32.0), mat_stone_dark, bevel=0.08)
add_box(street_col, "ClockTowerCrown", (0.0, ct_y, 45.0), (11.0, 9.0, 14.0), mat_stone_dark, bevel=0.08)
# Tower vertical ribs placed OUTSIDE the 4.08m clock radius (no octagon clipping!)
for rx in (-6.8, -4.75, 4.75, 6.8):
    add_box(street_col, f"TowerRib_{rx}", (rx, ct_y - 7.1, 20.0), (0.72, 0.65, 39.0), mat_stone_warm, bevel=0.04)

# Deep 18-meter receding Gothic/Cyberpunk Tunnel with steel arched ribs & overhead lights!
add_box(street_col, "TunnelRoof", (0.0, ct_y + 2.0, 7.1), (6.4, 20.0, 0.45), mat_steel, bevel=0.02)
for t_step in range(6):
    ty = (ct_y - 6.8) + t_step * 3.2
    for px in (-2.95, 2.95):
        add_box(street_col, f"TunRibSide_{t_step}_{px}", (px, ty, 3.4), (0.38, 0.42, 6.8), mat_steel, bevel=0.02)
    add_box(street_col, f"TunRibTop_{t_step}", (0.0, ty, 6.72), (6.2, 0.42, 0.40), mat_steel, bevel=0.02)
    for sp_s in (-1, 1):
        ha = add_box(street_col, f"TunHaunch_{t_step}_{sp_s}", (sp_s * 2.25, ty, 5.95), (1.35, 0.36, 0.36), mat_steel, bevel=0.02)
        ha.rotation_euler = (0.0, math.radians(sp_s * 42.0), 0.0)
    # Recessed overhead ceiling strip light inside tunnel
    add_box(street_col, f"TunLightStrip_{t_step}", (0.0, ty + 1.4, 6.78), (2.4, 0.24, 0.08), mat_win_cyan if t_step % 2 == 0 else mat_win_warm, bevel=0.0)
# Moody atmospheric backlit fog panel deep inside tunnel (14m back — NOT clipped white!)
add_box(street_col, "TunnelDeepBackdrop", (0.0, ct_y + 11.5, 3.4), (6.4, 0.25, 6.8), mat_portal_glow, bevel=0.0)
add_light(street_col, "TunnelHazeLight", 'AREA', (0.0, ct_y + 3.0, 4.2),
          energy=1350.0, color=(0.45, 0.85, 1.0), size=4.2, rot=(math.radians(86), 0, 0))
add_light(street_col, "PortalWarmBacklight", 'AREA', (0.0, ct_y - 8.2, 3.8),
          energy=950.0, color=(1.0, 0.68, 0.32), size=4.8, rot=(math.radians(82), 0, 0))

# TRUE 48-SEGMENT CIRCULAR STAINED-GLASS ART-DECO ROSE CLOCK (UNCLIPPED!)
add_cyl(street_col, "ClockGlowFace", (0.0, ct_y - 7.18, 14.5), 3.92, 0.16, mat_clock_gold, rot=(math.radians(90), 0, 0), segs=48)
bpy.ops.mesh.primitive_torus_add(major_radius=4.05, minor_radius=0.28, major_segments=48, minor_segments=14,
                                 location=(0.0, ct_y - 7.28, 14.5), rotation=(math.radians(90), 0, 0))
bezel = bpy.context.active_object; bezel.data.materials.append(mat_steel)
bpy.ops.mesh.primitive_torus_add(major_radius=2.15, minor_radius=0.14, major_segments=36, minor_segments=10,
                                 location=(0.0, ct_y - 7.30, 14.5), rotation=(math.radians(90), 0, 0))
inner_ring = bpy.context.active_object; inner_ring.data.materials.append(mat_steel)
for sp_a in range(12):
    spoke = add_box(street_col, f"ClockSpoke_{sp_a}", (0.0, ct_y - 7.29, 14.5), (0.12, 0.14, 7.85), mat_steel, bevel=0.0)
    spoke.rotation_euler = (0.0, sp_a * math.tau / 12.0, 0.0)
h_hand = add_box(street_col, "ClockHourHand", (-0.55, ct_y - 7.36, 15.65), (0.28, 0.12, 2.5), mat_steel, bevel=0.02)
h_hand.rotation_euler = (0.0, math.radians(-22), 0.0)
m_hand = add_box(street_col, "ClockMinHand", (0.25, ct_y - 7.38, 16.0), (0.20, 0.12, 3.4), mat_steel, bevel=0.02)
m_hand.rotation_euler = (0.0, math.radians(12), 0.0)

# Multi-story Art Deco Office Window Grid on upper clock tower (replaces flat white rectangle!)
for row_i, wz in enumerate((21.0, 24.4, 27.8, 31.2, 34.6)):
    for col_i, wx in enumerate((-3.2, -1.6, 0.0, 1.6, 3.2)):
        r_tw = rng.random()
        tw_mat = mat_win_warm if r_tw < 0.34 else (mat_win_amber if r_tw < 0.56 else (mat_win_cyan if r_tw < 0.66 else mat_win_dark))
        add_box(street_col, f"TowerWin_{row_i}_{col_i}", (wx, ct_y - 7.06, wz), (1.15, 0.12, 2.2), tw_mat, bevel=0.0)
        add_box(street_col, f"TowerMul_{row_i}_{col_i}", (wx, ct_y - 7.12, wz), (0.08, 0.12, 2.2), mat_steel, bevel=0.0)

# Prominent Hero Vertical Marquee Sign ("HOTEL") on right mid-ground (signature element from ref 1!)
add_box(street_col, "HeroMarqueeFrame", (8.15, 42.0, 10.2), (1.75, 0.36, 7.6), mat_steel, bevel=0.04)
add_uv_quad(street_col, "HeroMarqueeFace", (8.15, 41.80, 10.2), 1.56, 7.25, (0.0, 0.0, 0.0), billboard_mats[0])
add_light(street_col, "HeroMarqueeLight", 'POINT', (7.2, 41.5, 10.2), energy=650.0, color=(1.0, 0.25, 0.12), size=1.2)

# Asymmetric Cyberpunk Street Furniture (Road sign, hydrants, trash bins, glowing kiosks, rain streaks!)
# 1) Realistic painted metallic blue/white traffic sign on left sidewalk (non-emissive!)
mat_sign_blue = make_car_paint("RoadSignBluePaint", (0.06, 0.22, 0.48, 1.0))
add_cyl(street_col, "RoadSignPost", (-6.25, 19.5, 1.55), 0.042, 3.1, mat_steel, segs=10)
add_cyl(street_col, "RoadSignRim", (-6.25, 19.46, 2.85), 0.35, 0.03, mat_chrome, rot=(math.radians(90), 0, 0), segs=24)
add_cyl(street_col, "RoadSignDisc", (-6.25, 19.43, 2.85), 0.31, 0.025, mat_sign_blue, rot=(math.radians(90), 0, 0), segs=24)
add_box(street_col, "RoadSignBar", (-6.25, 19.41, 2.85), (0.44, 0.02, 0.09), mat_chrome, bevel=0.005)
# 2) Street fire hydrants & metallic trash cans (asymmetric placement)
for hy_x, hy_y in ((-6.35, 11.2), (6.35, 27.5)):
    add_cyl(street_col, f"HydrantBody_{hy_y}", (hy_x, hy_y, 0.56), 0.13, 0.72, mat_car_burgundy, segs=14)
    add_cyl(street_col, f"HydrantCap_{hy_y}", (hy_x, hy_y, 0.96), 0.15, 0.10, mat_steel, segs=14)
    add_cyl(street_col, f"HydrantNoz_{hy_y}", (hy_x, hy_y, 0.70), 0.06, 0.34, mat_steel, rot=(0, math.radians(90), 0), segs=10)
for tb_x, tb_y in ((6.55, 12.8), (-6.55, 29.0), (6.55, 39.5)):
    add_cyl(street_col, f"TrashCan_{tb_y}", (tb_x, tb_y, 0.62), 0.26, 0.88, mat_steel, segs=16)
    add_cyl(street_col, f"TrashLid_{tb_y}", (tb_x, tb_y, 1.08), 0.28, 0.08, mat_steel, segs=16)
# 3) Glowing sidewalk vending / news kiosk on right sidewalk
add_box(street_col, "VendingKiosk", (7.65, 15.2, 1.32), (0.85, 1.55, 2.25), mat_steel, bevel=0.04)
add_uv_quad(street_col, "VendingScreen", (7.20, 15.2, 1.55), 1.15, 1.15, (0.0, 0.0, -90.0), billboard_mats[1])
# 4) Subtle diagonal specular rain streaks catching foreground & mid-ground streetlamp pools!
mat_rain = bpy.data.materials.new("RainStreakMat")
mat_rain.use_nodes = True
rn = mat_rain.node_tree.nodes; rl_n = mat_rain.node_tree.links; rn.clear()
ro = rn.new("ShaderNodeOutputMaterial")
r_mix = rn.new("ShaderNodeMixShader"); r_mix.inputs["Fac"].default_value = 0.14
r_tr = rn.new("ShaderNodeBsdfTransparent")
r_em = rn.new("ShaderNodeEmission"); r_em.inputs["Color"].default_value = (0.80, 0.90, 1.0, 1.0); r_em.inputs["Strength"].default_value = 1.15
rl_n.new(r_tr.outputs["BSDF"], r_mix.inputs[1])
rl_n.new(r_em.outputs["Emission"], r_mix.inputs[2])
rl_n.new(r_mix.outputs["Shader"], ro.inputs["Surface"])
rain_bm = bmesh.new()
for _ in range(120):
    rx_r = rng.uniform(-7.5, 7.5)
    ry_r = rng.uniform(8.0, 38.0)  # always safely ahead of camera final y=4.4!
    rz_r = rng.uniform(0.8, 9.5)
    rlen = rng.uniform(0.28, 0.52)
    m_r = Matrix.Translation((rx_r, ry_r, rz_r)) @ Matrix.Rotation(math.radians(4.5), 4, 'Y')
    bmesh.ops.create_cone(rain_bm, cap_ends=False, cap_tris=False, segments=4, radius1=0.0026, radius2=0.0012, depth=rlen, matrix=m_r)
rain_me = bpy.data.meshes.new("RainStreaks")
rain_bm.to_mesh(rain_me); rain_bm.free()
rain_obj = bpy.data.objects.new("RainStreaks", rain_me)
rain_obj.data.materials.append(mat_rain)
street_col.objects.link(rain_obj)
# Animate falling rain drops gently across frames 1..96
rain_obj.location.z = 0.0
rain_obj.keyframe_insert(data_path="location", frame=1)
rain_obj.location.z = -1.8
rain_obj.keyframe_insert(data_path="location", frame=96)

# === 8. ORNATE STREETLAMPS ===
for side in (-1, 1):
    for ly in (8.0, 22.0, 36.0, 50.0):
        lx = side * 6.05
        add_cyl(street_col, f"LampPost_{side}_{int(ly)}", (lx, ly, 2.85), 0.075, 5.7, mat_steel, segs=10)
        add_box(street_col, f"LampArm_{side}_{int(ly)}", (lx - side * 0.55, ly, 5.55), (1.15, 0.08, 0.08), mat_steel, bevel=0.01)
        bpy.ops.mesh.primitive_uv_sphere_add(segments=14, ring_count=10, radius=0.20, location=(lx - side * 0.98, ly, 5.35))
        globe = bpy.context.active_object; globe.data.materials.append(mat_lamp_globe)
        add_light(street_col, f"LampLight_{side}_{int(ly)}", 'POINT',
                  (lx - side * 0.98, ly, 5.02), energy=520.0, color=(1.0, 0.70, 0.32), size=0.35)

# === 9. SCULPTED CURVED HERO VEHICLES (TUCKED WHEELS + FLUSH GLASS + CHROME EXHAUST!) ===
def add_sculpted_hero_car(name, loc, yaw_deg, paint_mat):
    car_col = bpy.data.collections.new(name)
    street_col.children.link(car_col)
    root = bpy.data.objects.new(f"{name}_Root", None)
    root.location = loc; root.rotation_euler = (0.0, 0.0, math.radians(yaw_deg))
    car_col.objects.link(root)

    stations = [
        (-2.24, [(0.0, 0.34), (0.74, 0.36), (0.90, 0.56), (0.86, 0.80), (0.60, 0.86), (0.0, 0.87)]),
        (-1.85, [(0.0, 0.24), (0.88, 0.28), (1.02, 0.58), (0.96, 0.88), (0.72, 0.96), (0.0, 0.97)]),
        (-1.25, [(0.0, 0.22), (0.92, 0.28), (1.05, 0.62), (0.96, 0.92), (0.70, 1.24), (0.0, 1.32)]),
        (-0.35, [(0.0, 0.22), (0.92, 0.26), (1.02, 0.58), (0.94, 0.92), (0.68, 1.36), (0.0, 1.42)]),
        ( 0.45, [(0.0, 0.22), (0.92, 0.26), (1.02, 0.58), (0.94, 0.92), (0.68, 1.32), (0.0, 1.38)]),
        ( 1.05, [(0.0, 0.22), (0.92, 0.28), (1.05, 0.62), (0.96, 0.90), (0.76, 0.96), (0.0, 0.98)]),
        ( 1.75, [(0.0, 0.24), (0.88, 0.28), (1.02, 0.58), (0.94, 0.82), (0.72, 0.88), (0.0, 0.90)]),
        ( 2.22, [(0.0, 0.30), (0.76, 0.32), (0.90, 0.52), (0.86, 0.72), (0.60, 0.76), (0.0, 0.78)]),
    ]
    mesh = bpy.data.meshes.new(f"{name}_Shell")
    bm = bmesh.new()
    crease = bm.edges.layers.float.get("crease_edge") or bm.edges.layers.float.new("crease_edge")
    rings = [[bm.verts.new((x, y, z)) for (x, z) in prof] for (y, prof) in stations]
    n_p = len(rings[0])
    for i in range(len(rings) - 1):
        for j in range(n_p - 1):
            f = bm.faces.new((rings[i][j], rings[i+1][j], rings[i+1][j+1], rings[i][j+1]))
            f.smooth = True
    for end_ring in (rings[0], list(reversed(rings[-1]))):
        bm.faces.new(end_ring).smooth = False
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    for e in bm.edges:
        v0, v1 = e.verts[0].co, e.verts[1].co
        if v0.z < 0.30 and v1.z < 0.30:
            e[crease] = 0.78
    bm.to_mesh(mesh); bm.free()

    body = bpy.data.objects.new(f"{name}_Shell", mesh)
    body.data.materials.append(paint_mat); body.parent = root; car_col.objects.link(body)
    mir = body.modifiers.new("Mirror", 'MIRROR')
    mir.use_axis[0] = True; mir.use_clip = True; mir.merge_threshold = 0.002
    sub = body.modifiers.new("Subsurf", 'SUBSURF')
    sub.levels = 2; sub.render_levels = 3

    def cpart(pname, ploc, psize, pmat, bev=0.04):
        o = add_box(car_col, f"{name}_{pname}", ploc, psize, pmat, bevel=bev)
        o.parent = root; return o

    # Flush tinted glass, crisp thin LED taillight bar, chrome bumper & dual exhausts
    cpart("GlassR", (0.0, -0.95, 1.12), (1.28, 0.30, 0.32), mat_win_dark, bev=0.05)
    cpart("GlassF", (0.0, 0.80, 1.14), (1.30, 0.30, 0.32), mat_win_dark, bev=0.05)
    cpart("TailBar", (0.0, -2.23, 0.67), (1.52, 0.07, 0.09), mat_taillight, bev=0.02)
    cpart("BumperR", (0.0, -2.26, 0.35), (1.72, 0.12, 0.12), mat_chrome, bev=0.03)
    cpart("BumperF", (0.0, 2.24, 0.33), (1.74, 0.12, 0.12), mat_chrome, bev=0.03)
    for ex in (-0.54, 0.54):
        ex_p = add_cyl(car_col, f"{name}_Exhaust_{ex}", (ex, -2.28, 0.27), 0.045, 0.24, mat_chrome, rot=(math.radians(90), 0, 0), segs=12)
        ex_p.parent = root
    for lx in (-0.66, 0.66):
        cpart(f"Head_{lx}", (lx, 2.22, 0.60), (0.34, 0.09, 0.14), mat_headlight, bev=0.02)
    # Wheels tucked cleanly inside fenders (wx = ±0.86)
    for wx in (-0.86, 0.86):
        for wy in (-1.36, 1.38):
            w = add_cyl(car_col, f"{name}_Wheel_{wx}_{wy}", (wx, wy, 0.35), 0.36, 0.25, mat_rubber, rot=(0, math.radians(90), 0), segs=20)
            w.parent = root
            rim = add_cyl(car_col, f"{name}_Rim_{wx}_{wy}", (wx + (0.03 if wx > 0 else -0.03), wy, 0.35), 0.22, 0.23, mat_chrome, rot=(0, math.radians(90), 0), segs=16)
            rim.parent = root

    tl = add_light(car_col, f"{name}_TailPool", 'POINT', (0.0, -2.65, 0.54), energy=95.0, color=(1.0, 0.07, 0.04), size=0.35)
    tl.parent = root
    hl = add_light(car_col, f"{name}_HeadBeam", 'SPOT', (0.0, 2.45, 0.65), energy=700.0, color=(0.88, 0.96, 1.0), size=0.25, rot=(math.radians(-82), 0, 0), spot_size=0.95)
    hl.parent = root
    return root

add_sculpted_hero_car("HeroCar_RightFG", (3.65, 7.2, 0.0), -11.0, mat_car_obsidian)
add_sculpted_hero_car("HeroCar_MidRight", (1.60, 16.5, 0.0), 2.0, mat_car_emerald)
add_sculpted_hero_car("HeroCar_LeftFG", (-4.15, 6.2, 0.0), 13.0, mat_car_midnight)
add_sculpted_hero_car("HeroCar_MidLeft", (-2.75, 22.5, 0.0), -4.0, mat_car_burgundy)
add_sculpted_hero_car("HeroCar_FarCenter", (1.90, 31.5, 0.0), 0.0, mat_car_midnight)

# === 10. REAL 3D-SCANNED HERO WALKER + SIDEWALK ARCADE PEDESTRIANS ===
walker = import_glb_asset(
    street_col, "HeroWalker_Scan", "walking-pedestrian-man.glb",
    (-0.55, 14.8, 0.0), target_height=1.78, yaw_deg=180.0, darken=0.32, coat_weight=0.22
)
if walker is not None:
    for f_i in (1, 24, 48, 72, 96):
        t = (f_i - 1) / 95.0
        walker.location.y = 14.8 + t * 3.4
        walker.location.z = 0.025 * abs(math.sin(t * math.pi * 4.0))
        walker.keyframe_insert(data_path="location", frame=f_i)

ped_specs = [
    ("Ped_ArcadeL1", "woman-in-trench-coat.glb", (-7.15, 13.6, 0.18), 1.68, 165.0, 0.42),
    ("Ped_ArcadeL2", "man-in-black-suit.glb",    (-7.65, 14.4, 0.18), 1.78, 140.0, 0.55),
    ("Ped_ArcadeL3", "man-in-trench-coat.glb",   (-6.90, 21.8, 0.18), 1.76, -15.0, 0.38),
    ("Ped_ArcadeR1", "woman-in-trench-coat.glb", (7.35,  24.2, 0.18), 1.69, 195.0, 0.40),
]
for pname, pglb, ploc, ph, pyaw, pdk in ped_specs:
    import_glb_asset(street_col, pname, pglb, ploc, target_height=ph, yaw_deg=pyaw, darken=pdk, coat_weight=0.18)

# === 11. HEIGHT-FADED VOLUMETRIC STREET MIST (CRISP CONTRAST — ZERO MILKY WASH!) ===
mat_vol = bpy.data.materials.new("StreetVolumetricMist_C2")
mat_vol.use_nodes = True
vn = mat_vol.node_tree.nodes; vl = mat_vol.node_tree.links; vn.clear()
vo = vn.new("ShaderNodeOutputMaterial")
pv = vn.new("ShaderNodeVolumePrincipled")
pv.inputs["Color"].default_value = (0.76, 0.88, 0.84, 1.0)
pv.inputs["Anisotropy"].default_value = 0.68
v_tc = vn.new("ShaderNodeTexCoord")
v_sep = vn.new("ShaderNodeSeparateXYZ")
v_mr = vn.new("ShaderNodeMapRange")
v_mr.clamp = True
v_mr.inputs["From Min"].default_value = 0.0   # bottom of volume box
v_mr.inputs["From Max"].default_value = 0.65  # clears out above mid-skyline!
v_mr.inputs["To Min"].default_value = 0.0036  # subtle atmospheric mist at street level
v_mr.inputs["To Max"].default_value = 0.0004
vl.new(v_tc.outputs["Generated"], v_sep.inputs["Vector"])
vl.new(v_sep.outputs["Z"], v_mr.inputs["Value"])
vl.new(v_mr.outputs["Result"], pv.inputs["Density"])
vl.new(pv.outputs["Volume"], vo.inputs["Volume"])

bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 34.0, 13.0))
vol_box = bpy.context.active_object; vol_box.scale = (26.0, 74.0, 28.0); vol_box.data.materials.append(mat_vol)

# === 12. BLENDER 5.0.1 COMPOSITOR (CRISP GLOW + SELECTIVE ANAMORPHIC STREAKS!) ===
try:
    scene.render.use_compositing = True
    scene.render.compositor_device = 'CPU'
    ctree = bpy.data.node_groups.new("Cyberpunk_AAA_Comp_C2", "CompositorNodeTree")
    scene.compositing_node_group = ctree
    cn, cl = ctree.nodes, ctree.links

    rl = cn.new("CompositorNodeRLayers")
    glare_fog = cn.new("CompositorNodeGlare")
    if "Type" in glare_fog.inputs: glare_fog.inputs["Type"].default_value = "Fog Glow"
    if "Quality" in glare_fog.inputs: glare_fog.inputs["Quality"].default_value = "High"
    if "Threshold" in glare_fog.inputs: glare_fog.inputs["Threshold"].default_value = 2.2
    if "Size" in glare_fog.inputs: glare_fog.inputs["Size"].default_value = 0.46
    cl.new(rl.outputs["Image"], glare_fog.inputs["Image"])

    glare_str = cn.new("CompositorNodeGlare")
    if "Type" in glare_str.inputs: glare_str.inputs["Type"].default_value = "Streaks"
    if "Quality" in glare_str.inputs: glare_str.inputs["Quality"].default_value = "High"
    if "Threshold" in glare_str.inputs: glare_str.inputs["Threshold"].default_value = 6.5
    if "Streaks" in glare_str.inputs: glare_str.inputs["Streaks"].default_value = 2
    if "Angle Offset" in glare_str.inputs: glare_str.inputs["Angle Offset"].default_value = 0.0
    if "Fade" in glare_str.inputs: glare_str.inputs["Fade"].default_value = 0.88
    cl.new(glare_fog.outputs["Image"], glare_str.inputs["Image"])

    lens = cn.new("CompositorNodeLensdist")
    if "Distortion" in lens.inputs: lens.inputs["Distortion"].default_value = -0.004
    if "Dispersion" in lens.inputs: lens.inputs["Dispersion"].default_value = 0.005
    cl.new(glare_str.outputs["Image"], lens.inputs["Image"])

    ctree.interface.new_socket(name="Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    cout = cn.new("NodeGroupOutput")
    cl.new(lens.outputs["Image"], cout.inputs["Image"])
except Exception as e:
    print(f"[WARN] Compositor 5.0 note: {e}", flush=True)

# === 13. CINEMATIC 30mm HUMAN-EYE-HEIGHT STEADICAM PUSH-IN ===
cam_data = bpy.data.cameras.new("CyberpunkCinemaCam")
cam_data.lens = 30.0
cam_data.dof.use_dof = True
cam_data.dof.focus_distance = 16.5
cam_data.dof.aperture_fstop = 2.4
cam_obj = bpy.data.objects.new("CyberpunkCinemaCam", cam_data)
scene.collection.objects.link(cam_obj)
scene.camera = cam_obj

cam_obj.location = (0.0, -1.2, 1.55)
cam_obj.rotation_euler = (math.radians(92.8), 0.0, 0.0)
cam_obj.keyframe_insert(data_path="location", frame=1)
cam_obj.keyframe_insert(data_path="rotation_euler", frame=1)

cam_obj.location = (0.14, 4.4, 1.60)
cam_obj.rotation_euler = (math.radians(93.4), 0.0, math.radians(-0.8))
cam_obj.keyframe_insert(data_path="location", frame=96)
cam_obj.keyframe_insert(data_path="rotation_euler", frame=96)

print(f"[CYBERPUNK AAA C2] Rendering frames {start_f}..{end_f} -> {out_prefix}", flush=True)
bpy.ops.render.render(animation=True)
print(f"[CYBERPUNK AAA C2] Done frames {start_f}..{end_f}!", flush=True)
