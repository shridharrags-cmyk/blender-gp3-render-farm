#!/usr/bin/env python3
"""
Yamaha Guitars — Flagship Collection Headless Blender 5.x (and 3.4+) Cycles Commercial Render Script
Renders 6 vertical 9:16 (1080x1920 @ 60fps) hero 3D commercial clips with:
  - Cycles GPU (OPTIX/CUDA auto-detect, CPU fallback) + OIDN Denoising + Persistent Data
  - AgX color management (AgX - Medium High Contrast; Filmic fallback on Blender 3.x)
  - Crisp 3-point commercial softbox + guitar-colored signature rim lights
  - Dark glossy studio floor (#05060A) with subtle contact reflection
  - ZERO baked-in text/words (typography is composited downstream in Antigravity)

Usage:
  blender --background --python render_yamaha_3d.py -- --glb-dir ./output --out-dir ./renders --mode full
  blender --background --python render_yamaha_3d.py -- --glb-dir ./output --out-dir ./lookdev --mode lookdev
"""
import os
import sys
import math
import json
import argparse
import subprocess
import bpy
from mathutils import Vector, Euler

# Parse CLI args after '--'
argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
parser = argparse.ArgumentParser()
parser.add_argument("--glb-dir", required=True)
parser.add_argument("--out-dir", required=True)
parser.add_argument("--mode", choices=["lookdev", "full"], default="full")
parser.add_argument("--shots", default="all", help="Comma-separated shot keys or 'all'")
parser.add_argument("--samples", type=int, default=32)
parser.add_argument("--shard-idx", type=int, default=0, help="0-based shard index for distributed rendering")
parser.add_argument("--shard-count", type=int, default=1, help="Total shards per shot")
parser.add_argument("--skip-encode", action="store_true", help="Render PNG frames only without ffmpeg MP4 encode")
args = parser.parse_args(argv)

os.makedirs(args.out_dir, exist_ok=True)


def hex_to_rgb(h):
    h = h.lstrip("#")
    r, g, b = [int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)]
    def s2l(c):
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    return (s2l(r), s2l(g), s2l(b))


def configure_render(res_x, res_y, fps, samples, use_gpu=True):
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = (bpy.app.version >= (4, 0, 0))
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.025
    scene.cycles.max_bounces = 6
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 4
    scene.cycles.transmission_bounces = 2
    scene.render.use_persistent_data = True

    # Auto-detect CUDA / OPTIX GPU on Kaggle / Colab
    gpu_enabled = False
    if use_gpu:
        try:
            prefs = bpy.context.preferences.addons["cycles"].preferences
            for backend in ("OPTIX", "CUDA"):
                try:
                    prefs.compute_device_type = backend
                    prefs.get_devices()
                    devs = [d for d in prefs.devices if d.type == backend]
                    if devs:
                        for d in prefs.devices:
                            d.use = (d.type == backend)
                        scene.cycles.device = "GPU"
                        gpu_enabled = True
                        print(f"[CYCLES] Enabled GPU backend: {backend} ({len(devs)} device(s))", flush=True)
                        break
                except Exception:
                    continue
        except Exception:
            pass
    if not gpu_enabled:
        scene.cycles.device = "CPU"
        print("[CYCLES] Using CPU backend", flush=True)

    scene.render.resolution_x = res_x
    scene.render.resolution_y = res_y
    scene.render.resolution_percentage = 100
    scene.render.fps = fps
    scene.render.image_settings.file_format = "PNG"

    # AgX Color Management (Blender 4.0+/5.x), graceful Filmic fallback on 3.4
    try:
        scene.view_settings.view_transform = "AgX"
        try:
            scene.view_settings.look = "AgX - Medium High Contrast"
        except Exception:
            pass
    except Exception:
        scene.view_settings.view_transform = "Filmic"
        try:
            scene.view_settings.look = "Medium High Contrast"
        except Exception:
            pass
    scene.view_settings.exposure = 0.15

    # Subtle Compositor Glare (Fog Glow) for commercial rim highlights & cobalt emblem bloom
    try:
        scene.use_nodes = True
        nt = scene.node_tree
        nodes, links = nt.nodes, nt.links
        nodes.clear()
        rl = nodes.new("CompositorNodeRLayers")
        glare = nodes.new("CompositorNodeGlare")
        glare.glare_type = "FOG_GLOW"
        glare.quality = "MEDIUM"
        glare.threshold = 2.0
        glare.size = 6
        comp = nodes.new("CompositorNodeComposite")
        links.new(rl.outputs["Image"], glare.inputs["Image"])
        links.new(glare.outputs["Image"], comp.inputs["Image"])
    except Exception:
        pass


def setup_studio_environment(rim_hex, floor_z=-0.52, rim_energy=480.0, add_backlight_rim=False):
    scene = bpy.context.scene
    # Deep obsidian studio void world
    world = bpy.data.worlds.new("YamahaStudioWorld")
    scene.world = world
    world.use_nodes = True
    wn, wl = world.node_tree.nodes, world.node_tree.links
    wn.clear()
    wo = wn.new("ShaderNodeOutputWorld")
    bg = wn.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = (*hex_to_rgb("#04060B"), 1.0)
    bg.inputs["Strength"].default_value = 0.35
    wl.new(bg.outputs["Background"], wo.inputs["Surface"])

    # Dark glossy studio floor (#05060A) with subtle contact reflection
    bpy.ops.mesh.primitive_plane_add(size=16.0, location=(0.0, 0.0, floor_z))
    floor = bpy.context.active_object
    floor.name = "StudioFloor"
    m_floor = bpy.data.materials.new("StudioFloorMat")
    m_floor.use_nodes = True
    bsdf = m_floor.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*hex_to_rgb("#05060A"), 1.0)
    bsdf.inputs["Metallic"].default_value = 0.15
    bsdf.inputs["Roughness"].default_value = 0.24
    for cname in ("Coat Weight", "Clearcoat"):
        if cname in bsdf.inputs:
            bsdf.inputs[cname].default_value = 0.22
    floor.data.materials.append(m_floor)

    def add_area(name, loc, target, energy, color_rgb, size_x, size_y, hide_glossy=False):
        ld = bpy.data.lights.new(name, type="AREA")
        ld.shape = "RECTANGLE"
        ld.size = size_x
        ld.size_y = size_y
        ld.energy = energy
        ld.color = color_rgb
        lo = bpy.data.objects.new(name, ld)
        lo.location = loc
        direction = Vector(target) - Vector(loc)
        lo.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        lo.visible_camera = False
        if hide_glossy:
            lo.visible_glossy = False
        scene.collection.objects.link(lo)
        return lo

    # 3-Point Commercial Softbox Rig + Signature Colored Rim
    add_area("KeySoftbox", (-1.35, -1.65, 1.05), (0.0, 0.0, 0.12), 185.0, (1.0, 0.97, 0.93), 1.2, 2.2)
    add_area("FillStrip", (1.65, -1.35, 0.35), (0.0, 0.0, 0.10), 85.0, (0.78, 0.88, 1.0), 0.7, 2.4)
    rim_rgb = hex_to_rgb(rim_hex)
    add_area("SignatureRimL", (-1.05, 1.25, 0.55), (0.0, 0.0, 0.10), rim_energy, rim_rgb, 0.45, 2.2, hide_glossy=True)
    add_area("SignatureRimR", (1.10, 1.15, 0.25), (0.0, 0.0, 0.05), rim_energy * 0.75, rim_rgb, 0.40, 2.0, hide_glossy=True)
    add_area("TopKicker", (0.0, -0.35, 1.95), (0.0, 0.0, 0.15), 110.0, (0.95, 0.98, 1.0), 0.5, 1.2)

    if add_backlight_rim:
        add_area("HollowFrameBackRim", (0.0, 1.45, 0.18), (0.0, 0.0, 0.05), rim_energy * 1.25, rim_rgb, 0.9, 1.3, hide_glossy=True)


def import_glb_as_root(glb_path, name):
    before = set(bpy.context.scene.objects)
    bpy.ops.import_scene.gltf(filepath=glb_path)
    added = [o for o in bpy.context.scene.objects if o not in before]
    root = bpy.data.objects.new(name, None)
    bpy.context.scene.collection.objects.link(root)
    for o in added:
        if o.parent is None:
            o.parent = root
    return root


def create_tracked_camera(name, lens_mm, target_loc=(0.0, 0.0, 0.12)):
    scene = bpy.context.scene
    target = bpy.data.objects.new(f"{name}_Target", None)
    target.location = target_loc
    scene.collection.objects.link(target)

    cam_data = bpy.data.cameras.new(name)
    cam_data.lens = lens_mm
    cam_data.sensor_width = 36.0
    cam_data.clip_start = 0.02
    cam_data.clip_end = 100.0
    cam_obj = bpy.data.objects.new(name, cam_data)
    scene.collection.objects.link(cam_obj)

    trk = cam_obj.constraints.new(type="TRACK_TO")
    trk.target = target
    trk.track_axis = "TRACK_NEGATIVE_Z"
    trk.up_axis = "UP_Y"
    scene.camera = cam_obj
    return cam_obj, target


def ease_in_out(t):
    return t * t * (3.0 - 2.0 * t)


def render_clip(shot_key, frames_total, build_fn, fps=60):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    res_x, res_y = (540, 960) if args.mode == "lookdev" else (1080, 1920)
    samples = 14 if args.mode == "lookdev" else args.samples
    configure_render(res_x, res_y, fps, samples, use_gpu=(args.mode == "full"))

    build_fn(frames_total)

    scene = bpy.context.scene
    if args.mode == "lookdev":
        hero_f = 1 if shot_key == "g3d_05_carousel" else max(1, int(frames_total * 0.45))
        scene.frame_set(hero_f)
        out_png = os.path.join(args.out_dir, f"lookdev_{shot_key}.png")
        scene.render.filepath = out_png
        bpy.ops.render.render(write_still=True)
        print(f"[LOOKDEV] Rendered {out_png}", flush=True)
    else:
        frame_dir = os.path.join(args.out_dir, f"frames_{shot_key}")
        os.makedirs(frame_dir, exist_ok=True)
        if args.shard_count > 1:
            per = math.ceil(frames_total / args.shard_count)
            f_start = args.shard_idx * per + 1
            f_end = min(frames_total, (args.shard_idx + 1) * per)
        else:
            f_start, f_end = 1, frames_total
        if f_start > frames_total:
            print(f"[RENDER] Shard {args.shard_idx}/{args.shard_count} empty for {shot_key}, skipping.", flush=True)
            return
        scene.frame_start = f_start
        scene.frame_end = f_end
        scene.render.filepath = os.path.join(frame_dir, "frame_")
        print(f"[RENDER] Starting {shot_key}: frames {f_start}..{f_end}/{frames_total} @ {res_x}x{res_y} {fps}fps ({samples} spp)...", flush=True)
        bpy.ops.render.render(animation=True)
        if not args.skip_encode and args.shard_count == 1:
            mp4_path = os.path.join(args.out_dir, f"{shot_key}.mp4")
            cmd = [
                "ffmpeg", "-y", "-framerate", str(fps),
                "-i", os.path.join(frame_dir, "frame_%04d.png"),
                "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", mp4_path,
            ]
            subprocess.run(cmd, check=True)
            print(f"[MP4 DONE] {mp4_path}", flush=True)


def shot_01_pacifica(n_frames):
    setup_studio_environment("#00F0FF", floor_z=-0.34, rim_energy=520.0)
    root = import_glb_as_root(os.path.join(args.glb_dir, "pacifica_612viix.glb"), "Pacifica")
    root.location = (0.0, 0.0, 0.0)
    cam, tgt = create_tracked_camera("Cam_Pacifica", lens_mm=24.0, target_loc=(0.0, 0.0, 0.14))

    for f in range(1, n_frames + 1):
        u = (f - 1) / max(1, n_frames - 1)
        if u < 0.35:
            s = ease_in_out(u / 0.35)
            ang = math.radians(-22.0 + 14.0 * s)
            rad = 1.38 - 0.36 * s
            cz = -0.14 + 0.52 * s
            tz = 0.08 + 0.30 * s
        else:
            s = ease_in_out((u - 0.35) / 0.65)
            ang = math.radians(-8.0 + 180.0 * s)
            rad = 1.02 - 0.12 * math.sin(s * math.pi)
            cz = 0.38 - 0.44 * s
            tz = 0.38 - 0.46 * s
        cam.location = (math.sin(ang) * rad, -math.cos(ang) * rad, cz)
        tgt.location = (0.0, 0.0, tz)
        cam.keyframe_insert("location", frame=f)
        tgt.keyframe_insert("location", frame=f)


def shot_02_revstar(n_frames):
    setup_studio_environment("#FF4D2E", floor_z=-0.34, rim_energy=540.0)
    root = import_glb_as_root(os.path.join(args.glb_dir, "revstar_rss02t.glb"), "Revstar")
    root.rotation_euler = (math.radians(-6.0), math.radians(10.0), math.radians(-14.0))
    cam, tgt = create_tracked_camera("Cam_Revstar", lens_mm=35.0, target_loc=(0.0, 0.0, 0.06))

    for f in range(1, n_frames + 1):
        u = (f - 1) / max(1, n_frames - 1)
        s = ease_in_out(u)
        ang = math.radians(-48.0 + 96.0 * s)
        rad = 1.18 - 0.24 * math.sin(s * math.pi)
        cz = -0.22 + 0.56 * s
        tz = -0.10 + 0.24 * s
        cam.location = (math.sin(ang) * rad, -math.cos(ang) * rad, cz)
        tgt.location = (0.02 * math.sin(s * math.pi), 0.0, tz)
        cam.keyframe_insert("location", frame=f)
        tgt.keyframe_insert("location", frame=f)


def shot_03_ll16(n_frames):
    setup_studio_environment("#FFB347", floor_z=-0.36, rim_energy=520.0)
    root = import_glb_as_root(os.path.join(args.glb_dir, "ll16_are.glb"), "LL16")
    root.rotation_euler = (math.radians(-4.0), 0.0, math.radians(12.0))
    cam, tgt = create_tracked_camera("Cam_LL16", lens_mm=50.0, target_loc=(0.0, 0.0, 0.05))

    for f in range(1, n_frames + 1):
        u = (f - 1) / max(1, n_frames - 1)
        s = ease_in_out(u)
        ang = math.radians(28.0 - 52.0 * s)
        rad = 1.48 - 0.22 * math.sin(s * math.pi)
        cz = -0.20 + 0.58 * s
        tz = -0.06 + 0.26 * s
        cam.location = (math.sin(ang) * rad, -math.cos(ang) * rad, cz)
        tgt.location = (0.0, 0.0, tz)
        cam.keyframe_insert("location", frame=f)
        tgt.keyframe_insert("location", frame=f)


def shot_04_slg200s(n_frames):
    setup_studio_environment("#A855F7", floor_z=-0.42, rim_energy=620.0, add_backlight_rim=True)
    root = import_glb_as_root(os.path.join(args.glb_dir, "slg200s.glb"), "SLG200S")
    cam, tgt = create_tracked_camera("Cam_SLG", lens_mm=35.0, target_loc=(0.0, 0.0, 0.06))

    for f in range(1, n_frames + 1):
        u = (f - 1) / max(1, n_frames - 1)
        s = ease_in_out(u)
        root.rotation_euler = (
            math.radians(-12.0 + 24.0 * s),
            math.radians(-18.0 + 36.0 * s),
            math.radians(-26.0 + 56.0 * s),
        )
        root.location = (0.0, 0.0, 0.06 + 0.05 * math.sin(u * math.tau))
        root.keyframe_insert("rotation_euler", frame=f)
        root.keyframe_insert("location", frame=f)

        ang = math.radians(-24.0 + 48.0 * s)
        rad = 1.24 - 0.16 * math.sin(s * math.pi)
        cam.location = (math.sin(ang) * rad, -math.cos(ang) * rad, 0.08 + 0.14 * s)
        tgt.location = (0.0, 0.0, 0.08)
        cam.keyframe_insert("location", frame=f)
        tgt.keyframe_insert("location", frame=f)


def shot_05_carousel(n_frames):
    setup_studio_environment("#0055FF", floor_z=-0.38, rim_energy=480.0)
    carousel_rig = bpy.data.objects.new("CarouselRig", None)
    bpy.context.scene.collection.objects.link(carousel_rig)

    items = [
        ("pacifica_612viix.glb", "#00F0FF"),
        ("revstar_rss02t.glb", "#FF4D2E"),
        ("ll16_are.glb", "#FFB347"),
        ("slg200s.glb", "#A855F7"),
    ]
    R = 0.85
    for idx, (fname, hex_c) in enumerate(items):
        ang = idx * (math.tau / 4.0)
        g_root = import_glb_as_root(os.path.join(args.glb_dir, fname), f"Carousel_{idx}")
        g_root.parent = carousel_rig
        g_root.location = (math.sin(ang) * R, -math.cos(ang) * R, 0.08)
        g_root.rotation_euler = (0.0, 0.0, ang)

        ld = bpy.data.lights.new(f"SlotRim_{idx}", type="POINT")
        ld.energy = 75.0
        ld.color = hex_to_rgb(hex_c)
        ld.shadow_soft_size = 0.28
        lo = bpy.data.objects.new(f"SlotRim_{idx}", ld)
        lo.parent = carousel_rig
        lo.visible_camera = False
        lo.visible_glossy = False
        lo.location = (math.sin(ang) * (R - 0.32), -math.cos(ang) * (R - 0.32), 0.22)
        bpy.context.scene.collection.objects.link(lo)

    cam, tgt = create_tracked_camera("Cam_Carousel", lens_mm=36.0, target_loc=(0.0, -R, 0.18))
    cam.location = (0.0, -R - 1.58, 0.24)
    cam.keyframe_insert("location", frame=1)

    for f in range(1, n_frames + 1):
        u = (f - 1) / max(1, n_frames - 1)
        beat_f = u * 3.0
        b_idx = min(2, int(beat_f))
        b_frac = beat_f - b_idx
        snapped = b_idx + (ease_in_out(min(1.0, b_frac * 1.65)))
        carousel_rig.rotation_euler = (0.0, 0.0, -snapped * (math.pi * 0.5))
        carousel_rig.keyframe_insert("rotation_euler", frame=f)


def shot_06_emblem_lockup(n_frames):
    setup_studio_environment("#0055FF", floor_z=-0.55, rim_energy=680.0, add_backlight_rim=True)
    root = import_glb_as_root(os.path.join(args.glb_dir, "yamaha_tuning_fork_emblem.glb"), "YamahaEmblem")
    cam, tgt = create_tracked_camera("Cam_Emblem", lens_mm=45.0, target_loc=(0.0, 0.0, 0.0))

    for f in range(1, n_frames + 1):
        u = (f - 1) / max(1, n_frames - 1)
        s = ease_in_out(u)
        root.rotation_euler = (
            math.radians(18.0 * (1.0 - s)),
            0.0,
            math.radians(-42.0 * (1.0 - s)),
        )
        root.location = (0.0, 0.25 * (1.0 - s), -0.06 * (1.0 - s))
        root.keyframe_insert("rotation_euler", frame=f)
        root.keyframe_insert("location", frame=f)

        cam.location = (0.28 * (1.0 - s), -1.65 + 0.32 * s, -0.18 * (1.0 - s))
        tgt.location = (0.0, 0.0, 0.0)
        cam.keyframe_insert("location", frame=f)
        tgt.keyframe_insert("location", frame=f)


SHOTS = {
    "g3d_01_pacifica": (229, shot_01_pacifica),
    "g3d_02_revstar": (229, shot_02_revstar),
    "g3d_03_ll16": (229, shot_03_ll16),
    "g3d_04_slg200s": (171, shot_04_slg200s),
    "g3d_05_carousel": (143, shot_05_carousel),
    "g3d_06_emblem_lockup": (151, shot_06_emblem_lockup),
}

if __name__ == "__main__":
    selected = list(SHOTS.keys()) if args.shots == "all" else [s.strip() for s in args.shots.split(",")]
    for key in selected:
        nf, fn = SHOTS[key]
        render_clip(key, nf, fn, fps=60)
    print("ALL SELECTED SHOTS COMPLETE!", flush=True)
