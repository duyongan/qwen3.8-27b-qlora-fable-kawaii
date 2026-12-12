# -*- coding: utf-8 -*-
"""Runs *inside* Blender.

Usage:
    blender --background --factory-startup --python blender_runner.py -- \
        --main main.py --mode fast --frames 8 --result result.json

fast mode replaces the final `bpy.ops.render.render(animation=True)` with a
hook that renders 8 evenly spaced still frames at 50% resolution, then
reports a scene summary.  full mode executes main.py unchanged and reads
output.mp4 with Blender's own movie-clip API (no ffmpeg needed).

The result is printed as:
    __RL_RESULT__{"ok": true, ...}
and written to --result.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
import traceback
from pathlib import Path

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector

RESULT_MARKER = "__RL_RESULT__"
_RENDER_CALL = re.compile(r"bpy\.ops\.render\.render\s*\(\s*animation\s*=\s*True\s*\)")
_RENDER_CALL_PLAIN = re.compile(r"bpy\.ops\.render\.render\s*\(\s*\)")


def parse_args():
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    p = argparse.ArgumentParser()
    p.add_argument("--main", required=True)
    p.add_argument("--mode", choices=("norender", "fast", "full"), default="norender")
    p.add_argument("--frames", type=int, default=8)
    p.add_argument("--result", required=True)
    return p.parse_args(argv)


def _sampled_frames(scene, n):
    start, end = int(scene.frame_start), int(scene.frame_end)
    if end < start:
        start, end = 1, 1
    if n <= 1 or end == start:
        return [start]
    # Include both endpoints.
    return sorted({int(round(start + i * (end - start) / (n - 1))) for i in range(n)})


def _frame_stats(path: Path) -> dict:
    """Cheap image statistics using Blender's image loader (no PIL)."""
    img = bpy.data.images.load(str(path), check_existing=False)
    try:
        w, h = int(img.size[0]), int(img.size[1])
        px = img.pixels[:]
        n = w * h
        step = max(1, n // 20000)
        # Use the first sampled pixel as the background reference.
        br, bg, bb = px[0], px[1], px[2]
        vals = []
        nonbg = 0
        total = 0
        for i in range(0, n, step):
            j = 4 * i
            r, g, b = px[j], px[j + 1], px[j + 2]
            lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
            vals.append(lum)
            total += 1
            if abs(r - br) + abs(g - bg) + abs(b - bb) > 0.05:
                nonbg += 1
        mean = sum(vals) / max(1, len(vals))
        var = sum((v - mean) ** 2 for v in vals) / max(1, len(vals))
        return {
            "width": w,
            "height": h,
            "mean": round(mean, 6),
            "std": round(math.sqrt(var), 6),
            "nonbg": round(nonbg / max(1, total), 6),
        }
    finally:
        bpy.data.images.remove(img)


def _render_stills(scene, frames, out_dir: Path, resolution_percentage: int = 50):
    out_dir.mkdir(parents=True, exist_ok=True)
    old_pct = scene.render.resolution_percentage
    old_fmt = scene.render.image_settings.file_format
    old_path = scene.render.filepath
    scene.render.resolution_percentage = resolution_percentage
    scene.render.image_settings.file_format = "PNG"
    paths = []
    try:
        for idx, f in enumerate(frames):
            scene.frame_set(int(f))
            path = out_dir / f"frame_{idx + 1:02d}_f{int(f):04d}.png"
            scene.render.filepath = str(path)
            bpy.ops.render.render(write_still=True)
            paths.append(str(path))
    finally:
        scene.render.resolution_percentage = old_pct
        scene.render.image_settings.file_format = old_fmt
        scene.render.filepath = old_path
    return paths


def _mesh_face_count(obj, depsgraph) -> int:
    try:
        eo = obj.evaluated_get(depsgraph)
        me = eo.to_mesh()
        try:
            return len(me.polygons)
        finally:
            eo.to_mesh_clear()
    except Exception:
        return 0


def _world_aabb(obj):
    corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    xs = [c.x for c in corners]
    ys = [c.y for c in corners]
    zs = [c.z for c in corners]
    return [min(xs), min(ys), min(zs)], [max(xs), max(ys), max(zs)]


def _is_ancestor(a, b) -> bool:
    p = b.parent
    while p is not None:
        if p == a:
            return True
        p = p.parent
    return False


def _aabb_overlap(a, b):
    lo = [max(a[0][i], b[0][i]) for i in range(3)]
    hi = [min(a[1][i], b[1][i]) for i in range(3)]
    dims = [hi[i] - lo[i] for i in range(3)]
    if min(dims) <= 0.0:
        return 0.0, 0.0
    vol = dims[0] * dims[1] * dims[2]
    va = (a[1][0] - a[0][0]) * (a[1][1] - a[0][1]) * (a[1][2] - a[0][2])
    vb = (b[1][0] - b[0][0]) * (b[1][1] - b[0][1]) * (b[1][2] - b[0][2])
    ratio = vol / max(1e-9, min(va, vb))
    return vol, ratio


def summarize(scene, sampled_frames, frame_stats, video_info, mode, seconds):
    depsgraph = bpy.context.evaluated_depsgraph_get()
    objects_by_type = {}
    n_faces = 0
    mesh_names = []
    mesh_faces = {}
    for obj in bpy.data.objects:
        objects_by_type[obj.type] = objects_by_type.get(obj.type, 0) + 1
        if obj.type == "MESH":
            mesh_names.append(obj.name)
            faces = _mesh_face_count(obj, depsgraph)
            mesh_faces[obj.name] = faces
            n_faces += faces

    animated = []
    for obj in bpy.data.objects:
        ad = obj.animation_data
        if ad is not None and (ad.action is not None or ad.drivers or ad.nla_tracks):
            animated.append(obj.name)

    # World positions at the sampled frames.
    pos_by_obj = {name: [] for name in mesh_names}
    for f in sampled_frames:
        scene.frame_set(int(f))
        bpy.context.view_layer.update()
        for name in mesh_names:
            obj = bpy.data.objects.get(name)
            if obj is None:
                continue
            t = obj.matrix_world.translation
            pos_by_obj[name].append([int(f), round(t.x, 4), round(t.y, 4), round(t.z, 4)])

    moving = {}
    for name, rows in pos_by_obj.items():
        if len(rows) < 2:
            continue
        x0, y0, z0 = rows[0][1], rows[0][2], rows[0][3]
        dist = max(math.sqrt((r[1] - x0) ** 2 + (r[2] - y0) ** 2 + (r[3] - z0) ** 2) for r in rows)
        if dist > 1e-4:
            moving[name] = rows
    # Keep the JSON bounded.
    if len(moving) > 40:
        moving = dict(sorted(moving.items(), key=lambda kv: -len(kv[1]))[:40])

    camera = scene.camera
    outside = {}
    visible = set()
    # Use the AABB center rather than the origin: many procedural objects keep
    # their origin at the world origin, which would make framing checks useless.
    if camera is not None:
        for f in sampled_frames:
            scene.frame_set(int(f))
            bpy.context.view_layer.update()
            for name in mesh_names:
                obj = bpy.data.objects.get(name)
                if obj is None:
                    continue
                try:
                    lo, hi = _world_aabb(obj)
                except Exception:
                    continue
                center = Vector(((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2))
                co = world_to_camera_view(scene, camera, center)
                in_view = 0.0 <= co.x <= 1.0 and 0.0 <= co.y <= 1.0 and co.z > 0.0
                if in_view:
                    visible.add(name)
                else:
                    outside.setdefault(name, 0)
                    outside[name] += 1
    if len(outside) > 40:
        outside = dict(sorted(outside.items(), key=lambda kv: -kv[1])[:40])
    outside_str = {k: f"{v} of {len(sampled_frames)} sampled frames" for k, v in outside.items()}

    # AABBs and coarse overlap diagnostics at the last sampled frame.
    scene.frame_set(int(sampled_frames[-1]) if sampled_frames else int(scene.frame_start))
    bpy.context.view_layer.update()
    aabbs = {}
    mesh_stats = []
    for name in mesh_names:
        obj = bpy.data.objects.get(name)
        if obj is None:
            continue
        try:
            lo, hi = _world_aabb(obj)
        except Exception:
            continue
        aabbs[name] = (lo, hi)
        mesh_stats.append(
            {
                "name": name,
                "faces": mesh_faces.get(name, 0),
                "dims": [round(hi[i] - lo[i], 4) for i in range(3)],
            }
        )
    mesh_stats.sort(key=lambda row: -row["faces"])
    mesh_stats = mesh_stats[:80]

    scene_bbox = None
    if aabbs:
        los = [v[0] for v in aabbs.values()]
        his = [v[1] for v in aabbs.values()]
        scene_bbox = {
            "min": [round(min(v[i] for v in los), 4) for i in range(3)],
            "max": [round(max(v[i] for v in his), 4) for i in range(3)],
        }

    overlaps = []
    names = list(aabbs)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a = bpy.data.objects.get(names[i])
            b = bpy.data.objects.get(names[j])
            if a is None or b is None:
                continue
            if _is_ancestor(a, b) or _is_ancestor(b, a):
                continue
            vol, ratio = _aabb_overlap(aabbs[names[i]], aabbs[names[j]])
            if vol > 1e-4 and ratio > 0.05:
                overlaps.append({"a": names[i], "b": names[j], "volume": round(vol, 6), "ratio": round(ratio, 4)})
    overlaps.sort(key=lambda row: -row["ratio"])
    overlaps = overlaps[:40]

    summary = {
        "frame_range": [int(scene.frame_start), int(scene.frame_end)],
        "fps": float(scene.render.fps) / max(1.0, float(scene.render.fps_base)),
        "render": {
            "engine": scene.render.engine,
            "resolution_x": int(scene.render.resolution_x),
            "resolution_y": int(scene.render.resolution_y),
            "resolution_percentage": int(scene.render.resolution_percentage),
            "fps": float(scene.render.fps) / max(1.0, float(scene.render.fps_base)),
        },
        "camera": camera.name if camera is not None else None,
        "objects_by_type": objects_by_type,
        "mesh_names": mesh_names[:150],
        "n_mesh_objects": len(mesh_names),
        "n_faces_evaluated": n_faces,
        "animated_objects": animated[:80],
        "sampled_frames": sampled_frames,
        "n_moving_meshes": len(moving),
        "moving_mesh_world_positions": moving,
        "mesh_origins_outside_camera_view": outside_str,
        "n_visible_meshes": len(visible),
        "scene_bbox": scene_bbox,
        "aabb_overlap_pairs": overlaps,
        "mesh_stats": mesh_stats,
        "render_mode": mode,
        "render_seconds": round(seconds, 3),
        "frame_stats": frame_stats,
        "video": video_info,
    }
    return summary


def _video_info(path: Path):
    if not path.exists():
        return {"exists": False, "bytes": 0}
    info = {"exists": True, "bytes": path.stat().st_size}
    try:
        clip = bpy.data.movieclips.load(str(path))
        try:
            info.update(
                {
                    "n_frames": int(getattr(clip, "frame_duration", 0) or 0),
                    "width": int(clip.size[0]) if clip.size else 0,
                    "height": int(clip.size[1]) if clip.size else 0,
                    "fps": float(getattr(clip, "fps", 0.0) or 0.0),
                }
            )
        finally:
            bpy.data.movieclips.remove(clip)
    except Exception as exc:  # noqa: BLE001
        info["probe_error"] = f"{type(exc).__name__}: {exc}"
    return info


def main():
    args = parse_args()
    main_path = Path(args.main).resolve()
    result_path = Path(args.result).resolve()
    cwd = Path.cwd()
    started = time.time()
    payload = {
        "ok": False,
        "mode": args.mode,
        "seconds": 0.0,
        "error": None,
        "frames": [],
        "scene": None,
        "traceback": None,
    }
    try:
        src = main_path.read_text(encoding="utf-8")
        scene = bpy.context.scene
        called = {"fast": False, "norender": False}

        if args.mode == "norender":
            # Training mode: build the whole scene, but skip the expensive
            # 120-240 frame render.  The reward is computed from geometry.
            def __rl_no_render__():
                called["norender"] = True

            patched, n = _RENDER_CALL.subn("__rl_no_render__()", src)
            if n == 0:
                patched, n = _RENDER_CALL_PLAIN.subn("__rl_no_render__()", patched)
            globals_dict = {
                "__name__": "__main__",
                "__file__": str(main_path),
                "__rl_no_render__": __rl_no_render__,
            }
            exec(compile(patched, str(main_path), "exec"), globals_dict)
            if not called["norender"]:
                __rl_no_render__()
            sc = bpy.context.scene
            frames = _sampled_frames(sc, args.frames)
            payload["scene"] = summarize(
                sc,
                frames,
                [],
                {"exists": False, "bytes": 0, "norender": True},
                "norender",
                time.time() - started,
            )
        elif args.mode == "fast":
            frames = _sampled_frames(scene, args.frames)
            frame_paths = []

            def __rl_fast_render__():
                if called["fast"]:
                    return
                called["fast"] = True
                # Re-read the scene: main.py may have called read_factory_settings.
                sc = bpy.context.scene
                fs = _sampled_frames(sc, args.frames)
                frame_paths.extend(_render_stills(sc, fs, cwd / "frames"))
                payload["fast_frames"] = fs

            patched, n = _RENDER_CALL.subn("__rl_fast_render__()", src)
            if n == 0:
                patched, n = _RENDER_CALL_PLAIN.subn("__rl_fast_render__()", patched)
            globals_dict = {
                "__name__": "__main__",
                "__file__": str(main_path),
                "__rl_fast_render__": __rl_fast_render__,
            }
            exec(compile(patched, str(main_path), "exec"), globals_dict)
            if not called["fast"]:
                __rl_fast_render__()

            stats = []
            for p in frame_paths:
                st = _frame_stats(Path(p))
                st["path"] = p
                stats.append(st)
            payload["frames"] = [p for p in frame_paths]
            payload["scene"] = summarize(
                bpy.context.scene,
                payload.get("fast_frames", frames),
                stats,
                {"exists": False, "bytes": 0, "fast_mode": True},
                "fast",
                time.time() - started,
            )
        else:
            globals_dict = {"__name__": "__main__", "__file__": str(main_path)}
            exec(compile(src, str(main_path), "exec"), globals_dict)
            mp4 = cwd / "output.mp4"
            video = _video_info(mp4)
            scene = bpy.context.scene
            frames = _sampled_frames(scene, args.frames)
            frame_paths = _render_stills(scene, frames, cwd / "frames_full")
            stats = []
            for p in frame_paths:
                st = _frame_stats(Path(p))
                st["path"] = p
                stats.append(st)
            payload["frames"] = frame_paths
            payload["scene"] = summarize(
                scene,
                frames,
                stats,
                video,
                "full",
                time.time() - started,
            )

        payload["ok"] = True
    except BaseException as exc:  # noqa: BLE001 - capture script failures
        payload["error"] = f"{type(exc).__name__}: {exc}"
        payload["traceback"] = traceback.format_exc()
    finally:
        payload["seconds"] = round(time.time() - started, 3)
        text = RESULT_MARKER + json.dumps(payload, ensure_ascii=False)
        print(text, flush=True)
        try:
            result_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass


if __name__ == "__main__":
    main()
