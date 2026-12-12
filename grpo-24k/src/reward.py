# -*- coding: utf-8 -*-
"""Rule-based reward v0 for the Blender agent.

Five components, matching the design:

    R_run     0.10  hard gate: script executes, scene valid, frames non-empty
    R_struct  0.35  object count / faces / animation / motion / framing / detail
    R_task    0.35  keyword coverage + whether requested action exists
    R_visual  0.15  frame contrast / non-background coverage / framing
    R_eff     0.05  tool calls, duplicate commands, script size, render time

A VLM judge will replace most of R_task and part of R_visual later; the
interface is intentionally a plain dict so it can be swapped in without
touching the trainer.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "with", "without", "in", "on", "at", "of", "to",
    "from", "for", "by", "as", "is", "are", "was", "were", "be", "been", "being", "it",
    "its", "this", "that", "these", "those", "there", "here", "which", "who", "whom",
    "whose", "what", "when", "where", "while", "into", "onto", "over", "under", "about",
    "around", "through", "during", "before", "after", "then", "than", "also", "can",
    "could", "may", "might", "will", "would", "should", "has", "have", "had", "do",
    "does", "did", "not", "no", "yes", "very", "more", "most", "some", "any", "each",
    "other", "another", "such", "only", "just", "like", "appears", "seen", "shows",
    "video", "scene", "moment", "likely", "suggests", "suggest", "background",
    "foreground", "focus", "main", "small", "large", "white", "black", "red", "blue",
    "green", "yellow", "gray", "grey", "brown", "color", "colored",
    # Spatial relations are hard to match to object names; leave them out of
    # the keyword coverage score.  Structure/framing handles them instead.
    "front", "back", "left", "right", "behind", "above", "below", "near",
    "next", "side", "top", "bottom", "middle", "center", "centre", "across",
    "along", "toward", "towards", "away", "inside", "outside", "between",
    "among", "against", "onto", "upon", "off", "down", "up", "out",
}

# Simple synonym expansion for common scene words.  This is a v0 stand-in for
# the VLM checklist; it lets a valid "standing man" match legs/feet even when
# the object is not literally named "standing".
SYNONYMS = {
    "standing": ("stand", "leg", "foot", "feet", "man", "person", "human"),
    "sitting": ("sit", "chair", "seat", "man", "person"),
    "walking": ("walk", "leg", "foot", "feet", "man", "person"),
    "running": ("run", "leg", "foot", "feet", "man", "person"),
    "driving": ("drive", "wheel", "vehicle", "tractor", "car", "truck", "seat"),
    "riding": ("ride", "wheel", "vehicle", "bicycle", "bike", "horse"),
    "holding": ("hold", "hand", "arm", "grip"),
    "wearing": ("wear", "jacket", "shirt", "hat", "helmet", "clothes"),
    "woman": ("woman", "female", "lady", "girl", "person"),
    "man": ("man", "male", "guy", "boy", "person"),
    "person": ("person", "man", "woman", "human", "people"),
    "tractor": ("tractor", "wheel", "vehicle", "machine"),
    "car": ("car", "vehicle", "wheel"),
    "house": ("house", "building", "wall", "roof"),
    "building": ("building", "house", "wall", "roof", "tower"),
}

ACTION_VERBS = {
    "moving", "move", "moves", "driving", "drive", "drives", "walking", "walk",
    "running", "run", "jumping", "jump", "spinning", "spin", "rotating", "rotate",
    "turning", "turn", "opening", "open", "closing", "close", "lifting", "lift",
    "pressing", "press", "pulling", "pull", "pushing", "push", "pouring", "pour",
    "flying", "fly", "swimming", "swim", "dancing", "dance", "rolling", "roll",
    "swinging", "swing", "waving", "wave", "hitting", "hit", "cutting", "cut",
    "digging", "dig", "carrying", "carry", "throwing", "throw", "catching", "catch",
    "climbing", "climb", "falling", "fall", "rising", "rise", "bouncing", "bounce",
    "typing", "type", "playing", "play", "riding", "ride", "operating", "operate",
}


def _clamp(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, value))


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z][a-zA-Z0-9_-]+", text.lower())


def keywords_of(description: str, limit: int = 24) -> list[str]:
    seen = set()
    out = []
    for tok in _tokens(description):
        if len(tok) < 3 or tok in STOPWORDS or tok in seen:
            continue
        seen.add(tok)
        out.append(tok)
        if len(out) >= limit:
            break
    return out


def _as_dict(result) -> dict:
    if isinstance(result, dict):
        return result
    out = {
        "ok": getattr(result, "ok", False),
        "mode": getattr(result, "mode", "fast"),
        "seconds": getattr(result, "seconds", 0.0),
        "scene": getattr(result, "scene", {}) or {},
        "frames": getattr(result, "frames", []) or [],
        "video": getattr(result, "video", None) or {},
        "error": getattr(result, "error", None),
    }
    return out


def compute_reward(
    result,
    description: str,
    tool_calls: list[str] | None = None,
    script_text: str = "",
    static_ok: bool = True,
    mode: str | None = None,
) -> dict:
    payload = _as_dict(result)
    scene = payload.get("scene") or {}
    video = payload.get("video") or scene.get("video") or {}
    mode = mode or payload.get("mode") or "fast"
    tool_calls = tool_calls or []

    n_mesh = int(scene.get("n_mesh_objects") or 0)
    n_faces = int(scene.get("n_faces_evaluated") or 0)
    animated = scene.get("animated_objects") or []
    n_moving = int(scene.get("n_moving_meshes") or 0)
    mesh_names = scene.get("mesh_names") or list((scene.get("moving_mesh_world_positions") or {}).keys())
    frame_stats = scene.get("frame_stats") or []
    outside = scene.get("mesh_origins_outside_camera_view") or {}
    sampled = scene.get("sampled_frames") or []

    n_empty = sum(
        1 for st in frame_stats if float(st.get("std") or 0.0) < 1e-3 or float(st.get("nonbg") or 0.0) < 0.005
    )
    camera_ok = bool(scene.get("camera"))
    scene_ok = n_mesh >= 2 and n_faces >= 100
    frame_range = scene.get("frame_range") or [0, 0]
    try:
        n_scene_frames = int(frame_range[1]) - int(frame_range[0]) + 1
    except Exception:
        n_scene_frames = 0
    frame_range_ok = 120 <= n_scene_frames <= 240
    render = scene.get("render") or {}
    try:
        render_spec_ok = (
            int(render.get("resolution_x") or 0) == 1280
            and int(render.get("resolution_y") or 0) == 720
            and int(render.get("resolution_percentage") or 0) == 100
            and abs(float(render.get("fps") or 0.0) - 24.0) < 1e-3
            and str(render.get("engine") or "") == "BLENDER_WORKBENCH"
        )
    except Exception:
        render_spec_ok = False
    if mode == "norender":
        # Geometry-only mode: no pixels were produced, so the scene and camera
        # are the gate.  The render contract itself is checked statically.
        frames_ok = scene_ok and camera_ok
    else:
        frames_ok = len(frame_stats) >= 1 and n_empty == 0
    if mode == "full":
        n_video_frames = int(video.get("n_frames") or 0)
        video_ok = bool(video.get("exists")) and int(video.get("bytes") or 0) > 10_000
        if n_video_frames:
            video_ok = video_ok and 120 <= n_video_frames <= 240
    else:
        video_ok = True  # fast mode validates frames; full video is checked on submit
    exec_ok = bool(payload.get("ok"))

    hard = {
        "exec_ok": exec_ok,
        "camera_ok": camera_ok,
        "scene_ok": scene_ok,
        "frames_ok": frames_ok,
        "frame_range_ok": frame_range_ok,
        "render_spec_ok": render_spec_ok,
        "script_ok": bool(static_ok),
        "video_ok": video_ok,
    }
    hard_ok = all(hard.values())

    # ------------------------------------------------------------- R_struct
    mesh_score = _clamp((n_mesh - 2) / 18.0)
    if n_faces < 1000:
        face_score = 0.0
    elif n_faces < 5000:
        face_score = 0.3
    elif n_faces <= 50000:
        face_score = 0.6 + 0.4 * (n_faces - 5000) / 45000.0
    elif n_faces <= 500000:
        face_score = 1.0
    else:
        face_score = _clamp(1.0 - (n_faces - 500000) / 500000.0)
    anim_score = 1.0 if animated else 0.0
    move_score = _clamp(n_moving / 3.0)
    if outside:
        bad_fracs = []
        for desc in outside.values():
            m = re.match(r"(\d+)\s+of\s+(\d+)", str(desc))
            if m and int(m.group(2)):
                bad_fracs.append(int(m.group(1)) / int(m.group(2)))
        outside_ratio = sum(bad_fracs) / max(1, len(bad_fracs))
    else:
        outside_ratio = 0.0
    n_visible = int(scene.get("n_visible_meshes") or 0)
    visible_score = _clamp(n_visible / max(1, n_mesh))
    # AABB-center visibility is the reliable framing signal; the origin-based
    # "outside" list is kept only as a diagnostic (many procedural objects keep
    # their origin at the world origin, and AABB overlaps are too coarse).
    framing_score = visible_score
    detail_score = _clamp(n_mesh / 30.0)
    overlaps = scene.get("aabb_overlap_pairs") or []
    overlap_penalty = _clamp(len(overlaps) / 10.0)  # diagnostic only
    r_struct = (
        0.15 * mesh_score
        + 0.25 * face_score
        + 0.15 * anim_score
        + 0.15 * move_score
        + 0.15 * visible_score
        + 0.15 * detail_score
    )

    # --------------------------------------------------------------- R_task
    kws = keywords_of(description)
    name_blob = " ".join(mesh_names).lower()
    moving_blob = " ".join((scene.get("moving_mesh_world_positions") or {}).keys()).lower()
    def _match(k: str) -> bool:
        if k in name_blob or k in moving_blob:
            return True
        return any(s in name_blob or s in moving_blob for s in SYNONYMS.get(k, ()))

    matched = [k for k in kws if _match(k)]
    coverage = _clamp(len(matched) / max(3.0, min(len(kws), 8.0)))
    action_expected = any(t in ACTION_VERBS for t in _tokens(description))
    if not action_expected:
        action_score = 0.7
    elif n_moving >= 1:
        action_score = 1.0
    else:
        action_score = 0.0
    r_task = 0.7 * coverage + 0.3 * action_score

    # ------------------------------------------------------------- R_visual
    if frame_stats:
        contrast = sum(float(st.get("std") or 0.0) for st in frame_stats) / len(frame_stats)
        nonbg = sum(float(st.get("nonbg") or 0.0) for st in frame_stats) / len(frame_stats)
        contrast_score = _clamp(contrast / 0.12)
        nonbg_score = _clamp(nonbg / 0.25)
        r_visual = 0.4 * contrast_score + 0.3 * nonbg_score + 0.3 * framing_score
    else:
        # No-render mode: visual signal is geometric, not pixel-based.
        contrast, nonbg = 0.0, 0.0
        contrast_score = nonbg_score = 0.0
        r_visual = visible_score

    # ---------------------------------------------------------------- R_eff
    n_calls = len(tool_calls)
    repeated = 0
    counts: dict[str, int] = {}
    for c in tool_calls:
        counts[c] = counts.get(c, 0) + 1
    for c, n in counts.items():
        if c != "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT":
            repeated += max(0, n - 1)
    calls_score = 1.0 if n_calls <= 12 else _clamp(1.0 - (n_calls - 12) / 12.0)
    repeat_score = _clamp(1.0 - repeated / 3.0)
    script_bytes = len(script_text.encode("utf-8")) if script_text else 0
    script_score = 1.0 if script_bytes <= 60000 else _clamp(1.0 - (script_bytes - 60000) / 140000.0)
    seconds = float(payload.get("seconds") or 0.0)
    time_score = 1.0 if seconds <= 120 else _clamp(1.0 - (seconds - 120) / 300.0)
    r_eff = (calls_score + repeat_score + script_score + time_score) / 4.0

    components = {
        "R_run": 0.10 if hard_ok else 0.0,
        "R_struct": r_struct,
        "R_task": r_task,
        "R_visual": r_visual,
        "R_eff": r_eff,
    }
    total = (
        0.10 * components["R_run"]
        + 0.45 * r_struct
        + 0.35 * r_task
        + 0.05 * r_visual
        + 0.05 * r_eff
    )

    caps = []
    if not exec_ok:
        total = 0.0
        caps.append("execution_failed")
    elif not hard["script_ok"]:
        total = min(total, 0.05)
        caps.append("script_check_failed")
    elif not scene_ok or n_empty:
        total = min(total, 0.15)
        caps.append("degenerate_scene_or_empty_frames")
    elif coverage < 0.3:
        total = min(total, 0.35)
        caps.append("core_entity_coverage_below_30pct")
    elif action_expected and n_moving == 0:
        total = min(total, 0.50)
        caps.append("action_expected_but_no_motion")

    return {
        "reward": round(float(total), 6),
        "components": {k: round(float(v), 6) for k, v in components.items()},
        "hard_gates": hard,
        "caps_applied": caps,
        "details": {
            "n_mesh_objects": n_mesh,
            "n_faces_evaluated": n_faces,
            "n_animated_objects": len(animated),
            "n_moving_meshes": n_moving,
            "n_visible_meshes": n_visible,
            "n_sampled_frames": len(sampled),
            "n_scene_frames": n_scene_frames,
            "n_empty_frames": n_empty,
            "n_aabb_overlaps": len(overlaps),
            "overlap_penalty": round(overlap_penalty, 4),
            "visible_score": round(visible_score, 4),
            "contrast": round(contrast, 6),
            "nonbg": round(nonbg, 6),
            "outside_ratio": round(outside_ratio, 6),
            "keywords": kws,
            "keywords_matched": matched,
            "coverage": round(coverage, 4),
            "action_expected": action_expected,
            "n_tool_calls": n_calls,
            "n_repeated_commands": repeated,
            "script_bytes": script_bytes,
            "seconds": round(seconds, 3),
            "mode": mode,
        },
    }


def _cli():
    ap = argparse.ArgumentParser()
    ap.add_argument("--result", required=True, help="result.json produced by blender_runner.py")
    ap.add_argument("--description", required=True)
    ap.add_argument("--script", default="")
    ap.add_argument("--static-ok", action="store_true")
    ap.add_argument("--calls", default="", help="commands separated by ||")
    args = ap.parse_args()
    payload = json.loads(Path(args.result).read_text(encoding="utf-8"))
    calls = [c.strip() for c in args.calls.split("||") if c.strip()] if args.calls else []
    script = Path(args.script).read_text(encoding="utf-8") if args.script else ""
    out = compute_reward(payload, args.description, calls, script, args.static_ok)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    _cli()
