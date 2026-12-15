# -*- coding: utf-8 -*-
"""Sandboxed tool execution for the Blender agent RL rollout.

The policy talks to one bash tool.  This module implements the small,
auditable command set used by the SFT trajectories:

    cat <<'EOF' > main.py ... EOF   write the script
    check_script main.py             AST static check
    run_blender main.py              fast Blender execution + scene summary
    sed -i 's/.../.../' main.py      small fixes
    ls / pwd / cat / head / tail / grep / wc / sed -n main.py  read-only
    echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT

Everything else is blocked and returned as a tool error.  Blender runs in a
subprocess with a hard timeout.  `main.py` itself is untrusted; the static
check rejects the imports/calls the task contract forbids.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import shlex
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNNER_SCRIPT = HERE / "blender_runner.py"
RESULT_MARKER = "__RL_RESULT__"

FORBIDDEN_IMPORTS = {
    "subprocess",
    "socket",
    "shutil",
    "urllib",
    "http",
    "requests",
    "ftplib",
    "telnetlib",
    "paramiko",
    "ctypes",
    "importlib",
    "multiprocessing",
    "pty",
}

FORBIDDEN_ATTR_CALLS = {
    "os.system",
    "os.popen",
    "os.exec",
    "os.execv",
    "os.execve",
    "os.execl",
    "os.spawn",
    "os.fork",
    "os.kill",
    "os.remove",
    "os.unlink",
    "os.rmdir",
    "os.removedirs",
    "os.rename",
    "os.replace",
    "os.chmod",
    "os.chown",
    "bpy.ops.wm.save_as_mainfile",
    "bpy.ops.wm.save_mainfile",
    "bpy.ops.wm.quit_blender",
}

FORBIDDEN_NAMES = {"eval", "exec", "compile", "__import__", "open"}

REQUIRED_SNIPPETS = (
    ("bpy", "does not use bpy"),
    ("camera", "does not set a camera"),
    ("BLENDER_WORKBENCH", "does not use BLENDER_WORKBENCH"),
    ("bpy.ops.render.render", "does not call bpy.ops.render.render"),
    ("output.mp4", "does not write output.mp4"),
    ("FFMPEG", "does not set the FFMPEG output format"),
    ("MPEG4", "does not set MPEG4"),
    ("H264", "does not set H264"),
    ("resolution_x", "does not set resolution_x"),
    ("resolution_y", "does not set resolution_y"),
    ("fps", "does not set fps"),
    ("frame_start", "does not set frame_start"),
    ("frame_end", "does not set frame_end"),
)

MAX_SCRIPT_BYTES = 400_000
MAX_TOOL_CALLS = 12


@dataclass
class StaticCheck:
    ok: bool
    problems: list[str] = field(default_factory=list)
    stats: dict = field(default_factory=dict)

    def report(self) -> str:
        stats = json.dumps(self.stats, ensure_ascii=False)
        if self.ok:
            return f"STATIC CHECK PASSED\nstats: {stats}"
        lines = ["STATIC CHECK FAILED"]
        lines.extend(f"problem: {p}" for p in self.problems)
        lines.append(f"stats: {stats}")
        return "\n".join(lines)


@dataclass
class RunResult:
    ok: bool
    mode: str
    returncode: int | None
    seconds: float
    scene: dict | None = None
    frames: list[str] = field(default_factory=list)
    video: dict | None = None
    error: str | None = None
    traceback: str | None = None
    stdout: str = ""
    stderr: str = ""
    timed_out: bool = False


def _call_name(node: ast.AST) -> str | None:
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return None


def check_script_text(text: str) -> StaticCheck:
    problems: list[str] = []
    stats = {
        "lines": text.count("\n") + 1,
        "bytes": len(text.encode("utf-8")),
        "n_bpy_ops_calls": text.count("bpy.ops."),
    }
    if stats["bytes"] > MAX_SCRIPT_BYTES:
        problems.append(f"script too large: {stats['bytes']} bytes > {MAX_SCRIPT_BYTES}")
    try:
        tree = ast.parse(text)
    except SyntaxError as exc:
        problems.append(f"syntax error line {exc.lineno}: {exc.msg}")
        return StaticCheck(False, problems, stats)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in FORBIDDEN_IMPORTS:
                    problems.append(f"forbidden import: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root in FORBIDDEN_IMPORTS:
                problems.append(f"forbidden import: from {node.module}")
        elif isinstance(node, ast.Call):
            name = _call_name(node.func)
            if name is not None:
                if name in FORBIDDEN_NAMES:
                    problems.append(f"forbidden call: {name}()")
                for bad in FORBIDDEN_ATTR_CALLS:
                    if name == bad or name.startswith(bad + "."):
                        problems.append(f"forbidden call: {name}()")

    for snippet, message in REQUIRED_SNIPPETS:
        if snippet not in text:
            problems.append(message)

    # Deduplicate while preserving order.
    seen = set()
    unique = []
    for p in problems:
        if p not in seen:
            seen.add(p)
            unique.append(p)
    return StaticCheck(not unique, unique, stats)


def default_blender_bin() -> str:
    env = os.environ.get("RL_BLENDER_BIN") or os.environ.get("BLENDER_BIN")
    if env:
        return env
    candidates = [
        "/root/autodl-fs/blender-4.5.3-linux-x64/blender",
        str(HERE.parent / "sft_repro" / "blender-4.5.3-linux-x64" / "blender"),
    ]
    for p in candidates:
        if Path(p).exists():
            return p
    return shutil.which("blender") or "blender"


def _tail(text: str, n: int = 2500) -> str:
    text = text or ""
    return text[-n:]


class Harness:
    def __init__(
        self,
        blender_bin: str | None = None,
        runner_script: str | Path | None = None,
        fast_timeout: int = 300,
        full_timeout: int = 1200,
        fast_frames: int = 8,
    ):
        self.blender_bin = blender_bin or default_blender_bin()
        self.runner_script = str(runner_script or RUNNER_SCRIPT)
        self.fast_timeout = fast_timeout
        self.full_timeout = full_timeout
        self.fast_frames = fast_frames

    # ------------------------------------------------------------------ tools
    def check_script(self, workdir: Path, filename: str = "main.py") -> StaticCheck:
        path = workdir / filename
        if not path.exists():
            return StaticCheck(False, [f"{filename} does not exist"], {})
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            return StaticCheck(False, [f"{filename} is not UTF-8"], {})
        return check_script_text(text)

    def run_blender(self, workdir: Path, mode: str = "fast") -> RunResult:
        workdir = Path(workdir).resolve()
        workdir.mkdir(parents=True, exist_ok=True)
        result_path = workdir / "result.json"
        if result_path.exists():
            result_path.unlink()
        timeout = self.full_timeout if mode == "full" else self.fast_timeout
        cmd = [
            self.blender_bin,
            "--background",
            "--factory-startup",
            "--python",
            self.runner_script,
            "--",
            "--main",
            "main.py",
            "--mode",
            mode,
            "--frames",
            str(self.fast_frames),
            "--result",
            "result.json",
        ]
        started = time.time()
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(workdir),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
            )
        except subprocess.TimeoutExpired as exc:
            return RunResult(
                ok=False,
                mode=mode,
                returncode=None,
                seconds=time.time() - started,
                error=f"Blender timeout after {timeout}s",
                stdout=_tail(exc.stdout or ""),
                stderr=_tail(exc.stderr or ""),
                timed_out=True,
            )
        except FileNotFoundError as exc:
            return RunResult(
                ok=False,
                mode=mode,
                returncode=None,
                seconds=time.time() - started,
                error=f"Blender binary not found: {exc}",
            )

        payload = None
        if result_path.exists():
            try:
                payload = json.loads(result_path.read_text(encoding="utf-8"))
            except Exception:
                payload = None
        if payload is None:
            for line in (proc.stdout or "").splitlines():
                if line.startswith(RESULT_MARKER):
                    try:
                        payload = json.loads(line[len(RESULT_MARKER) :])
                    except Exception:
                        payload = None
                    break
        if payload is None:
            return RunResult(
                ok=False,
                mode=mode,
                returncode=proc.returncode,
                seconds=time.time() - started,
                error="Blender produced no result payload",
                stdout=_tail(proc.stdout),
                stderr=_tail(proc.stderr),
            )

        scene = payload.get("scene") or {}
        return RunResult(
            ok=bool(payload.get("ok")),
            mode=mode,
            returncode=proc.returncode,
            seconds=float(payload.get("seconds", time.time() - started)),
            scene=scene,
            frames=list(payload.get("frames") or []),
            video=scene.get("video") if isinstance(scene, dict) else None,
            error=payload.get("error"),
            traceback=payload.get("traceback"),
            stdout=_tail(proc.stdout),
            stderr=_tail(proc.stderr),
        )

    # -------------------------------------------------------------- dispatch
    def execute_tool(self, command: str, workdir: Path, mode: str = "norender") -> tuple[str, bool]:
        """Return (tool_response_json, submitted)."""
        command = (command or "").strip()
        if not command:
            return self._tool(1, "empty command"), False

        if command == "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT":
            return self._tool(0, ""), True

        heredoc = self._parse_main_heredoc(command)
        if heredoc is not None:
            (workdir / "main.py").write_text(heredoc, encoding="utf-8")
            return self._tool(0, ""), False

        try:
            parts = shlex.split(command, posix=True)
        except ValueError as exc:
            return self._tool(1, f"BLOCKED: cannot parse command: {exc}"), False
        if not parts:
            return self._tool(1, "empty command"), False
        head = parts[0]

        if head == "check_script":
            target = parts[1] if len(parts) > 1 else "main.py"
            if target != "main.py":
                return self._tool(1, "BLOCKED: only main.py can be checked"), False
            report = self.check_script(workdir, "main.py")
            return self._tool(0 if report.ok else 1, report.report()), False

        if head == "run_blender":
            target = parts[1] if len(parts) > 1 else "main.py"
            if target != "main.py":
                return self._tool(1, "BLOCKED: only main.py can be run in v0"), False
            result = self.run_blender(workdir, mode=mode)
            return self._tool(0 if result.ok else 1, self._format_run_report(result)), False

        if head == "sed" and "-i" in parts:
            return self._run_sed_pipeline(command, workdir), False

        if head in {"ls", "pwd", "cat", "head", "tail", "grep", "wc"} or (
            head == "sed" and "-n" in parts
        ):
            return self._run_readonly(parts, workdir), False

        return self._tool(
            1,
            "BLOCKED: v0 allows only main.py heredoc, check_script, run_blender, "
            "sed -i, read-only commands and the submit command",
        ), False

    # --------------------------------------------------------------- helpers
    @staticmethod
    def _tool(returncode: int, output: str) -> str:
        return json.dumps({"returncode": int(returncode), "output": output}, ensure_ascii=False)

    @staticmethod
    def _parse_main_heredoc(command: str) -> str | None:
        # Accept any all-caps/word delimiter, quoted or not:
        #   cat <<'EOF' > main.py ... EOF
        #   cat > main.py <<EOF ... EOF
        patterns = [
            re.compile(
                r"cat\s*<<\s*(['\"]?)([A-Za-z_][A-Za-z0-9_]*)\1\s*>\s*(?:\./)?main\.py\s*\n(.*)\n\2\s*$",
                re.S,
            ),
            re.compile(
                r"cat\s*>\s*(?:\./)?main\.py\s*<<\s*(['\"]?)([A-Za-z_][A-Za-z0-9_]*)\1\s*\n(.*)\n\2\s*$",
                re.S,
            ),
        ]
        for pat in patterns:
            m = pat.match(command)
            if m:
                return m.group(3) + "\n"
        return None

    def _run_sed_pipeline(self, command: str, workdir: Path) -> str:
        chunks = [c.strip() for c in command.split("&&")]
        outputs = []
        rc = 0
        for chunk in chunks:
            try:
                parts = shlex.split(chunk, posix=True)
            except ValueError as exc:
                return self._tool(1, f"BLOCKED: cannot parse sed: {exc}")
            if len(parts) < 3 or parts[0] != "sed" or "-i" not in parts:
                return self._tool(1, f"BLOCKED: only 'sed -i ... main.py' is allowed: {chunk}")
            if parts[-1] != "main.py":
                return self._tool(1, f"BLOCKED: sed target must be main.py: {chunk}")
            bad = [p for p in parts[1:] if p.startswith("/") or ".." in p]
            if bad:
                return self._tool(1, f"BLOCKED: absolute/parent path in sed: {bad}")
            proc = subprocess.run(
                parts, cwd=str(workdir), capture_output=True, text=True, encoding="utf-8", errors="replace"
            )
            rc = proc.returncode or rc
            if proc.stdout:
                outputs.append(proc.stdout)
            if proc.stderr:
                outputs.append(proc.stderr)
        return self._tool(rc, "".join(outputs))

    def _run_readonly(self, parts: list[str], workdir: Path) -> str:
        if any(p.startswith("/") or ".." in p for p in parts[1:]):
            return self._tool(1, "BLOCKED: absolute/parent path in read-only command")
        if parts[0] == "pwd" and len(parts) == 1:
            return self._tool(0, str(workdir) + "\n")
        if parts[0] == "ls":
            proc = subprocess.run(
                parts, cwd=str(workdir), capture_output=True, text=True, encoding="utf-8", errors="replace"
            )
            return self._tool(proc.returncode, proc.stdout + proc.stderr)
        # Every other read-only command must target main.py.
        if "main.py" not in parts:
            return self._tool(1, "BLOCKED: read-only commands must target main.py")
        proc = subprocess.run(
            parts, cwd=str(workdir), capture_output=True, text=True, encoding="utf-8", errors="replace"
        )
        return self._tool(proc.returncode, (proc.stdout or "") + (proc.stderr or ""))

    def _format_run_report(self, result: RunResult) -> str:
        if not result.ok:
            head = f"RUN FAILED\nseconds: {result.seconds:.1f}"
            if result.error:
                head += f"\nproblem: {result.error}"
            if result.timed_out:
                head += "\nproblem: blender timed out"
            tb = result.traceback or result.stderr
            if tb:
                head += "\n\n" + _tail(tb, 3000)
            return head
        if result.mode == "norender":
            lines = [
                "RUN OK (no render): scene built and geometry checked; "
                "training mode skips the 120-240 frame video",
                f"seconds: {result.seconds:.1f}",
                "scene summary:",
                self._format_scene(result.scene or {}),
            ]
            return "\n".join(lines)
        if result.mode == "fast":
            lines = [
                f"RUN OK (fast): script executed; {len(result.frames)} frames rendered for validation",
                f"seconds: {result.seconds:.1f}",
                f"fast_frames: {len(result.frames)} (full video is rendered only at submission)",
                "scene summary:",
                self._format_scene(result.scene or {}),
            ]
            return "\n".join(lines)
        video = result.video or {}
        lines = [
            "RUN OK: script executed and rendered a valid video",
            f"seconds: {result.seconds:.1f}",
            f"video: {json.dumps(video, ensure_ascii=False)}",
            "scene summary:",
            self._format_scene(result.scene or {}),
        ]
        return "\n".join(lines)

    @staticmethod
    def _format_scene(scene: dict) -> str:
        lines = [
            f"  frame_range: {scene.get('frame_range')}",
            f"  fps: {scene.get('fps')}",
            f"  camera: {json.dumps(scene.get('camera'), ensure_ascii=False)}",
            f"  objects_by_type: {json.dumps(scene.get('objects_by_type'), ensure_ascii=False)}",
            f"  n_faces_evaluated: {scene.get('n_faces_evaluated')}",
            f"  animated_objects: {json.dumps(scene.get('animated_objects'), ensure_ascii=False)}",
            f"  n_moving_meshes: {scene.get('n_moving_meshes')}",
        ]
        moving = scene.get("moving_mesh_world_positions") or {}
        if moving:
            lines.append("  moving_mesh_world_positions (frame, x, y, z):")
            for name, rows in list(moving.items())[:12]:
                lines.append(f"    {name}: {json.dumps(rows, ensure_ascii=False)}")
        outside = scene.get("mesh_origins_outside_camera_view") or {}
        if outside:
            lines.append("  mesh_origins_outside_camera_view:")
            for name, desc in list(outside.items())[:12]:
                lines.append(f"    {name}: {json.dumps(desc, ensure_ascii=False)}")
        return "\n".join(lines)


def _self_test(args):
    script = Path(args.script)
    text = script.read_text(encoding="utf-8")
    root = Path(args.workdir or tempfile.mkdtemp(prefix="rl_smoke_"))
    workdir = root / "known_good"
    workdir.mkdir(parents=True, exist_ok=True)
    (workdir / "main.py").write_text(text, encoding="utf-8")
    harness = Harness(fast_timeout=args.timeout)
    print(f"[self-test] workdir={workdir}")
    print(f"[self-test] blender={harness.blender_bin}")
    check = harness.check_script(workdir)
    print(check.report())
    result = harness.run_blender(workdir, mode=args.mode)
    print(harness._format_run_report(result))
    out = {
        "ok": result.ok,
        "mode": result.mode,
        "seconds": result.seconds,
        "error": result.error,
        "scene": result.scene,
        "frames": result.frames,
    }
    print(json.dumps(out, ensure_ascii=False))


def _cli():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("self-test")
    p.add_argument("--script", default=str(HERE / "test_assets" / "known_good_main.py"))
    p.add_argument("--workdir", default=None)
    p.add_argument("--mode", choices=("norender", "fast", "full"), default="norender")
    p.add_argument("--timeout", type=int, default=300)
    p.set_defaults(func=_self_test)

    p = sub.add_parser("check-script")
    p.add_argument("--workdir", required=True)
    p.set_defaults(func=lambda a: print(Harness().check_script(Path(a.workdir)).report()))

    p = sub.add_parser("run")
    p.add_argument("--workdir", required=True)
    p.add_argument("--mode", choices=("norender", "fast", "full"), default="norender")
    p.set_defaults(
        func=lambda a: print(Harness()._format_run_report(Harness().run_blender(Path(a.workdir), a.mode)))
    )

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    _cli()
