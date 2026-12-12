# -*- coding: utf-8 -*-
"""Structural / repetition gate for an SFT checkpoint's full-HTML output.

The 150-step checkpoint in the 8K run produced 3,498 characters of `55555...`
while the loss had collapsed to 0.001. Loss alone is not a gate. This script
checks the generated HTML before anyone continues training.

Usage:
    python src/gate_check.py --html out/tuned.html
    python src/gate_check.py --dir out --pattern "*_tuned.html" --render

`--render` is optional and requires Playwright (`pip install playwright`).
Without it the gate is structural only; `--require-render` makes render
mandatory.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def longest_run(text: str) -> int:
    best = cur = 1
    for i in range(1, len(text)):
        if text[i] == text[i - 1]:
            cur += 1
            best = max(best, cur)
        else:
            cur = 1
    return best if text else 0


def check_html(path: Path, text: str, min_chars: int = 1000, max_run: int = 200) -> dict:
    low = text.lower()
    r = {
        "path": str(path),
        "chars": len(text),
        "has_html": ("<html" in low) or ("<!doctype html>" in low),
        "has_close_html": "</html>" in low,
        "has_script": "<script" in low,
        "has_three": "three" in low,
        "unique_chars": len(set(text)),
        "longest_run": longest_run(text),
        "degenerate": False,
        "structural_ok": False,
        "render": None,
        "pass": False,
    }
    r["degenerate"] = (
        len(text) < min_chars
        or r["unique_chars"] < 20
        or r["longest_run"] > max_run
    )
    r["structural_ok"] = (
        r["has_html"] and r["has_close_html"] and r["has_script"]
        and r["has_three"] and not r["degenerate"]
    )
    return r


def render_check(path: Path) -> dict:
    try:
        from playwright.sync_api import sync_playwright
    except Exception as exc:  # noqa: BLE001
        return {"render_success": False, "skipped": True, "error": f"playwright unavailable: {exc}"}
    errors = []
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1280, "height": 720})
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
            page.goto(path.resolve().as_uri(), wait_until="load", timeout=30000)
            page.wait_for_timeout(1500)
            canvas = page.evaluate(
                """() => { const c = document.querySelector('canvas');
                return c ? {w: c.width, h: c.height} : null; }"""
            )
            png = path.with_suffix(".gate.png")
            page.screenshot(path=str(png), full_page=True)
            browser.close()
        ok = bool(canvas and canvas.get("w") and canvas.get("h") and canvas["w"] > 0
                  and canvas["h"] > 0 and not errors)
        return {"render_success": ok, "canvas": canvas, "errors": errors[:20],
                "screenshot": str(png)}
    except Exception as exc:  # noqa: BLE001
        return {"render_success": False, "error": f"{type(exc).__name__}: {exc}"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--html", default="", help="one generated HTML file")
    ap.add_argument("--dir", default="", help="directory of generated HTML files")
    ap.add_argument("--pattern", default="*_tuned.html")
    ap.add_argument("--json", default="")
    ap.add_argument("--min-chars", type=int, default=1000)
    ap.add_argument("--max-run", type=int, default=200)
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--require-render", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()

    if a.self_test:
        good = ("<!DOCTYPE html><html><head><script type='module'>import * as THREE "
                "from 'three';</script></head><body>"
                + "<p>lorem ipsum dolor sit amet consectetur</p>" * 60
                + "<canvas width=1280 height=720></canvas></body></html>")
        bad = "55555" * 1000
        g = check_html(Path("good.html"), good)
        b = check_html(Path("bad.html"), bad)
        print("good:", g["structural_ok"], "bad:", b["structural_ok"],
              "good_chars:", g["chars"], "bad_run:", b["longest_run"])
        return 0 if g["structural_ok"] and not b["structural_ok"] else 1

    paths = []
    if a.html:
        paths = [Path(a.html)]
    elif a.dir:
        paths = sorted(Path(a.dir).glob(a.pattern))
    if not paths:
        print("no HTML files found", file=sys.stderr)
        return 2

    results = {}
    for path in paths:
        text = path.read_text(encoding="utf-8", errors="replace") if path.exists() else ""
        r = check_html(path, text, a.min_chars, a.max_run)
        if a.render and r["structural_ok"]:
            r["render"] = render_check(path)
        r["pass"] = bool(
            r["structural_ok"]
            and (not a.require_render or (r["render"] and r["render"].get("render_success")))
        )
        results[str(path)] = r
    overall = bool(results) and all(v["pass"] for v in results.values())
    payload = {"pass": overall, "samples": results}
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    print(text)
    if a.json:
        Path(a.json).write_text(text, encoding="utf-8")
    return 0 if overall else 1


if __name__ == "__main__":
    raise SystemExit(main())
