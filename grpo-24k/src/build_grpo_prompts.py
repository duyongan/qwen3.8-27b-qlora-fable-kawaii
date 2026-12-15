#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build the GRPO prompt file.

One JSONL line per prompt:
    {"id": "...", "prompt": "用户的第一条场景描述"}

Sources:
  * OS RL split: 开源数据/rl_grpo_train.json (1,510 prompts; 168 eval held out
    in rl_eval.json), or the raw SFT file via --os-file.
  * SD: 自蒸馏通过jsonl/*.jsonl (300 selected; includes colleague A/B by default)

The GRPO trainer only consumes the prompt text; it does not replay the SFT
trajectory. Use `--exclude-colleague` if you want SD-LOCAL only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def first_user_message(record: dict) -> str | None:
    messages = record.get("messages") or []
    for msg in messages:
        if msg.get("role") == "user":
            content = msg.get("content")
            if isinstance(content, str) and content.strip():
                return content.strip()
    return None


def iter_jsonl(path: Path):
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                yield line_no, json.loads(line)
            except Exception:
                continue


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--os-file", default="", help="raw SFT JSONL (messages)")
    ap.add_argument("--os-rl-file", default="", help="RL split JSON list with id/prompt")
    ap.add_argument("--sd-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-os", type=int, default=0)
    ap.add_argument("--max-sd", type=int, default=0)
    ap.add_argument("--exclude-colleague", action="store_true")
    args = ap.parse_args()
    if not args.os_file and not args.os_rl_file:
        raise SystemExit("provide --os-file or --os-rl-file")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    counts = {"os": 0, "sd": 0, "skipped": 0}

    os_path = Path(args.os_file) if args.os_file else None
    os_rl_path = Path(args.os_rl_file) if args.os_rl_file else None
    with out_path.open("w", encoding="utf-8") as out:
        if os_rl_path and os_rl_path.exists():
            records = json.loads(os_rl_path.read_text(encoding="utf-8"))
            for rec in records:
                if args.max_os and counts["os"] >= args.max_os:
                    break
                prompt = rec.get("prompt") or first_user_message(rec)
                if not isinstance(prompt, str) or not prompt.strip():
                    counts["skipped"] += 1
                    continue
                rid = rec.get("id", counts["os"])
                out.write(json.dumps(
                    {"id": f"os_{rid}", "prompt": prompt.strip()},
                    ensure_ascii=False,
                ) + "\n")
                counts["os"] += 1
        elif os_path and os_path.exists():
            for line_no, rec in iter_jsonl(os_path):
                if args.max_os and counts["os"] >= args.max_os:
                    break
                prompt = first_user_message(rec)
                if not prompt:
                    counts["skipped"] += 1
                    continue
                out.write(json.dumps(
                    {"id": f"os_{line_no}", "prompt": prompt},
                    ensure_ascii=False,
                ) + "\n")
                counts["os"] += 1

        sd_dir = Path(args.sd_dir)
        if sd_dir.exists():
            for path in sorted(sd_dir.glob("*.jsonl")):
                if args.exclude_colleague and path.name.startswith("colleague"):
                    continue
                stem = path.stem
                for line_no, rec in iter_jsonl(path):
                    if args.max_sd and counts["sd"] >= args.max_sd:
                        break
                    prompt = first_user_message(rec)
                    if not prompt:
                        counts["skipped"] += 1
                        continue
                    out.write(json.dumps(
                        {"id": f"sd_{stem}_{line_no}", "prompt": prompt},
                        ensure_ascii=False,
                    ) + "\n")
                    counts["sd"] += 1

    manifest = {
        "out": str(out_path),
        "os_file": str(os_path) if os_path else "",
        "os_rl_file": str(os_rl_path) if os_rl_path else "",
        "sd_dir": str(sd_dir),
        "counts": counts,
        "total": counts["os"] + counts["sd"],
        "exclude_colleague": args.exclude_colleague,
    }
    out_path.with_suffix(".manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
