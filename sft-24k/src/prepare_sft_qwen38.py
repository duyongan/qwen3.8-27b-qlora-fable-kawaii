#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Prepare Qwen3.8-27B LoRA SFT data from Blender agent trajectories.

Data selection (operator-approved, updated 2026-12-09):
  * all sample.jsonl under the six published dataset roots
  * plus the five approved partial samples:
      my_collection_architecture_r2/002/sample.partial.jsonl
      my_collection_complex/006/sample.partial.jsonl
      my_collection_architecture_r3/002/sample.partial.jsonl
      my_collection_architecture_r3/004/sample.partial.jsonl
      my_collection_architecture_r3/005/sample.partial.jsonl
  * pilot_articulated, remaining r3, loop, *_rejected, *_failed are excluded

Conversion:
  * <think>...</think> at the start of an assistant message -> reasoning_content
  * tool_call -> assistant content wrapped in a textual <tool_call> block
  * tool_response -> role "tool"
  * consecutive assistant pieces (think + tool_call) are merged into one turn
  * images are dropped (text-only SFT)

Rendering:
  * one apply_chat_template call per conversation with
    return_assistant_tokens_mask=True; only assistant tokens get labels
  * long conversations are split into windows at assistant-turn boundaries,
    each window keeps the system + task preamble
  * a single oversized turn may exceed --max-length up to --hard-cap

Output: JSONL with input_ids / attention_mask / labels, one training example
per line, plus a JSON manifest with per-window stats.

24K plan defaults: --max-length 24576 / --hard-cap 24576.  For the 8xA800
24K run, pass --data-root and the output/manifest paths explicitly, or use
the example command in src/README.md.
"""

from __future__ import annotations

import argparse
import json
import re
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path

PUBLISHED_ROOTS = (
    "my_collection",
    "my_collection_architecture",
    "my_collection_architecture_r2",
    "my_collection_complex",
    "my_collection_materials",
    "my_collection_scenes",
)
APPROVED_PARTIALS = (
    "my_collection_architecture_r2/002/sample.partial.jsonl",
    "my_collection_complex/006/sample.partial.jsonl",
    "my_collection_architecture_r3/002/sample.partial.jsonl",
    "my_collection_architecture_r3/004/sample.partial.jsonl",
    "my_collection_architecture_r3/005/sample.partial.jsonl",
)
ALLOWED_R3_MARKERS = (
    "my_collection_architecture_r3_002",
    "my_collection_architecture_r3/002",
    "my_collection_architecture_r3_004",
    "my_collection_architecture_r3/004",
    "my_collection_architecture_r3_005",
    "my_collection_architecture_r3/005",
)
FORBIDDEN_PARTS = (
    "pilot_articulated",
    "my_collection_architecture_loop",
    "my_collection_architecture_failed",
    "my_collection_architecture_rejected",
    "my_collection_scenes_rejected",
)

THINK_RE = re.compile(r"\s*<think>(.*?)</think>\s*(.*)\s*$", re.S)


def parse_think(text: str) -> tuple[str, str]:
    match = THINK_RE.match(text)
    if match:
        return match.group(1).strip(), match.group(2).strip()
    return "", text.strip()


def source_label(source: Path, data_root: Path) -> str:
    try:
        return source.resolve().relative_to(data_root.resolve()).as_posix()
    except ValueError:
        return str(source.resolve())


def discover_sources(data_root: Path, extra_dirs=(), only_extra=False) -> list[Path]:
    files: list[Path] = []
    if not only_extra:
        for root in PUBLISHED_ROOTS:
            files.extend(sorted((data_root / root).glob("*/sample.jsonl")))
        for rel in APPROVED_PARTIALS:
            path = data_root / rel
            if not path.is_file():
                raise FileNotFoundError(f"approved partial sample missing: {path}")
            files.append(path)

    for extra in extra_dirs:
        extra = Path(extra)
        if not extra.is_dir():
            raise NotADirectoryError(f"--source-dir is not a directory: {extra}")
        for path in sorted(extra.glob("**/*.jsonl")):
            if path.name.startswith("prepared_"):
                continue
            files.append(path)

    deduped: list[Path] = []
    seen: set[Path] = set()
    for path in files:
        resolved = path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        label = source_label(path, data_root)
        label_norm = label.replace("\\", "/")
        for forbidden in FORBIDDEN_PARTS:
            if forbidden in label_norm:
                raise RuntimeError(f"forbidden source selected: {label}")
        if (
            "my_collection_architecture_r3" in label_norm
            and not any(marker in label_norm for marker in ALLOWED_R3_MARKERS)
        ):
            raise RuntimeError(f"unapproved r3 source selected: {label}")
        deduped.append(path)
    return deduped


def build_messages(record: dict) -> list[dict]:
    """Convert one teacher sample to a Qwen chat conversation (text only)."""
    raw_tools = record.get("tools") or []
    if isinstance(raw_tools, str):
        raw_tools = json.loads(raw_tools) if raw_tools.strip() else []
    system_text = "Available tools (JSON):\n" + json.dumps(
        raw_tools, ensure_ascii=False
    )

    messages = record.get("messages") or []
    if not isinstance(messages, list) or not messages:
        raise ValueError("record.messages must be a non-empty list")

    system_prompt = ""
    for msg in messages:
        if msg.get("role") == "system":
            system_prompt = str(msg.get("content", "")).strip()
            break
    if system_prompt:
        system_text += "\n\n" + system_prompt

    rendered: list[dict] = [{"role": "system", "content": system_text}]
    pending: dict | None = None

    def flush() -> None:
        nonlocal pending
        if pending is not None:
            rendered.append(pending)
            pending = None

    for msg in messages:
        role = msg.get("role")
        content = str(msg.get("content", ""))
        if role == "system":
            continue
        if role == "user":
            flush()
            rendered.append({"role": "user", "content": content})
        elif role == "assistant":
            reasoning, rest = parse_think(content)
            if pending is None:
                pending = {"role": "assistant", "content": rest}
                if reasoning:
                    pending["reasoning_content"] = reasoning
            else:
                if rest:
                    old = pending.get("content", "")
                    pending["content"] = old + ("\n" if old else "") + rest
                if reasoning:
                    old = pending.get("reasoning_content", "")
                    pending["reasoning_content"] = old + ("\n" if old else "") + reasoning
        elif role == "tool_call":
            if pending is None:
                pending = {"role": "assistant", "content": ""}
            block = "<tool_call>\n" + content + "\n</tool_call>"
            old = pending.get("content", "")
            pending["content"] = old + ("\n" if old else "") + block
        elif role == "tool_response":
            flush()
            rendered.append({"role": "tool", "content": content})
        else:
            raise ValueError(f"unsupported role: {role}")

    flush()

    if not any(m["role"] == "user" for m in rendered):
        raise ValueError("conversation has no user message")
    return rendered


def render_conversation(tokenizer, messages: list[dict], enable_thinking: bool):
    output = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=False,
        enable_thinking=enable_thinking,
        return_assistant_tokens_mask=True,
    )
    input_ids = output["input_ids"]
    assistant_mask = output["assistant_masks"]
    if len(input_ids) != len(assistant_mask):
        raise RuntimeError("assistant mask length mismatch")
    labels = [token if keep else -100 for token, keep in zip(input_ids, assistant_mask)]
    if all(label == -100 for label in labels):
        raise RuntimeError("example has no supervised assistant tokens")
    return input_ids, labels, assistant_mask


def split_preamble_units(messages: list[dict]):
    """preamble = system + first user; units = one assistant turn + tool replies."""
    preamble: list[dict] = []
    index = 0
    for msg in messages:
        preamble.append(msg)
        index += 1
        if msg["role"] == "user":
            break
    if not preamble or preamble[0]["role"] != "system" or preamble[-1]["role"] != "user":
        raise ValueError("expected system + user preamble")

    units: list[list[dict]] = []
    for msg in messages[index:]:
        if msg["role"] == "assistant":
            units.append([msg])
        else:
            if not units:
                raise ValueError("message before first assistant turn")
            units[-1].append(msg)
    return preamble, units


def estimate_tokens(tokenizer, messages: list[dict]) -> int:
    total = 0
    for msg in messages:
        for key in ("content", "reasoning_content"):
            text = msg.get(key)
            if text:
                total += len(tokenizer(text, add_special_tokens=False)["input_ids"])
        total += 16  # rough chat-template overhead per message
    return total


def truncate_tool_outputs(tokenizer, preamble, assistant_msg, tool_msgs, hard_cap,
                          enable_thinking):
    """Last-resort fallback: keep the assistant target, trim tool observations."""
    base = preamble + [assistant_msg]
    base_ids, _, _ = render_conversation(tokenizer, base, enable_thinking)
    budget = hard_cap - len(base_ids) - 16
    if budget <= 0:
        raise RuntimeError("assistant turn alone exceeds hard cap")

    trimmed: list[dict] = []
    remaining = budget
    for msg in tool_msgs:
        ids = tokenizer(msg["content"], add_special_tokens=False)["input_ids"]
        if len(ids) <= remaining:
            trimmed.append(msg)
            remaining -= len(ids) + 8
            continue
        keep = max(0, remaining - 8)
        if keep < 16:
            break
        head = keep // 2
        tail = keep - head
        text = tokenizer.decode(ids[:head]) + "\n...[truncated]...\n" + tokenizer.decode(ids[-tail:])
        trimmed.append({"role": "tool", "content": text})
        remaining = 0
        break
    return trimmed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", required=True,
                        help="Qwen3.8-27B model directory or HF id")
    parser.add_argument("--data-root", type=Path, default=Path("."),
                        help="root containing the published collection folders; "
                             "pass an explicit path in the training environment")
    parser.add_argument("--source-dir", type=Path, action="append", default=[],
                        help="extra folder scanned recursively for sample.jsonl / "
                             "sample.partial.jsonl (repeatable); for colleague batches")
    parser.add_argument("--only-source-dirs", action="store_true",
                        help="use only --source-dir folders, skip the default dataset roots")
    parser.add_argument("--output", type=Path,
                        default=Path("prepared_qwen38_sft_24k.jsonl"))
    parser.add_argument("--manifest", type=Path,
                        default=Path("prepared_qwen38_sft_24k.manifest.json"))
    parser.add_argument("--text-output", type=Path, default=None,
                        help="optional readable jsonl: one window per line with messages")
    parser.add_argument("--max-length", type=int, default=24576,
                        help="soft window budget in tokens (24K plan)")
    parser.add_argument("--hard-cap", type=int, default=24576,
                        help="hard cap for a single oversized turn")
    parser.add_argument("--no-thinking", action="store_true",
                        help="render with enable_thinking=False")
    args = parser.parse_args()

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    enable_thinking = not args.no_thinking

    sources = discover_sources(
        args.data_root, args.source_dir, args.only_source_dirs
    )
    print(f"sources: {len(sources)} samples")
    print(f"tokenizer: {args.tokenizer}")
    print(f"max_length={args.max_length} hard_cap={args.hard_cap} thinking={enable_thinking}")

    manifest_examples: list[dict] = []
    total_tokens = 0
    total_supervised = 0
    window_count = 0
    record_count = 0
    over_budget = 0
    skipped_oversized = 0
    skipped_examples: list[dict] = []
    per_source: dict[str, int] = {}

    with ExitStack() as stack:
        dst = stack.enter_context(args.output.open("w", encoding="utf-8"))
        text_dst = (
            stack.enter_context(args.text_output.open("w", encoding="utf-8"))
            if args.text_output else None
        )
        for source in sources:
            source_rel = source_label(source, args.data_root)
            def iter_lines(path):
                with path.open("r", encoding="utf-8") as handle:
                    for line in handle:
                        if line.strip():
                            yield line

            line_count = sum(1 for _ in iter_lines(source))
            if line_count == 0:
                print(f"  skip empty {source_rel}")
                continue
            multi = line_count > 1
            for line_no, raw_line in enumerate(iter_lines(source), 1):
                record_count += 1
                rel = f"{source_rel}#L{line_no}" if multi else source_rel
                record = json.loads(raw_line)
                if "messages" not in record and "input_ids" in record:
                    raise ValueError(
                        f"{rel} looks already tokenized; pass the raw sample jsonl"
                    )
                messages = build_messages(record)
                preamble, units = split_preamble_units(messages)

                # Fast path: the whole trajectory fits.
                full_ids, full_labels, _ = render_conversation(
                    tokenizer, messages, enable_thinking
                )
                if len(full_ids) <= args.max_length:
                    windows = [list(range(len(units)))]
                else:
                    preamble_est = estimate_tokens(tokenizer, preamble)
                    budget = max(1, args.max_length - preamble_est)
                    windows = []
                    current: list[int] = []
                    current_est = 0
                    for index, unit in enumerate(units):
                        unit_est = estimate_tokens(tokenizer, unit)
                        if current and current_est + unit_est > budget:
                            windows.append(current)
                            current = []
                            current_est = 0
                        current.append(index)
                        current_est += unit_est
                    if current:
                        windows.append(current)

                # Render windows; recursively split any that exceed the hard cap.
                def emit(indices: list[int]) -> None:
                    nonlocal window_count, total_tokens, total_supervised, over_budget
                    nonlocal skipped_oversized
                    selected = [msg for index in indices for msg in units[index]]
                    ids, labels, _ = render_conversation(
                        tokenizer, preamble + selected, enable_thinking
                    )
                    if len(ids) > args.hard_cap and len(indices) > 1:
                        middle = len(indices) // 2
                        emit(indices[:middle])
                        emit(indices[middle:])
                        return
                    if len(ids) > args.hard_cap:
                        assistant_msg = units[indices[0]][0]
                        tool_msgs = units[indices[0]][1:]
                        try:
                            tool_msgs = truncate_tool_outputs(
                                tokenizer, preamble, assistant_msg, tool_msgs,
                                args.hard_cap, enable_thinking
                            )
                        except RuntimeError as exc:
                            if "assistant turn alone exceeds hard cap" not in str(exc):
                                raise
                            skipped_oversized += 1
                            skipped_examples.append({
                                "source": rel,
                                "units": [indices[0], indices[-1]],
                                "chars": sum(
                                    len(msg.get("content") or "")
                                    for msg in units[indices[0]]
                                ),
                            })
                            print(
                                f"  SKIP oversized single turn {rel} unit "
                                f"{indices[0]}",
                                flush=True,
                            )
                            return
                        ids, labels, _ = render_conversation(
                            tokenizer, preamble + [assistant_msg] + tool_msgs,
                            enable_thinking
                        )
                    supervised = sum(1 for label in labels if label != -100)
                    dst.write(json.dumps({
                        "input_ids": ids,
                        "attention_mask": [1] * len(ids),
                        "labels": labels,
                    }, ensure_ascii=False) + "\n")
                    if text_dst is not None:
                        text_dst.write(json.dumps({
                            "source": rel,
                            "window": window_count,
                            "messages": preamble + selected,
                        }, ensure_ascii=False) + "\n")
                    window_count += 1
                    total_tokens += len(ids)
                    total_supervised += supervised
                    if len(ids) > args.max_length:
                        over_budget += 1
                    manifest_examples.append({
                        "source": rel,
                        "window": window_count - 1,
                        "units": [indices[0], indices[-1]],
                        "tokens": len(ids),
                        "supervised_tokens": supervised,
                        "over_max_length": len(ids) > args.max_length,
                    })

                for indices in windows:
                    try:
                        emit(indices)
                    except RuntimeError as exc:
                        if "assistant turn alone exceeds hard cap" not in str(exc):
                            raise
                        skipped_oversized += 1
                        skipped_examples.append({
                            "source": rel,
                            "units": [indices[0], indices[-1]],
                            "chars": sum(
                                len(msg.get("content") or "")
                                for index in indices for msg in units[index]
                            ),
                        })
                        print(
                            f"  SKIP oversized {rel} units "
                            f"{indices[0]}-{indices[-1]}",
                            flush=True,
                        )
                per_source[rel] = len(windows)
                print(f"  {rel}: {len(units)} units -> {len(windows)} window(s)")

    manifest = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "tokenizer": str(args.tokenizer),
        "template": {
            "add_generation_prompt": False,
            "enable_thinking": enable_thinking,
            "return_assistant_tokens_mask": True,
        },
        "max_length": args.max_length,
        "hard_cap": args.hard_cap,
        "text_output": str(args.text_output) if args.text_output else None,
        "source_files": len(sources),
        "records": record_count,
        "sources": len(sources),
        "examples": window_count,
        "total_tokens": total_tokens,
        "supervised_tokens": total_supervised,
        "examples_over_max_length": over_budget,
        "skipped_oversized": skipped_oversized,
        "skipped_examples": skipped_examples[:100],
        "windows_per_source": per_source,
        "examples_detail": manifest_examples,
    }
    args.manifest.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print()
    print(f"wrote {window_count} examples -> {args.output}")
    print(f"total tokens: {total_tokens:,}  supervised: {total_supervised:,} "
          f"({total_supervised / max(1, total_tokens):.1%})")
    print(f"examples over soft max_length: {over_budget}")
    print(f"skipped oversized turns: {skipped_oversized}")
    print(f"manifest -> {args.manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
