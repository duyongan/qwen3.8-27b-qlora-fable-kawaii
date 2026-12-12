# -*- coding: utf-8 -*-
"""Build the exact SFT prompt for a Video-Coder RL record.

The SFT data ships a system message plus a long user message that contains
the task, the script contract, the two tools and the command rules.  The
only thing that changes between records is the `<scene_description>` block.
Keep everything else byte-identical so the RL policy sees the same
distribution it was trained on.
"""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEMPLATE_PATH = HERE / "task_template.md"

SYSTEM_PROMPT = (
    "You are an expert Blender technical artist and Python programmer. "
    "You write Blender Python (bpy) scripts that build and animate 3D scenes "
    "and render them as untextured white-model (clay) videos. You work in a "
    "Linux shell through a bash tool."
)


def load_template() -> str:
    return TEMPLATE_PATH.read_text(encoding="utf-8")


def build_user_content(description: str, template: str | None = None) -> str:
    template = template if template is not None else load_template()
    if "{scene_description}" not in template:
        raise ValueError("task_template.md is missing {scene_description}")
    return template.replace("{scene_description}", description.strip())


def build_messages(description: str, template: str | None = None) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_content(description, template)},
    ]


def render_prompt(tokenizer, description: str, enable_thinking: bool = True) -> str:
    """Render the prompt text exactly as the SFT preparation did.

    The SFT data did not pass a `tools` argument to apply_chat_template; the
    tool schema is described in the user message and tool calls are textual
    `<tool_call>...</tool_call>` blocks.  Keep it that way.
    """
    messages = build_messages(description)
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )


def load_records(path: str | Path) -> list[dict]:
    path = Path(path)
    if path.suffix == ".jsonl":
        with path.open(encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
    with path.open(encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        # Accept {"data": [...]} or {"records": [...]} style wrappers.
        for key in ("data", "records", "items"):
            if key in data and isinstance(data[key], list):
                return data[key]
        raise ValueError(f"unsupported json wrapper in {path}")
    if not isinstance(data, list):
        raise ValueError(f"unsupported json payload in {path}")
    return data


def description_of(record: dict) -> str:
    for key in ("prompt", "description", "scene_description", "text"):
        value = record.get(key)
        if isinstance(value, str) and value.strip():
            return value
    raise ValueError(f"record has no prompt/description: keys={list(record)[:10]}")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(HERE.parent / "开源数据" / "rl_grpo_train.json"))
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--chars", type=int, default=2500)
    args = ap.parse_args()
    records = load_records(args.data)
    rec = records[args.index]
    content = build_user_content(description_of(rec))
    print(f"records={len(records)} index={args.index} id={rec.get('id')}")
    print(content[: args.chars])
