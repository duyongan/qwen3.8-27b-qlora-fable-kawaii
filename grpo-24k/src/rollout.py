# -*- coding: utf-8 -*-
"""Multi-turn rollout for the Blender agent.

The policy generates one assistant message per turn.  The message may contain
`<think>...</think>` and exactly one `<tool_call>...</tool_call>` block with:

    {"name": "bash", "arguments": {"command": "..."}}

The command is passed to Harness.execute_tool(); the tool response is appended
as a `role: "tool"` message.  The loop stops on the submit command or after
max_turns.  The final reward is computed from a fresh geometry-only run of the
submitted main.py (norender by default).

This module is model-agnostic.  The trainer supplies a Policy object with:

    generate(messages, max_new_tokens) -> str
    build_training_example(messages) -> (input_ids, assistant_mask) | None

so the same rollout loop can be tested with a mock policy.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import prompt_builder
from harness import Harness, RunResult
from reward import compute_reward

SUBMIT_COMMAND = "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"
THINK_RE = re.compile(r"<think>(.*?)</think>", re.S)
TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.S)
SPECIAL_TOKENS_RE = re.compile(r"<\|im_end\|>|<\|endoftext\|>|<\|im_start\|>")


class Policy(Protocol):
    def generate(self, messages: list[dict], max_new_tokens: int, greedy: bool = False) -> str: ...
    def build_training_example(self, messages: list[dict]): ...


@dataclass
class RolloutConfig:
    max_turns: int = 12
    max_new_tokens: int = 8192
    max_tool_output_chars: int = 4000
    tool_mode: str = "norender"       # mode used by run_blender during rollout
    final_mode: str = "norender"      # fresh validation after submit
    max_history_tokens: int = 24000    # trainer-side context guard
    greedy: bool = False               # eval uses greedy decoding
    build_training_example: bool = True  # eval can skip token reconstruction


@dataclass
class RolloutResult:
    record_id: str
    description: str
    messages: list[dict]
    tool_calls: list[str]
    submitted: bool
    final_result: RunResult
    static_ok: bool
    reward: dict
    input_ids: list[int] | None
    assistant_mask: list[int] | None
    turns: int
    workdir: str
    seconds: float
    error: str | None = None
    extra: dict = field(default_factory=dict)


def clean_assistant_text(text: str) -> str:
    text = SPECIAL_TOKENS_RE.sub("", text or "")
    return text.strip()


def parse_assistant(text: str) -> tuple[str, str, dict | None, str | None]:
    """Return (reasoning, content_without_think, tool_call_dict, parse_error).

    `content_without_think` keeps the `<tool_call>` block so the chat template
    sees the same structure as the SFT data.
    """
    text = clean_assistant_text(text)
    reasoning = ""
    rest = text
    m = THINK_RE.search(text)
    if m:
        reasoning = m.group(1).strip()
        rest = (text[: m.start()] + text[m.end() :]).strip()
    tm = TOOL_CALL_RE.search(rest)
    if tm is None:
        return reasoning, rest, None, "NO_TOOL_CALL"
    raw = tm.group(1).strip()
    try:
        payload = json.loads(raw)
    except Exception as exc:  # noqa: BLE001
        return reasoning, rest, None, f"BAD_TOOL_CALL_JSON: {exc}"
    if not isinstance(payload, dict) or payload.get("name") != "bash":
        return reasoning, rest, None, "TOOL_CALL_NOT_BASH"
    args = payload.get("arguments") or {}
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except Exception as exc:  # noqa: BLE001
            return reasoning, rest, None, f"BAD_TOOL_CALL_ARGUMENTS: {exc}"
    if not isinstance(args, dict):
        return reasoning, rest, None, "TOOL_CALL_ARGUMENTS_NOT_OBJECT"
    command = args.get("command")
    if not isinstance(command, str) or not command.strip():
        return reasoning, rest, None, "TOOL_CALL_EMPTY_COMMAND"
    return reasoning, rest, {"name": "bash", "command": command}, None


def truncate_tool_output(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n...[tool output truncated: {len(text) - limit} chars omitted]"


def _assistant_message(reasoning: str, content: str) -> dict:
    msg = {"role": "assistant", "content": content}
    if reasoning:
        msg["reasoning_content"] = reasoning
    return msg


def _error_response(message: str) -> str:
    return json.dumps({"returncode": 1, "output": f"ERROR: {message}"}, ensure_ascii=False)


def run_rollout(
    policy: Policy,
    harness: Harness,
    record: dict,
    workdir: Path,
    cfg: RolloutConfig | None = None,
) -> RolloutResult:
    cfg = cfg or RolloutConfig()
    started = time.time()
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    description = prompt_builder.description_of(record)
    messages = prompt_builder.build_messages(description)
    tool_calls: list[str] = []
    submitted = False
    turns = 0
    error = None

    for turn in range(cfg.max_turns):
        turns += 1
        try:
            assistant = policy.generate(messages, cfg.max_new_tokens, greedy=cfg.greedy)
        except Exception as exc:  # noqa: BLE001
            error = f"generate: {type(exc).__name__}: {exc}"
            break
        reasoning, content, parsed, parse_error = parse_assistant(assistant)
        messages.append(_assistant_message(reasoning, content))
        if parse_error:
            messages.append(
                {
                    "role": "tool",
                    "content": _error_response(
                        f"{parse_error}. Reply with exactly one bash tool call."
                    ),
                }
            )
            continue
        command = parsed["command"]
        tool_calls.append(command)
        response, was_submit = harness.execute_tool(command, workdir, mode=cfg.tool_mode)
        messages.append(
            {"role": "tool", "content": truncate_tool_output(response, cfg.max_tool_output_chars)}
        )
        if was_submit:
            submitted = True
            break

    # Fresh validation of the final main.py, independent of whatever the
    # policy last ran.  Geometry-only by default; full render for eval.
    static = harness.check_script(workdir)
    final_result = harness.run_blender(workdir, mode=cfg.final_mode)
    script_text = ""
    main_path = workdir / "main.py"
    if main_path.exists():
        try:
            script_text = main_path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            script_text = ""
    reward = compute_reward(
        final_result,
        description,
        tool_calls=tool_calls,
        script_text=script_text,
        static_ok=static.ok,
        mode=cfg.final_mode,
    )
    if not submitted:
        reward["caps_applied"].append("not_submitted")
        reward["reward"] = round(min(float(reward["reward"]), 0.50), 6)

    input_ids = None
    assistant_mask = None
    if cfg.build_training_example:
        try:
            built = policy.build_training_example(messages)
            if built is not None:
                input_ids, assistant_mask = built
        except Exception as exc:  # noqa: BLE001
            error = f"build_training_example: {type(exc).__name__}: {exc}"

    return RolloutResult(
        record_id=str(record.get("id") or ""),
        description=description,
        messages=messages,
        tool_calls=tool_calls,
        submitted=submitted,
        final_result=final_result,
        static_ok=static.ok,
        reward=reward,
        input_ids=input_ids,
        assistant_mask=assistant_mask,
        turns=turns,
        workdir=str(workdir),
        seconds=time.time() - started,
        error=error,
        extra={"parse": {"submitted": submitted}},
    )
