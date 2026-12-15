# -*- coding: utf-8 -*-
"""Model-free smoke test for the rollout/tool/reward loop.

The mock policy emits the known-good main.py, then check_script, run_blender,
and the submit command.  Run on a machine with Blender + the rl/ code:

    python rl/test_rollout_mock.py --workdir /tmp/rl_mock
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import rollout as rollout_lib  # noqa: E402
from harness import Harness  # noqa: E402


class MockPolicy:
    def __init__(self, script_text: str):
        self.script_text = script_text

    def _tool(self, command: str) -> str:
        payload = {"name": "bash", "arguments": {"command": command}}
        return "<think>mock step</think>\n<tool_call>" + json.dumps(payload) + "</tool_call>"

    def generate(self, messages, max_new_tokens, greedy=False):
        turn = sum(1 for m in messages if m.get("role") == "assistant")
        if turn == 0:
            command = "cat <<'EOF' > main.py\n" + self.script_text.rstrip("\n") + "\nEOF"
            return self._tool(command)
        if turn == 1:
            return self._tool("check_script main.py")
        if turn == 2:
            return self._tool("run_blender main.py")
        if turn == 3:
            return self._tool("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT")
        return "<think>done</think>\n<tool_call>{\"name\":\"bash\",\"arguments\":{\"command\":\"echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\"}}</tool_call>"

    def build_training_example(self, messages):
        raise NotImplementedError


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workdir", default="/tmp/rl_mock")
    ap.add_argument("--script", default=str(HERE / "test_assets" / "known_good_main.py"))
    args = ap.parse_args()
    script = Path(args.script).read_text(encoding="utf-8")
    policy = MockPolicy(script)
    cfg = rollout_lib.RolloutConfig(
        max_turns=6,
        max_tool_output_chars=4000,
        tool_mode="norender",
        final_mode="norender",
        build_training_example=False,
    )
    record = {"id": "mock", "prompt": "a man standing in front of a machine."}
    result = rollout_lib.run_rollout(policy, Harness(), record, Path(args.workdir), cfg)
    print(json.dumps({
        "submitted": result.submitted,
        "turns": result.turns,
        "tool_calls": result.tool_calls,
        "reward": result.reward,
        "seconds": result.seconds,
        "error": result.error,
    }, ensure_ascii=False, indent=2))
    assert result.submitted, "mock policy did not submit"
    assert len(result.tool_calls) == 4, result.tool_calls
    assert result.reward["reward"] > 0.5, result.reward
    assert all(result.reward["hard_gates"].values()), result.reward["hard_gates"]
    print("MOCK ROLLOUT OK")


if __name__ == "__main__":
    main()
