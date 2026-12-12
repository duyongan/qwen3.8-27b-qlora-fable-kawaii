# -*- coding: utf-8 -*-
"""Audit Fable-Kawaii SFT token lengths under the Qwen chat template.

Run on CPU (no GPU needed):
    python src/analyze_lengths.py --model /path/to/Qwen3.8-27B \
        --train /path/to/fable_sft/train.jsonl
"""
from __future__ import annotations

import argparse
import json
import statistics

from transformers import AutoTokenizer


def split_think(text: str):
    import re

    m = re.match(r"^<think>\s*(.*?)\s*</think>\s*(.*)$", text, re.S)
    return (m.group(1), m.group(2)) if m else (None, None)


def pct(vals, q):
    vals = sorted(vals)
    return vals[min(len(vals) - 1, int(q * len(vals)))] if vals else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--limits", default="8192,10240,12288,14336,16384,20480,24576,32768")
    ap.add_argument("--trust-remote-code", action="store_true")
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=a.trust_remote_code)
    rows = [json.loads(line) for line in open(a.train, encoding="utf-8") if line.strip()]

    stats, missing = [], 0
    for row in rows:
        msgs = row["messages"]
        reasoning, answer = split_think(msgs[2]["content"])
        if reasoning is None:
            missing += 1
            continue
        prompt_msgs = [{"role": "system", "content": msgs[0]["content"]},
                       {"role": "user", "content": msgs[1]["content"]}]
        full_msgs = prompt_msgs + [{"role": "assistant", "content": answer,
                                    "reasoning_content": reasoning}]
        no_think_msgs = prompt_msgs + [{"role": "assistant", "content": answer}]
        p = tok(tok.apply_chat_template(prompt_msgs, tokenize=False,
                                        add_generation_prompt=True),
                add_special_tokens=False)["input_ids"]
        f = tok(tok.apply_chat_template(full_msgs, tokenize=False,
                                        add_generation_prompt=False),
                add_special_tokens=False)["input_ids"]
        n = tok(tok.apply_chat_template(no_think_msgs, tokenize=False,
                                        add_generation_prompt=False),
                add_special_tokens=False)["input_ids"]
        stats.append((len(p), len(f), len(n)))

    print(f"rows={len(rows)} analyzed={len(stats)} missing_think={missing}")
    for idx, name in enumerate(("prompt_tokens", "full_tokens", "no_think_tokens")):
        vals = [s[idx] for s in stats]
        print(f"{name}: min={min(vals)} p50={pct(vals,.5)} p90={pct(vals,.9)} "
              f"p99={pct(vals,.99)} max={max(vals)} mean={statistics.mean(vals):.0f}")
    limits = [int(x) for x in a.limits.split(",") if x.strip()]
    for limit in limits:
        full_fit = sum(1 for s in stats if s[1] <= limit)
        no_fit = sum(1 for s in stats if s[2] <= limit)
        print(f"limit={limit:5d}  full={full_fit:4d}/{len(stats)} "
              f"({full_fit / len(stats):5.1%})  no_think={no_fit:4d}/{len(stats)} "
              f"({no_fit / len(stats):5.1%})")


if __name__ == "__main__":
    main()
