# -*- coding: utf-8 -*-
"""Build a QLoRA SFT set from Fable-Kawaii (zh) with a **token-based** gate.

The teacher version filtered by 30,000 assistant characters. For Qwen3.8 that
is not a length gate: the same sample can be ~8K tokens in one chat-template
rendering and 12-15K in another (and 8K context only fits 1/1081 full samples).
This version renders the actual chat template, counts tokens, and keeps only
samples that fit -- no silent HTML truncation.

Usage:
    python src/build_dataset.py \
      --model /path/to/Qwen3.8-27B \
      --src ../fable-repo/data/sft_3822_zh_messages.jsonl \
      --out-dir fable_sft --max-tokens 16384
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
import re
import statistics

from transformers import AutoTokenizer

FIT_LIMITS = (4096, 8192, 10240, 12288, 14336, 16384, 20480, 24576, 32768)


def split_think(text: str):
    m = re.match(r"^<think>\s*(.*?)\s*</think>\s*(.*)$", text, re.S)
    if not m:
        return None, None
    return m.group(1), m.group(2)


def pct(vals, q):
    vals = sorted(vals)
    return vals[min(len(vals) - 1, int(q * len(vals)))]


def token_length(tok, msgs):
    """Return (prompt_tokens, full_tokens, no_think_tokens) or None."""
    sys_m, user_m, asst = msgs[0]["content"], msgs[1]["content"], msgs[2]["content"]
    reasoning, answer = split_think(asst)
    if reasoning is None:
        return None
    prompt_msgs = [
        {"role": "system", "content": sys_m},
        {"role": "user", "content": user_m},
    ]
    full_msgs = prompt_msgs + [
        {"role": "assistant", "content": answer, "reasoning_content": reasoning}
    ]
    prompt = tok.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
    full = tok.apply_chat_template(full_msgs, tokenize=False, add_generation_prompt=False)
    p = tok(prompt, add_special_tokens=False)["input_ids"]
    f = tok(full, add_special_tokens=False)["input_ids"]
    if f[: len(p)] != p:
        p = f[: len(p)]
    no_think_msgs = prompt_msgs + [{"role": "assistant", "content": answer}]
    no_think = tok.apply_chat_template(no_think_msgs, tokenize=False, add_generation_prompt=False)
    n = tok(no_think, add_special_tokens=False)["input_ids"]
    return len(p), len(f), len(n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Qwen3.8-27B path (tokenizer source)")
    ap.add_argument("--src", default=r"..\fable-repo\data\sft_3822_zh_messages.jsonl")
    ap.add_argument("--out-dir", default="fable_sft")
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--val-ratio", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--trust-remote-code", action="store_true")
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=a.trust_remote_code)
    rows, skipped, missing_think = [], 0, 0
    lens = []
    with open(a.src, "rb") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            msgs = r["messages"]
            out = token_length(tok, msgs)
            if out is None:
                missing_think += 1
                continue
            p, full, no_think = out
            lens.append({"prompt": p, "full": full, "no_think": no_think})
            if full > a.max_tokens:
                skipped += 1
                continue
            rows.append(
                {
                    "uid": r.get("uid"),
                    "level": r.get("level"),
                    "domain": r.get("domain"),
                    "messages": msgs,
                    "tokens": {"prompt": p, "full": full, "no_think": no_think},
                }
            )

    random.seed(a.seed)
    random.shuffle(rows)
    n_val = max(1, int(len(rows) * a.val_ratio))
    val, train = rows[:n_val], rows[n_val:]
    os.makedirs(a.out_dir, exist_ok=True)
    for name, part in (("train.jsonl", train), ("val.jsonl", val)):
        p = os.path.join(a.out_dir, name)
        with open(p, "w", encoding="utf-8") as f:
            for r in part:
                f.write(json.dumps({"messages": r["messages"]}, ensure_ascii=False) + "\n")
        print(f"{name}: {len(part)} rows, {os.path.getsize(p) / 1048576:.1f} MB")

    full_vals = [x["full"] for x in lens]
    no_vals = [x["no_think"] for x in lens]
    fit = {
        str(limit): {
            "full": sum(1 for v in full_vals if v <= limit),
            "no_think": sum(1 for v in no_vals if v <= limit),
            "total": len(full_vals),
        }
        for limit in FIT_LIMITS
    }
    manifest = {
        "src": a.src,
        "model": a.model,
        "max_tokens": a.max_tokens,
        "total": len(lens),
        "kept": len(rows),
        "skipped_over_max": skipped,
        "missing_think": missing_think,
        "train": len(train),
        "val": len(val),
        "levels": dict(sorted(collections.Counter(r.get("level") for r in rows).items())),
        "token_stats": {
            "full": {
                "min": min(full_vals) if full_vals else 0,
                "p50": pct(full_vals, 0.5) if full_vals else 0,
                "p90": pct(full_vals, 0.9) if full_vals else 0,
                "p99": pct(full_vals, 0.99) if full_vals else 0,
                "max": max(full_vals) if full_vals else 0,
                "mean": round(statistics.mean(full_vals), 1) if full_vals else 0,
            },
            "no_think": {
                "min": min(no_vals) if no_vals else 0,
                "p50": pct(no_vals, 0.5) if no_vals else 0,
                "p90": pct(no_vals, 0.9) if no_vals else 0,
                "max": max(no_vals) if no_vals else 0,
            },
        },
        "fit_at": fit,
    }
    with open(os.path.join(a.out_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    print("\nfit counts (full / no_think / total):")
    for limit in FIT_LIMITS:
        x = fit[str(limit)]
        print(f"  {limit:5d}: {x['full']:4d} / {x['no_think']:4d} / {x['total']}")


if __name__ == "__main__":
    main()
