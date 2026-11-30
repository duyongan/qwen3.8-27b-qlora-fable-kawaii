# -*- coding: utf-8 -*-
"""Build a QLoRA-ready SFT set from Fable-Kawaii (zh), keeping only samples that
fit a modest context window, so the full HTML is actually learned (no truncation).
"""
import json
import os
import random

SRC = r"..\fable-repo\data\sft_3822_zh_messages.jsonl"
OUT_DIR = "fable_sft"
CHAR_LIMIT = 30000          # assistant 字符上限（约 8-10K token）
VAL_RATIO = 0.1
SEED = 42

rows = []
with open(SRC, "rb") as f:
    for line in f:
        if not line.strip():
            continue
        r = json.loads(line)
        a = r["messages"][2]["content"]
        if len(a) > CHAR_LIMIT:
            continue
        rows.append({
            "uid": r["uid"],
            "level": r["level"],
            "domain": r["domain"],
            "messages": r["messages"],
        })

random.seed(SEED)
random.shuffle(rows)
n_val = max(1, int(len(rows) * VAL_RATIO))
val, train = rows[:n_val], rows[n_val:]

os.makedirs(OUT_DIR, exist_ok=True)
for name, part in (("train.jsonl", train), ("val.jsonl", val)):
    p = os.path.join(OUT_DIR, name)
    with open(p, "w", encoding="utf-8") as f:
        for r in part:
            f.write(json.dumps({"messages": r["messages"]}, ensure_ascii=False) + "\n")
    print(f"{name}: {len(part)} rows, {os.path.getsize(p)/1048576:.1f} MB")

from collections import Counter
print("levels:", dict(sorted(Counter(r["level"] for r in rows).items())))
print("total chars:", f"{sum(len(r['messages'][2]['content']) for r in rows):,}")
print("avg assistant chars:", int(sum(len(r['messages'][2]['content']) for r in rows) / len(rows)))
