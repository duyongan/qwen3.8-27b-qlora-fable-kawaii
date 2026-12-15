# -*- coding: utf-8 -*-
"""Evaluate a GRPO adapter on the held-out RL prompts.

Default: greedy decoding, G=1, final_mode=full (a real 120-240 frame MP4 per
prompt).  Use --final-mode norender for a fast geometry-only pass, and --sample
to evaluate stochastic rollouts.

Launch (6 GPUs):
    torchrun --standalone --nproc_per_node=6 eval_rl.py \
      --model /root/autodl-fs/models/Qwen3.8-27B \
      --adapter /root/autodl-fs/outputs/qwen38-grpo-smoke/final_adapter \
      --data /root/autodl-fs/rl_data/rl_eval.json \
      --output /root/autodl-fs/outputs/qwen38-grpo-eval
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch.distributed as dist

import prompt_builder
import rollout as rollout_lib
from harness import Harness
from model_runtime import load_policy


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--adapter", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--G", type=int, default=1)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--max-turns", type=int, default=12)
    p.add_argument("--max-new-tokens", type=int, default=8192)
    p.add_argument("--max-tool-output-chars", type=int, default=4000)
    p.add_argument("--tool-mode", choices=("norender", "fast", "full"), default="norender")
    p.add_argument("--final-mode", choices=("norender", "fast", "full"), default="full")
    p.add_argument("--sample", action="store_true", help="sample instead of greedy")
    p.add_argument("--temperature", type=float, default=0.9)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--max-context-tokens", type=int, default=24000)
    p.add_argument("--trust-remote-code", action="store_true")
    return p.parse_args()


def init_distributed():
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        dist.init_process_group("nccl")
        rank = dist.get_rank()
        world = dist.get_world_size()
        local = int(os.environ.get("LOCAL_RANK", rank))
    else:
        rank, world, local = 0, 1, 0
    if torch.cuda.is_available():
        torch.cuda.set_device(local)
    return rank, world, local


def main() -> int:
    args = parse_args()
    rank, world, local = init_distributed()
    records = prompt_builder.load_records(args.data)
    if args.limit > 0:
        records = records[: args.limit]
    rank_records = records[rank::world]
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    if rank == 0:
        (output / "eval_config.json").write_text(
            json.dumps(vars(args), indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"[eval] records={len(records)} rank_records={len(rank_records)} world={world}", flush=True)

    policy = load_policy(
        args.model,
        args.adapter,
        local_rank=local,
        trust_remote_code=args.trust_remote_code,
        verbose=rank == 0,
    )
    harness = Harness()
    cfg = rollout_lib.RolloutConfig(
        max_turns=args.max_turns,
        max_new_tokens=args.max_new_tokens,
        max_tool_output_chars=args.max_tool_output_chars,
        tool_mode=args.tool_mode,
        final_mode=args.final_mode,
        max_history_tokens=args.max_context_tokens,
        greedy=not args.sample,
        build_training_example=False,
    )

    rows = []
    started = time.time()
    for i, record in enumerate(rank_records):
        for g in range(args.G):
            workdir = output / "rollouts" / f"r{rank}_i{i}_g{g}"
            t0 = time.time()
            try:
                rr = rollout_lib.run_rollout(policy, harness, record, workdir, cfg)
                row = {
                    "id": rr.record_id,
                    "category": record.get("category"),
                    "difficulty": record.get("difficulty"),
                    "g": g,
                    "reward": rr.reward["reward"],
                    "components": rr.reward["components"],
                    "hard_gates": rr.reward.get("hard_gates", {}),
                    "caps_applied": rr.reward.get("caps_applied", []),
                    "submitted": rr.submitted,
                    "turns": rr.turns,
                    "tool_calls": len(rr.tool_calls),
                    "seconds": round(rr.seconds, 3),
                    "workdir": rr.workdir,
                    "error": rr.error,
                }
            except Exception as exc:  # noqa: BLE001
                row = {
                    "id": str(record.get("id") or ""),
                    "category": record.get("category"),
                    "difficulty": record.get("difficulty"),
                    "g": g,
                    "reward": 0.0,
                    "components": {},
                    "hard_gates": {},
                    "caps_applied": ["eval_exception"],
                    "submitted": False,
                    "turns": 0,
                    "tool_calls": 0,
                    "seconds": round(time.time() - t0, 3),
                    "workdir": str(workdir),
                    "error": f"{type(exc).__name__}: {exc}",
                }
            rows.append(row)
            if rank == 0:
                print(
                    f"[eval {len(rows)}] id={row['id']} reward={row['reward']:.4f} "
                    f"submitted={row['submitted']} {row['seconds']:.1f}s",
                    flush=True,
                )

    rank_path = output / f"eval_rank{rank}.jsonl"
    with rank_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    if world > 1:
        dist.barrier()

    if rank == 0:
        merged = []
        for r in range(world):
            p = output / f"eval_rank{r}.jsonl"
            if p.exists():
                with p.open(encoding="utf-8") as f:
                    merged.extend(json.loads(line) for line in f if line.strip())
        detail_path = output / "eval_details.jsonl"
        with detail_path.open("w", encoding="utf-8") as f:
            for row in merged:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

        def agg(rows_subset):
            n = len(rows_subset)
            if n == 0:
                return {"n": 0}
            comps = defaultdict(float)
            for row in rows_subset:
                for k, v in row.get("components", {}).items():
                    comps[k] += float(v)
            return {
                "n": n,
                "reward_mean": sum(float(r["reward"]) for r in rows_subset) / n,
                "reward_std": float(torch.tensor([float(r["reward"]) for r in rows_subset]).std().item())
                if n > 1 else 0.0,
                "submitted_rate": sum(1 for r in rows_subset if r.get("submitted")) / n,
                "hard_pass_rate": sum(
                    1 for r in rows_subset if r.get("hard_gates") and all(r["hard_gates"].values())
                ) / n,
                "mean_turns": sum(r.get("turns", 0) for r in rows_subset) / n,
                "mean_tool_calls": sum(r.get("tool_calls", 0) for r in rows_subset) / n,
                "mean_seconds": sum(r.get("seconds", 0.0) for r in rows_subset) / n,
                "components": {k: v / n for k, v in comps.items()},
            }

        by_category = defaultdict(list)
        by_difficulty = defaultdict(list)
        for row in merged:
            by_category[str(row.get("category"))].append(row)
            by_difficulty[str(row.get("difficulty"))].append(row)
        metrics = {
            "overall": agg(merged),
            "by_category": {k: agg(v) for k, v in sorted(by_category.items())},
            "by_difficulty": {k: agg(v) for k, v in sorted(by_difficulty.items())},
            "n_records": len(records),
            "elapsed_s": round(time.time() - started, 1),
            "final_mode": args.final_mode,
            "greedy": not args.sample,
            "G": args.G,
            "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        (output / "eval_metrics.json").write_text(
            json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(json.dumps(metrics["overall"], indent=2, ensure_ascii=False), flush=True)

    if world > 1:
        dist.barrier()
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
