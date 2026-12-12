# -*- coding: utf-8 -*-
"""GRPO trainer for the Blender agent (geometry-first) — 8-GPU / 24K.

Launch (8 GPUs, 24K):
    torchrun --standalone --nproc_per_node=8 train_grpo_8gpu_24k.py \
      --model /root/autodl-fs/models/Qwen3.8-27B \
      --adapter /root/autodl-fs/outputs/qwen38-8gpu-full-24k-3ep/final_adapter \
      --data /root/autodl-fs/rl_data/rl_grpo_prompts_os1700_sd300.json \
      --output /root/autodl-fs/outputs/qwen38-grpo-8gpu-24k-plan \
      --G 4 --prompts-per-step 1 --max-turns 6 --max-new-tokens 12288 \
      --max-context-tokens 24576 --max-seq-len 24576 --kl-beta 0.02

Changes vs. the 6-card pilot trainer
------------------------------------
* Defaults: 24K context, 12K generation, 6 turns (the pilot's 3 turns caused
  zero successful submissions).
* KL anchor: a frozen copy of the 8-card 24K SFT adapter is loaded as `ref`;
  `beta * k3_kl` is added to the token loss; `ref_kl` is logged.
* Global metrics: hard_pass / submitted / reward_std / components are
  all-reduced across ranks (the pilot only reported rank-0 local values).
* Every rollout writes `trajectory.json` for diagnosis.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
from bitsandbytes.optim import PagedAdamW8bit
from torch.optim.lr_scheduler import LambdaLR

import grpo
import prompt_builder
import rollout as rollout_lib
from harness import Harness
from model_runtime import ContextTooLong, load_policy


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--adapter", required=True, help="SFT adapter (policy start)")
    p.add_argument("--resume", default=None, help="adapter checkpoint to resume from")
    p.add_argument("--data", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--G", type=int, default=4)
    p.add_argument("--prompts-per-step", type=int, default=1, help="per rank")
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--max-prompts", type=int, default=0, help="global limit for smoke")
    p.add_argument("--epochs", type=int, default=1, help="repeat the prompt pass N times")
    p.add_argument("--lr", type=float, default=1e-6)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--clip-eps", type=float, default=0.2)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--warmup-steps", type=int, default=2)
    p.add_argument("--max-new-tokens", type=int, default=12288)
    p.add_argument("--max-context-tokens", type=int, default=24576)
    p.add_argument("--max-seq-len", type=int, default=24576)
    p.add_argument("--max-tool-output-chars", type=int, default=4000)
    p.add_argument("--max-turns", type=int, default=6)
    p.add_argument("--kl-beta", type=float, default=0.02,
                   help="K3 KL coefficient against the frozen SFT ref adapter")
    p.add_argument("--ref-adapter", default="",
                   help="frozen ref adapter path; defaults to --adapter")
    p.add_argument("--temperature", type=float, default=0.9)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--tool-mode", choices=("norender", "fast", "full"), default="norender")
    p.add_argument("--final-mode", choices=("norender", "fast", "full"), default="norender")
    p.add_argument("--save-steps", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--trust-remote-code", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--cleanup-rollouts", action="store_true")
    return p.parse_args()


def init_distributed():
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        # Rollout lengths vary a lot across ranks; the default 10-minute NCCL
        # watchdog fires while a fast rank waits for a slow rank's generation.
        dist.init_process_group("nccl", timeout=timedelta(hours=2))
        rank = dist.get_rank()
        world = dist.get_world_size()
        local = int(os.environ.get("LOCAL_RANK", rank))
    else:
        rank, world, local = 0, 1, 0
    if torch.cuda.is_available():
        torch.cuda.set_device(local)
    return rank, world, local


def all_reduce_sum(value: float, world: int, device) -> float:
    if world <= 1:
        return float(value)
    t = torch.tensor([float(value)], device=device)
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return float(t.item())


def all_reduce_max_int(value: int, world: int, device) -> int:
    if world <= 1:
        return int(value)
    t = torch.tensor([int(value)], device=device)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return int(t.item())


def is_main(rank: int) -> bool:
    return rank == 0


def lr_lambda_factory(total_steps: int, warmup: int):
    def fn(step: int) -> float:
        if total_steps <= 0:
            return 1.0
        if step < warmup:
            return float(step + 1) / max(1, warmup)
        progress = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    return fn


def summarize_rewards(results):
    comps = {}
    for key in ("R_run", "R_struct", "R_task", "R_visual", "R_eff"):
        vals = [r.reward["components"].get(key, 0.0) for r in results]
        comps[key] = sum(vals) / max(1, len(vals))
    comps["reward"] = sum(r.reward["reward"] for r in results) / max(1, len(results))
    comps["hard_pass"] = sum(
        1 for r in results if all(r.reward.get("hard_gates", {}).values())
    ) / max(1, len(results))
    comps["submitted"] = sum(1 for r in results if r.submitted) / max(1, len(results))
    comps["turns"] = sum(r.turns for r in results) / max(1, len(results))
    comps["tool_calls"] = sum(len(r.tool_calls) for r in results) / max(1, len(results))
    comps["rollout_seconds"] = sum(r.seconds for r in results) / max(1, len(results))
    return comps


def summarize_rewards_global(results, world: int, device) -> dict:
    """Global averages over successful rollout results, all-reduced across ranks."""
    keys = ("R_run", "R_struct", "R_task", "R_visual", "R_eff")
    sums = {k: 0.0 for k in keys}
    reward_sum = 0.0
    hard_pass = 0.0
    submitted = 0.0
    turns = 0.0
    tool_calls = 0.0
    rollout_seconds = 0.0
    n = len(results)
    for r in results:
        comp = r.reward.get("components", {})
        for k in keys:
            sums[k] += float(comp.get(k, 0.0))
        reward_sum += float(r.reward.get("reward", 0.0))
        hard_pass += 1.0 if all(r.reward.get("hard_gates", {}).values()) else 0.0
        submitted += 1.0 if r.submitted else 0.0
        turns += float(r.turns)
        tool_calls += float(len(r.tool_calls))
        rollout_seconds += float(r.seconds)
    vals = [sums[k] for k in keys] + [
        reward_sum,
        hard_pass,
        submitted,
        turns,
        tool_calls,
        rollout_seconds,
        float(n),
    ]
    t = torch.tensor(vals, dtype=torch.float64, device=device)
    if world > 1:
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
    vals = t.tolist()
    n_g = max(1.0, vals[-1])
    out = {k: vals[i] / n_g for i, k in enumerate(keys)}
    out["reward"] = vals[5] / n_g
    out["hard_pass"] = vals[6] / n_g
    out["submitted"] = vals[7] / n_g
    out["turns"] = vals[8] / n_g
    out["tool_calls"] = vals[9] / n_g
    out["rollout_seconds"] = vals[10] / n_g
    return out


def save_trajectory(workdir, rr) -> None:
    """Persist the full rollout transcript next to the Blender result."""
    payload = {
        "record_id": rr.record_id,
        "description": rr.description,
        "messages": rr.messages,
        "tool_calls": rr.tool_calls,
        "submitted": rr.submitted,
        "turns": rr.turns,
        "seconds": rr.seconds,
        "error": rr.error,
        "reward": rr.reward,
    }
    try:
        (Path(workdir) / "trajectory.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8"
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[trajectory][warn] {type(exc).__name__}: {exc}", flush=True)


def main() -> int:
    args = parse_args()
    rank, world, local = init_distributed()
    device = torch.device(f"cuda:{local}" if torch.cuda.is_available() else "cpu")
    random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)

    records = prompt_builder.load_records(args.data)
    if args.max_prompts > 0:
        records = records[: args.max_prompts]
    random.Random(args.seed).shuffle(records)
    rank_records = records[rank::world]
    train_records = rank_records * max(1, args.epochs)
    local_steps = math.ceil(len(train_records) / max(1, args.prompts_per_step))
    total_steps = all_reduce_max_int(local_steps, world, device)
    if args.max_steps > 0:
        total_steps = min(total_steps, args.max_steps)

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    if is_main(rank):
        run_config = dict(vars(args))
        run_config.update(
            {
                "rank": rank,
                "world_size": world,
                "n_records": len(records),
                "n_rank_records": len(rank_records),
                "n_rank_records_train": len(train_records),
                "total_steps": total_steps,
                "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            }
        )
        (output / "run_config.json").write_text(
            json.dumps(run_config, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"[data] records={len(records)} rank_records={len(rank_records)} "
              f"world={world} total_steps={total_steps}", flush=True)

    if args.dry_run:
        if is_main(rank):
            sample = prompt_builder.build_user_content(prompt_builder.description_of(records[0]))
            print(sample[:1200])
            print(f"[dry-run] would run {total_steps} steps x {args.prompts_per_step} prompts/rank x G={args.G}")
        if world > 1:
            dist.barrier()
            dist.destroy_process_group()
        return 0

    policy = load_policy(
        args.model,
        args.resume or args.adapter,
        local_rank=local,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        trust_remote_code=args.trust_remote_code,
        verbose=is_main(rank),
    )
    if args.kl_beta > 0:
        ref_path = args.ref_adapter or args.adapter
        policy.model.load_adapter(ref_path, adapter_name="ref", is_trainable=False)
        policy.model.set_adapter("default")
        if is_main(rank):
            print(f"[grpo] loaded frozen ref adapter: {ref_path}", flush=True)
    dropped = policy.disable_dropout()
    if is_main(rank):
        print(f"[grpo] disabled {dropped} dropout modules for deterministic log-probs", flush=True)
    params = policy.trainable_parameters()
    optimizer = PagedAdamW8bit(params, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = LambdaLR(optimizer, lr_lambda_factory(total_steps, args.warmup_steps))

    harness = Harness()
    rollout_cfg = rollout_lib.RolloutConfig(
        max_turns=args.max_turns,
        max_new_tokens=args.max_new_tokens,
        max_tool_output_chars=args.max_tool_output_chars,
        tool_mode=args.tool_mode,
        final_mode=args.final_mode,
        max_history_tokens=args.max_context_tokens,
    )

    metrics_path = output / "metrics.jsonl"
    if is_main(rank):
        metrics_path.write_text("", encoding="utf-8")
    totals = {"steps": 0, "tokens": 0.0, "loss_sum": 0.0, "reward_sum": 0.0, "reward_n": 0.0}

    for step in range(total_steps):
        t0 = time.time()
        torch.cuda.reset_peak_memory_stats(device) if torch.cuda.is_available() else None
        start = step * args.prompts_per_step
        batch_records = train_records[start : start + args.prompts_per_step]

        results = []  # [(group_index, RolloutResult)]
        group_rewards = [0.0] * (len(batch_records) * args.G)
        for pi, record in enumerate(batch_records):
            for g in range(args.G):
                gi = pi * args.G + g
                workdir = output / "rollouts" / f"step_{step:04d}" / f"r{rank}_p{pi}_g{g}"
                try:
                    rr = rollout_lib.run_rollout(policy, harness, record, workdir, rollout_cfg)
                except Exception as exc:  # noqa: BLE001
                    if is_main(rank):
                        print(f"[rollout][error] step={step} p={pi} g={g}: {type(exc).__name__}: {exc}",
                              flush=True)
                    continue
                group_rewards[gi] = float(rr.reward["reward"])
                results.append((gi, rr))
                save_trajectory(workdir, rr)

        # ------------------------------------------------------------ rewards
        rewards_t = torch.tensor(group_rewards, dtype=torch.float32, device=device)
        if rewards_t.numel() == 0:
            adv = torch.zeros(0, device=device)
        else:
            adv = grpo.group_advantages(rewards_t, args.G)

        # Only rollouts with a training example and within the sequence budget
        # contribute tokens / gradients.
        valid = []
        for gi, rr in results:
            if rr.input_ids is None or rr.assistant_mask is None:
                continue
            if len(rr.input_ids) > args.max_seq_len:
                continue
            valid.append((gi, rr))

        local_tokens = sum(len(rr.assistant_mask) for _, rr in valid)
        global_tokens = all_reduce_sum(local_tokens, world, device)

        local_loss_sum = 0.0
        local_kl = 0.0
        local_ref_kl_sum = 0.0
        local_ref_kl_tokens = 0
        local_clip = 0.0
        local_ratio = 0.0
        n_examples = 0
        if global_tokens > 0:
            for gi, rr in valid:
                adv_value = float(adv[gi].item()) if gi < adv.numel() else 0.0
                try:
                    logp, n = policy.logprobs(rr.input_ids, rr.assistant_mask)
                except Exception as exc:  # noqa: BLE001
                    if is_main(rank):
                        print(f"[logprob][error] {type(exc).__name__}: {exc}", flush=True)
                    continue
                if n == 0:
                    continue
                ref_logp = None
                if args.kl_beta > 0:
                    policy.set_adapter("ref")
                    with torch.no_grad():
                        ref_logp, _ = policy.logprobs(
                            rr.input_ids, rr.assistant_mask, train=False
                        )
                    policy.set_adapter("default")
                    policy.training_mode(train=True)
                old = logp.detach()
                adv_t = torch.full_like(logp, adv_value)
                mask = torch.ones_like(logp, dtype=torch.bool)
                token_loss = grpo.grpo_token_loss(logp, old, adv_t, mask, args.clip_eps)
                loss = token_loss.sum() / global_tokens
                if ref_logp is not None:
                    kl_tokens = grpo.k3_kl(logp, ref_logp, mask)
                    kl_sum = float(kl_tokens.sum().detach().item())
                    local_ref_kl_sum += kl_sum
                    local_ref_kl_tokens += n
                    loss = loss + (args.kl_beta * kl_tokens.sum() / global_tokens)
                loss.backward()
                stats = grpo.compute_stats(
                    logp.detach(), old, float(token_loss.sum().detach().item()), n, args.clip_eps
                )
                local_loss_sum += stats.loss_sum
                local_kl += stats.approx_kl
                local_clip += stats.clip_fraction
                local_ratio += stats.ratio_mean
                n_examples += 1
                del logp, old, adv_t, mask, token_loss, loss
                if ref_logp is not None:
                    del ref_logp
                if args.kl_beta > 0:
                    del kl_tokens
                if n_examples % 4 == 0 and torch.cuda.is_available():
                    torch.cuda.empty_cache()

            # manual all-reduce of LoRA gradients (SUM); the loss was already
            # normalized by the global token count.
            for p in params:
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
                if world > 1:
                    dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
            torch.nn.utils.clip_grad_norm_(params, args.grad_clip)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
        else:
            if is_main(rank):
                print(f"[step {step}] no supervision tokens; skipping update", flush=True)

        # ----------------------------------------------------------- metrics
        global_tokens_f = all_reduce_sum(local_tokens, world, device)
        reward_sum = all_reduce_sum(sum(group_rewards), world, device)
        reward_n = all_reduce_sum(len(group_rewards), world, device)
        reward_sq_sum = all_reduce_sum(sum(float(x) ** 2 for x in group_rewards), world, device)
        loss_sum_g = all_reduce_sum(local_loss_sum, world, device)
        kl_g = all_reduce_sum(local_kl, world, device)
        ref_kl_sum_g = all_reduce_sum(local_ref_kl_sum, world, device)
        ref_kl_tokens_g = all_reduce_sum(local_ref_kl_tokens, world, device)
        clip_g = all_reduce_sum(local_clip, world, device)
        ratio_g = all_reduce_sum(local_ratio, world, device)
        n_ex_g = all_reduce_sum(n_examples, world, device)
        comps = summarize_rewards_global([rr for _, rr in results], world, device)
        step_time = time.time() - t0
        peak_mib = (
            torch.cuda.max_memory_allocated(device) / (1024 ** 2)
            if torch.cuda.is_available() else 0.0
        )
        row = {
            "step": step + 1,
            "wall_time": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "step_time_s": round(step_time, 3),
            "lr": scheduler.get_last_lr()[0],
            "global_tokens": int(global_tokens_f),
            "n_examples": int(n_ex_g),
            "n_rollouts": int(reward_n),
            "reward_mean": round(reward_sum / max(1.0, reward_n), 6),
            "reward_std": round(
                math.sqrt(
                    max(
                        0.0,
                        reward_sq_sum / max(1.0, reward_n)
                        - (reward_sum / max(1.0, reward_n)) ** 2,
                    )
                ),
                6,
            ),
            "loss_mean": round(loss_sum_g / max(1.0, global_tokens_f), 6),
            "approx_kl": round(kl_g / max(1.0, n_ex_g), 6),
            "ref_kl": round(ref_kl_sum_g / max(1.0, ref_kl_tokens_g), 6),
            "clip_fraction": round(clip_g / max(1.0, n_ex_g), 6),
            "ratio_mean": round(ratio_g / max(1.0, n_ex_g), 6),
            "peak_vram_mib": round(peak_mib, 1),
            **{f"mean_{k}": round(v, 6) for k, v in comps.items()},
        }
        totals["steps"] += 1
        totals["tokens"] += global_tokens_f
        totals["loss_sum"] += loss_sum_g
        totals["reward_sum"] += reward_sum
        totals["reward_n"] += reward_n
        if is_main(rank):
            with metrics_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(
                f"[step {step + 1}/{total_steps}] reward={row['reward_mean']:.4f} "
                f"loss={row['loss_mean']:.4f} tokens={row['global_tokens']} "
                f"examples={row['n_examples']} step={row['step_time_s']:.1f}s "
                f"vram={row['peak_vram_mib']:.0f}MiB",
                flush=True,
            )
            if args.save_steps > 0 and (step + 1) % args.save_steps == 0:
                ckpt = output / f"checkpoint-{step + 1:04d}"
                policy.save_adapter(str(ckpt))
                print(f"[checkpoint] saved {ckpt}", flush=True)
        if world > 1:
            dist.barrier()
        if args.cleanup_rollouts:
            for _, rr in results:
                try:
                    import shutil
                    shutil.rmtree(rr.workdir, ignore_errors=True)
                except Exception:
                    pass

    if is_main(rank):
        final_dir = output / "final_adapter"
        policy.save_adapter(str(final_dir))
        final_metrics = dict(totals)
        final_metrics["mean_loss"] = totals["loss_sum"] / max(1.0, totals["tokens"])
        final_metrics["mean_reward"] = totals["reward_sum"] / max(1.0, totals["reward_n"])
        final_metrics["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        (output / "final_metrics.json").write_text(
            json.dumps(final_metrics, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"[done] saved {final_dir}", flush=True)
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
