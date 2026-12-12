#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Qwen3.8-27B 8-GPU / 24K / full-data QLoRA SFT (8x A800 80GB).

Matches the run documented in docs/8卡24K全量方案复盘.md:
  - 8 processes, 24,576-token windows, 3 epochs, global batch 32
  - 5,605 open-source + 1,000 self-distilled trajectories (full data)
  - grad-accum 4, LoRA r=16 / alpha=32 / dropout=0.05
  - group_by_length with a 1,200-window mega-batch
  - DDP-safe supervised-token loss with exact global normalization
  - trajectory-level 90/10 split, exact token-weighted eval every 200 steps
  - rank-0-only save every 200 steps, save_total_limit=2, final full eval

Kept from the verified 7-GPU script:
  - per-rank device binding (never device_map="auto" under DDP)
  - DDP-safe loss: the forward goes through the DDP-wrapped model
  - exact global supervised-token normalization across ranks and accumulation
  - exact token-weighted eval (not an average of per-batch means)
  - four memory fixes: supervised-only lm_head/CE, Flash/mem-efficient SDPA
    only, fp32 Q/K/V cast to bf16 at SDPA, chunked/checkpointed lm_head

Launch (8 GPUs):
  torchrun --standalone --nnodes=1 --nproc_per_node=8 \
    src/train_sft_qwen38_8gpu.py \
    --model /path/to/Qwen3.8-27B \
    --data /path/to/prepared_qwen38_sft_24k.jsonl \
    --manifest /path/to/prepared_qwen38_sft_24k.manifest.json \
    --output /path/to/outputs/qwen38-8gpu-24k

Smoke (longest 32 windows, 20 steps, no eval):
  ./src/run_train_8gpu.sh smoke

24K OOM fallback order:
  1) --grad-accum 4 -> 2 (global batch 32 -> 16)
  2) --max-token-length 24576 -> 20480
  3) sequence parallel (Megatron / DeepSpeed-Ulysses); plain DDP is not enough

Important:
  - Run the 24K longest-window smoke before the 3-epoch full run.
  - Requires transformers >= 5.8 (Qwen3_5ForConditionalGeneration).
  - `--expected-world-size 8` guards against accidentally running a 7-GPU job;
    use `--allow-any-world-size` only for a single-GPU smoke test.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import os
import random
import socket
import subprocess
import sys
import time
from dataclasses import dataclass

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
import torch.distributed as dist
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader, Sampler, Subset

# ---------------------------------------------------------------------------
# SDPA patches (same as the verified single-GPU v1 script).
# Math SDPA materializes a 20K x 20K attention matrix (~20.7 GiB) and OOMs.
# ---------------------------------------------------------------------------
torch.backends.cuda.enable_flash_sdp(True)
torch.backends.cuda.enable_mem_efficient_sdp(True)
torch.backends.cuda.enable_math_sdp(False)

_ORIG_SDPA = torch.nn.functional.scaled_dot_product_attention


def _sdpa_bf16(query, key, value, *args, **kwargs):
    # Qwen3.5 linear-attention layers keep the residual stream in float32, so
    # full-attention Q/K/V arrive as float32. Flash/mem-efficient SDPA requires
    # bf16/fp16; cast here to avoid the math fallback.
    if query.dtype == torch.float32:
        query = query.to(torch.bfloat16)
    if key.dtype == torch.float32:
        key = key.to(torch.bfloat16)
    if value.dtype == torch.float32:
        value = value.to(torch.bfloat16)
    return _ORIG_SDPA(query, key, value, *args, **kwargs)


torch.nn.functional.scaled_dot_product_attention = _sdpa_bf16

from datasets import load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoTokenizer,
    BitsAndBytesConfig,
    Qwen3_5ForConditionalGeneration,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)

MAX_TOKEN_LENGTH = 24576
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
LR = 1e-4
GRAD_ACCUM = 4
WARMUP_RATIO = 0.03
WEIGHT_DECAY = 0.01
MAX_GRAD_NORM = 1.0
EVAL_RATIO = 0.10
EVAL_SUBSET_SIZE = 256
TRAIN_SAMPLING_STRATEGY = "group_by_length"
LENGTH_MEGABATCH_SIZE = 1200
EXPECTED_WORLD_SIZE = 8
DDP_TIMEOUT = 7200
SD_SOURCE_PREFIX = "自蒸馏通过jsonl/"
TARGET_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
    "in_proj_a", "in_proj_b", "in_proj_qkv", "in_proj_z", "out_proj",
]
EXPECTED_LORA_MODULES = 48 * 5 + 16 * 4 + 64 * 3  # 496
EXPECTED_TRAINABLE_PARAMS = 116_727_808


# ---------------------------------------------------------------------------
# Distributed helpers
# ---------------------------------------------------------------------------
def dist_initialized() -> bool:
    return dist.is_available() and dist.is_initialized()


def get_rank() -> int:
    if dist_initialized():
        return dist.get_rank()
    return int(os.environ.get("RANK", "0"))


def get_world_size() -> int:
    if dist_initialized():
        return dist.get_world_size()
    return int(os.environ.get("WORLD_SIZE", "1"))


def is_main_process() -> bool:
    return get_rank() == 0


# ---------------------------------------------------------------------------
# Collator (same as v1; batch=1 means no padding)
# ---------------------------------------------------------------------------
@dataclass
class PadCollator:
    pad_token_id: int
    pad_to_multiple_of: int = 1  # batch=1: no padding, avoid math SDPA fallback

    def __call__(self, features):
        max_len = max(len(x["input_ids"]) for x in features)
        m = self.pad_to_multiple_of
        max_len = ((max_len + m - 1) // m) * m
        input_ids, attention, labels = [], [], []
        for x in features:
            n = max_len - len(x["input_ids"])
            input_ids.append(x["input_ids"] + [self.pad_token_id] * n)
            attention.append(x["attention_mask"] + [0] * n)
            labels.append(x["labels"] + [-100] * n)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def _append_jsonl(path: str, record: dict):
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


def _dir_size_mb(path: str) -> float:
    total = 0
    for root, _, files in os.walk(path):
        for name in files:
            try:
                total += os.path.getsize(os.path.join(root, name))
            except OSError:
                pass
    return round(total / (1024 ** 2), 1)


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _gpu_info() -> str:
    try:
        return subprocess.check_output(
            ["nvidia-smi", "-L"], text=True, timeout=30
        ).strip()
    except Exception as e:
        return f"nvidia-smi unavailable: {e!r}"


def _versions() -> dict:
    import accelerate
    import bitsandbytes
    import datasets
    import peft
    import transformers

    return {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_count": torch.cuda.device_count(),
        "transformers": transformers.__version__,
        "peft": peft.__version__,
        "bitsandbytes": bitsandbytes.__version__,
        "datasets": datasets.__version__,
        "accelerate": accelerate.__version__,
    }


def patch_qwen_linear_attention():
    """Make the FLA fast path accept Qwen3.5's float32 residual stream.

    Qwen3.5 keeps the residual stream in float32, but FLA's
    ChunkGatedDeltaRuleFunction asserts q/k/v are bf16. Cast q/k/v (and beta)
    at the FLA boundary; keep g in float32 (the kernel requires fp32 g).
    Disable the fused gated norm and use the torch implementation, which
    tolerates mixed dtypes; the FLA chunk kernel is the performance-critical
    part.
    """
    import transformers.models.qwen3_5.modeling_qwen3_5 as qwen_modeling

    if qwen_modeling.chunk_gated_delta_rule is None:
        return

    orig_chunk = qwen_modeling.chunk_gated_delta_rule
    orig_recurrent = qwen_modeling.fused_recurrent_gated_delta_rule

    def _bf16(t):
        return t.to(torch.bfloat16) if t is not None and t.dtype == torch.float32 else t

    def _chunk(q, k, v, *args, **kwargs):
        q, k, v = _bf16(q), _bf16(k), _bf16(v)
        if kwargs.get("beta") is not None:
            kwargs["beta"] = _bf16(kwargs["beta"])
        return orig_chunk(q, k, v, *args, **kwargs)

    def _recurrent(q, k, v, *args, **kwargs):
        q, k, v = _bf16(q), _bf16(k), _bf16(v)
        if kwargs.get("beta") is not None:
            kwargs["beta"] = _bf16(kwargs["beta"])
        return orig_recurrent(q, k, v, *args, **kwargs)

    qwen_modeling.chunk_gated_delta_rule = _chunk
    qwen_modeling.fused_recurrent_gated_delta_rule = _recurrent
    qwen_modeling.FusedRMSNormGated = None
    if is_main_process():
        print(
            "[fla] patched q/k/v/beta to bf16; torch gated norm enabled",
            flush=True,
        )


class MegaBatchLengthGroupedSampler(Sampler):
    """LengthGroupedSampler with an explicit mega-batch size.

    Transformers 5.8's LengthGroupedSampler only takes batch_size and derives
    mega_batch_mult = min(len(lengths) // (batch_size * 4), 50).  The 24K plan
    uses a ~1,200-window mega-batch, so this wrapper calls
    get_length_grouped_indices with an explicit mega_batch_mult.
    """

    def __init__(self, batch_size, dataset=None, lengths=None,
                 model_input_name="input_ids", mega_batch_size=1200,
                 generator=None):
        from transformers.trainer_pt_utils import LengthGroupedSampler

        self._base = LengthGroupedSampler(
            batch_size,
            dataset=dataset,
            lengths=lengths,
            model_input_name=model_input_name,
            generator=generator,
        )
        self.batch_size = self._base.batch_size
        self.lengths = self._base.lengths
        self.generator = self._base.generator
        self.mega_batch_size = max(1, int(mega_batch_size))

    def __len__(self):
        return len(self._base)

    def __iter__(self):
        from transformers.trainer_pt_utils import get_length_grouped_indices

        if "mega_batch_mult" not in inspect.signature(
            get_length_grouped_indices
        ).parameters:
            return iter(self._base)
        mega_batch_mult = max(
            1, int(round(self.mega_batch_size / self.batch_size))
        )
        indices = get_length_grouped_indices(
            self.lengths,
            self.batch_size,
            mega_batch_mult=mega_batch_mult,
            generator=self.generator,
        )
        return iter(indices)


# ---------------------------------------------------------------------------
# Trainer: supervised-token loss, DDP-safe, exact global normalization
# ---------------------------------------------------------------------------
class SupervisedLossTrainer(Trainer):
    """Only run lm_head + cross_entropy on non-ignored label positions.

    DDP-safe design:
      - `compute_loss` calls `model(**inputs)` on the DDP-wrapped model, so DDP
        prepares its reducer and syncs LoRA gradients.
      - The inner Qwen forward is patched (in main) to return hidden states
        only, so no full-vocabulary logits are materialized.
      - The loss is normalized by the global supervised-token count across all
        ranks and all gradient-accumulation micro-batches (`num_items_in_batch`).
    """

    def __init__(self, *args, lm_head=None, **kwargs):
        super().__init__(*args, **kwargs)
        if lm_head is None:
            raise ValueError("SupervisedLossTrainer requires lm_head=")
        self._lm_head = lm_head
        self._loss_step_id = -1
        self._step_loss_sum = None
        self._step_num_items = None
        self._step_total_tokens = 0
        self._step_windows = 0
        self._local_supervised_tokens_step = 0
        self._local_total_tokens_step = 0
        self._step_total_tokens_global = 0
        self._step_supervised_tokens_global = 0
        self._step_windows_global = 0
        self._last_data_load_time = 0.0
        self._last_metrics_step = -1
        self._exact_step_loss = None
        self._exact_step_loss_step = -1
        self._exact_total_sum = 0.0
        self._exact_total_count = 0.0
        self._exact_total_tokens = 0
        self._exact_total_windows = 0

    def _supervised_loss_sum(self, model, inputs):
        """Return (sum_of_token_losses, num_supervised_tokens, outputs)."""
        input_ids = inputs["input_ids"]
        attention_mask = inputs.get("attention_mask")
        if attention_mask is not None and bool(attention_mask.all()):
            attention_mask = None
        labels = inputs["labels"]

        # DDP forward: the patched Qwen forward returns hidden states only.
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        hidden = getattr(outputs, "last_hidden_state", None)
        if hidden is None:
            hidden = outputs[0]

        shift_hidden = hidden[:, :-1, :]
        shift_labels = labels[:, 1:]
        mask = shift_labels.ne(-100)
        selected_hidden = shift_hidden[mask]
        selected_labels = shift_labels[mask]
        n = int(selected_labels.numel())

        if n == 0:
            # Keep a graph connection so DDP still sees all trainable params.
            return hidden.sum() * 0.0, 0, outputs

        chunk = 1024

        def chunk_loss(h, y):
            logits = self._lm_head(h).float()
            return torch.nn.functional.cross_entropy(logits, y, reduction="sum")

        total = None
        for start in range(0, n, chunk):
            h = selected_hidden[start:start + chunk]
            y = selected_labels[start:start + chunk]
            if torch.is_grad_enabled():
                part = checkpoint(chunk_loss, h, y, use_reentrant=False)
            else:
                part = chunk_loss(h, y)
            total = part if total is None else total + part
        return total, n, outputs

    def compute_loss(self, model, inputs, return_outputs=False,
                     num_items_in_batch=None):
        if num_items_in_batch is None:
            raise RuntimeError(
                "num_items_in_batch is None. Exact DDP normalization needs "
                "`model_accepts_loss_kwargs=True` and "
                "`average_tokens_across_devices=True`. Check the Trainer setup."
            )

        local_sum, local_count, outputs = self._supervised_loss_sum(model, inputs)

        # DDP averages gradients over ranks. To make the final gradient equal to
        # the global token-weighted mean, scale each local sum by world_size and
        # divide by the global token count over all ranks and accumulation steps.
        world_size = get_world_size()
        loss = local_sum * world_size / num_items_in_batch

        if model.training:
            step_id = self.state.global_step
            if self._step_loss_sum is None or step_id != self._loss_step_id:
                self._loss_step_id = step_id
                self._step_loss_sum = torch.zeros(
                    (), device=local_sum.device, dtype=torch.float32
                )
                self._step_total_tokens = 0
                self._step_windows = 0
                self._local_supervised_tokens_step = 0
            self._step_loss_sum = self._step_loss_sum + local_sum.detach().float()
            self._step_num_items = (
                num_items_in_batch.detach()
                if torch.is_tensor(num_items_in_batch)
                else float(num_items_in_batch)
            )
            self._step_total_tokens += int(inputs["input_ids"].numel())
            self._step_windows += int(inputs["input_ids"].shape[0])
            self._local_supervised_tokens_step += int(local_count)

        return (loss, outputs) if return_outputs else loss

    def get_batch_samples(self, epoch_iterator, num_batches, device):
        """Measure the time spent prefetching the next gradient-accumulation step."""
        t0 = time.time()
        result = super().get_batch_samples(epoch_iterator, num_batches, device)
        self._last_data_load_time = time.time() - t0
        return result

    def _get_train_sampler(self, train_dataset=None):
        """Length-bucket one *global* optimizer step (all ranks together).

        The default Trainer sampler groups by per-device batch * grad_accum,
        which is only 4 here; that does not prevent one rank from getting a
        near-20K window while the others wait. Use
        world_size * per_device_batch * grad_accum as the group size so each
        global step contains similarly-sized windows.
        """
        if getattr(self.args, "train_sampling_strategy", "random") != "group_by_length":
            return super()._get_train_sampler(train_dataset)

        ds = train_dataset if train_dataset is not None else self.train_dataset
        if ds is None:
            return None

        from transformers.trainer_pt_utils import LengthGroupedSampler

        lengths = [len(x["input_ids"]) for x in ds]
        group_size = (
            self.args.world_size
            * self.args.train_batch_size
            * self.args.gradient_accumulation_steps
        )
        generator = torch.Generator()
        generator.manual_seed(self.args.seed)
        sampler_kwargs = {
            "dataset": ds,
            "lengths": lengths,
            "model_input_name": "input_ids",
            "generator": generator,
        }
        mega_batch = int(getattr(self.args, "length_megabatch_size", 0))
        supports_mega = "mega_batch_size" in inspect.signature(
            LengthGroupedSampler.__init__
        ).parameters
        if mega_batch > 0 and supports_mega:
            sampler_kwargs["mega_batch_size"] = mega_batch
        if is_main_process():
            print(
                f"[sampler] group_by_length, global group_size={group_size}, "
                f"mega_batch={mega_batch if mega_batch > 0 else 'default'}",
                flush=True,
            )
        if mega_batch > 0 and not supports_mega:
            return MegaBatchLengthGroupedSampler(
                group_size, mega_batch_size=mega_batch, **sampler_kwargs
            )
        return LengthGroupedSampler(group_size, **sampler_kwargs)

    def _save_checkpoint(self, model, trial):
        t0 = time.time()
        super()._save_checkpoint(model, trial)
        dt = time.time() - t0
        if self.is_world_process_zero():
            ckpt = os.path.join(
                self.args.output_dir, f"checkpoint-{self.state.global_step}"
            )
            _append_jsonl(
                os.path.join(self.args.output_dir, "checkpoint_metrics.jsonl"),
                {
                    "step": self.state.global_step,
                    "epoch": self.state.epoch,
                    "path": ckpt,
                    "size_mb": _dir_size_mb(ckpt),
                    "save_time_s": round(dt, 3),
                    "wall_time": time.strftime(
                        "%Y-%m-%dT%H:%M:%S", time.localtime()
                    ),
                },
            )

    @torch.no_grad()
    def evaluate_exact_stats(self, dataloader) -> dict:
        """Token-weighted eval loss and counts, gathered across ranks."""
        t0 = time.time()
        model = self.model
        was_training = model.training
        model.eval()

        total_sum = torch.zeros((), device=self.args.device, dtype=torch.float64)
        total_count = 0
        total_windows = 0
        total_tokens = 0
        try:
            for inputs in dataloader:
                inputs = self._prepare_inputs(inputs)
                local_sum, local_count, _ = self._supervised_loss_sum(model, inputs)
                total_sum = total_sum + local_sum.detach().double()
                total_count += local_count
                total_windows += int(inputs["input_ids"].shape[0])
                total_tokens += int(inputs["input_ids"].numel())

            if dist_initialized():
                stats_t = torch.tensor(
                    [
                        float(total_sum.item()),
                        float(total_count),
                        float(total_windows),
                        float(total_tokens),
                    ],
                    device=self.args.device,
                    dtype=torch.float64,
                )
                dist.all_reduce(stats_t, op=dist.ReduceOp.SUM)
                total_sum_val, count_f, windows_f, tokens_f = stats_t.tolist()
            else:
                total_sum_val = float(total_sum.item())
                count_f = float(total_count)
                windows_f = float(total_windows)
                tokens_f = float(total_tokens)
        finally:
            if was_training:
                model.train()

        runtime_s = time.time() - t0
        loss = total_sum_val / count_f if count_f > 0 else 0.0
        return {
            "loss": loss,
            "loss_sum": total_sum_val,
            "supervised_tokens": int(count_f),
            "windows": int(windows_f),
            "total_tokens": int(tokens_f),
            "runtime_s": runtime_s,
            "supervised_tokens_per_s": (count_f / runtime_s) if runtime_s > 0 else 0.0,
            "tokens_per_s": (tokens_f / runtime_s) if runtime_s > 0 else 0.0,
        }

    def evaluate_exact(self, dataloader) -> float:
        return self.evaluate_exact_stats(dataloader)["loss"]


class ExactLossCallback(TrainerCallback):
    """Exact token-weighted loss + complete per-step metrics."""

    def __init__(self, trainer: SupervisedLossTrainer):
        self.trainer = trainer
        self._last_log_time = None

    def on_train_begin(self, args, state, control, **kwargs):
        self._last_log_time = time.time()

    def on_step_end(self, args, state, control, **kwargs):
        t = self.trainer
        if t._step_loss_sum is None:
            s = torch.zeros((), device=args.device, dtype=torch.float32)
        else:
            s = t._step_loss_sum.clone()
        # Every rank must enter the collectives, even if its local sum is zero.
        if dist_initialized():
            dist.all_reduce(s, op=dist.ReduceOp.SUM)

        tok = torch.tensor(
            float(t._step_total_tokens), device=args.device, dtype=torch.float64
        )
        win = torch.tensor(
            float(t._step_windows), device=args.device, dtype=torch.float64
        )
        if dist_initialized():
            dist.all_reduce(tok, op=dist.ReduceOp.SUM)
            dist.all_reduce(win, op=dist.ReduceOp.SUM)
        t._step_total_tokens_global = int(tok.item())
        t._step_windows_global = int(win.item())
        t._local_total_tokens_step = int(t._step_total_tokens)

        denom = t._step_num_items
        if denom is None:
            t._step_loss_sum = None
            t._step_total_tokens = 0
            t._step_windows = 0
            return
        n = float(denom.detach().cpu()) if torch.is_tensor(denom) else float(denom)
        if n <= 0:
            t._step_loss_sum = None
            t._step_total_tokens = 0
            t._step_windows = 0
            return

        s_val = float(s.detach().cpu())
        t._exact_step_loss = s_val / n
        t._exact_step_loss_step = state.global_step
        t._step_supervised_tokens_global = int(n)
        t._exact_total_sum += s_val
        t._exact_total_count += n
        t._exact_total_tokens += t._step_total_tokens_global
        t._exact_total_windows += t._step_windows_global
        t._step_loss_sum = None
        t._step_total_tokens = 0
        t._step_windows = 0

    def on_log(self, args, state, control, logs=None, **kwargs):
        t = self.trainer
        if logs is None:
            return

        now = time.time()
        step_time = (now - self._last_log_time) if self._last_log_time else 0.0
        self._last_log_time = now

        if (
            t._exact_step_loss is not None
            and t._exact_step_loss_step == state.global_step
        ):
            logs["loss"] = t._exact_step_loss
            if state.global_step != t._last_metrics_step:
                total_tokens = t._step_total_tokens_global
                sup_tokens = t._step_supervised_tokens_global
                step_windows = t._step_windows_global
                logs["step_time_s"] = round(step_time, 3)
                logs["data_load_time_s"] = round(t._last_data_load_time, 3)
                logs["total_tokens"] = total_tokens
                logs["supervised_tokens"] = sup_tokens
                logs["windows"] = step_windows
                logs["tokens_per_s"] = (
                    round(total_tokens / step_time, 2) if step_time > 0 else 0.0
                )
                logs["supervised_tokens_per_s"] = (
                    round(sup_tokens / step_time, 2) if step_time > 0 else 0.0
                )
                logs["local_total_tokens"] = t._local_total_tokens_step
                logs["local_supervised_tokens"] = t._local_supervised_tokens_step
                logs["rank"] = get_rank()
                logs["world_size"] = get_world_size()
                logs["grad_accum"] = t.args.gradient_accumulation_steps
                logs["per_device_batch"] = t.args.per_device_train_batch_size
                logs["wall_time"] = time.strftime(
                    "%Y-%m-%dT%H:%M:%S", time.localtime()
                )
                if torch.cuda.is_available():
                    logs["peak_vram_mib"] = round(
                        torch.cuda.max_memory_allocated() / (1024 ** 2), 1
                    )
                    logs["allocated_mib"] = round(
                        torch.cuda.memory_allocated() / (1024 ** 2), 1
                    )
                    logs["reserved_mib"] = round(
                        torch.cuda.memory_reserved() / (1024 ** 2), 1
                    )
                _append_jsonl(
                    os.path.join(
                        t.args.output_dir, f"metrics_rank{get_rank()}.jsonl"
                    ),
                    logs,
                )
                if t.is_world_process_zero():
                    _append_jsonl(
                        os.path.join(t.args.output_dir, "metrics.jsonl"), logs
                    )
                t._last_metrics_step = state.global_step

        if t._exact_total_count > 0 and "train_loss" in logs:
            logs["train_loss"] = t._exact_total_sum / t._exact_total_count
        if torch.cuda.is_available():
            logs["peak_vram_mib"] = round(
                torch.cuda.max_memory_allocated() / (1024 ** 2), 1
            )


class PeriodicExactEvalCallback(TrainerCallback):
    """Exact token-weighted eval on a fixed subset every N optimizer steps."""

    def __init__(self, trainer: SupervisedLossTrainer, dataloader,
                 eval_steps: int, output_dir: str):
        self.trainer = trainer
        self.dataloader = dataloader
        self.eval_steps = eval_steps
        self.output_dir = output_dir

    def on_step_end(self, args, state, control, **kwargs):
        if self.eval_steps <= 0:
            return
        if state.global_step == 0 or state.global_step % self.eval_steps != 0:
            return
        stats = self.trainer.evaluate_exact_stats(self.dataloader)
        if is_main_process():
            os.makedirs(self.output_dir, exist_ok=True)
            path = os.path.join(self.output_dir, "eval_metrics.jsonl")
            record = {"step": state.global_step, "eval_loss": stats["loss"]}
            record.update(stats)
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(
                f"[exact-eval] step={state.global_step} "
                f"eval_loss={stats['loss']:.6f} "
                f"windows={stats['windows']} "
                f"sup_tokens={stats['supervised_tokens']} "
                f"runtime={stats['runtime_s']:.1f}s",
                flush=True,
            )


# ---------------------------------------------------------------------------
# Data split helpers
# ---------------------------------------------------------------------------
def load_manifest(path: str, ds) -> list:
    with open(path, encoding="utf-8") as f:
        manifest = json.load(f)
    entries = manifest["examples_detail"]
    if len(entries) != len(ds):
        raise ValueError(
            f"manifest entries ({len(entries)}) != dataset rows ({len(ds)})"
        )
    # Verify order on a few rows: token counts and supervised token counts must
    # match exactly. This is what lets us attach `source` by row order.
    check_rows = sorted({0, 1, max(0, len(ds) - 2), max(0, len(ds) - 1)})
    for i in check_rows:
        row = ds[i]
        tokens = len(row["input_ids"])
        sup = sum(1 for x in row["labels"] if x != -100)
        if entries[i]["tokens"] != tokens or entries[i]["supervised_tokens"] != sup:
            raise ValueError(
                f"manifest/dataset order mismatch at row {i}: "
                f"manifest=({entries[i]['tokens']}, {entries[i]['supervised_tokens']}) "
                f"dataset=({tokens}, {sup})"
            )
    return entries


def build_split(ds, entries, eval_ratio: float, seed: int, sd_prefix: str):
    """Attach source and split by trajectory, stratified by data source type."""
    sources = [e["source"] for e in entries]
    ds = ds.add_column("source", sources)

    all_sources = sorted(set(sources))
    self_distilled = [s for s in all_sources if s.startswith(sd_prefix)]
    other = [s for s in all_sources if not s.startswith(sd_prefix)]

    rng = random.Random(seed)
    eval_sources = set()
    for group in (self_distilled, other):
        g = list(group)
        rng.shuffle(g)
        n = max(1, round(len(g) * eval_ratio)) if g else 0
        eval_sources.update(g[:n])

    train_sources = set(all_sources) - eval_sources
    return ds, train_sources, eval_sources


def sample_train_sources(train_sources, frac: float, seed: int, sd_prefix: str):
    """Keep a stratified fraction of train trajectories; eval stays untouched."""
    if frac >= 1.0:
        return set(train_sources)
    self_distilled = [
        s for s in sorted(train_sources) if s.startswith(sd_prefix)
    ]
    other = [
        s for s in sorted(train_sources) if not s.startswith(sd_prefix)
    ]
    rng = random.Random(seed)
    kept = set()
    for group in (self_distilled, other):
        g = list(group)
        rng.shuffle(g)
        n = max(1, round(len(g) * frac)) if g else 0
        kept.update(g[:n])
    return kept


def split_stats(entries, sources, max_len: int):
    selected = [
        e for e in entries
        if e["source"] in sources and e["tokens"] <= max_len
    ]
    return {
        "windows": len(selected),
        "tokens": sum(e["tokens"] for e in selected),
        "supervised_tokens": sum(e["supervised_tokens"] for e in selected),
    }


def _percentile(sorted_vals, p):
    if not sorted_vals:
        return None
    k = (len(sorted_vals) - 1) * p
    lo = int(k)
    hi = min(lo + 1, len(sorted_vals) - 1)
    if lo == hi:
        return sorted_vals[lo]
    return round(
        sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (k - lo), 1
    )


def length_stats(entries, sources, max_len: int):
    vals = sorted(
        e["tokens"] for e in entries
        if e["source"] in sources and e["tokens"] <= max_len
    )
    return {
        "windows": len(vals),
        "min": vals[0] if vals else None,
        "p50": _percentile(vals, 0.50),
        "p75": _percentile(vals, 0.75),
        "p90": _percentile(vals, 0.90),
        "p95": _percentile(vals, 0.95),
        "max": vals[-1] if vals else None,
        "over_16k": sum(1 for v in vals if v > 16384),
        "over_20k": sum(1 for v in vals if v > 20480),
        "over_24k": sum(1 for v in vals if v > 24576),
    }


def source_breakdown(entries, sources, max_len: int, sd_prefix: str):
    sd = {s for s in sources if s.startswith(sd_prefix)}
    os_sources = set(sources) - sd
    out = {}
    for name, subset in (("selfdistill", sd), ("opensource", os_sources)):
        selected = [
            e for e in entries
            if e["source"] in subset and e["tokens"] <= max_len
        ]
        out[name] = {
            "trajectories": len(subset),
            "windows": len(selected),
            "tokens": sum(e["tokens"] for e in selected),
            "supervised_tokens": sum(e["supervised_tokens"] for e in selected),
        }
    return out


def write_split_manifest(path: str, entries, sources, max_len: int):
    rows = [
        {
            "source": e["source"],
            "window": e["window"],
            "tokens": e["tokens"],
            "supervised_tokens": e["supervised_tokens"],
        }
        for e in entries
        if e["source"] in sources and e["tokens"] <= max_len
    ]
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False)


def stratified_subset(ds, size: int, seed: int, sd_prefix: str):
    """Sample a fixed eval subset, stratified by self-distilled vs open source."""
    if size <= 0 or size >= len(ds):
        return ds
    sources = ds["source"]
    sd_idx = [
        i for i, s in enumerate(sources) if s.startswith(sd_prefix)
    ]
    os_idx = [
        i for i, s in enumerate(sources) if not s.startswith(sd_prefix)
    ]
    rng = random.Random(seed)

    n_sd = round(size * len(sd_idx) / max(1, len(ds))) if sd_idx else 0
    n_sd = max(0, min(n_sd, len(sd_idx), size))
    n_os = min(size - n_sd, len(os_idx))
    n_sd = min(size - n_os, len(sd_idx))

    chosen = rng.sample(sd_idx, n_sd) + rng.sample(os_idx, n_os)
    chosen.sort()
    return ds.select(chosen)


def make_exact_eval_loader(trainer, dataset):
    """Shard an eval dataset by rank with no padding/duplication."""
    ws = get_world_size()
    rank = get_rank()
    indices = list(range(rank, len(dataset), ws))
    return DataLoader(
        Subset(dataset, indices),
        batch_size=1,
        collate_fn=trainer.data_collator,
        num_workers=0,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True,
                   help="Qwen3.8-27B model directory")
    p.add_argument("--data", required=True,
                   help="prepared_*.jsonl (input_ids/attention_mask/labels)")
    p.add_argument("--manifest", default=None,
                   help="prepared_*.manifest.json; auto-detected from --data")
    p.add_argument("--output", default="./outputs/qwen38-8gpu-24k")
    p.add_argument("--max-token-length", type=int, default=MAX_TOKEN_LENGTH)
    p.add_argument("--epochs", type=float, default=3.0)
    p.add_argument("--max-steps", type=int, default=-1)
    p.add_argument("--per-device-batch", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=GRAD_ACCUM)
    p.add_argument("--lr", type=float, default=LR)
    p.add_argument("--warmup-ratio", type=float, default=WARMUP_RATIO)
    p.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY)
    p.add_argument("--max-grad-norm", type=float, default=MAX_GRAD_NORM)
    p.add_argument("--eval-ratio", type=float, default=EVAL_RATIO)
    p.add_argument("--eval-steps", type=int, default=200,
                   help="0 disables intermediate exact eval")
    p.add_argument("--eval-subset-size", type=int, default=EVAL_SUBSET_SIZE,
                   help="0 or >= eval size means full eval set")
    p.add_argument("--save-steps", type=int, default=200)
    p.add_argument("--save-total-limit", type=int, default=2)
    p.add_argument("--dataloader-num-workers", type=int, default=0)
    p.add_argument("--max-train-examples", type=int, default=0,
                   help="0 = all; useful for smoke tests")
    p.add_argument("--max-eval-examples", type=int, default=0,
                   help="0 = all; useful for smoke tests")
    p.add_argument("--sort-by-length", action="store_true",
                   help="with --max-train-examples, take the longest windows "
                        "first (use for the 24K memory test)")
    p.add_argument("--train-sampling-strategy", default=TRAIN_SAMPLING_STRATEGY,
                   choices=["random", "group_by_length"],
                   help="group_by_length buckets similar-length windows into "
                        "one global optimizer step; requires --grad-accum")
    p.add_argument("--length-megabatch-size", type=int,
                   default=LENGTH_MEGABATCH_SIZE,
                   help="LengthGroupedSampler mega-batch size (1,200 windows "
                        "in the 24K plan); 0 disables the mega-batch hint")
    p.add_argument("--train-source-frac", type=float, default=1.0,
                   help="fraction of train trajectories to keep, stratified by "
                        "source; eval is unchanged (1.0 = all)")
    p.add_argument("--sd-source-prefix", default=SD_SOURCE_PREFIX,
                   help="manifest source prefix used to mark self-distilled data")
    p.add_argument("--expected-world-size", type=int, default=EXPECTED_WORLD_SIZE,
                   help="fail if WORLD_SIZE differs; 0 disables the check")
    p.add_argument("--allow-any-world-size", action="store_true",
                   help="allow a different WORLD_SIZE (single-GPU smoke only)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume-from-checkpoint", default=None)
    p.add_argument("--ddp-timeout", type=int, default=DDP_TIMEOUT,
                   help="DDP/NCCL timeout in seconds")
    p.add_argument("--skip-final-eval", action="store_true")
    p.add_argument("--lora-r", type=int, default=LORA_R)
    p.add_argument("--lora-alpha", type=int, default=LORA_ALPHA)
    p.add_argument("--lora-dropout", type=float, default=LORA_DROPOUT)
    p.add_argument("--trust-remote-code", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    run_start_time = time.time()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required.")
    if not (0 <= args.eval_ratio < 1):
        raise ValueError("--eval-ratio must be in [0, 1).")
    if not (0 < args.train_source_frac <= 1):
        raise ValueError("--train-source-frac must be in (0, 1].")
    if args.per_device_batch < 1 or args.grad_accum < 1:
        raise ValueError("--per-device-batch and --grad-accum must be >= 1.")

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size_env = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size_env == 1 and torch.cuda.device_count() > 1:
        raise RuntimeError(
            "Multiple GPUs are visible but WORLD_SIZE=1. Launch with "
            "`torchrun --nproc_per_node=8 ...` or "
            "`accelerate launch --num_processes 8 ...`; do not run 8 processes "
            "as independent training jobs."
        )
    if (
        args.expected_world_size > 0
        and world_size_env != args.expected_world_size
        and not args.allow_any_world_size
    ):
        raise RuntimeError(
            f"Expected WORLD_SIZE={args.expected_world_size}, got "
            f"{world_size_env}. Use --allow-any-world-size only for a "
            "single-GPU smoke test."
        )
    torch.cuda.set_device(local_rank)

    if is_main_process():
        print(f"[ddp] world_size={world_size_env} local_rank={local_rank}")

    # ---- tokenizer ----
    tokenizer = AutoTokenizer.from_pretrained(
        args.model, trust_remote_code=args.trust_remote_code, use_fast=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # ---- 4-bit QLoRA ----
    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    device_map = {"": f"cuda:{local_rank}"} if world_size_env > 1 else "auto"
    if is_main_process():
        print(f"[model] device_map={device_map}")

    # Must run before model construction: the layer __init__ reads these globals.
    patch_qwen_linear_attention()

    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.model,
        quantization_config=quant_config,
        dtype=torch.bfloat16,
        device_map=device_map,
        attn_implementation="sdpa",
        trust_remote_code=args.trust_remote_code,
    )
    model.config.use_cache = False
    inner_lm = getattr(getattr(model, "model", None), "language_model", None)
    if inner_lm is not None and getattr(inner_lm, "config", None) is not None:
        inner_lm.config.use_cache = False

    model = prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=True
    )
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )

    lora = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=TARGET_MODULES,
    )
    model = get_peft_model(model, lora)

    # ---- DDP-safe hidden-state forward ----
    # The single-GPU v1 script called `base.model(...)` directly inside
    # compute_loss, which bypasses DDP.forward. Patch the inner Qwen forward
    # instead, so `model(**inputs)` still goes through the DDP wrapper.
    qwen = getattr(getattr(model, "base_model", None), "model", None)
    if qwen is None or not hasattr(qwen, "model") or not hasattr(qwen, "lm_head"):
        raise RuntimeError(
            "Could not locate the inner Qwen backbone / lm_head. "
            "Check the transformers/peft versions."
        )
    lm_head = qwen.lm_head

    def _hidden_forward(*fargs, **fkwargs):
        fkwargs.pop("labels", None)
        fkwargs["output_hidden_states"] = True
        fkwargs["use_cache"] = False
        return qwen.model(*fargs, **fkwargs)

    qwen.forward = _hidden_forward

    # ---- LoRA sanity checks ----
    lora_targets = sorted({
        name.split(".lora_A")[0]
        for name, _ in model.named_modules()
        if ".lora_A" in name
    })
    misplaced = [n for n in lora_targets if ".visual." in n or ".mtp." in n]
    if misplaced:
        raise RuntimeError(
            "LoRA was injected into visual/mtp modules: "
            + ", ".join(misplaced[:5])
        )
    if not any(".linear_attn." in n for n in lora_targets):
        raise RuntimeError(
            "No linear_attn modules received LoRA; check TARGET_MODULES."
        )
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if is_main_process():
        print(f"[lora] target modules: {len(lora_targets)} "
              f"(expected {EXPECTED_LORA_MODULES})")
        print(f"[lora] trainable params: {trainable:,} "
              f"(v1 reference {EXPECTED_TRAINABLE_PARAMS:,})")
        if len(lora_targets) != EXPECTED_LORA_MODULES:
            print("[lora][warning] module count differs from the v1 adapter")
        if trainable != EXPECTED_TRAINABLE_PARAMS:
            print("[lora][warning] trainable param count differs from v1")

    # ---- data ----
    ds = load_dataset("json", data_files=args.data, split="train")

    manifest_path = args.manifest
    if manifest_path is None:
        guess = (
            args.data[:-6] + ".manifest.json"
            if args.data.endswith(".jsonl")
            else args.data + ".manifest.json"
        )
        if not os.path.exists(guess):
            raise ValueError(
                "A manifest is required for trajectory-level splitting; "
                "pass --manifest explicitly."
            )
        manifest_path = guess

    entries = load_manifest(manifest_path, ds)
    with open(manifest_path, encoding="utf-8") as f:
        manifest_meta = json.load(f)
    ds, train_sources, eval_sources = build_split(
        ds, entries, args.eval_ratio, args.seed, args.sd_source_prefix
    )

    if args.train_source_frac < 1.0:
        before = len(train_sources)
        train_sources = sample_train_sources(
            train_sources, args.train_source_frac, args.seed + 2,
            args.sd_source_prefix,
        )
        if is_main_process():
            print(
                f"[data] train_source_frac={args.train_source_frac}: "
                f"{before} -> {len(train_sources)} train trajectories "
                f"(seed={args.seed + 2})",
                flush=True,
            )

    # Split first, then length-filter: this preserves whole trajectories.
    train_ds = ds.filter(lambda x: x["source"] in train_sources)
    eval_ds = ds.filter(lambda x: x["source"] in eval_sources)
    train_ds = train_ds.filter(
        lambda x: len(x["input_ids"]) <= args.max_token_length
    )
    eval_ds = eval_ds.filter(
        lambda x: len(x["input_ids"]) <= args.max_token_length
    )

    # Optional smoke limits. `--sort-by-length` selects the longest windows,
    # which is what the 24K memory test needs. Keep the counts divisible by
    # world_size so DistributedSampler does not pad with duplicate samples.
    ws = get_world_size()
    if args.max_train_examples > 0:
        n_train = max(ws, (args.max_train_examples // ws) * ws)
        if args.sort_by_length:
            lengths = [len(x["input_ids"]) for x in train_ds]
            indices = sorted(
                range(len(lengths)), key=lambda i: lengths[i], reverse=True
            )[:n_train]
            train_ds = train_ds.select(indices)
        else:
            train_ds = train_ds.select(
                list(range(min(len(train_ds), n_train)))
            )
    if args.max_eval_examples > 0:
        n_eval = max(ws, (args.max_eval_examples // ws) * ws)
        eval_ds = eval_ds.select(
            list(range(min(len(eval_ds), n_eval)))
        )

    # A distributed eval sampler pads to a multiple of world_size when the
    # eval set is not divisible by it. Use a multiple so no sample is counted
    # twice in the exact eval loss.
    eval_subset_size = args.eval_subset_size
    if eval_subset_size > 0:
        eval_subset_size = max(ws, (eval_subset_size // ws) * ws)
    eval_subset = stratified_subset(
        eval_ds, eval_subset_size, args.seed + 1, args.sd_source_prefix
    )

    train_stats = split_stats(entries, train_sources, args.max_token_length)
    eval_stats = split_stats(entries, eval_sources, args.max_token_length)
    global_batch = args.per_device_batch * get_world_size() * args.grad_accum
    steps_per_epoch = (
        math.ceil(len(train_ds) / global_batch) if len(train_ds) else 0
    )

    if is_main_process():
        print(f"[data] total rows: {len(ds)}; trainset sources: "
              f"{len(train_sources)}; evalset sources: {len(eval_sources)}")
        print(f"[data] train: {train_stats['windows']} windows / "
              f"{train_stats['tokens']:,} tokens / "
              f"{train_stats['supervised_tokens']:,} supervised "
              f"(dataset rows: {len(train_ds)})")
        print(f"[data] eval:  {eval_stats['windows']} windows / "
              f"{eval_stats['tokens']:,} tokens / "
              f"{eval_stats['supervised_tokens']:,} supervised "
              f"(dataset rows: {len(eval_ds)})")
        print(f"[data] eval subset: {len(eval_subset)} windows")
        print(f"[train] global_batch={global_batch} "
              f"(per_device={args.per_device_batch} x world={get_world_size()} "
              f"x accum={args.grad_accum}); ~{steps_per_epoch} steps/epoch")
        if args.max_train_examples == 0 and train_stats["windows"] != len(train_ds):
            print("[data][warning] manifest train stats and dataset rows differ")
        if args.max_eval_examples == 0 and eval_stats["windows"] != len(eval_ds):
            print("[data][warning] manifest eval stats and dataset rows differ")
        if args.max_train_examples > 0 or args.max_eval_examples > 0:
            print(f"[data] smoke limits: train={len(train_ds)} rows, "
                  f"eval={len(eval_ds)} rows")

    # ---- training arguments ----
    training_args = TrainingArguments(
        output_dir=args.output,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.per_device_batch,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        logging_steps=1,
        save_steps=args.save_steps,
        save_strategy="steps",
        save_total_limit=args.save_total_limit,
        bf16=True,
        fp16=False,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="paged_adamw_8bit",
        lr_scheduler_type="cosine",
        max_grad_norm=args.max_grad_norm,
        report_to="none",
        remove_unused_columns=False,
        dataloader_pin_memory=True,
        dataloader_num_workers=args.dataloader_num_workers,
        prediction_loss_only=True,
        seed=args.seed,
        data_seed=args.seed,
        train_sampling_strategy=args.train_sampling_strategy,
        ddp_find_unused_parameters=False,
        ddp_timeout=args.ddp_timeout,
        average_tokens_across_devices=True,
        eval_strategy="no",
        save_only_model=False,
    )
    # Not a TrainingArguments field in transformers 5.8; attach it for the
    # custom length-grouped sampler.
    training_args.length_megabatch_size = args.length_megabatch_size

    trainer = SupervisedLossTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_subset,
        data_collator=PadCollator(tokenizer.pad_token_id),
        processing_class=tokenizer,
        lm_head=lm_head,
    )
    # The patched forward accepts **kwargs, but set this explicitly so
    # Trainer computes num_items_in_batch and does NOT divide by grad-accum a
    # second time.
    trainer.model_accepts_loss_kwargs = True

    exact_cb = ExactLossCallback(trainer)
    trainer.add_callback(exact_cb)
    # Run before the progress-bar callback so the displayed loss is the exact
    # token-weighted value, not Trainer's internally scaled loss.
    callbacks = trainer.callback_handler.callbacks
    if exact_cb in callbacks:
        callbacks.remove(exact_cb)
        callbacks.insert(0, exact_cb)
    if args.eval_steps > 0:
        eval_loader = trainer.get_eval_dataloader(eval_subset)
        trainer.add_callback(PeriodicExactEvalCallback(
            trainer, eval_loader, args.eval_steps, args.output
        ))

    if is_main_process():
        os.makedirs(args.output, exist_ok=True)
        with open(os.path.join(args.output, "run_config.json"), "w",
                  encoding="utf-8") as f:
            json.dump({
                "argv": sys.argv,
                "args": vars(args),
                "versions": _versions(),
                "gpu_info": _gpu_info(),
                "hostname": socket.gethostname(),
                "train_stats": train_stats,
                "eval_stats": eval_stats,
                "global_batch": global_batch,
                "steps_per_epoch": steps_per_epoch,
                "start_time": time.strftime(
                    "%Y-%m-%dT%H:%M:%S", time.localtime(run_start_time)
                ),
            }, f, ensure_ascii=False, indent=2)

    try:
        train_result = trainer.train(
            resume_from_checkpoint=args.resume_from_checkpoint
        )
    except Exception as exc:
        if "out of memory" in str(exc).lower():
            if is_main_process():
                print(
                    "[oom] CUDA OOM during training. Fallback order:\n"
                    "  1) --grad-accum 4 -> 2 (global batch 32 -> 16)\n"
                    "  2) --max-token-length 24576 -> 20480\n"
                    "  3) sequence parallel (Megatron / DeepSpeed-Ulysses), "
                    "not plain DDP\n"
                    "Keep the same data split and eval ratio; record the "
                    "fallback in run_config.json.",
                    file=sys.stderr,
                    flush=True,
                )
        raise

    # ---- final exact eval, split by data source ----
    final_eval = None
    final_eval_loss = None
    if not args.skip_final_eval:
        eval_sd = eval_ds.filter(
            lambda x: x["source"].startswith(args.sd_source_prefix)
        )
        eval_os = eval_ds.filter(
            lambda x: not x["source"].startswith(args.sd_source_prefix)
        )
        final_eval = {}
        for name, subset in (("selfdistill", eval_sd), ("opensource", eval_os)):
            if len(subset) == 0:
                continue
            stats = trainer.evaluate_exact_stats(
                make_exact_eval_loader(trainer, subset)
            )
            final_eval[name] = stats
            if is_main_process():
                print(
                    f"[exact-eval] {name}: loss={stats['loss']:.6f} "
                    f"windows={stats['windows']} "
                    f"sup_tokens={stats['supervised_tokens']} "
                    f"runtime={stats['runtime_s']:.1f}s",
                    flush=True,
                )
        if final_eval:
            total_sum = sum(s["loss_sum"] for s in final_eval.values())
            total_sup = sum(s["supervised_tokens"] for s in final_eval.values())
            total_windows = sum(s["windows"] for s in final_eval.values())
            total_tokens = sum(s["total_tokens"] for s in final_eval.values())
            total_runtime = sum(s["runtime_s"] for s in final_eval.values())
            final_eval["overall"] = {
                "loss": total_sum / total_sup if total_sup else 0.0,
                "loss_sum": total_sum,
                "supervised_tokens": total_sup,
                "windows": total_windows,
                "total_tokens": total_tokens,
                "runtime_s": total_runtime,
                "supervised_tokens_per_s": (
                    total_sup / total_runtime if total_runtime > 0 else 0.0
                ),
                "tokens_per_s": (
                    total_tokens / total_runtime if total_runtime > 0 else 0.0
                ),
            }
            final_eval_loss = final_eval["overall"]["loss"]
            if is_main_process():
                print(
                    f"[exact-eval] overall: loss={final_eval_loss:.6f} "
                    f"windows={total_windows} "
                    f"sup_tokens={total_sup}",
                    flush=True,
                )

    exact_train_loss = (
        trainer._exact_total_sum / trainer._exact_total_count
        if trainer._exact_total_count > 0 else None
    )
    if exact_train_loss is not None:
        train_result.metrics["train_loss"] = exact_train_loss
    if is_main_process() and exact_train_loss is not None:
        print(f"[train] exact token-weighted train loss: "
              f"{exact_train_loss:.6f}", flush=True)

    if dist_initialized():
        dist.barrier()

    # ---- rank-0-only save ----
    if is_main_process():
        os.makedirs(args.output, exist_ok=True)
        trainer.save_model(args.output)
        tokenizer.save_pretrained(args.output)
        trainer.save_state()

        data_sha = _sha256_file(args.data)
        manifest_sha = _sha256_file(manifest_path)
        script_sha = _sha256_file(os.path.abspath(__file__))
        adapter_dir_size_mb = _dir_size_mb(args.output)
        train_runtime = float(train_result.metrics.get("train_runtime", 0.0) or 0.0)
        peak_vram_mib = (
            round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
            if torch.cuda.is_available() else None
        )
        total_sup = trainer._exact_total_count
        total_tok = trainer._exact_total_tokens
        metrics = {
            "exact_train_loss": exact_train_loss,
            "final_eval_loss": final_eval_loss,
            "final_eval": final_eval,
            "train_windows": train_stats["windows"],
            "train_windows_used": len(train_ds),
            "train_tokens": train_stats["tokens"],
            "train_supervised_tokens": train_stats["supervised_tokens"],
            "eval_windows": eval_stats["windows"],
            "eval_windows_used": len(eval_ds),
            "eval_tokens": eval_stats["tokens"],
            "eval_supervised_tokens": eval_stats["supervised_tokens"],
            "eval_subset_windows": len(eval_subset),
            "global_batch": global_batch,
            "steps_per_epoch": steps_per_epoch,
            "world_size": get_world_size(),
            "max_token_length": args.max_token_length,
            "length_megabatch_size": args.length_megabatch_size,
            "sd_source_prefix": args.sd_source_prefix,
            "grad_accum": args.grad_accum,
            "per_device_batch": args.per_device_batch,
            "global_step": trainer.state.global_step,
            "exact_train_tokens": total_tok,
            "exact_train_supervised_tokens": int(total_sup),
            "exact_train_windows": trainer._exact_total_windows,
            "train_runtime_s": train_runtime,
            "train_samples_per_second": train_result.metrics.get(
                "train_samples_per_second"
            ),
            "train_steps_per_second": train_result.metrics.get(
                "train_steps_per_second"
            ),
            "overall_tokens_per_s": (
                total_tok / train_runtime if train_runtime > 0 else None
            ),
            "overall_supervised_tokens_per_s": (
                total_sup / train_runtime if train_runtime > 0 else None
            ),
            "avg_step_time_s": (
                train_runtime / trainer.state.global_step
                if trainer.state.global_step > 0 else None
            ),
            "peak_vram_mib": peak_vram_mib,
            "adapter_dir_size_mb": adapter_dir_size_mb,
            "hostname": socket.gethostname(),
            "gpu_info": _gpu_info(),
            "versions": _versions(),
            "script_path": os.path.abspath(__file__),
            "script_sha256": script_sha,
            "data_path": os.path.abspath(args.data),
            "data_sha256": data_sha,
            "manifest_path": os.path.abspath(manifest_path),
            "manifest_sha256": manifest_sha,
            "command": " ".join(sys.argv),
            "run_start_time": time.strftime(
                "%Y-%m-%dT%H:%M:%S", time.localtime(run_start_time)
            ),
            "run_end_time": time.strftime(
                "%Y-%m-%dT%H:%M:%S", time.localtime()
            ),
            "run_wall_time_s": round(time.time() - run_start_time, 1),
            "output_dir": os.path.abspath(args.output),
        }
        with open(os.path.join(args.output, "final_metrics.json"), "w",
                  encoding="utf-8") as f:
            json.dump(metrics, f, ensure_ascii=False, indent=2)
        with open(os.path.join(args.output, "log_history.json"), "w",
                  encoding="utf-8") as f:
            json.dump(trainer.state.log_history, f, ensure_ascii=False,
                      indent=2, default=str)
        with open(os.path.join(args.output, "training_config.json"), "w",
                  encoding="utf-8") as f:
            json.dump(vars(args), f, ensure_ascii=False, indent=2)
        with open(os.path.join(args.output, "run_manifest.json"), "w",
                  encoding="utf-8") as f:
            json.dump({
                "run_start_time": metrics["run_start_time"],
                "run_end_time": metrics["run_end_time"],
                "run_wall_time_s": metrics["run_wall_time_s"],
                "command": metrics["command"],
                "hostname": metrics["hostname"],
                "gpu_info": metrics["gpu_info"],
                "versions": metrics["versions"],
                "args": vars(args),
                "data_path": metrics["data_path"],
                "data_sha256": metrics["data_sha256"],
                "manifest_path": metrics["manifest_path"],
                "manifest_sha256": metrics["manifest_sha256"],
                "script_path": metrics["script_path"],
                "script_sha256": metrics["script_sha256"],
                "train_stats": train_stats,
                "eval_stats": eval_stats,
                "final_metrics": metrics,
                "artifacts": {
                    "metrics_jsonl": os.path.join(args.output, "metrics.jsonl"),
                    "eval_metrics_jsonl": os.path.join(args.output, "eval_metrics.jsonl"),
                    "checkpoint_metrics_jsonl": os.path.join(args.output, "checkpoint_metrics.jsonl"),
                    "log_history_json": os.path.join(args.output, "log_history.json"),
                    "trainer_state_json": os.path.join(args.output, "trainer_state.json"),
                    "final_metrics_json": os.path.join(args.output, "final_metrics.json"),
                    "dataset_statistics_json": os.path.join(args.output, "dataset_statistics.json"),
                },
            }, f, ensure_ascii=False, indent=2)

        write_split_manifest(
            os.path.join(args.output, "train_manifest.json"),
            entries, train_sources, args.max_token_length,
        )
        write_split_manifest(
            os.path.join(args.output, "eval_manifest.json"),
            entries, eval_sources, args.max_token_length,
        )
        with open(os.path.join(args.output, "dataset_statistics.json"), "w",
                  encoding="utf-8") as f:
            json.dump({
                "train": train_stats,
                "eval": eval_stats,
                "train_windows_used": len(train_ds),
                "eval_windows_used": len(eval_ds),
                "eval_sources": sorted(eval_sources),
                "eval_subset_windows": len(eval_subset),
                "length_stats": {
                    "all": length_stats(entries, set(train_sources) | set(eval_sources), args.max_token_length),
                    "train": length_stats(entries, train_sources, args.max_token_length),
                    "eval": length_stats(entries, eval_sources, args.max_token_length),
                },
                "source_breakdown": {
                    "train": source_breakdown(entries, train_sources, args.max_token_length, args.sd_source_prefix),
                    "eval": source_breakdown(entries, eval_sources, args.max_token_length, args.sd_source_prefix),
                },
                "manifest_meta": {
                    "records": manifest_meta.get("records"),
                    "sources": manifest_meta.get("sources"),
                    "examples": manifest_meta.get("examples"),
                    "total_tokens": manifest_meta.get("total_tokens"),
                    "supervised_tokens": manifest_meta.get("supervised_tokens"),
                    "max_length": manifest_meta.get("max_length"),
                    "hard_cap": manifest_meta.get("hard_cap"),
                    "examples_over_max_length": manifest_meta.get("examples_over_max_length"),
                    "skipped_oversized": manifest_meta.get("skipped_oversized"),
                },
            }, f, ensure_ascii=False, indent=2)

        print(f"[save] adapter + tokenizer + metrics -> {args.output}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
