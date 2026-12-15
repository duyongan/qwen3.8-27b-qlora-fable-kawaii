# -*- coding: utf-8 -*-
"""QLoRA fine-tuning for Qwen3.8-27B on the Fable-Kawaii scene data.

Improvements over the teacher version
-------------------------------------
1. Causal-LM shift in the chunked CE: logits[t] predicts labels[t+1].
   The original `chunked_ce(logits, labels)` trained the model to copy the
   current token (loss -> 0.001, generation degenerates to `55555...`).
2. Over-long samples are **skipped**, not silently truncated. Truncating the
   HTML is what made 4K/8K runs learn only the prefix.
3. A loss gate watches the whole curve (not just step 1): a sustained loss
   below 0.05 or NaN/Inf stops training immediately. The copy-token bug is
   visible at step ~100, long before checkpoint-150.
4. Defaults follow the successful settings: lr 2e-5, max_len 16K, eval and
   save steps explicit. The old 1e-4 default collapses a 27B model quickly.
5. Multi-GPU: launch with `torchrun --nproc_per_node=8`. Each rank loads its
   own 4-bit copy on its local GPU (`device_map={"": local_rank}`); only rank 0
   saves the adapter. The training hyper-parameters are unchanged.
"""
import argparse
import json
import math
import os
import re
import statistics

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
                          Trainer, TrainerCallback, TrainingArguments)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training


def split_think(text):
    m = re.match(r"^<think>\s*(.*?)\s*</think>\s*(.*)$", text, re.S)
    if not m:
        return None, None
    return m.group(1), m.group(2)


def build_ids(tok, msgs):
    """Render prompt+assistant and return (input_ids, labels) without truncation."""
    sys_m, user_m, asst_m = msgs["system"], msgs["user"], msgs["assistant"]
    reasoning, answer = split_think(asst_m)
    if reasoning is None:
        return None
    prompt_msgs = [{"role": "system", "content": sys_m},
                   {"role": "user", "content": user_m}]
    full_msgs = prompt_msgs + [{"role": "assistant", "content": answer,
                                "reasoning_content": reasoning}]
    prompt = tok.apply_chat_template(prompt_msgs, tokenize=False,
                                     add_generation_prompt=True)
    full = tok.apply_chat_template(full_msgs, tokenize=False,
                                   add_generation_prompt=False)
    p = tok(prompt, add_special_tokens=False)["input_ids"]
    f = tok(full, add_special_tokens=False)["input_ids"]
    if f[:len(p)] != p:
        p = f[:len(p)]
    labels = [-100] * len(p) + f[len(p):]
    return f, labels


class SFTDataset(Dataset):
    """Tokenized SFT rows. Over-long HTML is skipped, never truncated."""

    def __init__(self, path, tok, max_len):
        self.tok = tok
        self.max_len = max_len
        self.rows = []
        skipped_long = 0
        lengths = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                msgs = json.loads(line)["messages"]
                item = {"system": msgs[0]["content"],
                        "user": msgs[1]["content"],
                        "assistant": msgs[2]["content"]}
                out = build_ids(tok, item)
                if out is None:
                    continue
                ids, labels = out
                if len(ids) < 32:
                    continue
                if len(ids) > max_len:
                    skipped_long += 1
                    continue
                lengths.append(len(ids))
                self.rows.append((ids, labels))
        self.lengths = lengths
        med = statistics.median(lengths) if lengths else 0
        print(f"[dataset] {path}: kept {len(self.rows)}, skipped_over_max {skipped_long}, "
              f"max_kept {max(lengths) if lengths else 0}, median {med}", flush=True)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        ids, labels = self.rows[i]
        return {"input_ids": ids, "labels": labels}


class Collator:
    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, batch):
        m = max(len(b["input_ids"]) for b in batch)
        input_ids, labels, attn = [], [], []
        for b in batch:
            n = len(b["input_ids"])
            pad = m - n
            input_ids.append(b["input_ids"] + [self.pad_id] * pad)
            labels.append(b["labels"] + [-100] * pad)
            attn.append([1] * n + [0] * pad)
        return {"input_ids": torch.tensor(input_ids),
                "attention_mask": torch.tensor(attn),
                "labels": torch.tensor(labels)}


def chunked_ce(logits, labels, chunk=512):
    """Chunked cross-entropy to avoid a full fp32 [T, 248K] logits tensor."""
    total, count = 0.0, 0
    for i in range(0, logits.size(1), chunk):
        lg = logits[:, i:i + chunk].float()
        lb = labels[:, i:i + chunk]
        total = total + F.cross_entropy(
            lg.reshape(-1, lg.size(-1)), lb.reshape(-1),
            ignore_index=-100, reduction="sum")
        count += int((lb != -100).sum())
    return total / max(count, 1)


class ChunkedTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        # Causal-LM shift: logits[t] predicts labels[t + 1].
        loss = chunked_ce(outputs.logits[:, :-1, :], labels[:, 1:])
        return (loss, outputs) if return_outputs else loss


class LossGateCallback(TrainerCallback):
    """Stop on the copy-token collapse or NaN; warn on the expected format spike."""

    def __init__(self, min_loss=0.05, max_loss=100.0, warn_high=8.0, after_steps=5):
        self.min_loss = min_loss
        self.max_loss = max_loss
        self.warn_high = warn_high
        self.after_steps = after_steps

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs or "loss" not in logs:
            return
        loss = float(logs["loss"])
        if not math.isfinite(loss):
            raise RuntimeError(f"[gate] non-finite loss at step {state.global_step}: {loss}")
        if loss > self.max_loss:
            raise RuntimeError(f"[gate] loss {loss} > {self.max_loss} at step {state.global_step}")
        if state.global_step > self.after_steps and loss < self.min_loss:
            raise RuntimeError(
                f"[gate] loss {loss} < {self.min_loss} at step {state.global_step}: "
                "likely causal-shift/label bug or degenerate copy objective; stop training")
        if state.global_step <= 1 and loss > self.warn_high:
            print(f"[gate][warn] first loss {loss} > {self.warn_high}; "
                  "format alignment can cause this, but verify the causal shift", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/autodl-fs/data/Qwen3.8-27B")
    ap.add_argument("--train", default="/root/autodl-tmp/fable_sft/train.jsonl")
    ap.add_argument("--val", default="/root/autodl-tmp/fable_sft/val.jsonl")
    ap.add_argument("--out", default="/root/autodl-tmp/qlora_out/qwen38-fable")
    ap.add_argument("--max_len", type=int, default=16384,
                    help="token cap; over-long samples are skipped, not truncated")
    ap.add_argument("--max_steps", type=int, default=150)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--grad_accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--max_samples", type=int, default=0)
    ap.add_argument("--save_steps", type=int, default=25)
    ap.add_argument("--save_total_limit", type=int, default=4)
    ap.add_argument("--eval_steps", type=int, default=50, help="0 disables eval")
    ap.add_argument("--init_adapter", default="", help="continue from this LoRA adapter")
    ap.add_argument("--resume", default="", help="resume from a Trainer checkpoint dir")
    ap.add_argument("--attn_implementation", default="sdpa")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--gate_min_loss", type=float, default=0.05)
    ap.add_argument("--gate_after_steps", type=int, default=5)
    ap.add_argument("--trust_remote_code", action="store_true")
    ap.add_argument("--longest_first", action="store_true")
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--load_only", action="store_true")
    a = ap.parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)

    if a.lr > 5e-5:
        print(f"[warn] lr={a.lr} is high for 27B QLoRA; 1e-4 collapsed generation in "
              f"the baseline. 2e-5 is the verified setting.", flush=True)

    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    train_ds = SFTDataset(a.train, tok, a.max_len)
    val_ds = SFTDataset(a.val, tok, a.max_len)
    if len(train_ds) == 0:
        raise SystemExit(
            f"no training samples fit max_len={a.max_len}; the Fable full HTML is "
            f"~12-15K tokens. Use --max_len 16384 or a template-completion task.")
    if a.longest_first:
        train_ds.rows.sort(key=lambda x: len(x[0]), reverse=True)
        print("[dataset] sorted train rows by length (longest first)", flush=True)
    if a.max_samples:
        train_ds.rows = train_ds.rows[:a.max_samples]
        val_ds.rows = val_ds.rows[:max(4, a.max_samples // 4)]

    if a.dry_run:
        for i in range(min(3, len(train_ds))):
            ids, labels = train_ds.rows[i]
            sup = sum(1 for x in labels if x != -100)
            print(f"sample {i}: tokens={len(ids)}, supervised={sup} "
                  f"({sup / len(ids):.1%}), head={tok.decode(ids[:20])!r}")
        return

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    print("[model] loading 4-bit ...", flush=True)
    from transformers import AutoConfig
    _cfg = AutoConfig.from_pretrained(a.model)
    if getattr(_cfg, "model_type", "") == "qwen3_5":
        from transformers import Qwen3_5ForConditionalGeneration as ModelCls
    else:
        ModelCls = AutoModelForCausalLM
    print("[model] class:", ModelCls.__name__, flush=True)
    model = ModelCls.from_pretrained(
        a.model, quantization_config=bnb, device_map={"": local_rank},
        dtype=torch.bfloat16, low_cpu_mem_usage=True,
        attn_implementation=a.attn_implementation)
    print("[attn]", getattr(model.config, "_attn_implementation", "?"), flush=True)
    if torch.cuda.is_available():
        print(f"[mem] after load: {torch.cuda.memory_allocated() / 2**30:.1f} GB", flush=True)
        n4 = sum(1 for m in model.modules() if type(m).__name__ == "Linear4bit")
        nlin = sum(1 for m in model.modules() if isinstance(m, torch.nn.Linear))
        print(f"[mem] Linear4bit={n4}, nn.Linear={nlin}", flush=True)
    model.config.use_cache = False
    if getattr(model.config, "text_config", None) is not None:
        model.config.text_config.use_cache = False
    if a.load_only:
        print("[mem] max:", round(torch.cuda.max_memory_allocated() / 2**30, 1), "GB",
              flush=True)
        return
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    if a.init_adapter:
        from peft import PeftModel
        print("[lora] continuing from", a.init_adapter, flush=True)
        model = PeftModel.from_pretrained(model, a.init_adapter, is_trainable=True)
    else:
        lora = LoraConfig(r=a.rank, lora_alpha=a.alpha, lora_dropout=0.05,
                          bias="none", task_type="CAUSAL_LM",
                          target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                          "gate_proj", "up_proj", "down_proj",
                                          "in_proj_qkv", "in_proj_z", "in_proj_b",
                                          "in_proj_a", "out_proj"])
        model = get_peft_model(model, lora)
    model.print_trainable_parameters()
    model.enable_input_require_grads()

    eval_kwargs = {}
    if a.eval_steps > 0 and len(val_ds) > 0:
        eval_kwargs = {"eval_strategy": "steps", "eval_steps": a.eval_steps}
    try:
        targs = TrainingArguments(
            output_dir=a.out,
            per_device_train_batch_size=a.batch,
            per_device_eval_batch_size=1,
            gradient_accumulation_steps=a.grad_accum,
            learning_rate=a.lr,
            lr_scheduler_type="cosine",
            warmup_ratio=0.03,
            max_steps=a.max_steps,
            logging_steps=1,
            save_steps=a.save_steps,
            save_total_limit=a.save_total_limit,
            seed=a.seed,
            bf16=True,
            optim="paged_adamw_8bit",
            gradient_checkpointing=True,
            report_to=[],
            remove_unused_columns=False,
            dataloader_num_workers=0,
            ddp_find_unused_parameters=False,
            **eval_kwargs,
        )
    except TypeError:
        if "eval_strategy" in eval_kwargs:
            eval_kwargs = {"evaluation_strategy": "steps", "eval_steps": a.eval_steps}
        targs = TrainingArguments(
            output_dir=a.out,
            per_device_train_batch_size=a.batch,
            per_device_eval_batch_size=1,
            gradient_accumulation_steps=a.grad_accum,
            learning_rate=a.lr,
            lr_scheduler_type="cosine",
            warmup_ratio=0.03,
            max_steps=a.max_steps,
            logging_steps=1,
            save_steps=a.save_steps,
            save_total_limit=a.save_total_limit,
            seed=a.seed,
            bf16=True,
            optim="paged_adamw_8bit",
            gradient_checkpointing=True,
            report_to=[],
            remove_unused_columns=False,
            dataloader_num_workers=0,
            ddp_find_unused_parameters=False,
            **eval_kwargs,
        )
    trainer = ChunkedTrainer(model=model, args=targs, train_dataset=train_ds,
                             eval_dataset=val_ds,
                             data_collator=Collator(tok.pad_token_id),
                             callbacks=[LossGateCallback(
                                 min_loss=a.gate_min_loss,
                                 after_steps=a.gate_after_steps)])
    trainer.train(resume_from_checkpoint=a.resume or None)
    if torch.cuda.is_available():
        print("[mem] max after train:",
              round(torch.cuda.max_memory_allocated() / 2**30, 1), "GB", flush=True)
    losses = [x for x in trainer.state.log_history if "loss" in x]
    if losses:
        print("[loss] last:", losses[-3:], flush=True)
    if trainer.is_world_process_zero():
        trainer.save_model(a.out)
        tok.save_pretrained(a.out)
        print("[done] adapter ->", a.out)


if __name__ == "__main__":
    main()
