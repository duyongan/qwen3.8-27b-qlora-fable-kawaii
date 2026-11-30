# -*- coding: utf-8 -*-
"""QLoRA fine-tuning for Qwen3.8-27B on the Fable-Kawaii scene data.

- 4-bit (NF4 + double quant) base model, LoRA adapters trained
- assistant 的 <think> 与正文拆开，按模型原生 chat template 渲染
- 只对 assistant 段计算损失（prompt 部分 -100）
"""
import argparse
import json
import os
import re
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
                          Trainer, TrainingArguments)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training


def split_think(text):
    m = re.match(r"^<think>\s*(.*?)\s*</think>\s*(.*)$", text, re.S)
    if not m:
        return None, None
    return m.group(1), m.group(2)


def build_ids(tok, msgs, max_len):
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
        # 模板在边界处切分不一致时，退化为按 prompt 文本长度对齐
        n = len(p)
        p = f[:n]
    labels = [-100] * len(p) + f[len(p):]
    return f[:max_len], labels[:max_len]


class SFTDataset(Dataset):
    def __init__(self, path, tok, max_len):
        self.tok = tok
        self.max_len = max_len
        self.rows = []
        skipped_long = 0
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                msgs = json.loads(line)["messages"]
                item = {"system": msgs[0]["content"],
                        "user": msgs[1]["content"],
                        "assistant": msgs[2]["content"]}
                out = build_ids(tok, item, max_len)
                if out is None:
                    continue
                ids, labels = out
                if len(ids) < 32:
                    continue
                if len(ids) >= max_len:      # 超长样本截断到上下文上限
                    skipped_long += 1
                    ids, labels = ids[:max_len], labels[:max_len]
                self.rows.append((ids, labels))
        print(f"[dataset] {path}: kept {len(self.rows)}, truncated {skipped_long}")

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
    """按 token 分块计算交叉熵，避免一次性生成 fp32 logits（12K×248K 会爆显存）。"""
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
        loss = chunked_ce(outputs.logits, labels)
        return (loss, outputs) if return_outputs else loss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/autodl-fs/data/Qwen3.8-27B")
    ap.add_argument("--train", default="/root/autodl-tmp/fable_sft/train.jsonl")
    ap.add_argument("--val", default="/root/autodl-tmp/fable_sft/val.jsonl")
    ap.add_argument("--out", default="/root/autodl-tmp/qlora_out/qwen38-fable")
    ap.add_argument("--max_len", type=int, default=8192)
    ap.add_argument("--max_steps", type=int, default=60)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--grad_accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--max_samples", type=int, default=0)
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--load_only", action="store_true")
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    train_ds = SFTDataset(a.train, tok, a.max_len)
    val_ds = SFTDataset(a.val, tok, a.max_len)
    if a.max_samples:
        train_ds.rows = train_ds.rows[:a.max_samples]
        val_ds.rows = val_ds.rows[:max(4, a.max_samples // 4)]

    if a.dry_run:
        for i in range(min(3, len(train_ds))):
            ids, labels = train_ds.rows[i]
            sup = sum(1 for x in labels if x != -100)
            print(f"sample {i}: tokens={len(ids)}, supervised={sup} "
                  f"({sup/len(ids):.1%}), head={tok.decode(ids[:20])!r}")
        return

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    print("[model] loading 4-bit ...", flush=True)
    # Qwen3.8 的 checkpoint 是 Qwen3_5ForConditionalGeneration（文本在 model.language_model.*）
    from transformers import AutoConfig
    _cfg = AutoConfig.from_pretrained(a.model)
    if getattr(_cfg, "model_type", "") == "qwen3_5":
        from transformers import Qwen3_5ForConditionalGeneration as ModelCls
    else:
        ModelCls = AutoModelForCausalLM
    print("[model] class:", ModelCls.__name__, flush=True)
    model = ModelCls.from_pretrained(
        a.model, quantization_config=bnb, device_map={"": 0},
        dtype=torch.bfloat16, low_cpu_mem_usage=True)
    if torch.cuda.is_available():
        print(f"[mem] after load: {torch.cuda.memory_allocated()/2**30:.1f} GB", flush=True)
        n4 = sum(1 for m in model.modules() if type(m).__name__ == "Linear4bit")
        nlin = sum(1 for m in model.modules() if isinstance(m, torch.nn.Linear))
        print(f"[mem] Linear4bit={n4}, nn.Linear={nlin}", flush=True)
    model.config.use_cache = False
    if getattr(model.config, "text_config", None) is not None:
        model.config.text_config.use_cache = False
    if a.load_only:
        print("[mem] max:", round(torch.cuda.max_memory_allocated() / 2**30, 1), "GB", flush=True)
        return
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    lora = LoraConfig(r=a.rank, lora_alpha=a.alpha, lora_dropout=0.05,
                      bias="none", task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                      "gate_proj", "up_proj", "down_proj",
                                      "in_proj_qkv", "in_proj_z", "in_proj_b",
                                      "in_proj_a", "out_proj"])
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()
    model.enable_input_require_grads()

    args = TrainingArguments(
        output_dir=a.out,
        per_device_train_batch_size=a.batch,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=a.grad_accum,
        learning_rate=a.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        max_steps=a.max_steps,
        logging_steps=1,
        save_steps=max(20, a.max_steps // 2),
        save_total_limit=2,
        bf16=True,
        optim="paged_adamw_8bit",
        gradient_checkpointing=True,
        report_to=[],
        remove_unused_columns=False,
        dataloader_num_workers=0,
        ddp_find_unused_parameters=False,
    )
    trainer = ChunkedTrainer(model=model, args=args, train_dataset=train_ds,
                             eval_dataset=val_ds,
                             data_collator=Collator(tok.pad_token_id))
    trainer.train()
    trainer.save_model(a.out)
    tok.save_pretrained(a.out)
    print("[done] adapter ->", a.out)


if __name__ == "__main__":
    main()
