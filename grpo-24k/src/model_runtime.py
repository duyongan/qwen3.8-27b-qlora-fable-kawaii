# -*- coding: utf-8 -*-
"""Qwen3.8-27B runtime shared by the GRPO trainer and evaluator.

This is the RL counterpart of the verified SFT runtime:

* Acceleration components in `qwen_accel.py`: FLA fast path patches
  (q/k/v/beta -> bf16, torch gated norm) and Flash/mem-efficient SDPA
  (math SDPA would materialize a huge matrix)
* 4-bit NF4 + LoRA, gradient checkpointing
* generation with the original Qwen forward
* training/log-prob forward with the inner Qwen forward patched to return
  hidden states, then a chunked lm_head so a 248K-vocab logits tensor is never
  materialized for the whole sequence

The two modes are toggled explicitly; `generate()` always restores the original
forward, and `logprobs()` always installs the hidden-state forward.
"""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
import torch.nn.functional as F

from qwen_accel import apply_sdpa_patch, patch_qwen_linear_attention  # noqa: E402

apply_sdpa_patch()

from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training  # noqa: E402
from transformers import AutoTokenizer, BitsAndBytesConfig, Qwen3_5ForConditionalGeneration  # noqa: E402

TARGET_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
    "in_proj_a", "in_proj_b", "in_proj_qkv", "in_proj_z", "out_proj",
]


class ContextTooLong(RuntimeError):
    pass


def _set_use_cache(model, qwen, value: bool):
    for obj in (model, qwen):
        cfg = getattr(obj, "config", None)
        if cfg is not None:
            cfg.use_cache = value
    inner_lm = getattr(getattr(qwen, "model", None), "language_model", None)
    if inner_lm is not None and getattr(inner_lm, "config", None) is not None:
        inner_lm.config.use_cache = value


class PolicyModel:
    def __init__(self, model, tokenizer, qwen, lm_head, local_rank: int):
        self.model = model
        self.tokenizer = tokenizer
        self.qwen = qwen
        self.lm_head = lm_head
        self.local_rank = local_rank
        self.device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
        self._orig_qwen_forward = qwen.forward
        self.vocab_size = int(getattr(lm_head, "out_features", 0) or 0)

        def hidden_forward(*args, **kwargs):
            kwargs.pop("labels", None)
            kwargs["output_hidden_states"] = True
            kwargs["use_cache"] = False
            return self.qwen.model(*args, **kwargs)

        self._hidden_forward = hidden_forward

    # ------------------------------------------------------------------ modes
    def generation_mode(self):
        self.qwen.forward = self._orig_qwen_forward
        self.model.eval()
        _set_use_cache(self.model, self.qwen, True)

    def training_mode(self, train: bool = True):
        self.qwen.forward = self._hidden_forward
        self.model.train(train)
        _set_use_cache(self.model, self.qwen, False)

    def set_adapter(self, name: str):
        """Switch between the trainable policy adapter and the frozen reference."""
        self.model.set_adapter(name)

    def disable_dropout(self) -> int:
        """Set every nn.Dropout to p=0 for deterministic log-probs.

        This lets DPO use train mode for the gradient forward (so gradient
        checkpointing is active) while the no-grad eval forward produces the
        same log-probs.
        """
        import torch.nn as nn

        changed = 0
        for module in self.model.modules():
            if isinstance(module, nn.Dropout) and module.p > 0:
                module.p = 0.0
                changed += 1
        return changed

    # -------------------------------------------------------------- generation
    @torch.no_grad()
    def generate(
        self,
        messages: list[dict],
        max_new_tokens: int = 8192,
        temperature: float = 0.9,
        top_p: float = 0.95,
        max_context_tokens: int = 24000,
        greedy: bool = False,
    ) -> str:
        self.generation_mode()
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )
        inputs = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        input_ids = inputs["input_ids"].to(self.device)
        attention_mask = inputs["attention_mask"].to(self.device)
        n_prompt = int(input_ids.shape[1])
        if n_prompt >= max_context_tokens:
            raise ContextTooLong(f"prompt {n_prompt} >= max_context {max_context_tokens}")
        max_new = min(max_new_tokens, max_context_tokens - n_prompt)
        if max_new <= 0:
            raise ContextTooLong(f"no room for generation: prompt={n_prompt}")
        gen_kwargs = dict(
            max_new_tokens=max_new,
            eos_token_id=self.tokenizer.eos_token_id,
            pad_token_id=self.tokenizer.pad_token_id,
            use_cache=True,
            return_dict_in_generate=True,
        )
        if greedy:
            gen_kwargs["do_sample"] = False
        else:
            gen_kwargs.update(do_sample=True, temperature=temperature, top_p=top_p)
        out = self.model.generate(input_ids=input_ids, attention_mask=attention_mask, **gen_kwargs)
        new_tokens = out.sequences[0, n_prompt:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=False)

    # ----------------------------------------------------------- training data
    def build_training_example(self, messages: list[dict]):
        output = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=False,
            enable_thinking=True,
            return_assistant_tokens_mask=True,
        )
        input_ids = output["input_ids"]
        assistant_mask = output.get("assistant_masks")
        if assistant_mask is None:
            raise RuntimeError("chat template did not return assistant_masks")
        while isinstance(input_ids, list) and input_ids and isinstance(input_ids[0], list):
            input_ids = input_ids[0]
        while isinstance(assistant_mask, list) and assistant_mask and isinstance(assistant_mask[0], list):
            assistant_mask = assistant_mask[0]
        if len(input_ids) != len(assistant_mask):
            raise RuntimeError("input_ids / assistant_masks length mismatch")
        if not any(assistant_mask):
            raise RuntimeError("example has no supervised assistant tokens")
        return list(input_ids), [int(x) for x in assistant_mask]

    # ------------------------------------------------------------- log probs
    def logprobs(
        self,
        input_ids: list[int],
        assistant_mask: list[int],
        chunk: int = 128,
        train: bool = True,
    ) -> tuple[torch.Tensor, int]:
        """Return (per-token log-probs for assistant tokens, token count).

        The returned tensor has grad enabled.  Caller detaches it to obtain the
        old-policy log-probs for the first (and only) update of a rollout batch.
        DPO uses train=False for deterministic eval-mode log-probs.
        """
        if len(input_ids) != len(assistant_mask):
            raise ValueError("input_ids / assistant_mask length mismatch")
        self.training_mode(train=train)
        ids = torch.tensor([input_ids], dtype=torch.long, device=self.device)
        attn = torch.ones_like(ids)
        outputs = self.model(input_ids=ids, attention_mask=attn)
        hidden = getattr(outputs, "last_hidden_state", None)
        if hidden is None:
            hidden = outputs[0]
        shift_hidden = hidden[:, :-1, :]
        shift_targets = ids[:, 1:]
        shift_mask = torch.tensor([assistant_mask], dtype=torch.bool, device=self.device)[:, 1:]
        selected_hidden = shift_hidden[shift_mask]
        selected_targets = shift_targets[shift_mask]
        n = int(selected_targets.numel())
        if n == 0:
            return selected_hidden.sum() * 0.0, 0
        pieces = []
        for start in range(0, n, chunk):
            h = selected_hidden[start : start + chunk]
            y = selected_targets[start : start + chunk]
            logits = self.lm_head(h).float()
            ce = F.cross_entropy(logits, y, reduction="none")
            pieces.append(-ce)
        return torch.cat(pieces, dim=0), n

    # ---------------------------------------------------------------- helpers
    def trainable_parameters(self):
        return [p for p in self.model.parameters() if p.requires_grad]

    def save_adapter(self, path: str):
        self.model.save_pretrained(path)
        try:
            self.tokenizer.save_pretrained(path)
        except Exception:
            pass


def load_policy(
    model_path: str,
    adapter_path: str | None = None,
    local_rank: int = 0,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    trust_remote_code: bool = False,
    verbose: bool = True,
) -> PolicyModel:
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    tokenizer = AutoTokenizer.from_pretrained(
        model_path, trust_remote_code=trust_remote_code, use_fast=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    if adapter_path:
        tmpl = os.path.join(adapter_path, "chat_template.jinja")
        if os.path.exists(tmpl):
            with open(tmpl, encoding="utf-8") as f:
                tokenizer.chat_template = f.read()

    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    patch_qwen_linear_attention(verbose=verbose)
    base = Qwen3_5ForConditionalGeneration.from_pretrained(
        model_path,
        quantization_config=quant_config,
        dtype=torch.bfloat16,
        device_map={"": local_rank},
        attn_implementation="sdpa",
        trust_remote_code=trust_remote_code,
    )
    base.config.use_cache = False
    inner_lm = getattr(getattr(base, "model", None), "language_model", None)
    if inner_lm is not None and getattr(inner_lm, "config", None) is not None:
        inner_lm.config.use_cache = False
    base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True)
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    if adapter_path:
        model = PeftModel.from_pretrained(base, adapter_path, is_trainable=True)
    else:
        lora = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=TARGET_MODULES,
        )
        model = get_peft_model(base, lora)
    try:
        model.enable_input_require_grads()
    except Exception:
        pass
    model.config.use_cache = False
    qwen = getattr(getattr(model, "base_model", None), "model", None)
    if qwen is None or not hasattr(qwen, "model") or not hasattr(qwen, "lm_head"):
        raise RuntimeError("could not locate the inner Qwen backbone / lm_head")
    if verbose:
        n = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"[policy] trainable params: {n:,}", flush=True)
    return PolicyModel(model, tokenizer, qwen, qwen.lm_head, local_rank)
