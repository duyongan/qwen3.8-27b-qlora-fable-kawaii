# -*- coding: utf-8 -*-
"""Generate a scene with Qwen3.8-27B (4-bit), optionally with a LoRA adapter,
and optionally compare base vs tuned on the same prompt."""
import argparse
import json
import re
import torch
from transformers import AutoTokenizer, BitsAndBytesConfig, Qwen3_5ForConditionalGeneration
from peft import PeftModel


def strip_html(text):
    m = re.search(r"```html\s*(.*?)```", text, re.S)
    return m.group(1) if m else text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/autodl-fs/data/Qwen3.8-27B")
    ap.add_argument("--adapter", default="")
    ap.add_argument("--val", default="/root/autodl-tmp/fable_sft/val.jsonl")
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--max_new_tokens", type=int, default=2048)
    ap.add_argument("--out", default="/root/autodl-tmp/qlora_out/tuned")
    ap.add_argument("--compare", action="store_true")
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=torch.bfloat16)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        a.model, quantization_config=bnb, device_map={"": 0},
        torch_dtype=torch.bfloat16, low_cpu_mem_usage=True)
    if a.adapter:
        model = PeftModel.from_pretrained(model, a.adapter)
    model.eval()

    rows = [json.loads(l) for l in open(a.val, encoding="utf-8") if l.strip()]
    msgs = rows[a.index]["messages"]
    prompt = tok.apply_chat_template(msgs[:2], tokenize=False, add_generation_prompt=True)
    ids = tok(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    print("[prompt tokens]", ids["input_ids"].shape[1], "| question:",
          msgs[1]["content"][:120], flush=True)

    def gen(tag):
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=a.max_new_tokens,
                                 do_sample=True, temperature=0.8, top_p=0.9,
                                 repetition_penalty=1.05)
        text = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
        print(f"[{tag}] chars={len(text)} html={len(strip_html(text))}", flush=True)
        path = f"{a.out}_{tag}.html"
        with open(path, "w", encoding="utf-8") as f:
            f.write(strip_html(text))
        with open(f"{a.out}_{tag}.txt", "w", encoding="utf-8") as f:
            f.write(text)
        print(f"[{tag}] saved {path}", flush=True)

    if a.adapter:
        gen("tuned")
    if a.compare:
        if a.adapter:
            with model.disable_adapter():
                gen("base")
        else:
            gen("base")


if __name__ == "__main__":
    main()
