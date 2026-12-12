# Qwen3.8-27B QLoRA · Fable-Kawaii 场景微调

用 **QLoRA（4-bit NF4 + LoRA）** 微调 `Qwen/Qwen3.8-27B`，数据来自 [Fable-Kawaii-3D-ThreeJS](https://huggingface.co/datasets/liumindmind/Fable-Kawaii-3D-ThreeJS)：让模型学会「中文场景描述 → 先规划、再输出单文件 Three.js HTML」。

> 适配器已发布：https://huggingface.co/dya/Qwen3.8-27B-Fable-Kawaii-QLoRA

> 这是一个**跑通并验证过**的最小工程：包含数据构建、4-bit 加载、LoRA 训练、推理对比，以及在 2026 年新架构上踩过的全部坑。

## 结果

| 项目 | 结果 |
| :--- | :--- |
| 基座 | Qwen3.8-27B（`qwen3_5` 混合线性注意力 + 视觉塔，51.8 GB） |
| 量化 | 4-bit NF4 双量化，显存 **16.7 GB**（bf16 需 ~55 GB） |
| 可训练参数 | 124.7 M（0.45%），LoRA 只挂注意力/MLP 投影 |
| 训练 | 4K 上下文，A800-80G，约 **46 s/步** |
| loss | 18.27 → 2.60（24 步，lr=1e-4）；验证 loss 17.47 → 1.53 |
| 生成 | lr=1e-4 会塌缩；**lr=2e-5 正常生成**（见 `samples/sample3_tuned.txt`） |

三轮对比：

| 轮次 | LoRA 目标 | lr | 步数 | 生成 |
| :--- | :--- | ---: | ---: | :--- |
| 1 | `all-linear`（含 lm_head） | 1e-4 | 24 | ❌ 空输出 |
| 2 | 仅 attn/MLP | 1e-4 | 30 | ❌ 立即 EOS / 复读 |
| 3 | 仅 attn/MLP | **2e-5** | 30 | ✅ 连贯规划文本 |

## 仓库结构

```
src/build_dataset.py   # Fable-Kawaii 中文 SFT → 训练用 jsonl（拆 think、按模板渲染）
src/train_qlora.py     # 4-bit 加载 + LoRA + 分块交叉熵 + Trainer
src/infer_qlora.py     # 加载适配器生成，可对比基座
docs/微调记录.md        # 完整记录：环境、配置、三轮实验、踩坑清单
samples/               # 微调后的生成样例
```

## SFT 24K 子项目（Blender / Three.js Agent）

本仓库还包含一个独立的 8×A800 / 24K SFT 子项目，记录全量 Video-Coder + 1,000 自蒸馏数据的
训练方案、复盘和脚本，复用同一 Qwen3.8-27B 基座：

- [sft-24k/README.md](sft-24k/README.md)
- [8 卡 24K 复盘](sft-24k/docs/8卡24K全量方案复盘.md)

## 关键环境（非常重要）

Qwen3.8 的 config 要求 `transformers >= 5.8`，但 **不要用 5.24**——它强制 `torch>=2.6`，会多下 3 GB 的 torch/CUDA。本项目实测可用组合：

```bash
python -m venv venv --system-site-packages
pip install torch==2.5.1                      # 或镜像自带版本
pip install transformers==5.8.0 peft==0.22.0 bitsandbytes==0.50.2 accelerate datasets
pip install triton==3.9.0 flash-linear-attention
# causal-conv1d 需要源码编译（否则线性注意力退回 PyTorch，一步 400+ 秒）
git clone --depth 1 https://github.com/Dao-AILab/causal-conv1d.git
pip install ./causal-conv1d --no-build-isolation --no-deps
```

加载模型必须用 `Qwen3_5ForConditionalGeneration`（权重在 `model.language_model.*`），`AutoModelForCausalLM` 对不上 key。

## 快速开始

```bash
# 1) 构建数据（需要本地有 Fable-Kawaii 的 data/sft_3822_zh_messages.jsonl）
python src/build_dataset.py

# 2) 训练
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python src/train_qlora.py \
  --model /path/to/Qwen3.8-27B \
  --max_len 4096 --max_steps 30 --grad_accum 8 --lr 2e-5 \
  --out ./out/lora

# 3) 推理
python src/infer_qlora.py --adapter ./out/lora --index 0 --max_new_tokens 1024
```

## 踩坑清单

| 现象 | 原因 | 解决 |
| :--- | :--- | :--- |
| `KeyError: 'qwen3_5'` | transformers 4.55 不认新架构 | 升到 5.8.0 |
| 5.24 拒绝加载 | 强制 torch≥2.6 | 降到 5.8.0 复用 torch 2.5.1 |
| 12K/16K OOM | logits×248K 词表的 fp32 交叉熵 | 分块 CE + 4K 上下文 |
| 一步 400+ 秒 | 线性注意力走纯 PyTorch | triton 3.9 + fla + causal-conv1d |
| 微调后空输出 | `all-linear` 把 lm_head 也套了 LoRA | 只挂 attn/MLP |
| 生成复读 | lr 1e-4 对 27B 太猛 | lr 2e-5 起步 |

## 后续

- 4K 会截断样本（原始单条 10–14K token），想吃全样本需要 torch≥2.6 的新栈或双卡；
- 30 步只是跑通，稳定风格迁移建议 300–600 步、lr 1e-5~2e-5；
- LoRA 适配器已发布：https://huggingface.co/dya/Qwen3.8-27B-Fable-Kawaii-QLoRA

## License

代码 MIT；数据遵循 Fable-Kawaii 的 MIT 协议；模型权重遵循 Qwen 的 Apache-2.0。
