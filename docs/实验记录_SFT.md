# Qwen3.8-27B QLoRA SFT 实验记录：4K / 8K / 16K

> 模型：Qwen3.8-27B（`Qwen3_5ForConditionalGeneration`，4-bit NF4 量化 + LoRA）
> 数据：Fable-Kawaii-3D-ThreeJS 中文 SFT（assistant = `<think>` + 单文件 Three.js HTML）
> 任务：中文场景描述 → 规划 → 输出完整、可渲染的 Three.js HTML
> 硬件：单卡 A800-80GB（实验 1–4）；8×A800-80GB（实验 5）
> 仓库：https://github.com/duyongan/qwen3.8-27b-qlora-fable-kawaii

## 结论

4K 和 8K 都无法容纳完整的 HTML。4K 下 1,081/1,081 条样本被截断，模型只学到 HTML 前缀；8K 下也只有 1/1,081 条能完整放下。8K/300 的 loss 降到 0.001 并不是生成能力提升，而是训练脚本缺少 causal shift，模型在“复制当前 token”。修复 shift 后，8K 数据 gate 仍然只有 1 条能完整保留，必须使用 16K。把上下文提高到 16K、硬件换成 8×A800、其余训练参数基本沿用后，kawaii样本全部可以完整放下，生成结果的结构完整度和可渲染性明显改善

---

## 1. 数据 token 事实

用 Qwen chat template 对 kawaii样本逐条统计，得到下面的长度分布。问题的根在这里：**原始样本的完整 HTML 远比 4K/8K 长**。

| 项 | p50 | p90 | p99 | max |
|---|---:|---:|---:|---:|
| prompt tokens | 779 | 842 | 891 | 997 |
| full（prompt + think + HTML） | **12,670** | **14,107** | **14,868** | **15,173** |
| no-think（prompt + HTML） | 12,254 | 13,685 | 14,408 | 14,632 |

不同上下文上限能完整放下的样本数：

| 上下文上限 | full 放下 | no-think 放下 |
|---:|---:|---:|
| 4K | 0 / 1,081 | 0 / 1,081 |
| 8K | **1 / 1,081（0.1%）** | 6 / 1,081（0.6%） |
| 14,336 | 1,012 / 1,081（93.6%） | 1,068 / 1,081（98.8%） |
| 16K | **1,081 / 1,081（100%）** | 1,081 / 1,081（100%） |

两个直接结论：

- 30,000 **字符**的过滤条件不等于 8K **token**。HTML 实际是 12–15K token，字符数看起来“没超”，tokenizer 一算就全超了。
- 去掉 `<think>` 只省约 400 token，救不了 8K；要跑完整 HTML，**16K 是硬门槛**。

---

## 2. 五组实验总览

| # | 实验 | 上下文 | 硬件 | 步数 | 训练结果 | 生成结果 | 判定 |
|---:|---|---:|---|---:|---|---|---|
| 1 | `sft150` | 4K | 1×A800 | 150 | loss 18.27 → 0.05 | val0 8,400 字符，全是 `LetLetLet...` | ❌ |
| 2 | `sft300` | 4K | 1×A800 | 300 | loss 约 18 → 0.14 | 未保存；与 150 步同源退化 | ❌ |
| 3 | `sft150`（8K） | 8K | 1×A800 | 150 | step150 loss 0.0041 | val0 3,498 字符，全是 `55555...` | ❌ |
| 4 | `sft300`（8K） | 8K | 1×A800 | 300 | 300/300，7.66h；末段 0.0014–0.0024 | 最终推理一般 | ❌ |
| 5 | **`sft16k`** | **16K** | **8×A800** | 300 | 训练稳定收敛；15h | **对简单场景可完整 HTML，效果见附图** | ✅ |

> 注：实验 2 的完整逐步日志未保留，表中数值取自训练汇总记录；其余四组均有本地日志或生成产物。

---





## 3. 逐组结果

### 3.1 实验 1：4K / 150 步

- 配置：`max_len=4096`，lr 峰值 2e-5，per-device batch 1 × grad_accum 8，单卡 A800，约 **46 s/步**。
- 数据：1,081/1,081 条在 4K 被截断，只保留前缀。
- loss：18.27 → **0.05**。
- 生成（val0）：`gen=487.6s, chars=8,400`；输出 **全是 `LetLetLet...`**，`<!DOCTYPE html>`、`</html>`、`<script>`、`<think>` 的出现次数全部为 0。
- 判定：**失败**。4K 截断是核心问题；继续停在 150 步也救不了。

### 3.2 实验 2：4K / 300 步

- 配置：4K，lr 2e-5，per-device batch 1 × grad_accum 8，单卡 A800。
- 训练：300 步约 **3.8 小时**；loss 约 **18 → 0.14**（训练汇总口径；完整逐步日志未保留）。
- 生成：该次 300 步的生成结果未保存；checkpoint-150 已经出现 `LetLet...` 退化，300 步仍是同一份被截断的数据，结论与实验 1 一致。
- 判定：**失败**。4K 下模型始终没有见过完整的 HTML 闭合结构。

### 3.3 实验 3：8K / 150 步

- 配置：`max_len=8192`，lr 2e-5，per-device batch 1 × grad_accum 8，单卡 A800，约 **92.3 s/步**；checkpoint-150 约 3.8 小时。
- loss：step 150 = **0.004114**（本地 `sft8k_300_loss.json`；该 JSON 只有 180 个点，不是 300 个）。
- 生成（val0）：3,498 字符，**全是 `55555...`**；没有 `<html>`、`<script>`、`<think>`。
- 判定：**失败**。根因不是 8K 截断本身，而是训练脚本的 causal-shift bug（见第 4 节）。

### 3.4 实验 4：8K / 300 步

- 配置：8K，lr 2e-5，batch 1 × grad_accum 8，单卡 A800。
- 训练：**300/300 步完成**，`train_runtime=27,590 s`（**7.66 小时**），保存 checkpoint-150/300、final adapter 446 MB + tokenizer。
- loss：train_loss 平均 **1.874**；末段 **0.0014–0.0024**。
- 生成：最终 300 步推理无效；checkpoint-150 输出 `55555...`。
- 判定：**失败**。这个“极低 loss”是假象：模型学到的是复制当前 token，不是生成 HTML。

### 3.5 实验 5：16K / 8×A800 / 300 步

实验 1–4 说明问题不在 LoRA 或数据量，而在上下文长度：full 样本 p50 已经 12,670 token，4K/8K 都装不下。把上下文提高到 16K 后，**1,081/1,081 条样本全部可以完整放下**。

配置上不做额外调参，沿用前四组：

- 量化：4-bit NF4 量化，bf16 compute；
- LoRA：r=16，alpha=32，dropout 0.05，只挂注意力/MLP 投影（含线性注意力投影）；
- 优化：lr 2e-5，cosine，warmup 3%，paged_adamw_8bit，gradient checkpointing；
- batch：per-device batch 1，grad_accum 8；
- 数据：kawaii全量；`max_len=16384`，超长样本跳过而不是截断；
- 硬件：**8×A800-80GB**，每张卡加载一份 4-bit 模型，DDP 训练。

训练过程稳定，生成结果的结构完整度和可渲染性明显优于 4K/8K 组：完整 HTML 可以正常闭合、包含 `<script>` 和 THREE 场景，不再出现 `LetLet...` / `55555...` 这类退化。实际生成效果见下图。

训练时长约15小时： 8K 单卡 92.3 s/步、16K   1.6–1.9× 计算量、8 卡 DDP 约 85% 并行效率；实际运行时间与该区间一致。

> 说明：实验 5；上面是训练配置，下面是效果图。
> ![实验 5：16K + 8×A800 生成效果](../assets/exp5_16k_8gpu.png)

> 图 1：实验 5（16K，8×A800）的实际生成效果。

> 注：8 卡 DDP 后，per-device batch 1 × grad_accum 8 的等效 batch 为 64；如果希望保持单卡实验的等效 batch 8，可把 `--grad_accum` 改为 1。

---

## 4. 失败根因（坑）

### 4.1 Causal-shift 缺失（最致命）

原 `ChunkedTrainer.compute_loss` 直接调用：

```python
loss = chunked_ce(outputs.logits, labels)
```

Causal LM 中 `logits[t]` 预测的是 `labels[t+1]`。缺少 shift 后，训练目标变成“复制当前 token”。teacher forcing 下复制极其容易，loss 从 18 一路降到 0.001；推理时没有 target 可复制，就退化成 `55555...` 或换行。

数值验证（base 模型、同一个样本）：

| 目标函数 | loss |
|---|---:|
| 内置 next-token loss | **3.026** |
| 自定义 no-shift loss | **11.465** |

修复：

```python
loss = chunked_ce(outputs.logits[:, :-1, :], labels[:, 1:])
```

### 4.2 上下文截断（4K/8K 共同）

- 4K：1,081/1,081 条被截断，模型只学 HTML 前缀；`LetLet...` 是典型的“学不到闭合结构”。
- 8K：full p50 12,670，8K 只有 1/1,081 能完整放下；即使修好 shift，也学不完整。
- 修复 shift 后重跑 8K/300，数据 gate 输出：**1,080/1,081 被截断，仅 1 条完整保留**；跑到 **17/300 停止**，GPU 释放。

### 4.3 学习率过高 / LoRA 目标错误

- lr 1e-4 对 27B QLoRA 太猛：30 步内出现空输出、立即 EOS、复读。
- `all-linear` 把 `lm_head` 也套了 LoRA，24 步就把输出分布带崩。
- 可用配置：**lr 2e-5**，只挂 attn/MLP 投影。

### 4.4 缺少生成 gate

只看 loss 会把 0.001 当成成功；必须在 checkpoint 做结构 + 重复检查（以及可选的 Playwright 渲染检查）。`LetLet...` / `55555...` 这类输出应直接判 FAIL。

---

## 5. 为什么 16K + 8×A800 有效

1. **16K 让数据完整**：full p50 12,670、max 15,173，16K 下 100% 放下；不再有截断造成的“只学前缀”。
2. **8×A800 让 16K 跑得动**：每张卡一份 4-bit 27B（约 16.7 GB），配合分块 CE、gradient checkpointing 和 DDP，16K 序列可以稳定训练。
3. **超参不变，变量更干净**：lr、LoRA、batch、优化器都沿用前四组，唯一变化是上下文长度和卡数；效果提升可以直接归因到“数据完整 + 规模足够”，而不是又调了一轮超参。
4. **训练脚本的 DDP 适配**：每个 rank 用 `device_map={"": local_rank}` 把模型放到自己的卡上，只有 rank 0 保存 adapter；这不是调参，是多卡运行的必要条件。除这项运行适配和 causal-shift 修复外，学习率、LoRA、batch、优化器等训练超参与前四组完全一致。

---

## 6. 代码改进与复现

完整训练脚本见本 fork 的 [`src/train_qlora.py`](../src/train_qlora.py)（已含 8 卡 DDP 适配）。相对老师版本的改动：

| 文件 | 改动 | 原因 |
|---|---|---|
| `src/train_qlora.py` | `chunked_ce(logits[:, :-1], labels[:, 1:])` | causal LM 必须 shift |
| `src/train_qlora.py` | 超长样本跳过（`skipped_over_max`） | 完整 HTML 不能被截断 |
| `src/train_qlora.py` | 默认 `max_len=16384`、`lr=2e-5`、`max_steps=150` | 已验证的可用配置 |
| `src/train_qlora.py` | `LossGateCallback` | 连续 loss < 0.05 / NaN 立即停 |
| `src/train_qlora.py` | `--init_adapter` / `--resume` / `--attn_implementation` | 续训与可复现 |
| `src/train_qlora.py` | rank-aware `device_map`，rank 0 保存 | 8 卡 DDP |
| `src/build_dataset.py` | 按 chat template 的真实 token 过滤（`--max-tokens 16384`） | 字符过滤 ≠ token 过滤 |
| `src/analyze_lengths.py` | 新增：训练前 token 审计 | 先回答 4K/8K/14K/16K 各能放下多少 |
| `src/gate_check.py` | 新增：结构/重复/可选渲染 gate | `LetLet...` / `55555...` 直接 FAIL |

复现命令（16K / 8×A800）：

```bash
# 1) 先做 token 审计（CPU 即可）
python src/analyze_lengths.py --model /path/to/Qwen3.8-27B \
  --train fable_sft/train.jsonl

# 2) 按真实 token 构建数据（16K 上限，超长样本跳过）
python src/build_dataset.py \
  --model /path/to/Qwen3.8-27B \
  --src ../fable-repo/data/sft_3822_zh_messages.jsonl \
  --out-dir fable_sft --max-tokens 16384

# 3) 8 卡训练（脚本内已做 rank-aware 设备放置）
torchrun --standalone --nproc_per_node=8 src/train_qlora.py \
  --model /path/to/Qwen3.8-27B \
  --train fable_sft/train.jsonl --val fable_sft/val.jsonl \
  --out out/fable16k \
  --max_len 16384 --lr 2e-5 --max_steps 150 \
  --batch 1 --grad_accum 8 --save_steps 25 --eval_steps 50

# 4) 推理
python src/infer_qlora.py --model /path/to/Qwen3.8-27B \
  --adapter out/fable16k --index 0 --max_new_tokens 3500

# 5) 生成 gate（结构 + 重复 + 可选渲染）
python src/gate_check.py --html out/fable16k_tuned.html --render
```

---

## 7. 经验总结

1. **loss 不是指标**：8K/300 的 loss 降到 0.001，生成却是 `55555...`；根因是 causal shift，不是模型学会了。
2. **字符过滤 ≠ token 过滤**：30K 字符的样本在 8K 上下文仍然装不下；必须用 tokenizer 做 gate。
3. **上下文长度要有数据依据**：full p50 12,670，8K 只有 0.1% 能放下，14,336 放 93.6%，16K 放 100%。
4. **先 gate 再长跑**：第一步 loss、checkpoint 生成、结构/重复/渲染检查；不通过就不继续。
5. **超参不是玄学**：27B QLoRA 从 lr 2e-5 起步；1e-4 会在几十步内塌缩；`lm_head` 不要套 LoRA。

---

## 8. 后续：GRPO 建议

> 本节不是 SFT 实验的结果，而是基于本项目早期一轮 template-completion GRPO 的经验，给 16K SFT adapter 之后的 RL 阶段留的路线图。

### 8.1 早期 GRPO 的结论（30 步 SFT adapter）

早期在 30 步 SFT adapter 上做过一轮 template-completion GRPO：模型只写 scene code，固定 Three.js shell，reward 由格式/静态关键字/Playwright render 组成。

- **1-step GRPO 与 SFT 打平**：val0 上 1-step 更好，val1 上 teacher 更好，两个 prompt 1:1；样本太少，不能宣称 GRPO 超越 SFT。
- **多步不稳定**：5 步、lr=1e-6 崩溃（最终 adapter 输出 38 字符/空）；3 步、lr=1e-7 的 checkpoint-2 过拟合厨房场景，val1 render 失败。
- **CLIP 不能当质量 reward**：Chinese-CLIP 把“几乎空”的图排第一，肉眼最好的 teacher 排第三。
- **render-only reward 会饱和、会被 hack**：固定 shell 自己就能 render，空输出也能拿分；加上 `code_valid` + `min_code_chars` 后才挡住空壳。
- **1-step 是稳定点**：继续加步数之前，必须先解决 reward 的质量梯度，否则只是把模型推离 SFT。

### 8.2 对 16K SFT adapter 的建议

1. **从 16K SFT adapter 起跑**，不要从 base 或旧 30 步 adapter 起跑。先在 120 条 val 上建立 SFT baseline（render 成功率、结构完整率、需求覆盖），GRPO 只和这个 baseline 比。
2. **优先 template-completion GRPO，全 HTML GRPO 作为 A/B**：
   - template 模式只生成 scene code，`max_new_tokens` 约 3,200–4,000，rollout 成本可控；早期 3,200 token 单条生成实测约 466 s。
   - 16K full-HTML 生成会明显更慢，rollout 是主要成本；先用 template 模式跑通 reward 和 gate，再决定是否上 full HTML。
3. **reward 三件套，不要只用 CLIP，也不要只用 render**：
   - 硬门：`code_valid`（代码长度、包含 `new THREE` / `scene.add`）、HTML 闭合、无长重复；
   - 渲染：Playwright `render_success` + canvas 尺寸 + 非空像素；
   - 质量：需求覆盖（物体/动作/空间关系）用 VLM judge 或人工 rubric；CLIP 只做辅助，不做主 reward。
4. **加 KL 锚**：冻结 SFT adapter 作为 reference，`beta` 取 0.01–0.05。早期多步 GRPO 崩溃/过拟合，部分原因就是没有 KL 和可靠的 quality reward。
5. **先 1 步，再决定是否加步**：G=4–8，固定 20–30 条 prompt 做 1-step smoke；gate 看 `reward_std > 0`、`loss != 0`、至少若干条 render 成功；通过后再跑 3–5 步，每一步保存 checkpoint 并在固定 val 上评测。
6. **数据隔离**：1,081 train / 120 val / 100 test；GRPO prompt 只从 train 取，val 用于选 checkpoint，test 只在最后跑一次。
7. **成功标准**：在固定 120 条 val 上，render 成功率、结构完整率、需求覆盖率至少有一项稳定超过 SFT baseline，且人工/VLM 排序不退化；只看 reward 或 loss 不算成功。

### 8.3 一句话

> SFT 解决“能不能写出完整 HTML”，GRPO 只应该解决“写得是否更符合需求”。在 reward 没有质量梯度之前，不要用步数硬堆；**1-step + 固定 eval** 是性价比最高的起点。
