# 8×A800 / 24K / GRPO（基于 8 卡 SFT adapter）

文档记录了我在 8×A800 / 24K / 全量 + 1,000 自蒸馏 SFT adapter 上做 GRPO 的方案与容量复盘。SFT 基座用 5,605 OS + 1,000 SD；GRPO 的 prompt 数据用 1,510 OS train + 300 SD（168 eval 另计）。路线是：先用 SFT 让模型学会完整 HTML / Blender 脚本，再用 GRPO 让它更符合需求。DRPO/GRPO 的选择可以按实际环境来；这里只写 GRPO。

**assets目录下面的压缩包就是最后运行的部分较好结果，想做同样的工作可以尝试此sft+grpo方案**



## 1. 实验

- **基座：8×A800 / 24K / 全量 OS + 1,000 SD 的 SFT adapter**
- **GRPO 硬件：8×A800-80GB**；
- **上下文：24K**；
- **数据：全量 OS 1,678（1,510 train + 168 eval）+ 300 SD；训练池 1,510 + 300 = 1,810 个 prompt**；eval 用 168 条 RL eval（带 gt_video）+ 固定 SFT val 子集；
- **rollout：G=4，每 rank 每步 1 个 prompt；`max_turns=6`，`max_new_tokens=12,288`，`norender`**；
- **多轮 epoch：课程式，主推 200–500 prompt × 1–3 epoch**；训练池 1,810 prompt 的 full-HTML GRPO 1 epoch 约 28.4 天

---

## 2. 数据

### 2.1 prompt 池

| 来源 | 数量 | 说明 |
|---|---:|---|
| 开源 Video-Coder RL split（OS） | **1,678**（1,510 train + 168 eval） | Apache-2.0；`rl_grpo_train.json` 1,510 + `rl_eval.json` 168 |
| 自蒸馏（SD-LOCAL） | **300** | 当前已有 97 条，需新增 203 条；蒸馏自某教师模型 |
| **训练池** | **1,810** | 1,510 OS train + 300 SD；168 eval 另计 |

- prompt 文件：`rl_grpo_prompts_os1700_sd300.json`，一行一条 `{id, prompt}`。
- 构建脚本：`src/build_grpo_prompts.py`；OS 用 `--os-rl-file 开源数据/rl_grpo_train.json`（1,510），SD 用 `--sd-dir 自蒸馏通过jsonl --max-sd 300`。
- Stage 0 可先用 `rl_grpo_pilot75.json` 限 12 条，验证链路。
- 若把 168 eval 也放进训练，训练池 1,978（248 步/epoch），但会失去 held-out eval；建议保留 168 eval。

### 2.2 上下文依据

- GRPO rollout 按 24K 设计；SFT 基座的窗口 max **24,293** token，0 个 >24,576，24K 能覆盖。
- GRPO prompt 池见 2.1：1,510 OS train + 300 SD；168 OS eval 另计。
- 24K 是窗口级上限；GRPO 的 rollout 也按 24K 设计，不把整条轨迹当训练单位。

### 2.3 eval

- 168 条 RL eval（Video-Coder RL split，带 gt_video）：用于 fixed eval / 视觉参考。
- 120 条 SFT val 子集：用于确认生成结构/执行没有退化。
- eval 用 `src/eval_rl.py`；`full` 模式跑完整渲染，训练默认 `norender`。

---

## 3. 历史 pilot：6 卡 16K 25% adapter（只作参考）

| 项 | 实测 |
|---|---:|
| 数据 | 75 prompts（12 类 + other；32 easy / 18 medium / 25 hard） |
| 硬件 | 6×A800，G=4，每 rank 4 条 rollout/步 |
| 生成 | `max_new_tokens=8192`、16K、`max_turns=3`、`norender` |
| step 1 / step 2 | **8,458 s（2h21m） / 6,778 s（1h53m）** |
| 硬门通过 | step 1：3/24；step 2：6/24 |
| 成功 submit | **0 / 48**（两步合计） |
| `main.py` 写出 | step 1：11/24；step 2：14/24 |
| 关键问题 | `max_turns=3` 是硬约束：成功路径通常要 4–5 轮；6 条成功样本全部没走到 submit，被 cap 到 0.5 |
| metrics bug | `mean_hard_pass` / `reward_std` / `mean_submitted` 只统计 rank 0 本地 4 条 |
| KL | 没有 ref / 没有 KL；`approx_kl` 恒为 0 |

**这段 pilot 用的是 6 卡 16K 25% adapter，不是本实验的基座。** 它只告诉我们：rollout 成本高、`max_turns` 必须 ≥6、没有 KL 多步容易崩、metrics 必须全局统计。

---

## 4. 训练配置

| 项 | 配置 |
|---|---|
| 硬件 | 8×A800-80GB NVLink |
| 基座 | **8 卡 24K SFT adapter**（policy 初始化 + frozen ref） |
| 上下文 | 24,576（rollout 与训练都按 24K） |
| 生成 | `max_new_tokens=12,288`；`max_turns=6`；G=4；temperature 0.9 / top_p 0.95 |
| 工具模式 | `norender`（geometry-first）；eval 可 `full` |
| 每步 prompt | 1 个/rank → **8 prompts/step**，G=4 → 32 rollouts/step |
| KL | 冻结 SFT adapter 作为 ref；`beta=0.02`（0.01–0.05），监控 `ref_kl`，>0.1 停 |
| reward | R_run 0.10 / R_struct 0.45 / R_task 0.35 / R_visual 0.05 / R_eff 0.05；硬门 + submit + `code_valid` |
| 全局 metrics | hard_pass / submitted / reward_std / components 全部 all-reduce |
| 轨迹 | 每条 rollout 保存 `trajectory.json` |
| 保存 | 每 5 步 checkpoint；final adapter |

### 4.1 脚本改动（相对 6 卡 pilot）

1. 默认 `max_turns=6`、`max_new_tokens=12288`、`max_context_tokens=24576`、`max_seq_len=24576`。
2. 新增 `--kl-beta`（默认 0.02）：加载冻结 SFT adapter 作为 `ref`，把 `beta * k3_kl` 加进 token loss，记录 `ref_kl`。
3. 全局 metrics：`hard_pass` / `submitted` / `reward_std` / components all-reduce，不再只看 rank 0。
4. 每条 rollout 写 `trajectory.json`（messages/tool_calls/submitted/reward/error）。
5. 加速组件 `src/qwen_accel.py`：FLA chunk kernel patch + Flash/mem-efficient SDPA + Q/K/V bf16；`model_runtime.py` 加载时自动应用。

---

## 5. 容量、时间与费用

GRPO 成本由 **rollout** 主导，不是训练更新。按 24K / 6 轮 / 12K 生成，单步 **2.5–3.5 h**（取 3.0 h）；如果改 template-completion（模型只写 scene code，`max_new_tokens≈3.2K`），单步可降到 **0.6–0.8 h**（取 0.7 h）。

| prompt 数 | 步数/epoch | 1 epoch（full HTML） | 3 epoch（full HTML） | 1 epoch（template） |
|---:|---:|---:|---:|---:|
| 8（Stage 0，1 步） | 1 | 3 h | — | 0.7 h |
| 50 | 7 | 21 h | 63 h | 4.9 h |
| 200 | 25 | 75 h | 225 h | 17.5 h |
| 500 | 63 | 189 h | 567 h | 44.1 h |
| 1,000 | 125 | 375 h | 1,125 h | 87.5 h |
| **1,810（训练池全量）** | **227** | **681 h（约 28.4 天）** | **2,043 h（约 85 天）** | **158.9 h（约 6.6 天）** |

> 训练池 = 1,510 OS train + 300 SD；168 OS eval 另计。若把 168 eval 也放进训练，训练池 1,978（248 步/epoch），成本更高，且失去 held-out eval。

费用（8×A800 按 ¥64/h）：

| 方案 | 时间 | 费用 |
|---|---:|---:|
| 8 prompt / 1 step smoke | 3 h | 约 ¥190 |
| 50 prompt / 1 epoch（full HTML） | 21 h | 约 ¥1,340 |
| 200 prompt / 1 epoch（full HTML） | 75 h | 约 ¥4,800 |
| 200 prompt / 3 epoch（full HTML） | 225 h | 约 ¥14,400 |
| 500 prompt / 1 epoch（full HTML） | 189 h | 约 ¥12,100 |
| 1,000 prompt / 1 epoch（full HTML） | 375 h | 约 ¥24,000 |
| 1,810 prompt / 1 epoch（full HTML） | 681 h | 约 ¥43,600 |
| 1,810 prompt / 3 epoch（full HTML） | 2,043 h | 约 ¥130,800 |
| 1,810 prompt / 1 epoch（template） | 158.9 h | 约 ¥10,200 |
| 200 prompt / 1 epoch（template） | 17.5 h | 约 ¥1,120 |

**结论：1,810 训练池的 full-HTML GRPO 1 epoch 约 28.4 天，3 epoch 约 85 天；template 模式 1 epoch 约 6.6 天、3 epoch 约 20 天。** 建议按 200–500 prompt 做课程式 GRPO；全量训练池用于最终放大，不作为第一轮。

---

## 6. 课程式执行

### Stage 0：修链路（8–12 prompts / 1 step）

- 8 条固定题（8 卡 × 1 prompt/step；从 12 条分层池取前 8 条），G=4，24K，6 轮，full HTML。
- 验收：至少 6/8 写出 `main.py`；至少 4/8 submit；至少 1 条硬门通过；`reward_std>0`；无 NaN/OOM。
- 预算：约 3 h / ¥190。
- 不通过就不进入下一阶段；先修 prompt/tool 格式。

### Stage 1：50 prompts / 1 epoch

- 验收：submit ≥80%（40/50），hard pass ≥30%（15/50），固定 eval 不低于 SFT baseline。
- 预算：约 21 h / ¥1,340。

### Stage 2：200 prompts / 1–3 epoch

- 验收：固定 eval 上 render 成功率/结构/覆盖至少一项稳定超过 SFT；人工/VLM 排序不退化；`ref_kl` 在 0.01–0.05。
- 预算：1 epoch 75 h / ¥4,800；3 epoch 225 h / ¥14,400。

### Stage 3：500–1,000 prompts（可选）

- 预算：500 prompt 1 epoch 189 h / ¥12,100；1,000 prompt 1 epoch 375 h / ¥24,000。
- 不建议第一轮直接上全量 1,810 prompt。

---

## 7. 指标

| 指标 | pilot | 本方案 |
|---|---:|---:|
| submit 率 | 0/48（成功样本） | **≥80%** |
| hard pass 率 | 6/24（25%，step 2） | **≥40%** |
| reward mean | 0.125（成功被 cap 到 0.5） | **≥0.5** |
| reward_std | 0（rank 0）/ 全局有差异 | **>0.1** |
| `ref_kl` | — | **0.01–0.05** |
| 生成 gate | — | 结构与重复不低于 SFT baseline |
| 固定 eval | — | 至少一项任务指标超过 SFT |

分阶段：

- Stage 0：能写 `main.py` + 能 submit；不崩。
- Stage 1：submit ≥80%，hard pass ≥30%，reward_std>0。
- Stage 2：固定 eval 至少一项超过 SFT；`ref_kl` <0.1；无 collapse。
- Stage 3：固定 eval 稳定，人工/VLM 不退化。

---

## 8. 复现

```bash
# 1) 环境
pip install -r requirements.txt

# 2) 构建 prompt 文件（1,510 OS train + 300 SD）
python src/build_grpo_prompts.py \
  --os-rl-file /path/to/开源数据/rl_grpo_train.json \
  --sd-dir /path/to/自蒸馏通过jsonl --max-sd 300 \
  --out /path/to/rl_grpo_prompts_os1700_sd300.json

# 3) 配置
cp configs/train_grpo_8gpu_24k.env.example configs/train_grpo_8gpu_24k.env
# 编辑 MODEL / SFT_ADAPTER / DATA / OUTPUT / BLENDER_BIN
# SFT_ADAPTER 必须是 8 卡 24K SFT adapter，不是 6 卡 16K

# 4) Stage 0
./src/run_grpo_8gpu.sh smoke

# 5) Stage 1 / 2
./src/run_grpo_8gpu.sh stage1
./src/run_grpo_8gpu.sh stage2
```

详见 [`src/README.md`](../src/README.md)。

---

## 9. 风险与回滚

| 风险 | 影响 | 处理 |
|---|---|---|
| 24K rollout OOM/超时 | 训练中断 | Stage 0 先验证；降 `max_new_tokens`/`max_turns`/G，或改 template |
| submit 仍为 0 | reward 全是 0/0.5，没有学习信号 | 修 task_template、检查 `max_turns`、把 submit 作为硬门 |
| reward 饱和/空壳 hack | reward 高但生成差 | `code_valid` + `min_code_chars` + 固定 eval |
| 多步 GRPO 崩 | adapter 输出空/复读 | KL 锚；先 1 步，再加步；每步存 checkpoint |
| 全量 1,810 prompt 太贵 | 预算爆 | 只做 200–500 prompt 课程；template 优先 |
| metrics 只看 rank 0 | 误判通过率 | 已改全局 all-reduce |
| 没有固定 eval | 不知道是否真的变好 | Stage 2 必须做固定 168/120 eval |

---

