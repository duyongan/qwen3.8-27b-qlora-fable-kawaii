# GRPO 脚本

本目录是 8×A800 / 24K / 全量 + 1,000 自蒸馏 SFT adapter 上的 GRPO 可执行版本；SFT 基座用 5,605 OS + 1,000 SD，GRPO prompt 用 1,510 OS train + 300 SD（168 eval 另计），对应
[8 卡 24K GRPO 方案复盘](../docs/8卡24K_GRPO方案复盘.md)。

**基座必须是 8 卡 24K SFT adapter**

## 文件

| 文件 | 作用 |
|---|---|
| `train_grpo_8gpu_24k.py` | 8 卡 24K GRPO 训练脚本；KL 锚、全局 metrics、轨迹保存 |
| `run_grpo_8gpu.sh` | 启动器：`smoke` / `stage1` / `stage2` / `stage2_3ep` / `custom` |
| `build_grpo_prompts.py` | 从 1,510 OS train + 300 SD 轨迹的第一条 user message 生成 prompt 文件 |
| `grpo.py` | 组内优势、token 裁剪目标、K3 KL |
| `prompt_builder.py` | 任务模板与 prompt 构造 |
| `rollout.py` | 多轮工具循环 + submit + 最终验收 |
| `harness.py` / `blender_runner.py` | 工具执行、Blender 建场/几何检查 |
| `reward.py` | 规则 reward（R_run/R_struct/R_task/R_visual/R_eff） |
| `qwen_accel.py` | 加速组件：FLA chunk kernel patch + Flash/mem-efficient SDPA + Q/K/V bf16 |
| `model_runtime.py` | Qwen3.8-27B 4bit + LoRA、生成/训练模式、分块 logprob；加载时自动应用 `qwen_accel` |
| `test_rollout_mock.py` | mock rollout 自测 |
| `task_template.md` | 工具调用/submit 契约 |

## 环境

```bash
pip install -r requirements.txt
# causal-conv1d 需要源码编译
git clone --depth 1 https://github.com/Dao-AILab/causal-conv1d.git
pip install ./causal-conv1d --no-build-isolation --no-deps
```

另外需要：

- Blender 4.5.3 Linux（训练 `norender` 也要建场；设 `BLENDER_BIN`）；
- ffmpeg（full render 时）；
- `transformers >= 5.8`（`Qwen3_5ForConditionalGeneration`）。

## 1. 构建 prompt 文件

```bash
python src/build_grpo_prompts.py \
  --os-rl-file /path/to/开源数据/rl_grpo_train.json \
  --sd-dir /path/to/自蒸馏通过jsonl --max-sd 300 \
  --out /path/to/rl_grpo_prompts_os1700_sd300.json
```

输出一行一条：

```json
{"id": "os_123", "prompt": "做一个厨房微缩场景：……"}
```

Stage 0 也可以直接用 `rl_grpo_pilot75.json` 限 12 条。

## 2. 配置

```bash
cp configs/train_grpo_8gpu_24k.env.example configs/train_grpo_8gpu_24k.env
# 编辑 MODEL / SFT_ADAPTER / DATA / OUTPUT / BLENDER_BIN
```

`SFT_ADAPTER` 必须是 8 卡 24K SFT adapter；启动脚本会拒绝 6 卡 16K 路径。

## 3. Stage 0（必须先跑）

```bash
./src/run_grpo_8gpu.sh smoke
```

8 卡 × 1 prompt/step，从 12 条池取前 8 条，1 步，24K，6 轮。验收：

- 至少 6/8 写出 `main.py`；
- 至少 4/8 submit；
- 至少 1 条硬门通过；
- `reward_std > 0`；
- 无 NaN/OOM。

## 4. Stage 1 / 2

```bash
./src/run_grpo_8gpu.sh stage1     # 50 prompts, 7 steps
./src/run_grpo_8gpu.sh stage2     # 200 prompts, 25 steps (1 epoch)
./src/run_grpo_8gpu.sh stage2_3ep # 200 prompts, 75 steps (3 epochs)
```

自定义：

```bash
MAX_PROMPTS=100 MAX_STEPS=13 ./src/run_grpo_8gpu.sh custom

# 全量训练池 1,810（1,510 OS + 300 SD），1 epoch
MAX_PROMPTS=0 MAX_STEPS=0 EPOCHS=1 ./src/run_grpo_8gpu.sh custom
```


