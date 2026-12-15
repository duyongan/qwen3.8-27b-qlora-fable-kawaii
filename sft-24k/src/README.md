# 训练脚本

本目录是 8×A800 / 24K / 全量 + 1,000 自蒸馏 SFT 的可执行版本，对应
[8 卡 24K 全量方案复盘](../docs/8卡24K全量方案复盘.md)。

## 文件

| 文件 | 作用 |
|---|---|
| `train_sft_qwen38_8gpu.py` | 8 卡 24K QLoRA SFT 主脚本；DDP-safe loss、全局监督 token 归一化、精确 token 加权 eval |
| `prepare_sft_qwen38.py` | 把教师轨迹切成 24K 训练窗口，输出 `input_ids/attention_mask/labels` + manifest |
| `run_train_8gpu.sh` | 启动器：`smoke` / `full` / `fallback20k` / `resume` |

## 环境

```bash
pip install -r requirements.txt
# causal-conv1d 需要源码编译
git clone --depth 1 https://github.com/Dao-AILab/causal-conv1d.git
pip install ./causal-conv1d --no-build-isolation --no-deps
```

要求 `transformers >= 5.8`，因为 Qwen3.8 需要用
`Qwen3_5ForConditionalGeneration`，并且权重在 `model.language_model.*`。

## 1. 准备 24K 数据

```bash
export MODEL=/path/to/Qwen3.8-27B
export DATA_ROOT=/path/to/数据处理

python src/prepare_sft_qwen38.py \
  --tokenizer "$MODEL" \
  --data-root "$DATA_ROOT" \
  --max-length 24576 \
  --hard-cap 24576 \
  --output /path/to/prepared_qwen38_sft_24k.jsonl \
  --manifest /path/to/prepared_qwen38_sft_24k.manifest.json
```

如果只处理一个自蒸馏目录：

```bash
python src/prepare_sft_qwen38.py \
  --tokenizer "$MODEL" \
  --only-source-dirs \
  --source-dir /path/to/sd_jsonl \
  --max-length 24576 \
  --hard-cap 24576 \
  --output /path/to/prepared_sd_24k.jsonl \
  --manifest /path/to/prepared_sd_24k.manifest.json
```

manifest 里的 `source` 必须保留来源前缀；默认用
`自蒸馏通过jsonl/` 区分自蒸馏与开源。如果 1,000 条 SD 放在别的目录，
设置 `SD_SOURCE_PREFIX` 或传 `--sd-source-prefix`。

## 2. 配置

```bash
cp configs/train_8gpu_24k.env.example configs/train_8gpu_24k.env
# 编辑 MODEL / DATA / MANIFEST / OUTPUT
```

## 3. 24K 最长窗口 smoke（必须先跑）

```bash
./src/run_train_8gpu.sh smoke
```

它会取最长的 32 个窗口跑 20 步，不做 eval，用来验证：

- 24K 不 OOM；
- 单步峰值显存；
- loss 不出现 NaN；
- DDP/NCCL 正常。

## 4. 全量 3 epoch

```bash
./src/run_train_8gpu.sh full
```

默认配置与复盘一致：

| 项 | 值 |
|---|---|
| 卡数 | 8×A800-80GB |
| 上下文 | 24,576 |
| epochs | 3 |
| per-device batch | 1 |
| grad-accum | 4 |
| global batch | 32 |
| lr / schedule | 1e-4 / cosine / warmup 3% |
| LoRA | r=16, alpha=32, dropout=0.05 |
| 采样 | `group_by_length`，1,200 窗口 mega-batch |
| eval | 轨迹级 90/10；每 200 步子集 eval；最后全量 eval |
| save | 每 200 步；`save_total_limit=2`；rank-0 保存 |

## 5. 24K OOM 时

按顺序降级：

```bash
./src/run_train_8gpu.sh fallback20k
```

等价于 `--grad-accum 2` + `--max-token-length 20480`。如果仍然 OOM，
再考虑序列并行（Megatron / DeepSpeed-Ulysses）；不要用普通 DDP 硬扛。

## 6. 续跑

```bash
./src/run_train_8gpu.sh resume /path/to/outputs/qwen38-8gpu-24k/checkpoint-200
```

## 7. 输出

训练结束后，输出目录包含：

- `run_config.json`：实际参数、world_size、数据统计
- `metrics.jsonl`：每步 token 加权 loss、吞吐、显存
- `eval_metrics.jsonl`：每 200 步子集 eval
- `final_metrics.json`：最终 token 加权 train/eval loss、耗时、费用相关字段
- `checkpoint-*`：最近两个 checkpoint
- adapter + tokenizer：rank-0 保存

把这些文件中的实际值记录到
`results/`，不要预填目标值。

## 8. 关键实现

- **DDP-safe loss**：`compute_loss` 走 DDP-wrapped `model(**inputs)`，不绕过 DDP reducer。
- **全局监督 token 归一化**：跨 rank × grad-accum 的 `num_items_in_batch` 归一化。
- **只对监督 token 算 lm_head/CE**：避免 24K × 248K 词表 logits。
- **显存修复**：强制 Flash/mem-efficient SDPA，fp32 Q/K/V 在 SDPA 边界转 bf16，lm_head/CE 分块 1024 + checkpoint。
- **1,200 窗口 megabatch**：Transformers 5.8 的 `LengthGroupedSampler` 不直接接收 `mega_batch_size`，脚本用 `MegaBatchLengthGroupedSampler` 显式传入 `mega_batch_mult = round(1200 / global_batch)`；global batch 32 时实际约 1,216 窗口。
- **精确 eval**：按监督 token 加权，不是 per-batch loss 平均。
- **rank-0 保存**：避免 8 个 rank 同时写 adapter。
