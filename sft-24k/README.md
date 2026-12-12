# SFT 24K 子项目（8×A800 / 24K / 全量 + 1,000 自蒸馏）

> 本目录是主仓库 [qwen3.8-27b-qlora-fable-kawaii](../README.md) 的独立 SFT 子项目。
> 它复用同一 Qwen3.8-27B 基座，但数据与目标不同：这里做的是 Blender / Three.js Agent 轨迹的
> 全量 + 自蒸馏 SFT，不是 Fable-Kawaii 场景微调。
>
> 本目录不包含训练数据、模型权重、API key 或服务器凭据。

## 1. 这是什么

记录 Qwen3.8-27B 在 **8×A800-80GB** 上做 **24K 上下文、全量数据 + 1,000 条自蒸馏** SFT 的
方案、复盘、训练脚本和运行结果目录。

目标：产出一个可用于 DPO / GRPO 的 SFT adapter，并补齐 final eval。

## 2. 复盘结果速览

| 阶段 | token 加权 train loss | eval_loss |
|---|---:|---:|
| 1 epoch | 0.49 | 0.46 |
| 2 epoch | 0.45 | 0.43 |
| **3 epoch** | **0.41** | **0.39** |

3 epoch 复盘记录：

- 8×A800-80GB、24K、global batch 32，约 **2,826 步**；
- 纯训练约 **92.3 h**，含 eval / checkpoint 约 **96.9 h**；
- 峰值显存 **< 78 GB**，无 NaN、无 OOM、无 NCCL 超时；
- final adapter 可加载、可生成完整 HTML / Blender 脚本；
- 生成 gate（结构 / 重复 / 渲染）通过率显著高于基准。

> 这些是复盘记录中的结果；复现时以本次运行的 `metrics.jsonl`、`final_metrics.json` 和 final eval 为准。

## 3. 关键数字

| 项 | 数值 |
|---|---|
| 数据 | 5,605 条开源 Video-Coder + 1,000 条自蒸馏 = **6,605 条轨迹** |
| 窗口 | **30,123** |
| 总 token | **361,978,941** |
| 监督 token | **232,923,989** |
| 上下文 | **24,576** |
| 训练 | 8×A800-80GB，3 epoch，global batch 32 |
| 步数 | 约 **2,826** |
| 纯训练 | 约 **92.3 h** |
| 含 eval / checkpoint | 约 **96.9 h** |
| 预算上限 | 约 **¥6,200** |

## 4. 文档与脚本

| 文件 | 内容 |
|---|---|
| [docs/8卡24K全量方案复盘.md](docs/8卡24K全量方案复盘.md) | **主文档**：数据、配置、结果、风险与结论 |
| [src/README.md](src/README.md) | 训练脚本说明、环境、数据准备、smoke / full / fallback |
| [src/train_sft_qwen38_8gpu.py](src/train_sft_qwen38_8gpu.py) | 8 卡 24K QLoRA SFT 主脚本 |
| [src/prepare_sft_qwen38.py](src/prepare_sft_qwen38.py) | 把教师轨迹切成 24K 窗口，输出 `input_ids/attention_mask/labels` + manifest |
| [src/run_train_8gpu.sh](src/run_train_8gpu.sh) | 启动器：`smoke` / `full` / `fallback20k` / `resume` |
| [configs/train_8gpu_24k.env.example](configs/train_8gpu_24k.env.example) | 路径与卡数配置模板 |
| [requirements.txt](requirements.txt) | 训练依赖 |

## 5. 快速开始

```bash
# 1. 安装依赖（causal-conv1d 需源码编译，见 src/README.md）
pip install -r requirements.txt

# 2. 准备 24K 数据
python src/prepare_sft_qwen38.py \
  --tokenizer /path/to/Qwen3.8-27B \
  --data-root /path/to/数据处理 \
  --max-length 24576 --hard-cap 24576 \
  --output /path/to/prepared_qwen38_sft_24k.jsonl \
  --manifest /path/to/prepared_qwen38_sft_24k.manifest.json

# 3. 配置路径
cp configs/train_8gpu_24k.env.example configs/train_8gpu_24k.env
# 编辑 MODEL / DATA / MANIFEST / OUTPUT

# 4. 先跑 24K 最长窗口 smoke
./src/run_train_8gpu.sh smoke

# 5. 全量 3 epoch
./src/run_train_8gpu.sh full
```

## 6. 目录结构

```text
sft-24k/
├── README.md
├── requirements.txt
├── .gitignore
├── .gitattributes
├── docs/
│   └── 8卡24K全量方案复盘.md
├── src/
│   ├── train_sft_qwen38_8gpu.py
│   ├── prepare_sft_qwen38.py
│   ├── run_train_8gpu.sh
│   └── README.md
├── configs/
│   └── train_8gpu_24k.env.example
├── assets/
│   ├── 自蒸馏数据的白模.png
│   ├── 自蒸馏视频的某帧.png
│   └── 玫瑰窗与彩窗近景.png
└── results/
    └── README.md
```

## 7. 数据示例

> ![自蒸馏数据的白模](assets/自蒸馏数据的白模.png)
> 图 1：自蒸馏数据中的白模示例（Blender 视口）。

> ![自蒸馏视频的某帧](assets/自蒸馏视频的某帧.png)
> 图 2：自蒸馏视频的某一帧（带材质与光影的最终画面）。

> ![玫瑰窗与彩窗近景](assets/玫瑰窗与彩窗近景.png)
> 图 3：玫瑰窗与彩窗近景（几何细节检查）。

## 8. 说明

- **保存 / eval**：每 200 步保存与子集 eval，最后按来源做全量 eval；`save_total_limit=2`。
- **24K OOM**：按 `--grad-accum 4 → 2`、`--max-token-length 24576 → 20480`、序列并行的顺序回退。
- 运行结果放 `results/`；不要提交 checkpoint、权重、原始数据、视频或 GLB。
- 本目录是主仓库的子项目，不单独初始化 git。
