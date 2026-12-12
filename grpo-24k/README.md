# grpo内部

8×A800 / 24K / 全量 + 1,000 自蒸馏 SFT adapter 上的 GRPO 方案与可执行版本。SFT 基座用 5,605 OS + 1,000 SD；GRPO prompt 用 1,510 OS train + 300 SD（168 eval 另计）。

> 基座是 8 卡 24K SFT adapter。

## 先看

- 方案与容量复盘：[`docs/8卡24K_GRPO方案复盘.md`](docs/8卡24K_GRPO方案复盘.md)
- 脚本说明：[`src/README.md`](src/README.md)
- 配置模板：[`configs/train_grpo_8gpu_24k.env.example`](configs/train_grpo_8gpu_24k.env.example)

## 快速开始

```bash
pip install -r requirements.txt

# 1) 构建 prompt 文件（1,510 OS train + 300 SD）
python src/build_grpo_prompts.py \
  --os-rl-file /path/to/开源数据/rl_grpo_train.json \
  --sd-dir /path/to/自蒸馏通过jsonl --max-sd 300 \
  --out /path/to/rl_grpo_prompts_os1700_sd300.json

# 2) 配置
cp configs/train_grpo_8gpu_24k.env.example configs/train_grpo_8gpu_24k.env
# 编辑 MODEL / SFT_ADAPTER / DATA / OUTPUT / BLENDER_BIN

# 3) Stage 0（必须先跑）
./src/run_grpo_8gpu.sh smoke
```

## 目录

```
grpo内部/
├── README.md
├── requirements.txt
├── .gitattributes / .gitignore
├── assets/        # GRPO 样例图/轨迹图
├── configs/       # 环境变量模板
├── docs/          # 方案复盘
├── results/       # eval/生成结果
└── src/           # 训练、rollout、reward、eval 脚本
```

