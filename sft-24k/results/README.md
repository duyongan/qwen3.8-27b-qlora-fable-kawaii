# 运行结果目录

训练结束后，把以下文件放在这里：

- `run_config.json`：实际参数、world_size、步数
- `metrics.jsonl`：每步 loss / step_time / vram / tokens
- `final_metrics.json`：token 加权 train / eval loss
- final eval 汇总
- 生成 gate 通过率与失败样例摘要

## 不要放

- 模型权重、checkpoint、adapter
- 原始训练数据
- 视频、GLB、Blend 等大型产物

这些大文件由对象存储或内部盘保存，仓库只保留可复核的汇总指标。
