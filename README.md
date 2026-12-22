# EgoGap

输入 RGB 视频和任务指令，使用 Qwen3-VL-8B-Instruct 回看示范，为每个目标帧生成一张空间相关度软标签。默认标注全部帧。

## 快速开始

开发机已配置好环境和权重。将示例中的视频路径和指令换成自己的即可运行。

```bash
bash run.sh --video /path/to/video.mp4 --instruction "Stack the blocks."
```

默认使用 GPU 0，结果写入 `outputs/` 下的新目录。打开 `visualization/report.html` 查看逐帧结果，训练用的数组在 `labels/`。

新机器需要 Linux、NVIDIA GPU 和 Python 3.12。执行 `bash scripts/setup.sh`，在 [默认配置](configs/default.yaml) 中设置本地 `model.path`。已有环境可用 `EGOGAP_PYTHON` 指定 Python 绝对路径。

### 多卡、续跑与可视化

```bash
bash run.sh --video /path/to/video.mp4 --instruction "Stack the blocks." \
  --gpu 0,1,2,3 --output outputs/stack

# 中断后可以更换 GPU，只补齐缺失或损坏的帧
bash run.sh --resume outputs/stack --gpu 0,1

# 从已完成的标注重新生成报告和视频，无需 GPU
bash scripts/visualize.sh outputs/stack
```

- 每张卡加载完整模型，各卡共享同一份上下文，按帧分工，最后按源帧号合并。
- 调试时可加 `--frames 0 20 40`。帧号从 0 开始，按升序列出且不重复。上下文仍覆盖全片。
- 续跑会校验原视频、配置快照、上下文和帧文件。新任务不会覆盖旧目录。若关闭原图保存，重建可视化也需要原视频。

## 处理流程与配置

视频 → 全段采样 → 当前完整帧上的单格查询框（默认绿色） → 独立批量打分 → 逐帧热力图与软标签。

默认值见 `configs/default.yaml`。`--config` 可覆盖部分字段，命令行参数优先。YAML 中相对路径从仓库根目录解析，命令行路径从当前工作目录解析。

| 设置 | 默认行为 |
|---|---|
| `context` | 均匀采样 16 帧，长边至多 448 像素。手选上下文时设 `sampling: manual` 并填写 `frame_indices` |
| `annotation` | 从头到尾逐帧。可修改 `stride`、`start_frame`、`end_frame`（不含终点）或指定 `frames` |
| `grid` | 16 列 × 9 行，无补边。原图宽高分别须被列数和行数整除，单格短边至少 16 像素 |
| `grid.box.color` | 默认 `green`（纯绿）。支持颜色名、RGB 三元组或带引号的十六进制颜色，如 `[0, 255, 0]`、`"#00ff00"`。绘框、提示词和交互报告共用该值 |
| `inference` | 每批 144 个独立请求，单词元解码，vLLM 复用共享前缀。显存不足可调小 `batch_size` |
| `scoring` | 取 `No` / `Yes` 在首词元的原始概率做二元 Softmax，得分即 `P(Yes)`。缺项或二元总概率低于 0.95 时重试一次，仍异常则记为无效 |
| `visualization` | 每帧保存四联图与代表性查询图。启用 `save_all_queries` 会显著增加磁盘用量 |

[评分规则](prompts/rubric.txt)按反事实清晰度判据分为 `No`（可模糊屏蔽，权重 0）与 `Yes`（必须保持清晰，权重 1）二元判断。每格内部独立对首词元 `No/Yes` 概率做 Softmax 归一化后输出连续相关度 `P(Yes) ∈ [0, 1]`，多格可以同时高分。

## 查看结果

| 路径 | 内容 |
|---|---|
| `context/contact_sheet.jpg` | 全片采样、目标帧时间轴和上下文拼图 |
| `frames/000000/` | 原图、预览、实际查询样例、分数和有效掩码。逐格详情在 `cells.jsonl`，计时在 `stats.json` |
| `labels/` | 源帧顺序的相关度、有效掩码、候选词概率、帧号和时间戳 |
| `visualization/` | 可离线打开的 `report.html`、`overlay.mp4` 和三栏对照 `comparison.mp4` |
| `progress.json`、`run.log`、`gpu-*.log` | 进度、各卡状态与推理日志 |
| `metadata.json`、`config.yaml`、`grid_config.json`、`prompt.txt`、`summary.json` | 视频与环境、运行配置快照、实际网格、模型输入模板和统计 |

```python
from pathlib import Path
import numpy as np

p = Path("outputs/stack/labels")
scores = np.load(p / "relevance.npy")       # float32 [T, 9, 16]
valid = np.load(p / "valid_mask.npy")      # bool    [T, 9, 16]
probs = np.load(p / "probabilities.npy")   # float32 [T, 9, 16, 2]  (No, Yes)
indices = np.load(p / "frame_indices.npy") # int64   [T]
times = np.load(p / "timestamps.npy")      # float64 [T]，视频 PTS 秒
```

训练时仅使用 `valid` 为真的格子，无效分数为 NaN。JSON 行列号从 1 开始，像素框为左闭右开。稀疏帧预览采用等间隔播放，时间对齐以保存的源帧号和 PTS 为准。

在仓库根目录执行 `cache/qwen3vl_vllm/env/bin/python -B -m unittest discover -s tests -v` 可运行测试。
