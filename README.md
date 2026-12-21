# EgoGap

输入 RGB 视频和任务指令，使用 Qwen3-VL-8B-Instruct 回看示范，为每个目标帧生成一张空间相关度软标签。默认标注全部帧。

## 快速开始

在 Linux、NVIDIA GPU 和 Python 3.12 环境下使用。开发机已有独立环境和本地权重，可以直接运行。新机器先执行 `bash scripts/setup.sh`，在 [configs/default.yaml](configs/default.yaml) 中设置本地 `model.path`。也可用 `EGOGAP_PYTHON` 指向已有环境的 Python 绝对路径。

```bash
bash run.sh --video data/demo.mp4 \
  --instruction "Remove the cap from the bottle and place it on the table to the right of the bottle."
```

默认使用 GPU 0。每次新建一个带时间戳的目录，终端会打印完整路径。先看 `visualization/report.html`，再读 `labels/`。

### 单机多卡

```bash
bash run.sh --video data/demo.mp4 --instruction "Stack the blocks." \
  --gpu 0,1,2,3 --output outputs/stack
```

每张卡独立加载一份模型，复用同一份视频采样，轮流分配源帧。各卡写入不同的帧目录，最后按源帧号合并。每张卡都需容纳完整模型。无需手动启动多个进程。

### 调试与恢复

```bash
bash run.sh --video data/demo.mp4 --instruction "Stack the blocks." --frames 0 20 40
bash run.sh --resume outputs/stack --gpu 0,1
bash scripts/visualize.sh outputs/stack
```

- 帧号从 0 开始，需升序且不重复。指定 `--frames` 只改变标注目标，视频上下文仍覆盖整段示范。
- `--resume` 复用运行目录里的配置、指令和上下文，检查输入哈希和每帧校验值，换卡后只分配剩余帧。新任务不能覆盖现有目录。
- `visualize.sh` 从已完成的结果重建 HTML 和两个视频，无需 GPU。若关闭原图保存，重建时需保留原视频。

## 处理流程与配置

视频 → 全段采样 → 当前完整帧上的单格红框 → 独立批量打分 → 逐帧热力图与软标签。

只维护一份 [默认配置](configs/default.yaml)。命令行参数优先于 `--config` 传入的 YAML，未提供的字段沿用默认值。YAML 中相对路径从仓库根目录解析，命令行路径从当前工作目录解析。

| 设置 | 默认行为 |
|---|---|
| `context` | 均匀采样 16 帧，长边至多 448 像素。手选上下文时设 `sampling: manual` 并填写 `frame_indices` |
| `annotation` | 从头到尾逐帧。可修改 `stride`、`start_frame`、`end_frame`（不含终点）或指定 `frames` |
| `grid` | 16 列 × 9 行，无补边。原图宽高分别须被列数和行数整除，单格短边至少 16 像素 |
| `inference` | 每批 144 个独立请求，单词元解码，vLLM 复用共享前缀。显存不足可调小 `batch_size` |
| `scoring` | 取 A–E 在首词元的原始概率。缺项或五档总概率低于 0.95 时重试一次，仍异常则记为无效 |
| `visualization` | 每帧保存四联图与代表性查询图。启用 `save_all_queries` 会显著增加磁盘用量 |

[评分规则](prompts/rubric.txt)从无关背景到核心证据分为五档。每格内部归一化后，按 0、0.25、0.5、0.75、1 加权求和。多格可以同时高分。分数表示模型对复现示范所需信息的判断，不代表真实落点概率。

## 查看结果

| 路径 | 内容 |
|---|---|
| `context/contact_sheet.jpg` | 全片采样、目标帧时间轴和上下文拼图 |
| `frames/000048/` | 原图、预览、实际查询样例、分数和有效掩码。逐格详情在 `cells.jsonl`，计时在 `stats.json` |
| `labels/` | 源帧顺序的相关度、有效掩码、五档概率、帧号和时间戳 |
| `visualization/` | 可离线打开的 `report.html`、`overlay.mp4` 和三栏对照 `comparison.mp4` |
| `progress.json`、`run.log`、`gpu-*.log` | 进度、各卡状态与推理日志 |
| `metadata.json`、`config.yaml`、`grid_config.json`、`prompt.txt`、`summary.json` | 视频与环境、运行配置快照、实际网格、模型输入模板和统计 |

```python
from pathlib import Path
import numpy as np

p = Path("outputs/stack/labels")
scores = np.load(p / "relevance.npy")       # float32 [T, 9, 16]
valid = np.load(p / "valid_mask.npy")      # bool    [T, 9, 16]
probs = np.load(p / "probabilities.npy")   # float32 [T, 9, 16, 5]
indices = np.load(p / "frame_indices.npy") # int64   [T]
times = np.load(p / "timestamps.npy")      # float64 [T]，视频 PTS 秒
```

训练时仅使用 `valid` 为真的格子，无效分数为 NaN。JSON 行列号从 1 开始，像素框为左闭右开。稀疏帧预览采用等间隔播放，时间对齐以保存的源帧号和 PTS 为准。

运行测试可执行 `cache/qwen3vl_vllm/env/bin/python -m unittest discover -s tests -v`。
