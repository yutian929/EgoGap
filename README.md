# EgoGap

用一张 RGB 图像和一条操作指令运行 [EgoAfford-Sa2VA](https://github.com/Pandenotium/EgoAfford-Sa2VA-finetuned)。Demo 使用作者的原生解码流程，保存三张原分辨率二值掩码、叠加图和单帧计时。只需一张 NVIDIA GPU，无需 VLA 或机器人。

| 通道 | 语义 | 文件 | 叠加色 |
| --- | --- | --- | --- |
| O | 操作对象 | `direct_object.png` | 红 |
| I | 操作工具 | `instrument.png` | 绿 |
| D | 目标位置 | `destination.png` | 蓝 |

## 准备环境

以下命令适用于 Linux x86_64、Python 3.12 和 CUDA 12。预编译的 FlashAttention 2.7.4.post1 适配这里的 PyTorch 2.6 与 Python 版本，和上游记录的 2.7.0.post2 有差异。可视化脚本使用 DejaVu Sans 字体。

```bash
git clone https://github.com/yutian929/EgoGap.git
cd EgoGap
git clone https://github.com/Pandenotium/EgoAfford-Sa2VA-finetuned.git upstream
git -C upstream checkout --detach 9629457d9e29515c414ede3afa4b3408cf7f48ef

uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install torch==2.6.0 torchvision==0.21.0 'setuptools<81' wheel ninja packaging \
  -r upstream/requirements-sa2va.txt
DS_BUILD_OPS=0 uv pip install --no-build-isolation deepspeed==0.17.6
uv pip install --no-deps 'https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1+cu12torch2.6cxx11abiFALSE-cp312-cp312-linux_x86_64.whl'
python egoafford_demo/download.py
```

下载脚本固定了 [EgoAfford 权重](https://huggingface.co/Pantheonmonilaum/EgoAfford-Sa2VA-finetuned)、[InternVL3-8B](https://huggingface.co/OpenGVLab/InternVL3-8B)、[SAM2](https://huggingface.co/facebook/sam2-hiera-large) 和 [EgoAfford v2 合成测试集](https://huggingface.co/datasets/Pantheonmonilaum/EgoAfford) 的版本。模型文件约 23 GB。已有本地文件时可执行 `.venv/bin/python egoafford_demo/download.py --check`，离线复核权重和样例的 SHA-256 并重建样例清单。

## 跑通公开样例

```bash
CUDA_VISIBLE_DEVICES=0 bash egoafford_demo/run.sh --repeat 10 --output outputs/demo_01
.venv/bin/python egoafford_demo/compare.py outputs/demo_01
```

选取喷瓶、勺子放进碗、用夹子把生菜放到盘中三帧，分别覆盖 O、O+D、O+I+D。标注仅用于推理结束后计算掩码 IoU。预测和标注同为空时记为 `null`，只有一方为空时记为 0。这三个样例用于检查流程，不能代表真实采集数据上的质量。

- `outputs/demo_01/comparison.jpg` 并排展示原图、预测与标注。脚本会从保存的 PNG 重新计算 IoU 并核对记录。
- `001/` 等子目录保存第一次正式推理的三张掩码（像素值为 0 或 255）、`overlay.png`、有标注时的 `labels.png` 和 `record.json`。
- `summary.json` 汇总加载时间、首次调用、预热、逐次耗时、均值、P50、P95 及显存峰值。`all_valid` 表示上游输出通过格式检查，`identical_masks` 比较同一输入重复推理时的像素一致性。

计时采用 batch size 1。单独记录首次推理，默认再预热 3 次，随后每张图依次测量 `--repeat` 次。计时前后同步 CUDA，从内存中的编码图像开始，包含解码、预处理、文本生成、分割和返回 CPU 掩码。模型加载、磁盘读写、绘图和后续策略均在计时之外。

## 一次实测

单卡 NVIDIA A800 80 GB，输入 1024 × 768，使用上游 `full_rule` 提示词和 `emit_empty` 策略。每帧重复 10 次，共计 30 次，平均 6.73 秒，P50 为 6.84 秒，P95 为 7.48 秒。PyTorch 分配显存峰值为 38.23 GiB。三张图各自重复输入时，掩码均逐像素一致。这个检查无法衡量视频相邻帧的稳定性。

| 指令 | O IoU | I IoU | D IoU | 单帧 P50 |
| --- | ---: | ---: | ---: | ---: |
| 拿起喷瓶 | 92.1% | 空 | 空 | 6.15 秒 |
| 把勺子放进碗 | 76.9% | 空 | 94.4% | 6.84 秒 |
| 用夹子把生菜放到盘中 | 97.2% | 65.2% | 96.9% | 7.18 秒 |

第三帧中，预测与标注的工具区域都集中在夹头。用于 RGB 遮挡时，需要留意任务相关部位与完整物体轮廓的区别。

## 换自己的图像

```bash
CUDA_VISIBLE_DEVICES=0 bash egoafford_demo/run.sh \
  --image data/frame.png --action 'Place the spoon into the bowl.' --repeat 3
```

也可传入 `--manifest data/frames.jsonl`，每行包含唯一 ID、相对清单的图像路径和指令。无需标注。省略 `--output` 会创建带时间戳的目录，显式指定时请使用新目录。

```json
{"id":"frame-001","image":"frame.png","action":"Place the spoon into the bowl."}
```
