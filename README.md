# EgoGap

在自己的 Python 脚本或 notebook 中导入 `egogap`，传入 RGB 示范和任务指令，得到逐帧空间相关度数组。数据集的下载和读取由调用方负责。

```python
import egogap

with egogap.EgoGap(gpu=0) as teacher:
    result = teacher.annotate(rgb_frames, "Stack the blocks.", fps=30)

print(result.relevance.shape)   # (标注帧数, 网格行数, 网格列数)
print(result.valid_mask.mean())
```

`rgb_frames` 可以是 `uint8` 格式的 `[T, H, W, 3]` RGB 数组，也可以是同尺寸的 PIL 图像列表。此例使用默认 16×9 网格，适用于 1280×720 等分辨率。输入视频路径时省略 `fps`，直接使用视频时间戳。

## 安装

在仓库根目录选择一种安装方式。使用 Linux 和 Python 3.12。GPU 标注还需要 NVIDIA GPU 和本地 Qwen3-VL-8B-Instruct 权重。

```bash
# 读取结果、生成报告或运行 CPU 测试
python -m pip install -e .

# 需要 GPU 推理时安装带 vLLM 的版本
python -m pip install -e '.[vllm]'
```

使用 `egogap.EgoGap(model="/path/to/Qwen3-VL-8B-Instruct")` 指定本地模型。也可以设置环境变量 `EGOGAP_MODEL`，或将权重目录放在 Python 环境的 `share/egogap/Qwen3-VL-8B-Instruct` 下。模型在第一次标注时加载。

## 配置

[内置默认配置](egogap/configs/default.yaml)可直接使用。要调整参数，可以在 Python 中修改配置对象，也可以传入字典或只包含改动字段的 YAML 文件。

```python
import egogap

cfg = egogap.load_config()
cfg.grid.cols = 16
cfg.grid.rows = 12
cfg.grid.box.width = 2
cfg.context.num_frames = 16
cfg.save("my.yaml")  # 导出到新文件，已有同名文件时会报错

with egogap.EgoGap(config=cfg, gpu="0,1") as teacher:
    print(teacher.config.grid)
    result = teacher.annotate(
        "demo.mp4",
        "Place the gray bowl on the plate.",
        target_frames=[0, 30, 60],
        output="outputs/demo",
    )
```

- `egogap.load_config("my.yaml")` 可以在加载模型前校验参数。`EgoGap(config="my.yaml")` 和 `EgoGap(config={"grid": {"rows": 12}})` 都支持局部覆盖。
- 配置优先级从低到高依次是内置默认值、`EGOGAP_MODEL`、用户配置、显式 Python 参数。相对路径从当前工作目录解析。每次运行会将最终配置写入 `config.yaml`。
- 网格列数和行数需分别整除输入宽高，单格短边默认至少 16 像素。查询框颜色会同步到提示词和报告。
- 标注帧号从 0 开始，需升序且不重复。省略 `target_frames` 时按配置中的标注范围处理，默认全部帧。标注范围不影响上下文采样，默认从全段均匀选取 16 帧。

## RoboTwin 示例

[示例](examples/robotwin.py)在包外读取 HDF5 和指令文件。运行示例额外需要 `h5py`，无需安装仿真器。以下代码在仓库根目录的 Python 会话中使用。

```python
import egogap
from examples.robotwin import CONFIG, read_episode

frames, instruction, fps = read_episode(episode=0)
with egogap.EgoGap(config=CONFIG, gpu=0) as teacher:
    result = teacher.annotate(
        frames,
        instruction,
        fps=fps,
        target_frames=[0, 61, 153],
        output="outputs/preview/episode0_head_camera",
    )

print(result.relevance.shape)   # (3, 12, 16)
print(result.path / "visualization/report.html")
```

默认数据根目录为 `data/robotwin/place_container_plate/aloha-agilex_clean_50`，可以通过 `read_episode(root=...)` 修改。`read_episode` 的参数与文件对应关系如下。

| 输入 | 来源 |
|---|---|
| `episode=0, camera="head_camera"` | `data/episode0.hdf5` 的 `observation/head_camera/rgb` |
| `index=7` | `instructions/episode0.json` 的 `seen[7]` |
| `fps=None` | 从 `video/episode0.mp4` 读取播放帧率。缺少预览视频时可传 `fps=30` |

实际帧来自 HDF5，示例会区分旧版反转通道的 JPEG 和带 XPL-RGB1 标记的标准 RGB JPEG。[RoboTwin 配置](examples/robotwin.yaml)使用 16×12 网格，每格 20×20 像素。

多条示范放在同一个 `with` 中顺序调用，每张 GPU 只加载一次模型。每次调用使用当前示范的指令和视频上下文。退出 `with` 或调用 `teacher.close()` 会释放模型。

```python
with egogap.EgoGap(config=CONFIG, gpu="0,1") as teacher:
    for episode in [0, 1, 2]:
        frames, instruction, fps = read_episode(episode=episode)
        result = teacher.annotate(
            frames, instruction, fps=fps, output=f"outputs/batch/episode{episode}"
        )
        print(episode, result.frame_indices.shape)
```

## 保存、读取与续跑

指定 `output` 时，程序会创建新目录并保存进度。数组和 PIL 输入会保存无损 `input.npy`，各卡通过内存映射读取。视频路径输入直接使用原文件，续跑时需保留视频及路径。

省略 `output` 时使用临时目录，跳过自动渲染。临时文件的生命周期跟随 `Result`。需要保留时调用 `result.save("outputs/saved")`，再调用 `result.visualize()` 生成报告。长视频建议直接指定 `output`，避免占满临时磁盘。

```python
import egogap

# 直接读取已完成的结果，生成交互报告和 MP4，无需 GPU
result = egogap.Result("outputs/preview/episode0_head_camera")
print(result.visualize())

# 中断或损坏时，复用配置快照并补齐缺失帧
result = egogap.resume("outputs/preview/episode0_head_camera", gpu=0)
```

| 结果字段 | 内容 |
|---|---|
| `result.relevance` | float32 的 [标注帧数, 行数, 列数] 相关度数组，无效格为 NaN |
| `result.valid_mask` | 同形状的布尔掩码，训练时仅使用有效格 |
| `result.probabilities` | 默认保存，末维依次为 No 和 Yes，关闭保存时为 None |
| `result.frame_indices`、`result.timestamps` | 源帧索引和对应的秒数，数组输入的第 i 帧时间为 i / fps |

标签保存在 `labels/` 下，逐格详情见 `frames/000000/cells.jsonl`。用浏览器打开 `visualization/report.html` 查看热力图。同目录还有 `comparison.mp4` 和 `overlay.mp4`。稀疏帧预览等间隔播放，训练时以帧号和时间戳为准。

默认使用[二元评分提示词](egogap/prompts/rubric.txt)。模型回看整段示范，独立判断当前帧每一格是否需要保持清晰。每格得分为归一化的 `P(Yes)`。缺失候选词或二者原始概率之和低于 0.95 时重试一次，仍异常则标为无效。有效率只反映概率和格式校验结果。

在仓库根目录执行 `python -m unittest discover -s tests -v` 可运行 CPU 测试。
