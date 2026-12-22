# EgoGap

在自己的 Python 脚本或 notebook 中导入 `egogap`，传入 RGB 示范和任务指令，得到逐帧空间相关度数组。数据集的下载和读取由调用方负责。

离线 Teacher 从示范生成标签。[Student](#student) 学习这些标签，在线只看当前 RGB 和指令，输出空间相关度和处理后的 RGB。

```python
import egogap

with egogap.EgoGap(gpu=0) as teacher:
    result = teacher.annotate(rgb_frames, "Stack the blocks.", fps=30)

print(result.relevance.shape)   # (标注帧数, 网格行数, 网格列数)
print(result.valid_mask.mean())
```

`rgb_frames` 可以是 `uint8` 格式的 `[T, H, W, 3]` RGB 数组，也可以是同尺寸的 PIL 图像列表。此例使用默认 16×9 网格，适用于 1280×720 等分辨率。输入视频路径时省略 `fps`，直接使用视频时间戳。

## 安装

在仓库根目录选择一种安装方式。使用 Linux 和 Python 3.12。GPU 标注还需要 NVIDIA GPU 和所选模型的本地权重。

```bash
# 读取结果、生成报告或运行 CPU 测试
python -m pip install -e .

# 训练或使用 Student，支持 CPU 或单张 GPU
python -m pip install -e '.[student]'

# 离线 Teacher 需要 vLLM。两者一起使用可安装 '.[vllm,student]'
python -m pip install -e '.[vllm]'
```

## 选择 Teacher 和 Student

默认 Teacher 为 RynnBrain1.1-9B。在 YAML 里改 `teacher.model` 即可切换模型。采样、网格、评分和输出格式保持一致。

```yaml
teacher:
  model: rynn9b

student:
  model: evp
```

| `teacher.model` | 本地权重目录名 | RoboTwin 示例的单卡显存比例 |
|---|---|---:|
| `qwen8b` | `Qwen3-VL-8B-Instruct` | 0.36 |
| `qwen32b` | `Qwen3-VL-32B-Instruct` | 0.94 |
| `rynn9b`（默认） | `RynnBrain1.1-9B` | 0.8 |

也可用 `egogap.EgoGap(model="rynn9b")` 或环境变量 `EGOGAP_TEACHER_MODEL=rynn9b`。程序优先从当前工作目录查找表中的权重目录，然后查找当前 Python 环境的 `share/egogap/`。也可以直接传本地路径，如 `egogap.EgoGap(model="/path/to/RynnBrain1.1-9B")`。模型在第一次标注时加载，切换时新建 `EgoGap` 实例并使用新的输出目录。

[RoboTwin 示例](examples/robotwin.yaml)的预算针对 80 GB A800。每张卡需要装下完整模型，多卡按标注帧分工。通用配置和示例都可按模型设置 `teacher.gpu_memory_utilization`，也可沿用单个数值覆盖所有模型。自定义目录名无法匹配表中名称时，默认使用 0.88。实际比例可查看 `cfg.teacher.memory_fraction`，也保存在运行目录的 `config.yaml`。

三个模型使用各自的分词器读取 No、Yes 两个候选词的概率。RynnBrain1.1 自动关闭思考模式，使首个生成词直接参与打分。断点续跑会校验本次使用的视觉预处理配置。模型的分数分布可能不同，共用筛选阈值前建议先抽查标注。

## 配置

`teacher` 管理模型、显存和调度，以及 `context`、`annotation`、`grid`、`inference`、`scoring` 五项标注设置。`student` 管理在线网络、权重和训练参数。`visualization`、`output`、`logging` 保留在顶层。

`cfg.teacher.model` 和 `cfg.student.model` 可独立修改。实例只暴露自身的设置，分别用 `teacher.config.model` 和 `student.config.model` 读取。旧配置无法直接续跑，已生成的标签仍可用于训练。

[内置默认配置](egogap/configs/default.yaml)可直接使用。要调整参数，可以在 Python 中修改配置对象，也可以传入字典或只包含改动字段的 YAML 文件。

```python
import egogap

cfg = egogap.load_config()
cfg.teacher.model = "rynn9b"
cfg.student.model = "evp"
cfg.teacher.grid.cols = 16
cfg.teacher.grid.rows = 12
cfg.teacher.grid.box.width = 2
cfg.teacher.context.num_frames = 16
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

- `egogap.load_config("my.yaml")` 可以在加载模型前校验参数。`EgoGap(config="my.yaml")` 和 `EgoGap(config={"teacher": {"grid": {"rows": 12}}})` 都支持局部覆盖。
- 配置优先级从低到高依次是内置默认值、环境变量（`EGOGAP_TEACHER_MODEL` 和 `EGOGAP_STUDENT_MODEL`）、用户配置、显式 Python 参数。相对路径从当前工作目录解析。标注目录的 `config.yaml` 只保存 Teacher 及通用设置，`teacher.model` 固定为实际使用的权重目录。
- 网格列数和行数需分别整除输入宽高，单格短边默认至少 16 像素。查询框颜色会同步到提示词和报告。
- 标注帧号从 0 开始，需升序且不重复。省略 `target_frames` 时按配置中的标注范围处理，默认全部帧。标注范围不影响上下文采样，默认从全段均匀选取 16 帧。

## Teacher 的上下文采样

在 YAML 的 `teacher.context` 中选择采样方法和整段示范的上下文帧数。切换采样只需改 `sampling`。`target_frames` 单独决定哪些帧需要标注。

```yaml
teacher:
  context:
    sampling: three_signal  # uniform 或 three_signal
    num_frames: 8
```

| 方法 | 所需输入 | 选择规则 |
|---|---|---|
| `uniform` | 视频或 RGB 帧 | 全段等间距采样。通用默认配置使用 16 帧 |
| `three_signal` | 视频或 RGB 帧，加上当前示范的轨迹 | 固定首尾帧，融合平移、旋转和手部构型变化，选出中间的 N−2 帧 |

三信号采样要求 N ≥ 2。短于 N 帧的示范保留所有帧。运动低于噪声阈值时使用均匀分布。缺少轨迹、帧数不一致或数值无效时，程序会在启动推理前报错。原有的 `manual` 和 `teacher.context.frame_indices` 仍可用于指定已知帧号，使用三信号时请保持 `frame_indices: null`。

### RoboTwin

[示例读取器](examples/robotwin.py)在包外读取 HDF5 和指令文件，额外需要 `h5py`，无需安装仿真器。[示例配置](examples/robotwin.yaml)启用三信号 8 帧，使用 16×12 网格，每格 20×20 像素。切到 `uniform` 后，读取器完全跳过机械臂状态。

在仓库根目录可以先预览帧号。这两条命令都不加载模型。加上 `--output` 后才会执行标注，此时可以用 `--targets 0 61 153` 指定标注帧。

```bash
python -m examples.robotwin_sampling --episode 0
python -m examples.robotwin_sampling --episode 0 --sampling uniform -n 8
```

```python
import egogap
from examples.robotwin import CONFIG, episode_inputs

with egogap.EgoGap(config=CONFIG, gpu=0) as teacher:
    result = teacher.annotate(
        **episode_inputs(teacher.config.context, episode=0),
        target_frames=[0, 61, 153],
        output="outputs/preview/episode0_head_camera",
    )

print(result.context_indices)   # [0, 13, 24, 47, 62, 95, 124, 153]
print(result.relevance.shape)   # (3, 12, 16)
print(result.path / "visualization/report.html")
```

默认数据根目录为 `data/robotwin/place_container_plate/aloha-agilex_clean_50`，可以通过 `episode_inputs(..., root=...)` 修改。实际帧来自 HDF5，读取器会区分旧版反转通道的 JPEG 和带 XPL-RGB1 标记的标准 RGB JPEG。

| 输入 | 来源 |
|---|---|
| `episode=0, camera="head_camera"` | `data/episode0.hdf5` 的 `observation/head_camera/rgb` |
| `sampling: three_signal` | 同一 HDF5 的 `endpose/{left,right}_endpose` 和 `endpose/{left,right}_gripper` |
| `index=7` | `instructions/episode0.json` 的 `seen[7]` |
| `fps=None` | 从 `video/episode0.mp4` 读取播放帧率。缺少预览视频时可传 `fps=30` |

多条示范放在同一个 `with` 中顺序调用，每张 GPU 只加载一次模型。每次调用都从本条示范选帧。退出 `with` 或调用 `teacher.close()` 会释放模型。

```python
with egogap.EgoGap(config=CONFIG, gpu="0,1") as teacher:
    for episode in [0, 1, 2]:
        result = teacher.annotate(
            **episode_inputs(teacher.config.context, episode=episode),
            output=f"outputs/batch/episode{episode}",
        )
        print(episode, result.context_indices, result.frame_indices.shape)
```

### 其他数据集

每次调用 `annotate()` 时传入本条示范的 `trajectory`，按臂名组织成 `{臂名: (pose, hand)}`。单臂只传一组。轨迹由 CPU 用于选帧，模型只接收选定的上下文图像和原有的查询输入。均匀采样时可省略轨迹。

- `pose` 形状为 `[T, 7]`，依次为 TCP 或手腕的 xyz 坐标（米）和四元数，整条轨迹保持一致的分量顺序。
- `hand` 为夹爪开度 `[T]` 或灵巧手关节构型 `[T, D]`。按每个通道的物理范围标定到 `[0, 1]`。
- T 是整段示范的源帧数。数据读取器需将各臂状态逐帧对齐到 RGB。若传感器频率不同，请先按时间戳同步。库校验帧数和数值，不会自动推断时钟偏移。

```python
import egogap

cfg = egogap.load_config({"teacher": {"context": {"sampling": "three_signal", "num_frames": 8}}})
arms = {"left": (left_pose, left_hand), "right": (right_pose, right_hand)}
ids = egogap.sample_context(cfg.teacher.context, len(rgb_frames), fps=30, trajectory=arms)
with egogap.EgoGap(config=cfg) as teacher:
    result = teacher.annotate(rgb_frames, instruction, fps=30, trajectory=arms)
    assert result.context_indices == ids
```

[采样实现](egogap/sampling.py)先计算逐帧平移距离、四元数相对转角、夹爪开度差或多指关节差的均方根，再用 PELT 检测运动状态变化点。三路运动强度与变化点增益分别归一化后相加。动态规划固定首尾帧，最小化各帧到最近选中帧的加权时间距离。双臂分别计算运动幅度，方向相反的手部动作也能保留。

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
| `result.frame_indices`、`result.timestamps` | 标注帧的源帧索引和对应的秒数，数组输入的第 i 帧时间为 i / fps |
| `result.context_indices` | Teacher 观看整段示范时实际使用的源帧号 |

运行目录中的 `config.yaml` 保存采样方式，`context/sampling.json` 保存帧号，`context/video.npy` 保存选中的图像。续跑时直接校验并复用这些文件，无需重新提供轨迹。

标签保存在 `labels/` 下，逐格详情见 `frames/000000/cells.jsonl`。用浏览器打开 `visualization/report.html` 查看热力图。同目录还有 `comparison.mp4` 和 `overlay.mp4`。稀疏帧预览等间隔播放，训练时以帧号和时间戳为准。

默认使用[二元评分提示词](egogap/prompts/rubric.txt)。模型回看整段示范，独立判断当前帧每一格是否需要保持清晰。每格得分为归一化的 `P(Yes)`。缺失候选词或二者原始概率之和低于 0.95 时重试一次，仍异常则标为无效。有效率只反映概率和格式校验结果。

## Student

### 从 Teacher 结果训练

在仓库根目录运行。[示例配置](examples/student.yaml)使用 `student.model: evp`，与 Teacher 的 `teacher.model` 独立。训练需要本地的 ResNet18 ImageNet-1K V1 权重和含 `model.safetensors` 的 CLIP ViT-B/32 目录。默认从 `cache/student/` 读取，也可以在 YAML 中设置 `student.evp.backbone` 和 `student.evp.clip_dir`。权重不随源码分发。

```python
import egogap

# result 是 teacher.annotate(...) 的返回值，也可以换成标注完成的目录。
with egogap.Student(config="examples/student.yaml") as student:
    metrics = student.fit(result, output="outputs/student.pt")
    print(metrics["selected_epoch"], metrics["history"][-1])
    pred = student.predict(rgb_frames[0], "Stack the blocks.")
    print(pred.relevance.shape, pred.rgb.shape)
```

多条示范可传 `student.fit(train_runs, validation=dev_runs, output="outputs/best.pt")`。两个列表分别放独立的训练和验证示范。训练会按源帧号从 `input.npy` 或原视频取图，使用各条示范自己的指令。所有示范需使用相同的网格。损失为有效格上的均方误差，全无效帧跳过。有验证集时保存验证 MSE 最低的一轮，否则保留最后一轮。训练会将冻结层的特征缓存在主机内存中，开启水平翻转增强会额外缓存一份训练特征。

输出为新的 `.pt` 文件，包含模型名、网格、模糊参数、网络权重、已编码的指令和训练记录。也可以省略 `output`，稍后调用 `student.save(path)`。从已有权重再次调用 `fit()` 会重新初始化优化器和学习率调度器。Teacher 的断点续跑不受 Student 配置影响。

### 单帧和批量推理

```python
import egogap

with egogap.Student(checkpoint="outputs/student.pt", device="cpu") as student:
    pred = student.predict(rgb_frames, "Stack the blocks.", batch_size=8)
    masks = pred.relevance     # float32 [B, rows, cols]，每格独立取值 0 到 1
    processed = pred.rgb       # uint8 [B, H, W, 3]，与原图同尺寸
```

单张 PIL 图像或 `uint8 [H,W,3]` 数组返回单张 RGB 和二维掩码。策略可直接传 `[0,1]` 浮点 Torch 张量，形状为 `[3,H,W]` 或 `[B,3,H,W]`，输出也为 Student 设备上的张量。一个批次共用一条指令。只有一条缓存指令时可省略指令，遇到新指令才加载 CLIP。加载已有权重无需单独的 ResNet18 文件，也无需启动 Teacher。

### RoboTwin 命令行示例

在 `thunderzhang` 的仓库根目录可用现有环境 `cache/qwen3vl_vllm/env/bin/python`。以下示例先用已恢复的历史权重预测第 61 帧，再以两条已完成的示范演示训练和验证。输出路径需为新路径。

```bash
RUN=outputs/robotwin/place_container_plate/aloha-agilex_clean_50
python -m examples.student --device cpu predict "$RUN/episode0/head_camera/input.npy" \
    --frame 61 --checkpoint cache/student/evp.pt --output outputs/student_preview
python -m examples.student --config examples/student.yaml train "$RUN/episode0/head_camera" \
    --validation "$RUN/episode1/head_camera" --output outputs/student_demo.pt
```

预测示例将 `rgb.png` 和 `relevance.npy` 写入输出目录。历史 `evp.pt` 用 Qwen3-VL 教师的稀疏标签训练，使用的指令是 “Pick up the container and place it on the plate.”。

### 更换 Student 网络

当前实现 [EVP](egogap/student/evp.py) 冻结 ResNet18 的前三组残差层和 CLIP 文本编码器。训练会更新 113,089 个掩码头参数。FiLM 用指令调制多尺度视觉特征，生成软掩码。高分区域保留清晰细节，低分区域更多采用高斯模糊图。

新模型在 [registry.py](egogap/student/registry.py) 的 `MODELS` 注册惰性加载函数，配置中将 `student.model` 改成注册名即可。模型模块实现 `build(settings, grid, pretrained=...)` 和 `encode_prompts(prompts, settings)`。网络的 `features(rgb)` 只做可缓存的冻结计算，`head(features, text)` 输出逐格分数，`forward(rgb, text)` 返回处理后的图像和分数。需要训练视觉主干时可让 `features` 直接返回 RGB，将主干放进可训练部分。加载时会校验权重与模型名是否一致。

在仓库根目录执行 `python -m unittest discover -s tests -v` 可运行 CPU 测试。安装 Student 依赖后会同时验证训练和推理。
