# EgoGap

在自己的 Python 脚本或 notebook 中导入 `egogap`，传入 RGB 示范和任务指令，得到逐帧空间相关度数组。数据集的下载和读取由调用方负责。

离线 Teacher 从示范生成标签。[Student](#student) 学习这些标签，在线用当前 RGB 和指令预测空间相关度。两者都可以[将末端执行器投影标为正例](#末端执行器投影)。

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

| `teacher.model` | 本地权重目录名 |
|---|---|
| `rynn9b`（默认） | `RynnBrain1.1-9B` |
| `qwen8b` | `Qwen3-VL-8B-Instruct` |
| `qwen32b` | `Qwen3-VL-32B-Instruct` |

也可用 `egogap.EgoGap(model="rynn9b")` 或环境变量 `EGOGAP_TEACHER_MODEL=rynn9b`。程序优先从当前工作目录查找表中的权重目录，然后查找当前 Python 环境的 `share/egogap/`。也可以直接传本地路径，如 `egogap.EgoGap(model="/path/to/RynnBrain1.1-9B")`。模型在第一次标注时加载，切换时新建 `EgoGap` 实例并使用新的输出目录。

所有模型共用一个 `teacher.gpu_memory_utilization` 数值，默认 `0.8` 表示每张卡的显存预算为 80%。换模型时预算保持不变。每张 GPU 都要放得下完整模型，多卡按标注帧分工。若大模型在独占的 80 GB 卡上预算不足，可按实际可用显存提高该值。

三个模型使用各自的分词器读取 No、Yes 两个候选词的概率。RynnBrain1.1 自动关闭思考模式，使首个生成词直接参与打分。断点续跑会校验本次使用的视觉预处理配置。模型的分数分布可能不同，共用筛选阈值前建议先抽查标注。

## 配置

[默认配置](egogap/configs/default.yaml)列出常用参数和中文说明。用户 YAML 只写改动字段即可。以 320×240 的普通视频为例，沿用默认 16 列，把行数设为 12 就能得到 20×20 像素的格子。

```yaml
teacher:
  grid:
    rows: 12  # 240 像素高，分成 12 行
```

也可以在 Python 中调整配置。Teacher 和 Student 的模型独立选择，在实例上分别读取 `teacher.config.model` 和 `student.config.model`。

```python
import egogap

cfg = egogap.load_config()
cfg.teacher.grid.rows = 12
cfg.teacher.context.num_frames = 8
cfg.save("my.yaml")  # 只导出常用参数和更改过的高级选项，写入新文件

with egogap.EgoGap(config=cfg, gpu="0,1") as teacher:
    print(teacher.config.grid)
    result = teacher.annotate(
        "demo.mp4",
        "Place the gray bowl on the plate.",
        target_frames=[0, 30, 60],
        output="outputs/demo",
    )
```

- `egogap.load_config("my.yaml")` 在加载模型前校验配置，未知字段会报错。配置优先级由低到高为内置默认值、模型环境变量（`EGOGAP_TEACHER_MODEL` 和 `EGOGAP_STUDENT_MODEL`）、用户 YAML 或字典、显式 Python 参数。相对路径从当前工作目录解析。
- 网格列数、行数要分别整除原图宽、高，每格短边至少 16 像素。默认框宽取格子短边的 10%，取整后限制在 1 到 4 像素。Teacher 默认一次提交一帧的全部格子，16×9 为 144 个，16×12 为 192 个。
- 帧号从 0 开始，需升序且不重复。`target_frames` 覆盖 `teacher.annotation.stride`，例如 `range(10, 20, 4)` 只标注 10、14、18 帧。手选上下文可传 `context_frames=[0, 30, 60]`，仅影响本次调用，自动采样所需的轨迹也可省略。
- 升级时将按模型划分的显存表改成一个数，把手动帧号移到 `annotate()`。输出目录由 `output=` 指定。旧的运行配置不能直接续跑，已完成的标签仍可通过 `egogap.Result` 读取和训练。

<details>
<summary>高级选项和运行快照</summary>

[配置类](egogap/config.py)提供可选的高级设置，按需在同一份 YAML 或配置对象中覆盖。

| 调整目标 | 可选参数 | 默认行为 |
|---|---|---|
| 单条请求和调度预算 | `teacher.max_model_len`、`teacher.max_num_seqs`、`teacher.max_num_batched_tokens` | 单条 16,384 token。RynnBrain 和 Qwen32B 调度上限为 16 条序列、4,096 token，其他模型沿用 vLLM 默认值 |
| 上下文与带框图片的大小 | `teacher.context.max_long_side`、`teacher.grid.max_long_side` | 长边上限分别为 448、640 像素，带框图随后对齐模型视觉步长 |
| 查询框和提交批量 | `teacher.grid.box.width`、`teacher.inference.batch_size` | 随网格自动计算 |
| 概率检查 | `teacher.scoring.min_probability_mass`、`teacher.scoring.max_retries` | No 与 Yes 的原始概率之和至少 0.95，无效格重试一次 |
| 额外文件 | `output.save_rgb`、`output.save_probabilities`、`output.save_raw_logprobs` | 只开启归一化概率数组，保留训练、复查和续跑所需的文件 |
| Student 训练与出图 | `student.train.seed`、`student.train.weight_decay`、`student.sigma` | 随机种子 1222、AdamW 权重衰减 0.01。仅 `soft` 模式使用模糊标准差，默认 4.0，加载权重时沿用保存的值 |

运行目录的 `config.yaml` 保存 Teacher 和导出设置，包含实际模型路径、框宽、查询批量和调度预设。Student 的训练参数和网格保存在 `.pt` 文件中。

</details>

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

三信号采样要求 N ≥ 2。短于 N 帧的示范保留所有帧。运动低于噪声阈值时使用均匀分布。缺少轨迹、帧数不一致或数值无效时，程序会在启动推理前报错。手选上下文时，`context_frames` 会覆盖自动采样方式和帧数。

### RoboTwin

[示例读取器](examples/robotwin.py)在包外读取 HDF5 和指令文件，额外需要 `h5py`，无需安装仿真器。[示例配置](examples/robotwin.yaml)启用三信号 8 帧，使用 16×12 网格，每格 20×20 像素。切到 `uniform` 后，读取器完全跳过机械臂状态。

[独立采样脚本](examples/three_signal_sampler.py)输出可直接传给 `annotate()` 的 `context_frames`。在仓库根目录可以先预览帧号。这两条命令都不加载模型。加上 `--output` 后才会执行标注，此时可以用 `--targets 0 61 153` 指定标注帧。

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
print(result.visualize())       # 按需导出网页报告和视频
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

指定 `output` 时，程序会创建新目录并保存进度。默认关闭自动可视化。要在标注结束后自动生成预览、报告和视频，设置 `visualization.enabled: true`。数组和 PIL 输入会保存无损 `input.npy`，各卡通过内存映射读取。视频路径输入直接使用原文件，续跑时需保留视频及路径。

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
| `result.raw_relevance` | 覆盖前的 Teacher 分数，无效格为 NaN |
| `result.end_effector_cells` | 与相关度同形状的投影命中格，未启用时为 None |
| `result.probabilities` | 原始模型概率，末维依次为 No 和 Yes，关闭保存时为 None |
| `result.frame_indices`、`result.timestamps` | 标注帧的源帧索引和对应的秒数，数组输入的第 i 帧时间为 i / fps |
| `result.context_indices` | Teacher 观看整段示范时实际使用的源帧号 |

运行目录中的 `config.yaml` 保存采样方式，`context/sampling.json` 保存帧号，`context/video.npy` 保存选中的图像。续跑时直接校验并复用这些文件，无需重新提供轨迹。

标签保存在 `labels/` 下，逐格详情见 `frames/000000/cells.jsonl`。用浏览器打开 `visualization/report.html` 查看热力图。同目录还有 `comparison.mp4` 和 `overlay.mp4`。稀疏帧预览等间隔播放，训练时以帧号和时间戳为准。

Teacher 使用固定的[二元评分提示词](egogap/prompts/rubric.txt)，以温度 0 生成一个回答 token。模型回看整段示范，独立判断当前帧每一格是否需要保持清晰。每格原始得分为归一化的 `P(Yes)`。缺失候选词或二者原始概率之和低于 0.95 时重试一次，仍异常则原始分数为 NaN。下游训练使用最终的 `relevance` 和 `valid_mask`。

## 末端执行器投影

Teacher 和 Student 共用顶层 `end_effector` 配置。默认关闭。[RoboTwin 示例配置](examples/robotwin_end_effector.yaml)已开启。夹爪、灵巧手或工具都可以传入与 Ego RGB 对齐的布尔掩码 `end_effector_mask`。将同一帧中所有需要保留的部件取并集。末端执行器完全不可见时传全 False。

```yaml
end_effector:
  preprocessing: dilate
```

| `end_effector.preprocessing` | 末端执行器标签 | 额外保留的区域 |
|---|---|---|
| `none`（默认） | 保持原始分数，无需掩码 | 无 |
| `grid` | 命中格标为 1 | 只保留命中格 |
| `dilate` | 命中格标为 1 | 命中格和周围一圈，最多八个邻格 |

例如，320×240 图像分成 16 列、12 行，每格 20×20 像素。投影覆盖一个像素就命中该格。若只命中一个内部格，`grid` 保留这 20×20 像素，`dilate` 保留 60×60 像素。两者都只把一个格子标为 1。可选的 `margin_px` 在映射到网格之前扩展像素掩码，默认 0。

**任务区域单独处理**。Teacher 对原始高分格使用 `dilate`。Student 由 `student.preprocessing` 控制。例如，设任务为 `dilate`、末端为 `grid`，原始分数 ≥ 0.5 的任务格扩一圈，再与命中格取并集。任务本身保留的区域不会被缩小。设任务为 `soft` 时，显式选择的末端格仍保持清晰。旧配置 `enabled: true` 等价于 `preprocessing: inherit`，继续让投影格跟随任务预处理。

**训练标签**。给 `teacher.annotate(..., end_effector_mask=mask)` 传整段 `[T,H,W]` 掩码。命中格的 `result.relevance` 为 1，`valid_mask` 为 True，即使模型原始回答无效也参与训练。`student.fit(result)` 直接读取这些标签。运行目录保存所选帧掩码，`labels/` 另存 `raw_relevance.npy` 和 `end_effector_cells.npy`。调用 `result.render_rgb()` 使用已保存的设置，传 `config=` 可以切换出图模式。

Student 单帧使用 `[H,W]`，批量使用 `[B,H,W]`，支持 NumPy 和 Torch 布尔掩码。启用后缺少同步掩码或尺寸不匹配会报错。关闭时忽略掩码。

### 复用已有标签或权重

在 thunderzhang 的 EgoGap 根目录运行。clean50 的 50 条投影在 `outputs/end_effector_projection/clean50/`，按源帧号与 HDF5 对齐。

```python
import egogap
import numpy as np
from examples.robotwin_end_effector import MASKS, TEACHER, load_mask

cfg = egogap.load_config("examples/robotwin_end_effector.yaml")
run = TEACHER / "episode1/head_camera"
mask = load_mask(MASKS / "episode1.npz")  # [T,H,W]，合并左右夹爪
result = egogap.Result(run)
teacher_scores = egogap.apply_end_effector(
    result.raw_relevance, mask[result.frame_indices], cfg.end_effector
)
teacher_rgb = result.render_rgb(config=cfg, end_effector_mask=mask)
rgb = np.load(run / "input.npy", mmap_mode="r")
with egogap.Student(config=cfg, checkpoint="outputs/robotwin_pi05_elevation_clean50/checkpoints/student.pt") as student:
    pred = student.predict(rgb[150], end_effector_mask=mask[150])
    student_scores, student_rgb = pred.relevance, pred.rgb
```

复用旧结果时，`render_rgb` 按 `result.frame_indices` 取帧，返回 `uint8 [N,H,W,3]`，原文件保持不变。需要用这些标签训练时，可在内存中设置 `result.relevance = teacher_scores` 和 `result.valid_mask = np.isfinite(teacher_scores)`，再把这个 `result` 传给 `student.fit`。

`python -m examples.student --config examples/robotwin_end_effector.yaml --device cpu predict` 在读取标准 clean50 头相机的 `input.npy` 时会匹配对应的投影。其他路径传 `--end-effector-mask` 指定布尔 `.npy` 或对应的 clean50 `.npz`。`examples.robotwin_sampling` 开启此选项并传 `--output` 时会额外导出 `processed_rgb.npy`。

### 仿真与离线投影

在线 RoboTwin 优先用头相机**同一次曝光**的分割 ID。重置场景后按名称重新获取左右掌部和夹指的 ID，排除腕相机与其余臂段。低机位用 `View.capture()` 返回的 `actors`，避免恢复支架后重新曝光。

```python
from examples.robotwin_end_effector import end_effector_ids, visible_mask

ids = end_effector_ids(sim.robot)  # 每次 reset 后
actors = head.get_picture("Segmentation")[..., 1]  # 与 head_rgb 对应
mask = visible_mask(actors, ids)
pred = student.predict(head_rgb, instruction, end_effector_mask=mask)
```

这里的默认连杆名适用于 ALOHA-AgileX。灵巧手可传自定义 `link_names`，也可以把任意数量的掌部和指节 ID 直接传给 `visible_mask`。只处理头相机，训练和评测保持一致。

若策略直接使用 EVP 的原始分数，保留任务分数和末端命中格两个输入，避免把 `grid` 也扩张一圈。下例使用同一设备上的 Torch 批量张量。

```python
from egogap.student.evp import preprocess

ee = cfg.end_effector
cells = None
if ee.enabled:
    cells = egogap.end_effector_cells(mask, scores.shape[-2:], margin_px=ee.margin_px)
processed_rgb, relevance = preprocess(
    rgb, scores, preprocessing=cfg.student.preprocessing, sigma=cfg.student.sigma,
    end_effector_cells=cells, end_effector_preprocessing=ee.preprocessing,
)
```

原版 clean50 HDF5 没有逐像素分割。`examples.robotwin_project` 用头相机内外参、末端位姿和 ALOHA-AgileX 的三维网格投影。`projected` 使用指令开度，`load_mask` 默认读取覆盖夹指全行程的 `envelope`，抓住物体时可减少漏保，可能额外保留周围背景和遮挡物。`tcp_camera` 是相机坐标系的抓取中心（米），`tcp_uv` 是像素坐标。第二维依次为左、右。抓取中心出画时，夹指仍可能可见。

重新生成时另需 `h5py`、`scipy`、`numba` 和 `opencv-python-headless`。下例在新目录中验证单条示范。省略 `--episodes` 处理全部 50 条。

```bash
python -m examples.robotwin_project \
  --assets outputs/robotwin_pi05_elevation_clean50/sim/assets/embodiments/aloha-agilex \
  --episodes 1 --output outputs/projection_check
```

## Student

### 从 Teacher 结果训练

在仓库根目录运行。[示例配置](examples/student.yaml)使用 `student.model: evp`，与 Teacher 的 `teacher.model` 独立。训练需要本地的 ResNet18 ImageNet-1K V1 权重和含 `model.safetensors` 的 CLIP ViT-B/32 目录。默认使用 `cache/student/resnet18-f37072fd.pth` 和 `cache/student/clip-vit-base-patch32/`，也可以在 YAML 中设置 `student.evp.backbone` 和 `student.evp.clip_dir`。权重不随源码分发。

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

EVP 默认使用 **Dilated Black**（`student.preprocessing: dilate`）。选中得分 ≥ 0.5 的任务格，向八个方向扩张一格，再用最近邻插值放大到原图尺寸。选区内保留原始 RGB，其余像素置黑。`grid` 跳过任务格扩张，`none` 返回完整原图并继续预测相关度。`pred.relevance` 返回扩张前的分数，启用末端执行器投影时已经包含命中格的 `1.0`。

策略训练和测试应使用相同的预处理配置。在 RoboTwin 中只对头部相机调用 `student.predict()`，腕部图像保持原样。加载旧权重时也使用当前配置。要复现旧版高斯模糊效果，可设置 `student.preprocessing: soft`，无需重新训练 Student。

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

当前实现 [EVP](egogap/student/evp.py) 冻结 ResNet18 的前三组残差层和 CLIP 文本编码器。训练会更新 113,089 个掩码头参数。FiLM 用指令调制多尺度视觉特征，生成逐格相关度。预处理方式只影响输出的 RGB。

新模型在 [registry.py](egogap/student/registry.py) 的 `MODELS` 注册惰性加载函数，配置中将 `student.model` 改成注册名即可。模型模块实现 `build(settings, grid, pretrained=...)` 和 `encode_prompts(prompts, settings)`。网络的 `features(rgb)` 只做可缓存的冻结计算，`head(features, text)` 输出逐格分数，`forward(rgb, text)` 返回处理后的图像和分数。需要训练视觉主干时可让 `features` 直接返回 RGB，将主干放进可训练部分。加载时会校验权重与模型名是否一致。

在仓库根目录执行 `python -m unittest discover -s tests -v` 可运行 CPU 测试。安装 Student 依赖后会同时验证训练和推理。
