# Plan B 离线 Teacher 实现与交接文档（Agent Handoff）

> **更新时间**：2026-12-19  
> **开发机**：`thunderzhang` (`8.147.67.185:1013`, 4× NVIDIA A800-SXM4-80GB, CUDA 13.0)  
> **仓库路径**：`/mnt/cpfs/zbl-cpfs-new/USERS/thunderzhang/EgoGap`  
> **代码目录**：`experiments/qwen3vl_planb/`  
> **输出目录**：`outputs/qwen3vl_planb/`（已被 `.gitignore` 忽略，留存本地）

---

## 1. 当前定位与核心结论

Plan B 使用 **Qwen3-VL-8B-Instruct + vLLM Automatic Prefix Caching (APC)** 实现离线全视频后验视觉相关度 Teacher，为后续在线轻量视觉预处理器 **EVP** 生成逐帧空间软标签 `relevance.npy`（连续值 ∈ `[0, 1]`）与 `valid_mask.npy`。

相比 Plan A（`Valen-Decision-1.5-4B` 多题组问），Plan B 已验证解决两大核心痛点：
1. **彻底消除组题顺序偏置**：单格独立请求，格与格互不可见，零双向注意力串扰。
2. **视频前缀只算一次锁死 KV Cache**：利用 Qwen3-VL 严格因果注意力与 vLLM `enable_prefix_caching=True`，将 `[System + Task + Sampled Video + 5-Level Rubric]` 固化为只读前缀 `P`，跨帧跨格复用（16 帧命中率 **71.7%–71.9%**，42 帧命中率 **86.3%–86.4%**）。

---

## 2. 环境、模型与文件清单

### 2.1 运行环境（隔离，零侵入现有 `valen15` / `lerobot`）
- **Python 路径**：`cache/qwen3vl_vllm/env/bin/python`
- **关键依赖版本**：`vllm==0.35.0`, `torch==2.14.0`, `transformers==5.25.1`, `qwen-vl-utils==0.0.14`, `av==19.1.0`
- **本地模型权重**：`/mnt/cpfs/zbl-cpfs-new/Models/Qwen3-VL-8B-Instruct`
- **测试源视频**：`data/rm003_fix_ex/.../faceImg.mp4`（420 帧, 20 FPS, `1280×720`；路径与 sha256 见 `outputs/valen15_grid/inputs.json`）

### 2.2 代码目录结构（`experiments/qwen3vl_planb/`）
| 文件 | 职责 |
| :--- | :--- |
| `grid_config.py` | **参数化原生分辨率网格配置模块（`GridConfig`）**。零补边、零变形；硬校验 `image_width % grid_cols == 0`、`image_height % grid_rows == 0` 与 `min_cell_px`；自动按 28px stride 计算 VLM 输入尺寸（如 `1280×720` → `644×364`）。 |
| `configs/grid_16x9_native.json` | 默认推荐配置：`1280×720` 切 `16×9`（单格 `80×80px`，144 格，零补边）。 |
| `configs/grid_32x8_native.json` | 宽细配置：`1280×720` 切 `32×8`（单格 `40×90px`，256 格，零补边）。 |
| `configs/grid_32x18_native.json` | 高密配置：`1280×720` 切 `32×18`（单格 `40×40px`，576 格，零补边）。 |
| `design.py` | 共享模型路径、任务文本 `TASK`、五档评分标准 `RUBRIC`（A=0.0 ~ E=1.0）、单格红框引导语与对比用的固定网格渲染。 |
| `run_planb.py` | **主推理脚本**。加载 `GridConfig` → 整条视频只解码 1 次（默认 `--nframes 16` 等间隔抽帧，长边缩至 `448px`）→ 启动 vLLM APC → Warmup 锁前缀 → 逐帧 160/144 格批量并发推理 → 读首 Token `{A..E}` logprobs 算期望得分 → 写出 `relevance.npy`, `valid_mask.npy`, `cells.jsonl`, `summary.json`, `grid_config.json`。 |
| `compare.py` | 将 Plan B 多模式输出与 Plan A（`outputs/valen15_grid/full/requests.jsonl`）对齐计算 Spearman、MAE、Top-16 重合度、关键地标分值并绘制热力图。 |
| `visualize_grid.py` | 生成单格红框真实 VLM 输入图与网格参考图（注意：当前版本若引用已删旧配置需同步更新为纯 native 配置，见第 6 节已知待办）。 |
| `launch_all.sh` | 4 卡 A800 并行跑 `redbox` / `fixed_grid` / `image_only` / `sep_nf42` 的启动脚本（旧 CLI 参数 `--image-side` 需同步为 `--grid-config`，见第 6 节）。 |

---

## 3. 核心实现机制与参数约定

### 3.1 因果前缀与单格独立打分
每条请求结构严格固定：
1. **固定前缀 `P`（只算一次，KV Cache 跨帧跨格复用）**：
   `[System: 只输出 A/B/C/D/E 单字母] + [Task] + [Sampled Video (默认等间隔 16 帧, 长边 448px)] + [5-Level Rubric]`
2. **可变后缀（每格独立请求，无历史串扰）**：
   `[Red-Box Guide] + [当前高清帧 + 唯一一个 4px 宽透明细红框, 等比缩至 644×364] + [固定提问]`
3. **一步读分（`temperature=0.0, max_tokens=1, logprobs=20`）**：
   - Qwen3-VL 对应单字母 Token ID：`A=32, B=33, C=34, D=35, E=36`。
   - **仅在单格 5 档内做 Softmax**（严禁跨格 Softmax，保证瓶盖、静态瓶身参照、未来空桌面落点可同时拿高分）：
     $$p = \mathrm{softmax}(z_A, z_B, z_C, z_D, z_E), \qquad S(r,c) = \frac{\sum_{k=0}^{4} k \cdot p_k}{4} \in [0,1]$$
   - 同步记录 `abcde_mass`（5 字母原始概率和）作为格式自检指标。

### 3.2 `GridConfig` 参数清单（以 `configs/grid_16x9_native.json` 为例）
```json
{
  "image_width": 1280,
  "image_height": 720,
  "grid_cols": 16,
  "grid_rows": 9,
  "max_long_side": 640,
  "box_color": [255, 32, 32],
  "box_width": 4,
  "min_cell_px": 16
}
```
- **已移除的设计**：不再使用 `pad_to_square` 补灰边，不再强求单格正方形（已移除 `max_cell_aspect` 与 `max_cells_warn`）。
- **硬性校验**：`image_width % grid_cols == 0` 且 `image_height % grid_rows == 0`，且单格最小边 `≥ min_cell_px`。

---

## 4. 已有实测基线数据（2026-12-19, 单卡 A800 80GB）

> 注：下表数据跑于重构 `GridConfig` 之前（旧 `16×16` 补灰边 160 有效格、`640×640` 输入）；重构为原生无补边 `16×9`（144 格、`644×364` 输入）后，单帧格数减少 10% 且单图视觉 token 减少 ~43%，预计速度会进一步快于下表。

| 实验目录 (`outputs/qwen3vl_planb/`) | 模式 | 视频前缀 | 推理耗时 / 帧 | 吞吐 (格/s) | 前缀命中率 | `{A..E}` 质量 | 外推 50 关键帧 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `redbox_nf16_im640` | 单格红框 | 16 帧 | **6.68 s** | **23.96** | **71.7%–71.9%** | **1.0000** | **5.57 min** |
| `redbox_sep_nf42_im640` (241/246 帧) | 单格红框 | 42 帧 (2FPS) | **6.66 s** | **24.03** | **86.3%–86.4%** | **1.0000** | **5.55 min** |
| `fixed_grid_nf16_im640` | 固定网格改坐标 | 16 帧 | 0.79 s | 202.68 | 96.8%–96.9% | 1.0000 | 0.66 min |
| `image_only_im640` | 无视频单格红框 | 0 帧 | 6.19 s | 25.83 | 36.3% | 1.0000 | 5.16 min |

**关键质量结论**（对比图见 `outputs/qwen3vl_planb/comparison_v1/heatmap_compare.png`）：
1. **`redbox` vs `image_only`（全片后验证据有效）**：第 48 帧未来实际落点空桌面 (`r08c09`) 从 `0.1685` → **`0.6139`**；第 144 帧遮挡手物交互区 (`r08c06`) 从 `0.5316` → **`0.8453`**；第 282 帧静态瓶身参照 (`r08c06`) 从 `0.5314` → **`0.9947`**。
2. **`redbox` vs `fixed_grid`**：`fixed_grid` 虽快 8 倍但 Qwen3-VL-8B 数 16×16 坐标存在全图高分漂移（均分 `0.80–0.84`），**正式标注必须用 `redbox` 单格红框**。
3. **吞吐与视频帧数**：vLLM APC 生效后，16 帧到 42 帧几乎零额外耗时；瓶颈在于当前帧单格红框图的 ViT 编码与 CPU 画图（`prep_s ≈ 2.8s/帧`，尚未做异步流水线）。

---

## 5. 常用运行命令（可直接复用）

```bash
cd /mnt/cpfs/zbl-cpfs-new/USERS/thunderzhang/EgoGap
PY=cache/qwen3vl_vllm/env/bin/python

# 1) 默认原生 16x9 无补边 + 默认等间隔 16 帧视频前缀（推荐首选）
CUDA_VISIBLE_DEVICES=0 VLLM_WORKER_MULTIPROC_METHOD=spawn $PY experiments/qwen3vl_planb/run_planb.py \
  --grid-config experiments/qwen3vl_planb/configs/grid_16x9_native.json \
  --mode redbox --frames 48 144 282 --nframes 16 --batch-size 144

# 2) 切换 32x8 配置（直接换 config 或命令行覆盖 --grid-cols / --grid-rows）
CUDA_VISIBLE_DEVICES=0 VLLM_WORKER_MULTIPROC_METHOD=spawn $PY experiments/qwen3vl_planb/run_planb.py \
  --grid-config experiments/qwen3vl_planb/configs/grid_32x8_native.json \
  --mode redbox --frames 48 144 282 --nframes 16 --batch-size 160
```

---

## 6. 已知待办与给后续 Agent 的优先任务（Next Steps）

1. **立刻收尾的 2 处小同步**：
   - `visualize_grid.py` 与 `launch_all.sh` 是在删掉 `grid_16x16_padded_legacy.json` 和 `--image-side` 之前写的，后续 Agent 若要重跑这两个辅助脚本，请先将它们同步到新的 `--grid-config` API。
   - `compare.py` 目前硬编码了 `3:13` 的旧 16×16 裁剪行，若要对比新原生 `16×9` / `32×8` 输出，需改为直接读取 `grid_config.json` 中的 `(grid_rows, grid_cols)`。
2. **用新原生无补边配置重跑一轮三帧基准**：
   - 用 `grid_16x9_native.json`（144 格）与 `grid_32x8_native.json`（256 格）各跑一轮第 48 / 144 / 282 帧，实测去掉灰边后单帧耗时与第 144 帧边缘格（旧 `r07c16` 误报）是否明显改善。
3. **工程提速（隐藏 CPU `prep_s`）**：
   - 目前每帧 CPU 渲染 144/160 张红框图约占 `2.8 s`，可用 `ThreadPoolExecutor` / 生产者-消费者队列在 GPU 跑第 `t` 帧时预渲染第 `t+1` 帧，零成本把端到端单帧耗时压回纯 GPU 时间。
4. **对接多条示范与稀疏关键帧策略**：
   - 将 `run_planb.py` 泛化为接收任意 `video_path + task_instruction + keyframe_indices`（而非只读 `outputs/valen15_grid/inputs.json`），支持 **50 关键帧/条** 批量打标并按多卡分片并行。
5. **尽早打通下游科学验证网关（重要，见本地 `ARIS_IROS2027_Review_20261219.md`）**：
   - 在大规模标注前，优先完成：① 人工理想掩码探针（验证弱纹理空桌面在 $I_{\text{proc}} = M_\theta \odot I + (1-M_\theta)\odot\mathrm{Blur}(I)$ 下能否向 $\pi_{0.5}$ 有效传递梯度与改变动作）；② 20 对“同开头、异落点”分叉示范验证全片 Teacher 的落点换向率。
