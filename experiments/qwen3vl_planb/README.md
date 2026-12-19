# Plan B Offline Teacher: Qwen3-VL-8B-Instruct + vLLM Automatic Prefix Caching

2026-12-19 在 `thunderzhang` 单卡 A800 80GB 上实现并验证离线 Teacher Plan B：
- **核心机制**：利用 Qwen3-VL 严格因果注意力与 vLLM 自动前缀缓存（`enable_prefix_caching=True`），将 `[System + Task + Sampled Video + 5-Level Rubric]` 固化为只读前缀 `P`，再对每个有效格发出独立请求（`max_tokens=1, logprobs=20`），仅在单格 `{A,B,C,D,E}` 五档内做 Softmax 计算期望相关度 $S \in [0,1]$，彻底消除 Plan A（Valen 1.5 多题组问）的顺序偏置。
- **支持三种对照模式**：
  - `redbox`：16×16 补边画布上仅绘制单个透明细红框（默认首选）。
  - `fixed_grid`：每帧单张固定编号网格图 + 题末改坐标文字（测试同帧当前图 KV 复用吞吐上界）。
  - `image_only`：去掉视频前缀的单格红框对照（验证全片后验信息的区分度）。

## 2026-12-19 A800 80GB 实测汇总（第 48 / 144 / 282 帧 480 有效格 + 第 241 / 246 分离帧）

| 模式 | 视频前缀 | 推理耗时 / 帧 (160格) | 吞吐 (格/秒) | 前缀缓存命中率 | `{A..E}` 总概率质量 | 外推 50 关键帧 / 条 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `redbox_nf16_im640` | 16 帧 | 6.68 s | 23.96 | 71.7% – 71.9% | 1.0000 | 5.57 min |
| `redbox_sep_nf42_im640` (241/246 帧) | 42 帧 (2FPS) | 6.66 s | 24.03 | 86.3% – 86.4% | 1.0000 | 5.55 min |
| `fixed_grid_nf16_im640` | 16 帧 | 0.79 s | 202.68 | 96.8% – 96.9% | 1.0000 | 0.66 min |
| `image_only_im640` | 0 帧 | 6.19 s | 25.83 | 36.3% | 1.0000 | 5.16 min |

关键结论：
1. **视频前缀加密几乎零开销**：视频从 16 帧增至 42 帧，vLLM APC 缓存命中率升至 86.4%，单帧耗时维持 6.66 s。
2. **全片后验信息显著提升早期落点与遮挡帧评分**：第 48 帧未来实际落点空桌面 (`r08c09`) 从无视频 `0.1685` 升至 `0.6139`；第 144 帧遮挡手物交互区 (`r08c06`) 从 `0.5316` 升至 `0.8453`。
3. **单格红框空间定位显著优于固定编号网格**：`fixed_grid` 存在全图高分漂移（均分 0.80–0.84），正式离线标注应采用 `redbox` 单格红框模式。

## 复现命令

```bash
PY=cache/qwen3vl_vllm/env/bin/python
CUDA_VISIBLE_DEVICES=0 VLLM_WORKER_MULTIPROC_METHOD=spawn $PY experiments/qwen3vl_planb/run_planb.py \
  --mode redbox --frames 48 144 282 --nframes 16 --batch-size 160 --out redbox_nf16_im640

$PY experiments/qwen3vl_planb/compare.py \
  --runs redbox_nf16_im640 fixed_grid_nf16_im640 image_only_im640 --out comparison_v1
```
