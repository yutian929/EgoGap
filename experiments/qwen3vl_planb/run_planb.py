"""Plan B Offline Teacher: Qwen3-VL-8B-Instruct + vLLM Automatic Prefix Caching (APC).

Implements:
1. Causal fixed video prefix P = [System + Task + Sampled Video + Rubric]
   so vLLM caches the video KV blocks once and reuses them across all frames & cells.
2. Exact independent per-cell scoring via max_tokens=1 and first-token logprobs
   over {A, B, C, D, E} -> softmax within the 5 levels -> S = sum(k * p_k) / 4.
3. Supports 3 modes for direct controlled comparison:
   - redbox:      Full padded image + single thin red box (visual pointing)
   - fixed_grid:  Single numbered 16x16 grid per frame + coordinate text (shares current-frame KV too!)
   - image_only:  Red-box mode WITHOUT video prefix (hindsight ablation)
4. Saves standard EgoGap artifacts: relevance.npy [T, 16, 16], valid_mask.npy [T, 16, 16],
   per-cell raw logprobs/probability mass jsonl, and throughput + prefix cache hit summary.
"""
import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path

import av
import numpy as np
from PIL import Image
from transformers import AutoProcessor
from vllm import LLM, SamplingParams

from design import (
    CELLS,
    EXTRA_FRAMES,
    FIXED_GRID_GUIDE,
    FRAMES,
    IMAGE_ONLY_RED_BOX_GUIDE,
    MODEL_PATH,
    OUT,
    RED_BOX_GUIDE,
    ROOT,
    RUBRIC,
    SYSTEM_PROMPT,
    TASK,
    VALEN_OUT,
    cell_id,
    pad_frame,
    render_fixed_grid,
    render_red_box,
)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sample_video_frames(video_path: Path, nframes: int = 16, max_side: int = 640):
    """Decode video once into a fixed list of RGB PIL frames + sampled indices + timestamps."""
    container = av.open(str(video_path))
    stream = container.streams.video[0]
    fps = float(stream.average_rate) if stream.average_rate else 20.0
    all_frames = []
    for frame in container.decode(video=0):
        all_frames.append(frame.to_image())
    container.close()
    total = len(all_frames)
    indices = np.linspace(0, total - 1, nframes).round().astype(int).tolist()
    sampled = []
    for idx in indices:
        im = all_frames[idx]
        w, h = im.size
        if max(w, h) > max_side:
            scale = max_side / max(w, h)
            im = im.resize((int(round(w * scale)), int(round(h * scale))), Image.BICUBIC)
        sampled.append(im)
    video_np = np.stack([np.asarray(im, dtype=np.uint8) for im in sampled], axis=0)
    metadata = {
        'fps': fps,
        'total_num_frames': total,
        'frames_indices': indices,
        'video_backend': 'pyav',
        'do_sample_frames': False,
    }
    return video_np, metadata, indices, fps, total


def resolve_letter_token_ids(tokenizer):
    """Find exact single-token IDs for A, B, C, D, E."""
    ids = {}
    for ch in 'ABCDE':
        toks = tokenizer.encode(ch, add_special_tokens=False)
        assert len(toks) == 1, f'Expected single token for {ch}, got {toks}'
        ids[ch] = toks[0]
    return ids


def build_prompt_text(processor, mode: str, rc, has_video: bool) -> str:
    r, c = rc
    user_content = []
    if has_video:
        user_content.append({'type': 'text', 'text': TASK})
        user_content.append({'type': 'video'})
        user_content.append({'type': 'text', 'text': RUBRIC})
    else:
        user_content.append({'type': 'text', 'text': RUBRIC})

    if mode == 'redbox':
        guide = RED_BOX_GUIDE if has_video else IMAGE_ONLY_RED_BOX_GUIDE
        user_content.append({'type': 'text', 'text': guide})
        user_content.append({'type': 'image'})
        user_content.append({
            'type': 'text',
            'text': 'Reply with one letter (A, B, C, D, or E) for the single red-boxed cell:',
        })
    elif mode == 'fixed_grid':
        user_content.append({'type': 'text', 'text': FIXED_GRID_GUIDE})
        user_content.append({'type': 'image'})
        user_content.append({
            'type': 'text',
            'text': f'Rate cell {r:02},{c:02}. Reply with one letter (A, B, C, D, or E):',
        })
    else:
        raise ValueError(f'Unknown mode: {mode}')

    messages = [
        {'role': 'system', 'content': SYSTEM_PROMPT},
        {'role': 'user', 'content': user_content},
    ]
    return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def extract_5level_score(output_obj, letter_ids):
    """Compute 5-level softmax probabilities & expected score S in [0, 1] from first-token logprobs."""
    seq = output_obj.outputs[0]
    top_text = seq.text.strip()
    lp_dict = seq.logprobs[0] if seq.logprobs else {}

    # Track total probability mass captured by A..E in returned logprobs
    raw_lps = {}
    mass = 0.0
    missing = []
    for ch in 'ABCDE':
        tid = letter_ids[ch]
        if tid in lp_dict:
            lp = float(lp_dict[tid].logprob)
            raw_lps[ch] = lp
            mass += math.exp(lp)
        else:
            missing.append(ch)
            raw_lps[ch] = -50.0  # floor when outside top-k

    # Softmax over A..E
    m = max(raw_lps.values())
    exps = {ch: math.exp(raw_lps[ch] - m) for ch in 'ABCDE'}
    z = sum(exps.values())
    probs = {ch: exps[ch] / z for ch in 'ABCDE'}
    score = sum(k * probs[ch] for k, ch in enumerate('ABCDE')) / 4.0
    return {
        'score': score,
        'probs': probs,
        'raw_logprobs': raw_lps,
        'abcde_mass': mass,
        'missing_letters': missing,
        'top_text': top_text,
        'num_cached_tokens': getattr(output_obj, 'num_cached_tokens', None),
        'prompt_tokens': len(output_obj.prompt_token_ids) if getattr(output_obj, 'prompt_token_ids', None) else None,
    }


def load_frame_image(cap, frame_idx: int, resize_side: int) -> Image.Image:
    key = str(frame_idx)
    if key in cap['images']:
        raw_path = ROOT / cap['images'][key]['path']
    else:
        raw_path = ROOT / f'outputs/face_20261210_155256/frames/{frame_idx:04}.png'
    assert raw_path.exists(), f'Missing frame image: {raw_path}'
    padded = pad_frame(Image.open(raw_path))
    if resize_side != 1280:
        # Render overlays at full 1280 then resize, so thin red box / tags stay crisp
        pass
    return padded


def maybe_resize(im: Image.Image, resize_side: int) -> Image.Image:
    if resize_side and im.size[0] != resize_side:
        return im.resize((resize_side, resize_side), Image.BICUBIC)
    return im


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('redbox', 'fixed_grid', 'image_only'), default='redbox')
    parser.add_argument('--frames', type=int, nargs='+', default=list(FRAMES))
    parser.add_argument('--nframes', type=int, default=16, help='Number of sampled frames for video prefix')
    parser.add_argument('--video-max-side', type=int, default=448, help='Max side for sampled video frames')
    parser.add_argument('--image-side', type=int, default=640, help='Square side for current-frame image input')
    parser.add_argument('--batch-size', type=int, default=32, help='Requests per llm.generate() call')
    parser.add_argument('--out', type=str, default=None, help='Subdir under outputs/qwen3vl_planb')
    parser.add_argument('--gpu-mem', type=float, default=0.88)
    parser.add_argument('--max-model-len', type=int, default=16384)
    parser.add_argument('--limit-cells', type=int, default=0, help='Debug: limit cells per frame (0=all 160)')
    args = parser.parse_args()

    out_dir = OUT / (args.out or f'{args.mode}_nf{args.nframes}_im{args.image_side}')
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = json.loads((VALEN_OUT / 'inputs.json').read_text())
    video_path = ROOT / cap['path']
    assert sha256_file(video_path) == cap['sha256']

    has_video = args.mode != 'image_only'
    video_np = video_meta = indices = None
    t_vid0 = time.perf_counter()
    if has_video:
        video_np, video_meta, indices, fps, total = sample_video_frames(
            video_path, nframes=args.nframes, max_side=args.video_max_side
        )
        print(f'[Video] decoded {total} frames -> sampled {len(indices)} frames '
              f'shape={video_np.shape} in {time.perf_counter()-t_vid0:.2f}s', flush=True)

    processor = AutoProcessor.from_pretrained(str(MODEL_PATH))
    letter_ids = resolve_letter_token_ids(processor.tokenizer)
    print(f'[Tokenizer] A..E token ids = {letter_ids}', flush=True)

    # Launch vLLM with Automatic Prefix Caching enabled
    t_load0 = time.perf_counter()
    llm_kwargs = dict(
        model=str(MODEL_PATH),
        dtype='bfloat16',
        gpu_memory_utilization=args.gpu_mem,
        max_model_len=args.max_model_len,
        enable_prefix_caching=True,
        limit_mm_per_prompt={'image': 1, 'video': 1} if has_video else {'image': 1},
        mm_processor_cache_gb=8,
        trust_remote_code=True,
    )
    llm = LLM(**llm_kwargs)
    load_s = time.perf_counter() - t_load0
    print(f'[vLLM] loaded {MODEL_PATH.name} with APC in {load_s:.2f}s', flush=True)

    # Use top-20 logprobs so all 5 letters A..E are captured cleanly in one forward pass
    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=1,
        logprobs=20,
    )

    cells = CELLS[:args.limit_cells] if args.limit_cells > 0 else CELLS
    T = len(args.frames)
    relevance = np.full((T, 16, 16), np.nan, dtype=np.float32)
    valid_mask = np.zeros((T, 16, 16), dtype=bool)
    for ti in range(T):
        for r, c in cells:
            valid_mask[ti, r - 1, c - 1] = True

    records_path = out_dir / 'cells.jsonl'
    if records_path.exists():
        records_path.unlink()

    frame_stats = []
    # Fixed prompt text for redbox mode (same for every cell!)
    redbox_prompt = build_prompt_text(processor, 'redbox', (4, 1), has_video) if args.mode != 'fixed_grid' else None

    # Warmup 1 request to populate prefix cache cleanly and separate cold vs warm timing
    t_warm0 = time.perf_counter()
    warm_padded = load_frame_image(cap, args.frames[0], args.image_side)
    if args.mode == 'fixed_grid':
        warm_img = maybe_resize(render_fixed_grid(warm_padded), args.image_side)
        warm_prompt = build_prompt_text(processor, 'fixed_grid', cells[0], has_video)
    else:
        warm_img = maybe_resize(render_red_box(warm_padded, cells[0]), args.image_side)
        warm_prompt = redbox_prompt
    warm_mm = {'image': warm_img}
    if has_video:
        warm_mm['video'] = (video_np, video_meta)
    warm_out = llm.generate([{'prompt': warm_prompt, 'multi_modal_data': warm_mm}], sampling_params, use_tqdm=False)[0]
    warm_s = time.perf_counter() - t_warm0
    warm_info = extract_5level_score(warm_out, letter_ids)
    print(f'[Warmup] 1 cell in {warm_s:.3f}s | prompt_tokens={warm_info["prompt_tokens"]} '
          f'cached={warm_info["num_cached_tokens"]} mass={warm_info["abcde_mass"]:.4f} '
          f'score={warm_info["score"]:.3f} top={warm_info["top_text"]!r}', flush=True)

    total_wall0 = time.perf_counter()
    with records_path.open('w') as fout:
        for ti, fidx in enumerate(args.frames):
            t_prep0 = time.perf_counter()
            padded = load_frame_image(cap, fidx, args.image_side)
            shared_grid_img = maybe_resize(render_fixed_grid(padded), args.image_side) if args.mode == 'fixed_grid' else None

            requests = []
            for rc in cells:
                if args.mode == 'fixed_grid':
                    im = shared_grid_img
                    prompt_txt = build_prompt_text(processor, 'fixed_grid', rc, has_video)
                else:
                    im = maybe_resize(render_red_box(padded, rc), args.image_side)
                    prompt_txt = redbox_prompt
                mm = {'image': im}
                if has_video:
                    mm['video'] = (video_np, video_meta)
                requests.append({'prompt': prompt_txt, 'multi_modal_data': mm})
            prep_s = time.perf_counter() - t_prep0

            t_inf0 = time.perf_counter()
            outputs = []
            for start in range(0, len(requests), args.batch_size):
                chunk = requests[start:start + args.batch_size]
                outputs.extend(llm.generate(chunk, sampling_params, use_tqdm=False))
            inf_s = time.perf_counter() - t_inf0

            masses = []
            cached_list = []
            prompt_toks_list = []
            missing_cnt = 0
            for rc, out_obj in zip(cells, outputs):
                info = extract_5level_score(out_obj, letter_ids)
                r, c = rc
                relevance[ti, r - 1, c - 1] = info['score']
                masses.append(info['abcde_mass'])
                if info['num_cached_tokens'] is not None:
                    cached_list.append(info['num_cached_tokens'])
                if info['prompt_tokens'] is not None:
                    prompt_toks_list.append(info['prompt_tokens'])
                if info['missing_letters']:
                    missing_cnt += 1
                rec = {'frame': fidx, 'r': r, 'c': c, 'cell': cell_id(rc), **info}
                fout.write(json.dumps(rec, ensure_ascii=False) + '\n')

            valid_scores = relevance[ti][valid_mask[ti]]
            top4_idx = np.argsort(-valid_scores)[:4]
            top4 = [(cell_id(cells[k]), round(float(valid_scores[k]), 4)) for k in top4_idx]
            cells_per_sec = len(cells) / inf_s
            avg_cached = float(np.mean(cached_list)) if cached_list else None
            avg_prompt = float(np.mean(prompt_toks_list)) if prompt_toks_list else None
            cache_ratio = (avg_cached / avg_prompt) if (avg_cached is not None and avg_prompt) else None
            stat = {
                'frame': fidx,
                'num_cells': len(cells),
                'prep_s': round(prep_s, 4),
                'infer_s': round(inf_s, 4),
                'total_frame_s': round(prep_s + inf_s, 4),
                'cells_per_sec': round(cells_per_sec, 2),
                'avg_prompt_tokens': round(avg_prompt, 1) if avg_prompt is not None else None,
                'avg_cached_tokens': round(avg_cached, 1) if avg_cached is not None else None,
                'cache_hit_ratio': round(cache_ratio, 4) if cache_ratio is not None else None,
                'min_abcde_mass': round(float(np.min(masses)), 4),
                'mean_abcde_mass': round(float(np.mean(masses)), 4),
                'cells_missing_any_letter': missing_cnt,
                'score_min': round(float(valid_scores.min()), 4),
                'score_max': round(float(valid_scores.max()), 4),
                'score_mean': round(float(valid_scores.mean()), 4),
                'top4': top4,
            }
            frame_stats.append(stat)
            print(
                f'[Frame {fidx:04}] infer={inf_s:.2f}s (prep={prep_s:.2f}s) '
                f'throughput={cells_per_sec:.2f} cells/s | '
                f'cached={avg_cached}/{avg_prompt} ({100*(cache_ratio or 0):.1f}%) | '
                f'mass_mean={stat["mean_abcde_mass"]:.4f} | top4={top4}',
                flush=True,
            )

    total_wall = time.perf_counter() - total_wall0
    np.save(out_dir / 'relevance.npy', relevance)
    np.save(out_dir / 'valid_mask.npy', valid_mask)

    avg_frame_s = float(np.mean([s['infer_s'] for s in frame_stats]))
    avg_cps = float(np.mean([s['cells_per_sec'] for s in frame_stats]))
    summary = {
        'model': str(MODEL_PATH),
        'mode': args.mode,
        'frames': args.frames,
        'nframes_video': args.nframes if has_video else 0,
        'video_sampled_indices': indices,
        'video_max_side': args.video_max_side if has_video else None,
        'image_side': args.image_side,
        'batch_size': args.batch_size,
        'load_s': round(load_s, 2),
        'warmup_s': round(warm_s, 3),
        'total_wall_s': round(total_wall, 2),
        'avg_infer_s_per_frame': round(avg_frame_s, 3),
        'avg_cells_per_sec': round(avg_cps, 2),
        'extrapolated_420frames_min': round(avg_frame_s * 420 / 60.0, 2),
        'extrapolated_50keyframes_min': round(avg_frame_s * 50 / 60.0, 2),
        'frame_stats': frame_stats,
    }
    (out_dir / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n')
    print(f'[DONE] saved to {out_dir} | avg={avg_frame_s:.2f}s/frame ({avg_cps:.2f} cells/s) | '
          f'420f={summary["extrapolated_420frames_min"]}min | 50kf={summary["extrapolated_50keyframes_min"]}min',
          flush=True)


if __name__ == '__main__':
    main()
