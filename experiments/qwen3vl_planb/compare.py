"""Compare Plan B runs (redbox, fixed_grid, image_only) against Plan A (Valen 1.5) and render heatmaps."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from design import CELLS, FRAMES, HEIGHT, OUT, PAD, ROOT, SIDE, STEP, VALEN_OUT, cell_id


def spearman(x, y):
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    if np.ptp(rx) == 0 or np.ptp(ry) == 0:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


def topk_overlap(x, y, k=16):
    tx = set(np.argsort(-x, kind='stable')[:k].tolist())
    ty = set(np.argsort(-y, kind='stable')[:k].tolist())
    return len(tx & ty)


def load_valen_mean():
    """Load Plan A (Valen 1.5 full 160-cell mean across 6 orders) for frames 48/144/282."""
    npz_candidates = list((VALEN_OUT / 'full').glob('*.npz')) + list((VALEN_OUT / 'full').glob('*.npy'))
    # Fallback: parse requests.jsonl directly so we are 100% faithful to Plan A
    raw = VALEN_OUT / 'full' / 'requests.jsonl'
    if not raw.exists():
        return None
    primary = ('row', 'reverse', 'column', 'shuffle11', 'shuffle29', 'shuffle47')
    arr = np.full((len(primary), 3, 16, 16), np.nan, dtype=np.float32)
    for line in raw.read_text().splitlines():
        rec = json.loads(line)
        fidx_s, order, _ = rec['case'].split('/')
        if order not in primary:
            continue
        fi = FRAMES.index(int(fidx_s))
        oi = primary.index(order)
        for ans in rec['response']['answers']:
            name = ans['name']  # r04c01
            r = int(name[1:3])
            c = int(name[4:6])
            arr[oi, fi, r - 1, c - 1] = float(ans['score']) / 4.0
    return np.nanmean(arr, axis=0)


def render_grid_heatmap(run_dirs: dict, out_png: Path, frames=FRAMES):
    cap = json.loads((VALEN_OUT / 'inputs.json').read_text())
    names = list(run_dirs.keys())
    nrows = len(frames)
    ncols = 1 + len(names)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 2.7 * nrows), dpi=160)
    if nrows == 1:
        axes = axes[None, :]

    for ri, fidx in enumerate(frames):
        raw_path = ROOT / cap['images'][str(fidx)]['path']
        raw_im = Image.open(raw_path).convert('RGB')
        ax0 = axes[ri, 0]
        ax0.imshow(raw_im)
        ax0.set_title(f'Frame {fidx:04} (Raw)', fontsize=10, fontweight='bold')
        ax0.axis('off')

        for ci, name in enumerate(names, start=1):
            rel = run_dirs[name]  # shape [T, 16, 16]
            # Crop to valid rows 3:13 (rows 4..13 in 1-based)
            grid_10x16 = rel[ri, 3:13, :]
            ax = axes[ri, ci]
            ax.imshow(raw_im, extent=[0, 16, 10, 0], alpha=0.45)
            im_h = ax.imshow(grid_10x16, cmap='inferno', vmin=0.0, vmax=1.0,
                             extent=[0, 16, 10, 0], alpha=0.68, interpolation='nearest')
            ax.set_title(f'{name}\nmax={np.nanmax(grid_10x16):.2f} mean={np.nanmean(grid_10x16):.2f}', fontsize=9.5)
            ax.set_xticks([])
            ax.set_yticks([])

    fig.subplots_adjust(right=0.92, wspace=0.06, hspace=0.18)
    cbar_ax = fig.add_axes([0.935, 0.15, 0.015, 0.7])
    fig.colorbar(im_h, cax=cbar_ax, label='Relevance Score [0, 1]')
    fig.savefig(out_png, bbox_inches='tight')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--runs', nargs='+', required=True, help='Subdir names under outputs/qwen3vl_planb')
    parser.add_argument('--out', default='comparison')
    args = parser.parse_args()

    out_dir = OUT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    arrays = {}
    summaries = {}
    valen = load_valen_mean()
    if valen is not None:
        arrays['PlanA_Valen1.5_mean'] = valen

    for name in args.runs:
        d = OUT / name
        rel = np.load(d / 'relevance.npy')
        arrays[name] = rel
        summaries[name] = json.loads((d / 'summary.json').read_text())

    valid = np.zeros((3, 16, 16), dtype=bool)
    valid[:, 3:13, :] = True

    pairwise = {}
    keys = list(arrays.keys())
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            a, b = keys[i], keys[j]
            xa, xb = arrays[a][valid], arrays[b][valid]
            per_frame = {}
            for fi, fidx in enumerate(FRAMES):
                fa = arrays[a][fi][valid[fi]]
                fb = arrays[b][fi][valid[fi]]
                per_frame[str(fidx)] = {
                    'spearman': round(spearman(fa, fb) or 0.0, 4),
                    'mae': round(float(np.mean(np.abs(fa - fb))), 4),
                    'top16_overlap': topk_overlap(fa, fb, 16),
                }
            pairwise[f'{a} vs {b}'] = {
                'overall_spearman': round(spearman(xa, xb) or 0.0, 4),
                'overall_mae': round(float(np.mean(np.abs(xa - xb))), 4),
                'per_frame': per_frame,
            }

    # Check key landmark cells across all runs (cap & landing zone)
    landmarks = {
        'f0048_cap_r06c07': (0, 6, 7),
        'f0048_bottle_r08c07': (0, 8, 7),
        'f0048_landing_r08c09': (0, 8, 9),
        'f0048_bg_r05c16': (0, 5, 16),
        'f0144_hand_cap_r08c06': (1, 8, 6),
        'f0144_bg_r05c16': (1, 5, 16),
        'f0282_cap_r08c08': (2, 8, 8),
        'f0282_bottle_r08c06': (2, 8, 6),
        'f0282_bg_r05c16': (2, 5, 16),
    }
    landmark_scores = {}
    for lname, (fi, r, c) in landmarks.items():
        landmark_scores[lname] = {
            k: round(float(arr[fi, r - 1, c - 1]), 4) for k, arr in arrays.items()
        }

    report = {
        'runs': {
            k: {
                'mode': s['mode'],
                'avg_infer_s_per_frame': s['avg_infer_s_per_frame'],
                'avg_cells_per_sec': s['avg_cells_per_sec'],
                'extrapolated_420frames_min': s['extrapolated_420frames_min'],
                'extrapolated_50keyframes_min': s['extrapolated_50keyframes_min'],
                'cache_hit_ratios': [fs['cache_hit_ratio'] for fs in s['frame_stats']],
                'mean_abcde_mass': [fs['mean_abcde_mass'] for fs in s['frame_stats']],
            }
            for k, s in summaries.items()
        },
        'pairwise': pairwise,
        'landmark_scores': landmark_scores,
    }
    (out_dir / 'comparison.json').write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
    render_grid_heatmap(arrays, out_dir / 'heatmap_compare.png')
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
