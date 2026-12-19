"""Render side-by-side visual examples of how Plan B draws single red-box queries."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw

from design import OUT, ROOT
from grid_config import GridConfig


def draw_full_grid_overlay(canvas: Image.Image, cfg: GridConfig, highlight_rc):
    im = canvas.copy().convert('RGBA')
    overlay = Image.new('RGBA', im.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    cw, ch = cfg.canvas_size
    for c in range(cfg.grid_cols + 1):
        x = round(c * cw / cfg.grid_cols)
        draw.line([(x, 0), (x, ch)], fill=(0, 230, 255, 110), width=1)
    for r in range(cfg.grid_rows + 1):
        y = round(r * ch / cfg.grid_rows)
        draw.line([(0, y), (cw, y)], fill=(0, 230, 255, 110), width=1)
    x0, y0, x1, y1 = cfg.cell_box(*highlight_rc)
    draw.rectangle([x0, y0, x1, y1], outline=(255, 32, 32, 255), width=cfg.box_width + 1)
    return Image.alpha_composite(im, overlay).convert('RGB')


def main():
    raw_path = ROOT / 'outputs/face_20261210_155256/frames/0048.png'
    raw = Image.open(raw_path).convert('RGB')

    cfg_legacy = GridConfig.from_json(ROOT / 'experiments/qwen3vl_planb/configs/grid_16x16_padded_legacy.json')
    cfg_16x9 = GridConfig.from_json(ROOT / 'experiments/qwen3vl_planb/configs/grid_16x9_native.json')
    cfg_32x18 = GridConfig.from_json(ROOT / 'experiments/qwen3vl_planb/configs/grid_32x18_native.json')

    # Pick the bottle-cap cell in each grid
    # On 1280x720, bottle cap top is around x=495, y=150
    rc_legacy = (6, 7)      # in 16x16 padded (y=400..480 -> raw y=120..200)
    rc_16x9 = (3, 7)        # in 16x9 native  (y=80..160)
    rc_32x18 = (5, 13)      # in 32x18 native (y=120..160, x=480..520)

    c_leg = cfg_legacy.prepare_canvas(raw)
    c_16x9 = cfg_16x9.prepare_canvas(raw)
    c_32x18 = cfg_32x18.prepare_canvas(raw)

    # Actual images fed to Qwen3-VL (single red box only, NO cyan grid lines!)
    vlm_leg = cfg_legacy.render_red_box(c_leg, rc_legacy)
    vlm_16x9 = cfg_16x9.render_red_box(c_16x9, rc_16x9)
    vlm_32x18 = cfg_32x18.render_red_box(c_32x18, rc_32x18)

    # Full grid reference (for human inspection)
    ref_leg = draw_full_grid_overlay(c_leg, cfg_legacy, rc_legacy)
    ref_16x9 = draw_full_grid_overlay(c_16x9, cfg_16x9, rc_16x9)
    ref_32x18 = draw_full_grid_overlay(c_32x18, cfg_32x18, rc_32x18)

    fig, axes = plt.subplots(2, 3, figsize=(16, 8.2), dpi=160)
    titles_top = [
        f'Old: 16x16 Padded 1280x1280 (160 valid + 96 gray)\nActual VLM Input {vlm_leg.size} | Red Box Only',
        f'New: 16x9 Native 1280x720 (144 cells, 80x80px, 0 pad)\nActual VLM Input {vlm_16x9.size} | Red Box Only',
        f'New: 32x18 Native 1280x720 (576 cells, 40x40px, 0 pad)\nActual VLM Input {vlm_32x18.size} | Red Box Only',
    ]
    titles_bot = [
        f'Grid Partition View (16x16 padded, highlight r{rc_legacy[0]:02}c{rc_legacy[1]:02})',
        f'Grid Partition View (16x9 native, highlight r{rc_16x9[0]:02}c{rc_16x9[1]:02})',
        f'Grid Partition View (32x18 native, highlight r{rc_32x18[0]:02}c{rc_32x18[1]:02})',
    ]
    for ax, im, t in zip(axes[0], [vlm_leg, vlm_16x9, vlm_32x18], titles_top):
        ax.imshow(im)
        ax.set_title(t, fontsize=10, fontweight='bold')
        ax.axis('off')
    for ax, im, t in zip(axes[1], [ref_leg, ref_16x9, ref_32x18], titles_bot):
        ax.imshow(im)
        ax.set_title(t, fontsize=9.5)
        ax.axis('off')

    plt.tight_layout()
    out_png = OUT / 'grid_drawing_demo.png'
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches='tight')
    plt.close(fig)
    print('Saved:', out_png)


if __name__ == '__main__':
    main()
