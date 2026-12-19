"""Shared geometry, rubric, and prompts for Plan B (Qwen3-VL-8B-Instruct + vLLM APC)."""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = Path('/mnt/cpfs/zbl-cpfs-new/Models/Qwen3-VL-8B-Instruct')
VALEN_OUT = ROOT / 'outputs/valen15_grid'
OUT = ROOT / 'outputs/qwen3vl_planb'

# Align with Plan A (valen15_grid) on frames 48, 144, 282; also support 241, 246 separation frames.
FRAMES = (48, 144, 282)
EXTRA_FRAMES = (241, 246)
SIDE, HEIGHT, PAD, STEP = 1280, 720, 280, 80
CELLS = [(r, c) for r in range(4, 14) for c in range(1, 17)]
assert len(CELLS) == 160

LEVELS = [
    ('A', 'Unrelated background or human arm/sleeve/environment clutter that contributes nothing to reproducing this demonstration.'),
    ('B', 'Slight incidental surrounding context with minimal relevance.'),
    ('C', 'Helpful static spatial reference (e.g., bottle body, table edge) that helps localize the action.'),
    ('D', 'Important evidence for tracking the hand-object state, occlusion boundary, approach/release clearance, or nearby placement margin.'),
    ('E', 'Essential evidence: the manipulated object (bottle cap), active contact region, or the actual final landing site (even while empty in early frames).'),
]

SYSTEM_PROMPT = (
    'You are an offline robot-imitation visual relevance teacher. '
    'You MUST answer with exactly ONE uppercase letter from {A, B, C, D, E} and nothing else.'
)

TASK = (
    'Task: remove the cap from the bottle and place it on the table to the right of the bottle. '
    'Watch the full demonstration video carefully, including the final placement of the cap on the table.'
)

RUBRIC = (
    'Rating rubric (judge each queried cell independently; multiple cells can be E or D):\n'
    + '\n'.join(f'- {k}: {desc}' for k, desc in LEVELS)
    + '\nIgnore gray letterbox padding and any thin red box or grid overlays; rate only the real visible image content inside the queried cell.'
)

RED_BOX_GUIDE = (
    'The separate high-resolution image below is the current frame. '
    'A single thin transparent red rectangle marks ONE target cell on a 16x16 canvas. '
    'Based on the full demonstration video above, rate how useful the visible real-image content '
    'INSIDE that single red rectangle is for reproducing THIS demonstration.'
)

FIXED_GRID_GUIDE = (
    'The separate high-resolution image below is the current frame overlaid with a 16x16 numbered grid '
    '(rows 04..13 run top-to-bottom, columns 01..16 run left-to-right; each tag reads row,column). '
    'Based on the full demonstration video above, rate how useful the visible real-image content '
    'inside the requested cell is for reproducing THIS demonstration.'
)

IMAGE_ONLY_RED_BOX_GUIDE = (
    'The image below is the current frame from a demonstration of: '
    'remove the cap from the bottle and place it on the table to the right of the bottle. '
    'A single thin transparent red rectangle marks ONE target cell on a 16x16 canvas. '
    'Rate how useful the visible real-image content INSIDE that single red rectangle is for reproducing this task.'
)


def cell_id(rc):
    return f'r{rc[0]:02}c{rc[1]:02}'


def cell_canvas_box(rc):
    r, c = rc
    return ((c - 1) * STEP, (r - 1) * STEP, c * STEP - 1, r * STEP - 1)


def pad_frame(raw_img: Image.Image) -> Image.Image:
    im = raw_img.convert('RGB')
    assert im.size == (SIDE, HEIGHT), f'Expected {(SIDE, HEIGHT)}, got {im.size}'
    padded = Image.new('RGB', (SIDE, SIDE), '#444950')
    padded.paste(im, (0, PAD))
    return padded


def render_red_box(padded: Image.Image, rc, width: int = 3) -> Image.Image:
    im = padded.copy()
    draw = ImageDraw.Draw(im)
    x0, y0, x1, y1 = cell_canvas_box(rc)
    draw.rectangle([x0, y0, x1, y1], outline=(255, 32, 32), width=width)
    return im


def render_fixed_grid(padded: Image.Image) -> Image.Image:
    im = padded.copy()
    face = '/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf'
    font = ImageFont.truetype(face, 13)
    edge = ImageFont.truetype(face, 24)
    draw = ImageDraw.Draw(im, 'RGBA')
    for j in range(17):
        draw.line((j * STEP, 3 * STEP, j * STEP, 13 * STEP), (231, 249, 255, 185), width=1)
    for j in range(3, 14):
        draw.line((0, j * STEP, SIDE, j * STEP), (231, 249, 255, 185), width=1)
    for c in range(1, 17):
        for y in (3 * STEP - 22, 13 * STEP + 22):
            draw.text(((c - 0.5) * STEP, y), str(c), font=edge, anchor='mm', fill='white')
    for r, c in CELLS:
        x, y = (c - 1) * STEP + 1, (r - 1) * STEP + 1
        if r == 13:
            y += 40
        draw.rectangle([x, y, x + 42, y + 15], fill=(12, 19, 23, 184))
        draw.text((x + 2, y + 1), f'{r:02},{c:02}', anchor='lt', fill='white', font=font)
    return im
