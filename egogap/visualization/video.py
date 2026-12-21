"""Stream H.264 diagnostics without retaining the whole video."""

from contextlib import contextmanager
from fractions import Fraction

import av
from PIL import Image, ImageDraw

from .frame import font


@contextmanager
def mp4(path, size, fps):
    tmp = path.with_suffix(".part.mp4")
    with av.open(str(tmp), "w", format="mp4", options={"movflags": "+faststart"}) as container:
        s = container.add_stream("libx264", rate=Fraction(fps).limit_denominator(100000))
        s.cctx.width, s.cctx.height = size
        s.cctx.pix_fmt = "yuv420p"
        s.cctx.options = {"preset": "veryfast", "threads": "3", "crf": "18"}

        def add(image):
            for packet in s.encode(av.VideoFrame.from_image(image)):
                container.mux(packet)

        yield add
        for packet in s.encode():
            container.mux(packet)
    tmp.replace(path)


def comparison(rgb, heat, overlay, stats, size):
    w, h = size
    canvas = Image.new("RGB", (3 * w, h + 60), "#101720")
    draw = ImageDraw.Draw(canvas)
    for col, (im, label) in enumerate(
        [(rgb, "RGB"), (heat, "Relevance   0 - 1"), (overlay, "Overlay")]
    ):
        canvas.paste(
            im.resize(size, Image.Resampling.NEAREST if col == 1 else Image.Resampling.LANCZOS),
            (col * w, 30),
        )
        draw.text((col * w + 10, 4), label, font=font(), fill="#c1ded7")
    draw.text(
        (10, h + 36),
        f"EgoGap   /   #{stats['frame']:06}     {stats['timestamp_s']:.3f} s     "
        f"Mean {stats['score_mean']}   |   Max {stats['score_max']}   |   "
        f"{stats['valid_cells']} valid",
        font=font(14),
    )
    return canvas
