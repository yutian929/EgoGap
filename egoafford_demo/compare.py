"""Render the three public demo cases and independently recheck the saved O/I/D masks."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
ROLES = ("direct_object", "instrument", "destination")
COLOR = ("#ea4038", "#1eac62", "#2274ee")


def render(out):
    data = json.loads((out / "summary.json").read_text())
    files = {r["id"]:r for r in map(json.loads, (ROOT / "demo/examples.jsonl").read_text().splitlines())}
    width, height = 404, 303
    step = height + 85
    sheet = Image.new("RGB", (3*width + 96, 158 + step*len(data["cases"])), "#f7f9f7")
    draw = ImageDraw.Draw(sheet)
    def label(x, y, msg, size, bold=False, color="#193c34"):
        name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
        draw.text((x, y), msg, font=ImageFont.truetype(name, size), fill=color)
    label(30, 18, "EgoAfford  /  O, I, D", 30, True)
    label(31, 62, "Public synthetic test samples   ·   Batch 1   ·   Mask IoU per role", 17)
    for k, (x, text) in enumerate(zip((686, 893, 1073), ("O   Direct object", "I   Instrument", "D   Destination"))):
        draw.ellipse((x,33,x+16,49), fill=COLOR[k])
        label(x+25,29,text,17,True)
    for x, col in enumerate(("Input", "Prediction", "Dataset label")):
        label(30+(width+18)*x,104,col,18,True)
    for n, case in enumerate(data["cases"]):
        row = files[case["id"]]
        assert row["action"] == case["action"]
        directory = out/case["directory"]
        raw = ROOT/"demo"/row["image"]
        assert hashlib.sha256(raw.read_bytes()).hexdigest() == case["input_sha256"]
        scores = []
        with np.load(ROOT/"demo"/row["mask"],allow_pickle=False) as gt:
            for tag, role in zip("OID",ROLES):
                mask = np.array(Image.open(directory/(role+".png")))
                assert mask.ndim == 2 and mask.shape == gt[role].shape and np.isin(mask,[0,255]).all()
                pred = mask > 0
                assert int(pred.sum()) == case["predicted_pixels"][role]
                union = (pred | gt[role]).sum()
                iou = round(float((pred & gt[role]).sum()/union),5) if union else None
                assert iou == case["iou"][role]
                scores.append(tag+"  "+("empty" if iou is None else f"{iou:.1%}"))
        top = 140 + step*n
        for x, path in enumerate((raw,directory/"overlay.png",directory/"labels.png")):
            with Image.open(path) as img:
                sheet.paste(img.convert("RGB").resize((width,height), Image.Resampling.LANCZOS),
                            (30+(width+18)*x,top))
        label(30,top+height+12,case["action"],17,True)
        label(602,top+height+12,"    ".join(scores),16)
        label(1066,top+height+12,"p50  %.0f ms" % case["latency_ms"]["p50"],17,True)
        if n < len(data["cases"])-1:
            draw.line((30,top+height+56,1278,top+height+56),fill="#c8d8cf",width=1)
    label(30,sheet.height-43,"Empty means both masks are empty.    Source   Pantheonmonilaum/EgoAfford v2    ·    No UMI observations",15)
    sheet.save(out/"comparison.jpg",quality=94,subsampling=0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output",type=Path)
    render(ap.parse_args().output)
