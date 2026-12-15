"""Single-image or JSONL EgoAfford v2 inference on one GPU. Uses the authors' native decoder."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
import time
from importlib.metadata import version

import numpy as np
from PIL import Image
import torch
from safetensors.torch import load_file

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE / "upstream"))
from egoafford_sa2va.config import configure
from egoafford_sa2va.common import ROLES, rows, ground_truth
COLORS = [(239, 62, 51), (33, 183, 99), (36, 117, 255)]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    src = parser.add_mutually_exclusive_group()
    src.add_argument("--image", type=Path)
    src.add_argument("--manifest", type=Path)
    parser.add_argument("--action")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--warmup", type=int, default=3, help="unmeasured calls after first")
    parser.add_argument("--repeat", type=int, default=1, help="measured passes per image")
    args = parser.parse_args()
    if bool(args.image) != bool(args.action and args.action.strip()):
        parser.error("--image and --action must be provided together")
    if args.warmup < 0 or args.repeat < 1:
        parser.error("Use warmup >= 0 and repeat >= 1")
    return args


def summarize(values):
    return {k: round(float(v), 2) for k, v in zip(
        ("mean", "p50", "p95", "min", "max"),
        (np.mean(values), *np.percentile(values, [50, 95]), min(values), max(values)))}


def overlay(image, masks):
    a = np.asarray(image, dtype=np.float32).copy()
    for mask, color in zip(masks, COLORS):
        a[mask] = .40 * a[mask] + .60 * np.array(color)
    return Image.fromarray(a.astype(np.uint8))


def save_result(folder, item, image_bytes, masks, info):
    folder.mkdir()
    with Image.open(io.BytesIO(image_bytes)) as f:
        rgb = f.convert("RGB")
    if masks.shape != (3, rgb.height, rgb.width) or masks.dtype != bool:
        raise RuntimeError("Expected three native-size Boolean masks")
    data = dict(id=item["id"], action=item["action"], size=list(rgb.size),
                input_sha256=hashlib.sha256(image_bytes).hexdigest(), **info)
    data["predicted_pixels"] = dict(zip(ROLES, masks.sum(axis=(1, 2)).tolist()))
    for name, mask in zip(ROLES, masks):
        Image.fromarray(mask.astype(np.uint8) * 255).save(folder / (name + ".png"))
    overlay(rgb, masks).save(folder / "overlay.png")
    if item.get("mask") or item.get("masks") or item.get("mask_path"):
        gt = ground_truth(item).astype(bool)
        if gt.shape != masks.shape:
            raise ValueError(f"Label size mismatch for {item['id']}")
        overlay(rgb, gt).save(folder / "labels.png")
        data["gt_pixels"] = dict(zip(ROLES, gt.sum(axis=(1, 2)).tolist()))
        # A double-empty channel is reported separately, not scored as an IoU of 1.
        data["iou"] = {name: (round(np.count_nonzero(a & b) / np.count_nonzero(a | b), 5)
                             if (a | b).any() else None) for name, a, b in zip(ROLES, masks, gt)}
    return data


def main():
    args = parse_args()
    items = ([dict(id=args.image.stem, image=str(args.image.resolve()), action=args.action)]
             if args.image else rows(args.manifest or BASE / "demo/examples.jsonl"))
    if not items or len({r["id"] for r in items}) != len(items):
        raise ValueError("Expected one or more distinct input IDs")
    for item in items:
        if not item["action"].strip() or not Path(item["image"]).is_file():
            raise ValueError(f"Invalid input for {item['id']}")
    out = args.output or BASE / "outputs" / time.strftime("demo_%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=False)
    cfg = configure(HERE / "config.json")
    from egoafford_sa2va.evaluate_internvl import load_native, infer_batch
    torch.cuda.set_device(0)
    print(f"GPU {torch.cuda.get_device_name(0)} | {len(items)} images | output {out}")
    t0 = time.perf_counter()
    model, processor, _ = load_native(None)
    weights = load_file(str(BASE / "pretrained/model.safetensors"), device="cpu")
    status = model.load_state_dict(weights, strict=False)
    missing = model._ego_trainable_keys.intersection(status.missing_keys)
    if missing or status.unexpected_keys:
        raise RuntimeError(f"{len(missing)} trained keys missing, {len(status.unexpected_keys)} unexpected")
    del weights
    torch.cuda.synchronize()
    load_s = time.perf_counter() - t0
    print(f"Loaded in {load_s:.2f}s | verified {len(model._ego_trainable_keys)} trainable keys")

    # Exclude filesystem and visualization, include decode, preprocessing, generation,
    # SAM2, thresholding and transfer of the three masks back to CPU.
    def run_one(row, image_bytes):
        inp = {"image": io.BytesIO(image_bytes), "action": row["action"]}
        torch.cuda.synchronize()
        start = time.perf_counter_ns()
        (pred, info), = infer_batch(model, processor, [inp], cfg["prompt"], cfg["policy"])
        torch.cuda.synchronize()
        return (time.perf_counter_ns() - start) / 1e6, pred, info

    warm = []
    for i in range(args.warmup + 1):
        row = items[i % len(items)]
        ms, _, info = run_one(row, Path(row["image"]).read_bytes())
        print("first" if i == 0 else "warmup", round(ms, 2), info["format_valid"])
        warm.append(ms)
    torch.cuda.reset_peak_memory_stats()
    cases = []
    timings = []
    for i, item in enumerate(items):
        buf = Path(item["image"]).read_bytes()
        times, flags, stable = [], [], True
        for j in range(args.repeat):
            ms, pred, info = run_one(item, buf)
            if j == 0:
                first = pred
                first_info = info
            stable = stable and np.array_equal(first, pred)
            flags.append(bool(info["format_valid"] and all(info["valid"]) and not info["error"]))
            times.append(ms)
            print(f"case {i+1}, run {j+1}: {ms:.1f} ms | valid={flags[-1]}")
        timings.extend(times)
        folder = out / f"{i+1:03d}"
        result = save_result(folder, item, buf, first, first_info)
        result.update(directory=folder.name, latencies_ms=[round(x, 3) for x in times],
                      latency_ms=summarize(times), all_valid=all(flags), identical_masks=stable)
        (folder / "record.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
        print(result["answer"], result.get("iou", ""))
        cases.append(result)
    summary = dict(gpu=torch.cuda.get_device_name(0), batch_size=1, load_s=round(load_s, 2),
                   versions={name: version(name) for name in ("torch","transformers","flash-attn")},
                   prompt=cfg["prompt"], policy=cfg["policy"], first_ms=round(warm[0], 2),
                   warmup_ms=[round(x, 2) for x in warm[1:]], measured_calls=len(timings),
                   latency_ms=summarize(timings), peak_allocated_gib=round(torch.cuda.max_memory_allocated()/2**30, 2),
                   scope="In-memory encoded image to native CPU O/I/D masks, CUDA synchronized",
                   cases=cases)
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "cases"}))
    if not all(c["all_valid"] for c in cases):
        raise SystemExit("Invalid O/I/D output. Check each record.json")


if __name__ == "__main__":
    main()
