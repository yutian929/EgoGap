"""Compute scores within a cell only. Never fabricate missing letter logits."""

import math

import numpy as np

from ..end_effector import end_effector_cells

# The prompt requires a single No/Yes token. This order also defines probabilities.npy.
ANSWERS = ("No", "Yes")


def score_letter_probs(logprobs, cfg):
    missing = [k for k in ANSWERS if logprobs.get(k) is None or not math.isfinite(logprobs[k])]
    mass = sum(math.exp(min(0.0, logprobs[k])) for k in ANSWERS if k not in missing)
    reason = None
    if missing:
        reason = "missing_letters"
    elif mass < cfg.min_probability_mass or mass <= 0:
        reason = "low_probability_mass"
    elif mass > 1.0001 or max(logprobs.values()) > 0.0001:
        reason = "invalid_logprobs"
    result = {
        "abcde_mass": mass,
        "missing_letters": missing,
        "error": reason,
        "valid": reason is None,
        "probs": None,
        "score": None,
        "entropy": None,
    }
    if mass > 0 and not missing:
        probs = [math.exp(min(0.0, logprobs[k])) / mass for k in ANSWERS]
        result["probs"] = dict(zip(ANSWERS, probs, strict=True))
        result["entropy"] = -sum(p * math.log(p) for p in probs if p > 0)
        if reason is None:
            result["score"] = result["probs"]["Yes"]
    return result


def extract(output, letter_ids, config):
    seq = output.outputs[0]
    first = seq.logprobs[0] if seq.logprobs else {}
    lps = {}
    for ch, token in letter_ids.items():
        lp = float(first[token].logprob) if token in first else None
        lps[ch] = lp if lp is not None and math.isfinite(lp) else None
    result = score_letter_probs(lps, config.teacher.scoring)
    if config.output.save_raw_logprobs:
        result["raw_logprobs"] = lps
    result.update(
        top_text=seq.text.strip(),
        prompt_tokens=len(output.prompt_token_ids),
        num_cached_tokens=getattr(output, "num_cached_tokens", None),
    )
    return result


def frame_labels(index, answers, grid, settings, end_effector_mask=None):
    """Keep unmodified probabilities and record which cells became positive labels."""
    records = [{"frame": index, **grid.cell(k), **answer} for k, answer in enumerate(answers)]
    scores = np.array([r["score"] for r in records], dtype=np.float32).reshape(grid.shape)
    raw, cells = scores, None
    if settings.enabled:
        cells = end_effector_cells(end_effector_mask, grid.shape, margin_px=settings.margin_px)
        scores = np.where(cells, 1.0, raw)
        for k in np.flatnonzero(cells):
            record = records[k]
            record.update(
                end_effector=True,
                raw_score=record["score"],
                raw_valid=record["valid"],
                raw_error=record["error"],
                score=1.0,
                valid=True,
                error=None,
            )
    valid = np.isfinite(scores)
    return records, raw, scores, valid, cells
