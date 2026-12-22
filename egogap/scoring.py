"""Compute scores within a cell only. Never fabricate missing letter logits."""

import math


def score_letter_probs(logprobs, cfg):
    missing = [k for k in cfg.levels if logprobs.get(k) is None or not math.isfinite(logprobs[k])]
    mass = sum(math.exp(min(0.0, logprobs[k])) for k in cfg.levels if k not in missing)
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
        probs = [math.exp(min(0.0, logprobs[k])) / mass for k in cfg.levels]
        result["probs"] = dict(zip(cfg.levels, probs, strict=True))
        result["entropy"] = -sum(p * math.log(p) for p in probs if p > 0)
        if reason is None:
            result["score"] = min(1.0, sum(p * w for p, w in zip(probs, cfg.weights, strict=True)))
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
