"""Lazy model factories shared by training, checkpoint loading and prediction.

Each entry returns a module with build(settings, grid, pretrained=...) and
encode_prompts(prompts, settings). The network separates cacheable features(rgb)
from a trainable head(features, text). A fully trainable network can use an
identity feature stage. Calling the network returns (processed_rgb, relevance).
With end-effector masks, Student renders head(features(rgb), text) itself.
"""


def _evp():
    from . import evp

    return evp


MODELS = {"evp": _evp}
