"""Lazy model factories shared by training, checkpoint loading and prediction.

Each entry supplies build(settings, grid, pretrained=...). Backends with
encode_prompts fuse a vector in the head. Others condition the frozen feature
extractor on the instruction itself. Both return (processed_rgb, relevance).
"""


def _evp():
    from . import evp

    return evp


def _qwen_vl():
    from . import qwen_vl

    return qwen_vl


MODELS = {"evp": _evp, "qwen-vl-0.8b": _qwen_vl}


def batch_features(net, rgb, instruction, vector):
    """Use the same frozen features for distillation and projected predictions."""
    if vector is None:
        return net.features(rgb, instruction), None
    return net.features(rgb), vector.expand(len(rgb), -1)


def checkpoint_module(net):
    """External frozen backbones need no snapshot, even during validation."""
    return getattr(net, "checkpoint_module", net)
