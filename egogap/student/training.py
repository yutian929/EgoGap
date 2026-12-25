"""Distill valid Teacher scores. Only the frozen feature stage is cached."""

import copy
import math

import torch

from .registry import batch_features, checkpoint_module


@torch.no_grad()
def cache_features(network, episodes, prompts, device, batch_size, *, flip=False):
    """Stream source images once. Keep features in host RAM instead of GPU memory."""
    network.eval()
    count = sum(len(item.rows) for item in episodes)
    total = count * (2 if flip else 1)
    features = None
    texts, scores, masks = [], [], []
    orientations = (False, True) if flip else (False,)
    start = 0
    for item in episodes:
        vector = prompts[item.instruction]
        if vector is not None:
            vector = vector.cpu()
        for rgb, y, valid in item.batches(batch_size):
            x = torch.from_numpy(rgb).to(device).permute(0, 3, 1, 2).float() / 255
            for mirrored in orientations:
                z, text = batch_features(
                    network, x.flip(-1) if mirrored else x, item.instruction, vector
                )
                if features is None:
                    features = torch.empty((total, *z.shape[1:]), dtype=z.dtype, device="cpu")
                features[start : start + len(x)].copy_(z)
                if text is not None:
                    texts.append(text)
                target, mask = torch.from_numpy(y).float(), torch.from_numpy(valid)
                scores.append(target.flip(-1) if mirrored else target)
                masks.append(mask.flip(-1) if mirrored else mask)
                start += len(x)
    if start != total:
        raise ValueError("Decoded frame count does not match Teacher labels")
    return features, torch.cat(texts) if texts else None, torch.cat(scores), torch.cat(masks)


def run_epoch(net, data, order, device, batch_size, optimizer=None):
    net.train(optimizer is not None)
    squared = absolute = 0.0
    count = 0
    with torch.set_grad_enabled(optimizer is not None):
        for ids in order.split(batch_size):
            features, texts, scores, valid = (
                None if a is None else a[ids].to(device) for a in data
            )
            pred = net.head(features, texts)
            # Index before subtraction. Invalid Teacher scores can contain NaN.
            error = pred[valid] - scores[valid]
            loss = error.square().mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite Student loss")
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            squared += loss.item() * error.numel()
            absolute += error.detach().abs().sum().item()
            count += error.numel()
    return {"mse": squared / count, "mae": absolute / count}


def fit(net, train, validation, prompts, device, cfg):
    """Select by validation MSE if supplied. Otherwise retain the final epoch."""
    data = cache_features(net, train, prompts, device, cfg.batch_size, flip=cfg.flip)
    if validation:
        dev = cache_features(net, validation, prompts, device, cfg.batch_size)
    parameters = [p for p in net.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=cfg.lr, weight_decay=cfg.weight_decay)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, cfg.epochs, eta_min=min(1e-4, cfg.lr)
    )
    rng = torch.Generator().manual_seed(cfg.seed)
    best = math.inf
    selected = cfg.epochs
    history = []
    for epoch in range(1, cfg.epochs + 1):
        order = torch.randperm(len(data[0]), generator=rng)
        metrics = run_epoch(net, data, order, device, cfg.batch_size, optimizer)
        schedule.step()
        row = {"epoch": epoch, "train": metrics}
        if validation:
            row["validation"] = run_epoch(
                net, dev, torch.arange(len(dev[0])), device, cfg.batch_size
            )
            if row["validation"]["mse"] < best:
                best = row["validation"]["mse"]
                selected = epoch
                weights = copy.deepcopy(checkpoint_module(net).state_dict())
        history.append(row)
    if validation:
        checkpoint_module(net).load_state_dict(weights)
    return {
        "train_frames": sum(len(item.rows) for item in train),
        "validation_frames": sum(len(item.rows) for item in validation),
        "trainable": sum(p.numel() for p in parameters),
        "parameters": sum(p.numel() for p in net.parameters()),
        "selected_epoch": selected,
        "history": history,
    }
