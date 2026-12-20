"""Shared final and trial optimization policy."""

import math
import torch

ARCH = {"embed_dim", "depth", "num_heads", "mlp_ratio", "patch_size"}
MODEL = ARCH | {"dropout", "attention_dropout"}


def apply_params(config: dict, params: dict) -> dict:
    unknown = params.keys() - MODEL - {"learning_rate", "batch_size", "weight_decay"}
    if unknown:
        raise ValueError(f"Unknown parameters: {unknown}")
    model = {**config["model"], **{k: v for k, v in params.items() if k in MODEL}}
    return {
        **config,
        **{k: v for k, v in params.items() if k not in MODEL},
        "model": model,
    }


def optimization(model, config):
    epochs = config["epochs"]
    warmup = config["warmup_epochs"]
    if epochs < 1 or warmup < 0:
        raise ValueError("Invalid epoch count or warmup")
    warmup = min(warmup, epochs - 1)

    def factor(i):
        if i < warmup:
            return (i + 1) / (warmup + 1)
        return (1 + math.cos(math.pi * (i - warmup) / (epochs - warmup))) / 2

    cls = {"adamw": torch.optim.AdamW, "adam": torch.optim.Adam}[
        config["optimizer"].lower()
    ]
    optimizer = cls(
        model.parameters(),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"],
    )
    return optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
