"""Optuna objective for tuning the configured image classifier."""

from __future__ import annotations

import os
from typing import Any, Mapping

import torch

from src.data.dataloader import create_dataloaders
from src.models import build_model
from src.tracking.mlflow_utils import MLflowTracker
from src.training.strategy import ARCH, apply_params, optimization
from src.training.loss import build_loss
from src.training.trainer import Trainer
from src.utils.seed import set_seed


def objective(trial: Any, config: Mapping[str, Any]) -> float:
    """Train one trial and return its final validation accuracy."""
    tuning_config = dict(config.get("tuning", {}))
    data_config = dict(config["data"])
    params = {
        "batch_size": trial.suggest_categorical(
            "batch_size", tuning_config["batch_sizes"]
        )
    }
    for key in ("learning_rate", "weight_decay", "dropout", "attention_dropout"):
        params[key] = trial.suggest_float(
            key,
            tuning_config[key + "_min"],
            tuning_config[key + "_max"],
            log=key in {"learning_rate", "weight_decay"},
        )
    if tuning_config["architecture"]:
        choices = tuning_config["choices"]
        if (
            set(choices) != ARCH
            or any(
                h <= 0 or d % h
                for h in choices["num_heads"]
                for d in choices["embed_dim"]
            )
            or any(
                p <= 0 or data_config["image_size"] % p for p in choices["patch_size"]
            )
        ):
            raise ValueError("Architecture choices must be mutually compatible")
        for key, values in choices.items():
            params[key] = trial.suggest_categorical(key, values)
    config = apply_params(config, params)
    config["epochs"] = tuning_config["epochs"]
    model_config = config["model"]
    batch_size = config["batch_size"]
    set_seed(int(config.get("seed", 42)) + int(trial.number))
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    num_workers = int(
        tuning_config.get("num_workers_per_trial", data_config.get("num_workers", 4))
    )
    loaders = create_dataloaders(
        data_config=data_config,
        batch_size=int(batch_size),
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        distributed=False,
        seed=int(config.get("seed", 42)),
    )
    if model_config["num_classes"] != loaders.num_classes:
        raise ValueError("Dataset and model class counts differ")
    model = build_model(model_config).to(device)
    optimizer, scheduler = optimization(model, config)
    tracker_config = dict(config.get("mlflow", {}))
    tracker = MLflowTracker(
        enabled=bool(tracker_config.get("enabled", True)),
        tracking_uri=tracker_config.get("tracking_uri"),
        experiment_name=f"{tracker_config.get('experiment_name', 'flora-ai-vit-v1')}-tuning",
    )
    gpu_id = os.getenv("TUNING_GPU_ID")
    if not gpu_id:
        gpu_id = "cpu" if device.type == "cpu" else "visible-gpu-0"
    # MLflowTracker becomes a no-op if the remote tracking service is unavailable.
    with tracker:
        tracker.log_params(
            {
                "trial": trial.number,
                **params,
                **{f"model.{k}": v for k, v in model_config.items()},
                **{f"data.{k}": v for k, v in data_config.items()},
                "parameter_count": sum(p.numel() for p in model.parameters()),
                "optimizer": config["optimizer"],
                "classes": len(loaders.class_names),
                "epochs": int(tuning_config.get("epochs", 10)),
                "device": str(device),
                "gpu_id": gpu_id,
                "num_workers": num_workers,
            }
        )
        trainer = Trainer(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            criterion=build_loss(str(config.get("loss", "cross_entropy"))),
            device=device,
            train_loader=loaders.train,
            val_loader=loaders.validation,
            tracker=tracker,
            mixed_precision=device.type == "cuda"
            and bool(config.get("mixed_precision", True)),
            grad_clip_norm=config.get("grad_clip_norm"),
            config=config,
        )
        result = trainer.fit(epochs=int(tuning_config.get("epochs", 10)))
    return float(result["last_metrics"].get("val_accuracy", 0.0))
