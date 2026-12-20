"""Versioned, weights-only readable Flora AI dictionaries."""

from pathlib import Path
import torch

from src.training_pipeline import __version__
from src.models import build_model
from src.data.transforms import preprocessing


def metadata(config):
    names = config["class_names"]
    model = config["model"]
    spec = preprocessing(config["data"])
    if (
        model["name"] != "vision-transformer"
        or model["image_size"] != spec["image_size"]
        or model["in_channels"] != spec["image_channels"]
        or len(set(names)) != len(names)
        or len(names) != model["num_classes"]
        or list(names) != config["data"].get("class_names", list(names))
    ):
        raise ValueError("Incompatible ViT preprocessing or class mapping")
    return dict(
        format_version=1,
        architecture_version=1,
        training_version=__version__,
        model=model,
        preprocessing=spec,
        class_names=names,
        class_to_idx={name: i for i, name in enumerate(names)},
    )


def read(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("format_version") != 1 or state.get("architecture_version") != 1:
        raise ValueError("Expected Flora AI ViT v1. Retrain legacy CNN checkpoints.")
    config = state.get("config") or dict(
        model=state["model"],
        data=state["preprocessing"],
        class_names=state["class_names"],
    )
    for key, value in metadata(config).items():
        if key != "training_version" and value != state[key]:
            raise ValueError(f"Incompatible artifact field: {key}")
    return state


def reconstruct(path):
    state = read(path)
    model = build_model(state["model"])
    model.load_state_dict(state["model_state_dict"])
    return model.eval(), state


def export(state, directory):
    portable = {
        **metadata(state["config"]),
        "model_state_dict": state["model_state_dict"],
    }
    Path(directory).mkdir(parents=True, exist_ok=True)
    torch.save(portable, Path(directory) / "model.pt")
