"""Evaluate a saved checkpoint on the configured Kaggle test split."""

import argparse
import json

from src.data.dataloader import create_dataloaders
from src.evaluation.evaluate import evaluate_model
from src.training.artifacts import reconstruct, export
from pathlib import Path
from src.tracking.mlflow_utils import load_environment

from src.training.loss import build_loss
from src.utils.config import load_pipeline_config
from src.utils.device import get_device


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate a configured image classifier."
    )
    parser.add_argument("--config", default="configs/train.yaml")
    parser.add_argument("--checkpoint", default=None)
    args = parser.parse_args()

    load_environment()
    config = load_pipeline_config(args.config)
    device = get_device(str(config.get("device", "auto")))
    data_config = config["data"]
    path = args.checkpoint or Path(config["checkpoint_dir"]) / "best.pth"
    model, checkpoint = reconstruct(path)
    saved = checkpoint.get("config")
    if saved:
        if saved["data"]["kaggle_dataset"] != data_config["kaggle_dataset"]:
            raise ValueError("Dataset ID differs from training")
        config["seed"] = saved["seed"]
        for key in ("validation_split", "test_split"):
            data_config[key] = saved["data"][key]
    data_config.update(checkpoint["preprocessing"])
    data_config["class_names"] = checkpoint["class_names"]
    loaders = create_dataloaders(
        data_config=data_config,
        batch_size=int(config.get("batch_size", 128)),
        num_workers=int(data_config.get("num_workers", 4)),
        pin_memory=bool(data_config.get("pin_memory", device.type == "cuda")),
        distributed=False,
        seed=int(config.get("seed", 42)),
    )
    if tuple(checkpoint["class_names"]) != loaders.class_names:
        raise ValueError("Dataset and checkpoint classes disagree")
    model.to(device)
    metrics = evaluate_model(
        model,
        loaders.test,
        device,
        classes=loaders.class_names,
        criterion=build_loss(str(config.get("loss", "cross_entropy"))),
    )
    output = Path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    if saved:
        export(checkpoint, output)
    (output / "test.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
