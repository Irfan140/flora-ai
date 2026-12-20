import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
import yaml
from PIL import Image

import evaluate
from train import run_training
from src.data.dataset import get_image_datasets
from src.models import build_model
from src.training.artifacts import reconstruct, read
from src.training.strategy import apply_params, optimization
from src.utils.config import load_pipeline_config

torch.set_num_threads(1)
BASE = load_pipeline_config("configs/train.yaml")


def fixture(root):
    data = dict(
        BASE["data"],
        data_dir=str(root / "images"),
        num_workers=0,
        pin_memory=False,
        auto_download=False,
        image_size=16,
    )
    for name in data["class_names"]:
        folder = root / "images" / name
        folder.mkdir(parents=True)
        for i in range(6):
            Image.new("RGB", (20, 20), (i, 10, 20)).save(folder / f"{i}.jpg")
    model = dict(BASE["model"], image_size=16, patch_size=8, depth=1, embed_dim=12)
    config = dict(
        BASE,
        epochs=2,
        batch_size=8,
        checkpoint_every=1,
        output_dir=str(root),
        checkpoint_dir=str(root / "checkpoints"),
        mlflow={"enabled": False, "tracking_uri": str(root / "logs")},
        data_config=str(root / "data.yaml"),
        model_config=str(root / "model.yaml"),
    )
    config["tuning"] = dict(
        config["tuning"],
        n_trials=1,
        epochs=1,
        journal_path=str(root / "study.log"),
        best_params_path=str(root / "best.json"),
    )
    for key, value in zip(("data", "model", "train"), (data, model, config)):
        (root / f"{key}.yaml").write_text(yaml.safe_dump(value))
    return str(root / "train.yaml")


class Pipeline(unittest.TestCase):
    def test_tokens(self):
        model = build_model(BASE["model"])
        print(
            "Trainable parameters",
            sum(p.numel() for p in model.parameters() if p.requires_grad),
        )
        x = torch.randn(2, 3, 128, 128)
        self.assertEqual(model.patch(x).shape, (2, 64, 192))
        self.assertEqual(model.position.shape, (1, 65, 192))
        self.assertEqual(model.blocks[0].attention.num_heads, 3)
        y = model(x)
        self.assertEqual(y.shape, (2, 5))
        torch.nn.functional.cross_entropy(y, torch.tensor([1, 2])).backward()
        self.assertGreater(model.cls.grad.abs().sum(), 0)
        with self.assertRaises(ValueError):
            model(x[:, :, :64])

    def test_invalid(self):
        for key, value in dict(
            depth=0, patch_size=7, num_heads=5, dropout=-1, attention_dropout=1
        ).items():
            with self.assertRaises(ValueError):
                build_model(dict(BASE["model"], **{key: value}))

    def test_params(self):
        self.assertTrue(Path(BASE["checkpoint_dir"]).is_absolute())
        config = apply_params(
            BASE,
            dict(
                embed_dim=144,
                depth=2,
                num_heads=4,
                patch_size=32,
                mlp_ratio=2,
                attention_dropout=0.2,
                dropout=0.2,
                learning_rate=0.001,
            ),
        )
        model = build_model(config["model"])
        self.assertEqual(len(model.blocks), 2)
        optimizer, scheduler = optimization(model, config)
        self.assertIsInstance(optimizer, torch.optim.AdamW)
        self.assertEqual(scheduler.base_lrs, [0.001])

    def test_pipeline(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = fixture(root)
            data = get_image_datasets(load_pipeline_config(path)["data"])
            self.assertEqual(list(data.class_names), BASE["data"]["class_names"])
            self.assertIsNot(data.train.dataset, data.validation.dataset)
            self.assertFalse(set(data.train.indices) & set(data.test.indices))
            run_training(path, {"dropout": 0.12})
            checkpoint = root / "checkpoints" / "best.pth"
            first = root / "checkpoints" / "checkpoint_epoch_1.pth"
            last = root / "checkpoints" / "last.pth"
            expected = read(last)["scheduler_state_dict"]
            result = run_training(path, resume=str(first))
            self.assertEqual(len(result["history"]), 1)
            self.assertEqual(read(last)["scheduler_state_dict"], expected)
            with patch("sys.argv", ["evaluate", "--config", path]):
                evaluate.main()
            self.assertEqual(
                len(json.loads((root / "test.json").read_text())["per_class"]), 5
            )
            model, _ = reconstruct(checkpoint)
            portable, state = reconstruct(root / "model.pt")
            self.assertNotIn("optimizer_state_dict", state)
            self.assertEqual(state["model"]["dropout"], 0.12)
            x = torch.randn(2, 3, 16, 16)
            torch.testing.assert_close(model(x), portable(x))

    def test_optuna_architecture(self):
        from optuna.trial import FixedTrial
        from src.tuning.objective import objective

        with TemporaryDirectory() as tmp:
            config = load_pipeline_config(fixture(Path(tmp)))
            params = dict(
                embed_dim=12, depth=2, num_heads=3, patch_size=8, mlp_ratio=2.0
            )
            config["tuning"].update(
                architecture=True,
                num_workers_per_trial=0,
                choices={k: [v] for k, v in params.items()},
            )
            trial = FixedTrial(
                dict(
                    params,
                    batch_size=32,
                    learning_rate=0.0002,
                    weight_decay=0.01,
                    dropout=0.2,
                    attention_dropout=0.1,
                )
            )
            with patch(
                "src.tuning.objective.build_model", wraps=build_model
            ) as factory:
                objective(trial, config)
                self.assertEqual(
                    factory.call_args.args[0],
                    apply_params(config, trial.params)["model"],
                )

    def test_legacy(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "old.pth"
            torch.save({"model_state_dict": {}}, path)
            with self.assertRaisesRegex(ValueError, "CNN"):
                read(path)
