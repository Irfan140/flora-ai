# Flora AI

Flora AI is a flower classification project for daisies, dandelions, roses, sunflowers and tulips. The goal is to let someone submit a photo and get a species prediction.

## What ships in v1.0.0

The [training component](training/README.md) turns labeled images into a versioned Vision Transformer artifact. PyTorch trains the model, Optuna selects hyperparameters on validation images, and MLflow tracks experiments locally or on DagsHub. Training supports CPU, one GPU and distributed GPUs.

The planned inference service will load the artifact and supply predictions to a future frontend. This release includes the training pipeline only. It contains no trained weights or benchmark results.

## Repository guide

- [Configuration](training/configs) controls data, architecture and optimization.
- [Source](training/src) implements the pipeline behind the training, tuning and evaluation commands.
- [Kaggle notebook](training/kaggle/kaggle_train.ipynb) runs the workflow on two T4s.
- [Tests](training/tests) use temporary synthetic images.
- [Release and migration notes](CHANGELOG.md) explain compatibility changes.

Start with the [training guide](training/README.md). Contributors should read [AGENTS.md](AGENTS.md).
