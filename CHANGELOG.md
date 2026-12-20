# Flora AI v1.0.0 — Vision Transformer Training Pipeline

Flora AI introduces an independent PyTorch training component. GitHub moved from flowers-image-classification to flora-ai. This is a training pipeline release without trained weights.

## Added and changed

- Replaced the custom CNN with a configurable, pre-normalized Vision Transformer trained from scratch.
- Added training-only augmentation, AdamW warmup and cosine scheduling, ViT-specific Optuna studies and optional architecture search.
- Adapted parallel tuning, distributed multi-GPU training, resumable checkpoints and MLflow/DagsHub tracking.
- Added per-class evaluation, confusion matrices and portable model.pt exports with versioned preprocessing and labels.
- Updated the manual Kaggle workflow, automated CPU tests and component documentation.

## Breaking changes and migration

Update your remote with `git remote set-url origin https://github.com/Irfan140/flora-ai.git`. Enter training/ and run `uv sync --locked`. Move local credentials into training/.env and reimport training/kaggle/kaggle_train.ipynb. Keep the original DagsHub destination. Start a new study and retrain. CNN checkpoints, old parameter files and journals are incompatible. Outputs now use outputs/vit-v1 and experiments/vit-v1.

## Known limitations

Synthetic CPU checks include two-process Gloo. Full flower training, CUDA mixed precision, NCCL, dual T4 execution and live tracking remain unverified. The inference service and frontend are planned for future releases.
