# Flora AI contributor guide

Work from training/ for the independent PyTorch component. Keep train.py, tune.py and evaluate.py thin. Under src/, data owns Kaggle discovery and transforms, models owns the custom pre-norm ViT factory, training owns optimization and artifacts, tuning owns trial objectives, evaluation owns metrics, tracking owns MLflow and utils owns configuration and DDP.

Keep irfan140/5-flowers paths in configs/data.yaml. Preserve daisy, dandelion, rose, sunflower and tulip, seeded 80/10/10 holdouts and training-only augmentation. Keep dimensions consistent with configs/model.yaml. Store optimization and search settings in configs/train.yaml. Preserve global batch semantics, rank-zero writes, artifact versioning and held-out test isolation.

Use four spaces, snake_case functions, PascalCase classes and clear type hints. Run uv sync --locked, then uv run python train.py, uv run python tune.py or uv run python evaluate.py as appropriate. For changes run uv run python -m compileall -q train.py tune.py evaluate.py src tests and uv run python -m unittest discover -s tests -v. Prefer synthetic fixtures. Report hardware limits.

Use feature branches, Conventional Commits and reviewed PRs with validation results. Keep secrets in training/.env or Kaggle Secrets. Commit only placeholder examples and clean notebooks. Exclude datasets, experiments, outputs and weights. Keep future services independent.
