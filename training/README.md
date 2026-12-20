# Flora AI training 1.0.0

## Installation

From a Linux shell with uv installed, clone the release. Run all subsequent commands from the training directory.

```bash
git clone --branch v1.0.0 https://github.com/Irfan140/flora-ai.git
cd flora-ai/training
uv sync --locked
cp .env.example .env
```

The local distribution is flora-ai-training and uses Python 3.13. Kaggle uses requirements.txt with the runtime's existing CUDA packages. Check device visibility with `uv run python -c "import torch; print(torch.cuda.device_count())"` locally.

## Data and reproducibility

[5-Flowers](https://www.kaggle.com/datasets/irfan140/5-flowers) is a cleaned copy of [imsparsh's dataset](https://www.kaggle.com/datasets/imsparsh/flowers-dataset), CC0-1.0. In configs/data.yaml, the ID irfan140/5-flowers drives automatic download. Set KAGGLE_API_TOKEN in .env if authentication is needed.

The loader searches nested directories for flowers/{daisy,dandelion,rose,sunflower,tulip} containing JPGs. Explicit train, validation and test folders must share the same classes. Missing holdouts come from training images. With unsplit data, seed 42 assigns approximately 80/10/10 by image count. Preserve the original files, order, seed, lockfile and configuration for comparisons. Parallel trial ordering and resumed random augmentation can vary.

ImageFolder converts to RGB. Training uses random resized crops, flips and brightness/contrast jitter when augment is true. Evaluation uses bilinear square resize. Both scale to [0,1] and normalize with mean [0.485,0.456,0.406] and standard deviation [0.229,0.224,0.225].

## Model and training

configs/model.yaml defines a randomly initialized pre-norm ViT. A stride-16 convolution produces 64 patches from 128×128 RGB images. A learned CLS token and positions feed six blocks of width 192, three heads, GELU MLP ratio 4 and separate dropout and attention dropout of 0.1. Layer normalization and a linear head produce five raw logits. The baseline has 2,830,853 parameters. Keep image dimensions consistent with data.yaml. Patch size must divide image size and heads must divide width.

Choose a fixed run or tuning followed by final training. Both write to the same output directory, so archive prior runs first.

```bash
uv run python train.py --config configs/train.yaml
uv run python tune.py --config configs/train.yaml
```

configs/train.yaml sets 30 epochs, AdamW at 0.0003, weight decay 0.01, three warmup epochs followed by cosine decay, gradient norm clipping at 1 and CUDA mixed precision. The loss is cross entropy. These settings are starting points.

Training automatically launches DDP across visible GPUs. Global batch 64 means 32 images per rank on two GPUs. Rank zero saves checkpoints and logs metrics. Use --no-ddp for one process. An explicit alternative is `uv run torchrun --standalone --nproc_per_node=2 train.py --config configs/train.yaml`.

## Optuna and recovery

Launch tune.py once. One worker per GPU optimizes last-epoch validation accuracy, with sequential CPU fallback. Twelve trials of ten epochs reduce the previous 40-trial compute budget. Trial settings include learning rate, batch size, weight decay and both dropouts. Enable tuning.architecture to also search width, depth, heads, MLP ratio and patch size. Every listed width must support every listed head count. Smaller patches increase attention memory. Reduce batch sizes if memory runs out.

Workers restart up to max_worker_restarts. Review failed trials before using results. If none succeed the coordinator falls back to base settings. Preserve experiments/vit-v1/optuna.log between sessions. After stopping old workers, resume with unchanged search settings. Use --resume-study NAME for a specific study. To separate tuning and training use the last two commands.

```bash
uv run python tune.py --resume
uv run python tune.py --skip-final-training
uv run python train.py --params-file experiments/vit-v1/best_params.json
```

## Evaluation and artifacts

Full checkpoints under outputs/vit-v1/checkpoints include unwrapped weights, optimizer, scheduler, scaler, epoch, best metric and resolved configuration. Keep best.pth alongside last.pth when moving a run. Periodic files are saved every five epochs. Resume uses the original training horizon and schedule.

```bash
uv run python train.py --resume outputs/vit-v1/checkpoints/last.pth
uv run python evaluate.py --config configs/train.yaml --checkpoint outputs/vit-v1/checkpoints/best.pth
```

Evaluate after model selection. The evaluator restores the saved architecture, normalization and split settings. outputs/vit-v1/test.json contains test loss, accuracy, macro precision, recall and F1, per-class scores and support, and a confusion matrix with true rows and predicted columns in class order.

Evaluation of a full checkpoint also writes outputs/vit-v1/model.pt. This PyTorch dictionary uses format_version 1 and architecture_version 1. It holds training_version, model_state_dict, model (all ViT arguments including name), preprocessing (RGB, size, channels, resize, scale, mean and std), class_names and class_to_idx. No optimizer or dataset is required to reconstruct it.

```python
from src.training.artifacts import reconstruct
from src.data.transforms import get_image_transform

model, artifact = reconstruct("outputs/vit-v1/model.pt")
transform = get_image_transform(artifact["preprocessing"])
```

Use RGB PIL inputs. The loader uses weights_only=True and validates metadata. Legacy CNN weights require the historical code or fresh ViT training.

## MLflow and Kaggle

Local MLflow uses experiments/vit-v1/mlflow.db and mlruns. For DagsHub set MLFLOW_TRACKING_URI to the repository MLflow URL, MLFLOW_TRACKING_USERNAME to your account and MLFLOW_TRACKING_PASSWORD to a write token. Leave MLFLOW_EXPERIMENT_NAME unset for separate flora-ai-vit-v1 and flora-ai-vit-v1-tuning experiments. Tracking errors issue a warning and training continues. Check local checkpoints if uploads fail.

Import kaggle/kaggle_train.ipynb manually into a fresh Kaggle notebook. Enable Internet, select GPU T4 x2 and attach DAGSHUB_TOKEN in Secrets. Attach KAGGLE_API_TOKEN if required. The existing DagsHub destination irfanmehmud140/flowers-image-classification remains independent of GitHub. Run all cells to clone the tag, install dependencies, download data, tune, train, evaluate and export. Save /kaggle/working/outputs/vit-v1 and /kaggle/working/flora-ai/training/experiments/vit-v1 before ending the session. If rerunning in an existing session, confirm the checkout version.

## Validation

```bash
uv run python -m compileall -q train.py tune.py evaluate.py src tests
uv run python -m unittest discover -s tests -v
```

Synthetic fixtures exercise the model and checkpoint lifecycle without downloading flowers. Confirm CUDA, NCCL, secrets and remote uploads on Kaggle separately.
