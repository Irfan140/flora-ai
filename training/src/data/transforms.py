"""ImageFolder decodes RGB before these transforms."""

from torchvision import transforms as T


def preprocessing(data: dict) -> dict:
    if data["image_channels"] != 3 or len(data["mean"]) != 3 or len(data["std"]) != 3:
        raise ValueError("Expected RGB normalization")
    if any(s <= 0 for s in data["std"]):
        raise ValueError("Normalization scales must be positive")
    return dict(
        mode="RGB",
        resize="bilinear",
        scale=1 / 255,
        **{k: data[k] for k in ("image_size", "image_channels", "mean", "std")},
    )


def get_image_transform(data: dict, training: bool = False):
    size = preprocessing(data)["image_size"]
    steps = [T.Resize((size, size), antialias=True)]
    if training and data.get("augment"):
        steps = [
            T.RandomResizedCrop(size, scale=(0.75, 1.0)),
            T.RandomHorizontalFlip(),
            T.ColorJitter(brightness=0.15, contrast=0.15),
        ]
    return T.Compose([*steps, T.ToTensor(), T.Normalize(data["mean"], data["std"])])
