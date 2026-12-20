"""Pre-normalized Vision Transformer for square images."""

import math

import torch
from torch import nn


class PatchEmbedding(nn.Module):
    def __init__(self, channels, width, patch):
        super().__init__()
        self.projection = nn.Conv2d(channels, width, patch, stride=patch)

    def forward(self, images):
        return self.projection(images).flatten(2).transpose(1, 2)


class EncoderBlock(nn.Module):
    def __init__(self, width, heads, hidden, dropout, attention_dropout):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(
            width, heads, dropout=attention_dropout, batch_first=True
        )
        self.dropout = nn.Dropout(dropout)
        self.mlp = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, width),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        q = self.norm(x)
        x = x + self.dropout(self.attention(q, q, q, need_weights=False)[0])
        return x + self.mlp(x)


class VisionTransformer(nn.Module):
    def __init__(
        self,
        *,
        image_size: int,
        patch_size: int,
        in_channels: int,
        num_classes: int,
        embed_dim: int,
        depth: int,
        num_heads: int,
        mlp_ratio: float,
        dropout: float,
        attention_dropout: float,
    ):
        super().__init__()
        dimensions = (
            image_size,
            patch_size,
            in_channels,
            num_classes,
            embed_dim,
            depth,
            num_heads,
        )
        if any(type(n) is not int or n <= 0 for n in dimensions):
            raise ValueError("ViT dimensions must be positive integers")
        if image_size % patch_size or embed_dim % num_heads:
            raise ValueError(
                "patch_size must divide image_size and num_heads must divide embed_dim"
            )
        if not math.isfinite(mlp_ratio) or embed_dim * mlp_ratio < 1:
            raise ValueError("Invalid MLP width")
        if not all(0 <= p < 1 for p in (dropout, attention_dropout)):
            raise ValueError("Dropout must be in [0, 1)")
        self.input_shape = (in_channels, image_size, image_size)
        self.num_classes = num_classes
        self.patch = PatchEmbedding(in_channels, embed_dim, patch_size)
        self.cls = nn.Parameter(torch.empty(1, 1, embed_dim))
        self.position = nn.Parameter(
            torch.empty(1, (image_size // patch_size) ** 2 + 1, embed_dim)
        )
        self.dropout = nn.Dropout(dropout)
        self.blocks = nn.Sequential(
            *(
                EncoderBlock(
                    embed_dim,
                    num_heads,
                    int(embed_dim * mlp_ratio),
                    dropout,
                    attention_dropout,
                )
                for _ in range(depth)
            )
        )
        self.head = nn.Sequential(
            nn.LayerNorm(embed_dim), nn.Linear(embed_dim, num_classes)
        )
        for parameter in (self.cls, self.position):
            nn.init.trunc_normal_(parameter, std=0.02)
        for layer in self.modules():
            if isinstance(layer, (nn.Linear, nn.Conv2d)):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        if (
            images.ndim != 4
            or images.shape[1:] != self.input_shape
            or not images.size(0)
        ):
            raise ValueError(f"Expected nonempty batch with CHW {self.input_shape}")
        tokens = torch.cat(
            (self.cls.expand(images.size(0), -1, -1), self.patch(images)), dim=1
        )
        return self.head(self.blocks(self.dropout(tokens + self.position))[:, 0])


def build_model(config: dict) -> VisionTransformer:
    params = dict(config)
    if params.pop("name", None) != "vision-transformer":
        raise ValueError(
            "Expected vision-transformer metadata. Retrain legacy CNN models."
        )
    return VisionTransformer(**params)
