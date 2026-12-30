"""Small CNN baseline for CAEVRIS environmental sound classification."""
from __future__ import annotations

import torch
from torch import nn


class EnvironmentalCNN(nn.Module):
    """Classify a single 198x64 Log-Mel feature map into environmental classes."""

    def __init__(self, num_classes: int = 8, dropout: float = 0.30) -> None:
        """Create a compact convolutional classifier with global average pooling."""
        super().__init__()
        if num_classes < 2:
            raise ValueError("num_classes must be at least 2.")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1).")
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Return unnormalized class logits for a batch of Log-Mel tensors."""
        if inputs.ndim != 4 or inputs.shape[1:] != (1, 198, 64):
            raise ValueError(
                f"Expected input shape (batch, 1, 198, 64), got {tuple(inputs.shape)}."
            )
        return self.classifier(self.features(inputs))
