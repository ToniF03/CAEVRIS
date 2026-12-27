"""Compact PyTorch CNN for environmental sound classification."""

from __future__ import annotations

from dataclasses import dataclass

LABELS = (
    "animal_sound",
    "environmental_sound",
    "human_vocalization",
    "impact_sound",
    "mechanical_sound",
    "music_sound",
)


@dataclass(frozen=True, slots=True)
class CNNConfig:
    """Describe the input feature shape and CNN channel widths."""

    n_mels: int = 64
    n_classes: int = len(LABELS)
    channels: tuple[int, ...] = (16, 32, 64)

    def validate(self) -> None:
        """Validate model dimensions before allocating the network."""
        if self.n_mels <= 0 or self.n_classes <= 1:
            raise ValueError("n_mels must be positive and n_classes must exceed one.")
        if not self.channels or any(channel <= 0 for channel in self.channels):
            raise ValueError("channels must contain positive channel counts.")


def build_cnn(config: CNNConfig | None = None):
    """Build a compact 2D CNN; import PyTorch only when model creation is requested."""
    try:
        import torch.nn as nn
    except ImportError as error:
        raise RuntimeError(
            "PyTorch is required for the classifier. Install the optional 'ml' dependency."
        ) from error

    settings = config or CNNConfig()
    settings.validate()
    layers: list[nn.Module] = []
    input_channels = 1
    for output_channels in settings.channels:
        layers.extend(
            [
                nn.Conv2d(
                    input_channels, output_channels, kernel_size=3, padding=1, bias=False
                ),
                nn.BatchNorm2d(output_channels),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2),
            ]
        )
        input_channels = output_channels

    class EnvironmentalCNN(nn.Module):
        """Map one log-Mel spectrogram to the configured class logits."""

        def __init__(self) -> None:
            """Initialize convolutional feature extraction and classification head."""
            super().__init__()
            self.features = nn.Sequential(*layers)
            self.pool = nn.AdaptiveAvgPool2d((1, 1))
            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Dropout(p=0.25),
                nn.Linear(input_channels, settings.n_classes),
            )

        def forward(self, inputs):
            """Return unnormalized class scores for a batch of spectrograms."""
            if inputs.ndim != 4 or inputs.shape[1] != 1:
                raise ValueError(
                    "Expected input shape [batch, 1, time_frames, mel_bins]."
                )
            if inputs.shape[-1] != settings.n_mels:
                raise ValueError(f"Expected {settings.n_mels} Mel bins.")
            return self.classifier(self.pool(self.features(inputs)))

    return EnvironmentalCNN()
