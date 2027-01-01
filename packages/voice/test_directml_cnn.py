
"""Test EnvironmentalCNN forward and backward passes on DirectML."""

import torch
import torch_directml

from caevris_voice.environmental.model_v03 import EnvironmentalCNN


def main() -> None:
    """Run a complete model training-step compatibility test."""
    device = torch_directml.device()
    model = EnvironmentalCNN(num_classes=8).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    inputs = torch.randn(4, 1, 198, 64, device=device)
    targets = torch.tensor([0, 1, 2, 3], device=device)

    model.train()
    optimizer.zero_grad(set_to_none=True)

    outputs = model(inputs)
    loss = torch.nn.functional.cross_entropy(outputs, targets)

    loss.backward()
    optimizer.step()

    print(f"Device: {device}")
    print(f"Output shape: {tuple(outputs.shape)}")
    print(f"Loss: {loss.item():.6f}")
    print("Forward pass: OK")
    print("Backward pass: OK")
    print("Optimizer step: OK")


if __name__ == "__main__":
    main()
