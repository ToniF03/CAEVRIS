from pathlib import Path

import torch


def main() -> None:
    """Convert the legacy PANNs checkpoint to modern PyTorch format."""

    checkpoint_path = (
        Path.home()
        / "panns_data"
        / "Cnn14_mAP=0.431.pth"
    )

    backup_path = checkpoint_path.with_suffix(".legacy.pth")
    converted_path = checkpoint_path.with_suffix(".converted.pth")

    if not checkpoint_path.exists():
        raise FileNotFoundError(checkpoint_path)

    print(f"Loading: {checkpoint_path}")

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    print("Saving converted checkpoint...")

    torch.save(
        checkpoint,
        converted_path,
        _use_new_zipfile_serialization=True,
    )

    print(f"Converted checkpoint: {converted_path}")
    print(f"Original checkpoint preserved: {checkpoint_path}")


if __name__ == "__main__":
    main()