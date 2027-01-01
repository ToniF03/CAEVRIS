"""Compare CPU and DirectML training-step performance for EnvironmentalCNN."""

from __future__ import annotations

import gc
import statistics
import time
import warnings

import torch
import torch_directml

from caevris_voice.environmental.model_v03 import EnvironmentalCNN


BATCH_SIZES = (8, 16, 32)
OPTIMIZER_MODES = (
    ("default", None),
    ("foreach_false", False),
)
WARMUP_STEPS = 5
MEASURED_STEPS = 25


def synchronize_if_needed(device_name: str, loss: torch.Tensor) -> None:
    """Force completion of queued work before recording a step duration."""
    # Reading a scalar from a DirectML tensor synchronizes queued device work.
    # This also works for CPU tensors and avoids relying on private APIs.
    _ = float(loss.detach().item())


def run_benchmark(
    device: torch.device,
    device_label: str,
    batch_size: int,
    optimizer_name: str,
    foreach: bool | None,
) -> dict[str, float | str | int]:
    """Measure median and mean training-step time for one configuration."""
    torch.manual_seed(20270101)

    model = EnvironmentalCNN(num_classes=8).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-3,
        foreach=foreach,
    )

    inputs = torch.randn(batch_size, 1, 198, 64, device=device)
    targets = torch.randint(0, 8, (batch_size,), device=device)

    def training_step() -> None:
        """Execute one forward, backward, and optimizer step."""
        optimizer.zero_grad(set_to_none=True)
        outputs = model(inputs)
        loss = torch.nn.functional.cross_entropy(outputs, targets)
        loss.backward()
        optimizer.step()
        synchronize_if_needed(device_label, loss)

    model.train()
    for _ in range(WARMUP_STEPS):
        training_step()

    durations: list[float] = []
    for _ in range(MEASURED_STEPS):
        started = time.perf_counter()
        training_step()
        durations.append((time.perf_counter() - started) * 1000.0)

    result = {
        "device": device_label,
        "batch_size": batch_size,
        "optimizer": optimizer_name,
        "mean_ms": statistics.mean(durations),
        "median_ms": statistics.median(durations),
        "min_ms": min(durations),
    }

    del inputs, targets, optimizer, model
    gc.collect()
    if device_label == "DirectML":
        # The scalar read above synchronizes each step; collect Python objects
        # before creating the next DirectML model.
        gc.collect()

    return result


def main() -> None:
    """Run all CPU and DirectML benchmark configurations."""
    devices: list[tuple[str, torch.device]] = [
        ("CPU", torch.device("cpu")),
        ("DirectML", torch_directml.device()),
    ]

    results: list[dict[str, float | str | int]] = []
    total = len(devices) * len(BATCH_SIZES) * len(OPTIMIZER_MODES)
    current = 0

    print("EnvironmentalCNN benchmark")
    print(f"Warm-up steps: {WARMUP_STEPS}; measured steps: {MEASURED_STEPS}")
    print("Timing includes forward, backward, and AdamW optimizer step.")
    print("Each measured step synchronizes by reading the loss scalar.")
    print()

    for device_label, device in devices:
        for batch_size in BATCH_SIZES:
            for optimizer_name, foreach in OPTIMIZER_MODES:
                current += 1
                print(
                    f"[{current}/{total}] {device_label}, batch={batch_size}, "
                    f"optimizer={optimizer_name} ...",
                    flush=True,
                )
                try:
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter("always")
                        result = run_benchmark(
                            device,
                            device_label,
                            batch_size,
                            optimizer_name,
                            foreach,
                        )
                    result["warnings"] = " | ".join(
                        str(item.message) for item in caught
                    )
                    results.append(result)
                    print(
                        f"  median={result['median_ms']:.2f} ms, "
                        f"mean={result['mean_ms']:.2f} ms"
                    )
                    if result["warnings"]:
                        print(f"  warning: {result['warnings']}")
                except Exception as exc:
                    print(f"  FAILED: {type(exc).__name__}: {exc}")
                    results.append(
                        {
                            "device": device_label,
                            "batch_size": batch_size,
                            "optimizer": optimizer_name,
                            "mean_ms": float("nan"),
                            "median_ms": float("nan"),
                            "min_ms": float("nan"),
                            "warnings": f"FAILED: {type(exc).__name__}: {exc}",
                        }
                    )

    print("\nSummary (median milliseconds per training step)")
    print(f"{'Device':<10} {'Batch':>6} {'Optimizer':<14} {'Median ms':>12}")
    print("-" * 48)
    for result in results:
        median = result["median_ms"]
        median_text = f"{median:.2f}" if isinstance(median, float) and median == median else "FAILED"
        print(
            f"{str(result['device']):<10} "
            f"{int(result['batch_size']):>6} "
            f"{str(result['optimizer']):<14} "
            f"{median_text:>12}"
        )

    print("\nInterpretation:")
    print("- Compare CPU and DirectML at the same batch size and optimizer mode.")
    print("- Lower median ms/step is faster.")
    print("- Check warnings and FAILED rows before choosing a backend.")
    print("- This is a synthetic fixed-batch benchmark, not a full-epoch benchmark.")


if __name__ == "__main__":
    main()
