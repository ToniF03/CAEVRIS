
"""Logarithmic Mel spectrogram computation."""

import numpy as np
from numpy.typing import NDArray


def compute_log_mel(
    mel_energies: NDArray,
    amin: float = 1e-10,
) -> NDArray[np.float64]:
    """Convert Mel energies into a numerically stable log-Mel representation."""
    energies = np.asarray(mel_energies)

    if energies.ndim not in (1, 2):
        raise ValueError("Mel energies must be 1D or 2D.")

    if not np.issubdtype(energies.dtype, np.number):
        raise ValueError("Mel energies must be numeric.")

    if energies.shape[-1] == 0:
        raise ValueError("Mel energies must not be empty.")

    energies = energies.astype(np.float64, copy=False)

    if not np.all(np.isfinite(energies)):
        raise ValueError("Mel energies must contain finite values.")

    if np.any(energies < 0):
        raise ValueError("Mel energies must not contain negative values.")

    if not np.isfinite(amin) or amin <= 0:
        raise ValueError("amin must be finite and positive.")

    return np.log10(np.maximum(energies, amin))
