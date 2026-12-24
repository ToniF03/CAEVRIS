
from __future__ import annotations

import threading
import numpy as np


class AudioRingBuffer:
    """Fixed-capacity, thread-safe audio ring buffer."""

    def __init__(self, capacity: int):
        if capacity <= 0:
            raise ValueError("Capacity must be positive")

        self.capacity = capacity

        self._buffer = np.zeros(
            capacity,
            dtype=np.float32
        )

        self._write_position = 0
        self._size = 0

        self._lock = threading.Lock()

    @property
    def size(self) -> int:
        """Return the number of samples currently in the buffer."""
        with self._lock:
            return self._size

    def clear(self) -> None:
        """Remove all samples currently stored in the buffer."""
        with self._lock:
            self._buffer.fill(0)

            self._write_position = 0
            self._size = 0

    def push(self, samples: np.ndarray) -> None:
        """Append samples, retaining only the newest data when full."""
        samples = np.asarray(
            samples,
            dtype=np.float32
        ).reshape(-1)

        if samples.size == 0:
            return

        # Keep only the newest samples if the chunk
        # itself exceeds the buffer capacity.
        if samples.size >= self.capacity:
            samples = samples[-self.capacity:]

        with self._lock:
            first_part = min(
                samples.size,
                self.capacity - self._write_position
            )

            # Write until the physical end of the array.
            self._buffer[
                self._write_position:
                self._write_position + first_part
            ] = samples[:first_part]

            # Continue at the beginning if necessary.
            remaining = samples.size - first_part

            if remaining > 0:
                self._buffer[:remaining] = samples[first_part:]

            self._write_position = (
                self._write_position + samples.size
            ) % self.capacity

            self._size = min(
                self.capacity,
                self._size + samples.size
            )

    def read_latest(
        self,
        count: int,
        pad: bool = False
    ) -> np.ndarray | None:
        """Return the latest available samples as a float32 array."""

        if count <= 0:
            raise ValueError("Count must be positive")

        with self._lock:
            if self._size < count and not pad:
                return None

            available = min(count, self._size)

            start = (
                self._write_position - available
            ) % self.capacity

            end = start + available

            if end <= self.capacity:
                result = self._buffer[start:end].copy()
            else:
                result = np.concatenate((
                    self._buffer[start:],
                    self._buffer[:end % self.capacity]
                ))

            if pad and available < count:
                result = np.pad(
                    result,
                    (count - available, 0)
                )

            return result.astype(np.float32, copy=False)
