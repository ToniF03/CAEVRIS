"""Utilities for sample-aligned frame-level VAD diagnostics as JSON Lines."""

from dataclasses import asdict, is_dataclass
from enum import Enum
import json
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import TextIO


def _json_default(value: object) -> object:
    """Convert common pipeline values into JSON-safe representations."""
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, BaseException):
        return repr(value)
    if is_dataclass(value):
        return asdict(value)
    if hasattr(value, "item"):
        return value.item()
    return repr(value)


class VADDiagnosticsWriter:
    """Write frame diagnostics, pipeline events, and phase markers to JSONL."""

    def __init__(self, path: str | Path) -> None:
        """Open the target file, creating parent directories if necessary."""
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file: TextIO = self.path.open("w", encoding="utf-8", newline="\n")
        self._frame_index = 0
        self._phase = "unlabeled"
        self._started_at = perf_counter()
        self._lock = Lock()

    @property
    def phase(self) -> str:
        """Return the currently active diagnostic phase label."""
        with self._lock:
            return self._phase

    @property
    def frame_index(self) -> int:
        """Return the number of frame records written so far."""
        with self._lock:
            return self._frame_index

    def set_phase(
        self,
        phase: str,
        *,
        sample_index: int | None = None,
        metadata: dict[str, object] | None = None,
    ) -> None:
        """Write a phase boundary tied to an absolute WAV sample position."""
        if not isinstance(phase, str) or not phase.strip():
            raise ValueError("phase must be a non-empty string")
        if sample_index is not None and sample_index < 0:
            raise ValueError("sample_index must be non-negative")
        with self._lock:
            self._ensure_open()
            self._phase = phase.strip()
            marker: dict[str, object] = {
                "record_type": "phase_marker",
                "phase": self._phase,
                "frame_index": self._frame_index,
                "elapsed_seconds": perf_counter() - self._started_at,
            }
            if sample_index is not None:
                marker["sample_index"] = int(sample_index)
            if metadata:
                marker["metadata"] = metadata
            self._write_record(marker)

    def write_event(self, event_type: str, payload: object | None = None) -> None:
        """Write a pipeline event such as calibration or buffer overrun."""
        if not isinstance(event_type, str) or not event_type:
            raise ValueError("event_type must be a non-empty string")
        if is_dataclass(payload):
            payload = asdict(payload)
        with self._lock:
            self._ensure_open()
            self._write_record({
                "record_type": "pipeline_event",
                "event_type": event_type,
                "payload": payload,
                "phase": self._phase,
                "frame_index": self._frame_index,
                "elapsed_seconds": perf_counter() - self._started_at,
            })

    def write(self, diagnostic: object, sample_index: int | None = None) -> None:
        """Serialize one dataclass diagnostic with phase and audio position."""
        if not is_dataclass(diagnostic):
            raise TypeError("diagnostic must be a dataclass instance")
        record = asdict(diagnostic)
        state = record.get("state")
        if isinstance(state, Enum):
            record["state"] = state.value
        with self._lock:
            self._ensure_open()
            record.update({
                "record_type": "frame",
                "frame_index": self._frame_index,
                "phase": self._phase,
                "elapsed_seconds": perf_counter() - self._started_at,
            })
            if sample_index is not None:
                record["sample_index"] = int(sample_index)
            self._write_record(record)
            self._frame_index += 1

    def _ensure_open(self) -> None:
        """Raise a clear error when writing after close."""
        if self._file.closed:
            raise RuntimeError("diagnostics writer is closed")

    def _write_record(self, record: dict[str, object]) -> None:
        """Write one compact UTF-8 JSON object and flush it to disk."""
        self._file.write(json.dumps(
            record, ensure_ascii=False, allow_nan=False, default=_json_default
        ) + "\n")
        self._file.flush()

    def close(self) -> None:
        """Flush and close the diagnostics file safely."""
        with self._lock:
            if not self._file.closed:
                self._file.flush()
                self._file.close()

    def __enter__(self) -> "VADDiagnosticsWriter":
        """Return this writer for use as a context manager."""
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        """Close this writer when leaving its context."""
        self.close()
