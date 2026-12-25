"""Utilities for recording frame-level VAD diagnostics as JSON Lines."""

from dataclasses import asdict, is_dataclass
from enum import Enum
import json
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import TextIO


class VADDiagnosticsWriter:
    """Write one VAD diagnostic record per line to a UTF-8 JSONL file."""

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

    def set_phase(self, phase: str) -> None:
        """Write a phase marker and label subsequent frame records."""
        if not isinstance(phase, str) or not phase.strip():
            raise ValueError("phase must be a non-empty string")
        with self._lock:
            if self._file.closed:
                raise RuntimeError("diagnostics writer is closed")
            self._phase = phase.strip()
            marker = {
                "record_type": "phase_marker",
                "phase": self._phase,
                "frame_index": self._frame_index,
                "elapsed_seconds": perf_counter() - self._started_at,
            }
            self._file.write(json.dumps(marker, ensure_ascii=False, allow_nan=False) + "\n")
            self._file.flush()

    def write_event(self, event_type: str, payload: object | None = None) -> None:
        """Write a pipeline event such as calibration or buffer overrun."""
        if not isinstance(event_type, str) or not event_type:
            raise ValueError("event_type must be a non-empty string")
        if is_dataclass(payload):
            payload = asdict(payload)

        def serialize(value: object) -> object:
            """Convert enums and otherwise unsupported event values to JSON."""
            if isinstance(value, Enum):
                return value.value
            if isinstance(value, Exception):
                return repr(value)
            return repr(value)

        with self._lock:
            if self._file.closed:
                raise RuntimeError("diagnostics writer is closed")
            record = {
                "record_type": "pipeline_event",
                "event_type": event_type,
                "payload": payload,
                "phase": self._phase,
                "frame_index": self._frame_index,
                "elapsed_seconds": perf_counter() - self._started_at,
            }
            self._file.write(
                json.dumps(record, ensure_ascii=False, allow_nan=False, default=serialize) + "\n"
            )
            self._file.flush()

    def write(self, diagnostic: object, sample_index: int | None = None) -> None:
        """Serialize one dataclass diagnostic with phase and audio position."""
        if not is_dataclass(diagnostic):
            raise TypeError("diagnostic must be a dataclass instance")
        record = asdict(diagnostic)
        state = record.get("state")
        if hasattr(state, "value"):
            record["state"] = state.value
        with self._lock:
            if self._file.closed:
                raise RuntimeError("diagnostics writer is closed")
            record["record_type"] = "frame"
            record["frame_index"] = self._frame_index
            record["phase"] = self._phase
            record["elapsed_seconds"] = perf_counter() - self._started_at
            if sample_index is not None:
                record["sample_index"] = int(sample_index)
            self._file.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            self._frame_index += 1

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
        """Close the diagnostics file when leaving its context."""
        self.close()
