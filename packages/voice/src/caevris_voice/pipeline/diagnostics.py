"""Utilities for recording frame-level VAD diagnostics as JSON Lines."""

from dataclasses import asdict, is_dataclass
import json
from pathlib import Path
from typing import TextIO


class VADDiagnosticsWriter:
    """Write one VAD diagnostic record per line to a UTF-8 JSONL file."""

    def __init__(self, path: str | Path) -> None:
        """Open the target file, creating parent directories if necessary."""
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file: TextIO = self.path.open("w", encoding="utf-8", newline="\n")
        self._frame_index = 0

    def write(self, diagnostic: object) -> None:
        """Serialize one dataclass diagnostic and add a monotonic frame index."""
        if not is_dataclass(diagnostic):
            raise TypeError("diagnostic must be a dataclass instance")
        record = asdict(diagnostic)
        state = record.get("state")
        if hasattr(state, "value"):
            record["state"] = state.value
        record["frame_index"] = self._frame_index
        self._file.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        self._frame_index += 1

    def close(self) -> None:
        """Flush and close the diagnostics file safely."""
        if not self._file.closed:
            self._file.flush()
            self._file.close()

    def __enter__(self) -> "VADDiagnosticsWriter":
        """Return this writer for use as a context manager."""
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        """Close the diagnostics file when leaving its context."""
        self.close()
