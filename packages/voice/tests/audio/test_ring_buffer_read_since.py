"""Tests for incremental ring-buffer reads."""
import numpy as np
import pytest
from caevris_voice.audio.ring_buffer import AudioRingBuffer

def test_read_since_returns_only_new_samples():
    """Return each appended sample once when the reader keeps up."""
    buffer = AudioRingBuffer(8)
    buffer.push(np.array([1, 2, 3], dtype=np.float32))
    samples, cursor, dropped = buffer.read_since(0)
    np.testing.assert_array_equal(samples, [1, 2, 3])
    assert cursor == 3
    assert dropped == 0
    buffer.push(np.array([4, 5], dtype=np.float32))
    samples, cursor, dropped = buffer.read_since(cursor)
    np.testing.assert_array_equal(samples, [4, 5])
    assert cursor == 5
    assert dropped == 0

def test_read_since_reports_overwritten_samples():
    """Report how many samples were overwritten before the reader caught up."""
    buffer = AudioRingBuffer(4)
    buffer.push(np.array([1, 2, 3], dtype=np.float32))
    buffer.push(np.array([4, 5, 6], dtype=np.float32))
    samples, cursor, dropped = buffer.read_since(0)
    np.testing.assert_array_equal(samples, [3, 4, 5, 6])
    assert cursor == 6
    assert dropped == 2

def test_read_since_rejects_invalid_cursor():
    """Reject negative and non-integer cursors."""
    buffer = AudioRingBuffer(4)
    with pytest.raises(ValueError):
        buffer.read_since(-1)


def test_read_since_counts_all_samples_in_oversized_push():
    """Keep absolute cursors correct when one push exceeds buffer capacity."""
    buffer = AudioRingBuffer(3)
    buffer.push(np.array([1, 2, 3, 4, 5], dtype=np.float32))
    samples, cursor, dropped = buffer.read_since(0)
    np.testing.assert_array_equal(samples, [3, 4, 5])
    assert cursor == 5
    assert dropped == 2
