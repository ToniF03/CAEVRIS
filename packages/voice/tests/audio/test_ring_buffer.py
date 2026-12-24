import numpy as np
import pytest
from caevris_voice.audio.ring_buffer import AudioRingBuffer


def test_initial_buffer_is_empty():
    """Verify that a newly created ring buffer is empty."""
    buffer = AudioRingBuffer(5)

    assert buffer.size == 0
    assert buffer.read_latest(1) is None


def test_push_and_read():
    """Verify that samples can be pushed and read from the buffer."""
    buffer = AudioRingBuffer(5)

    buffer.push(np.array([1, 2, 3], dtype=np.float32))

    result = buffer.read_latest(3)

    np.testing.assert_array_equal(result, [1, 2, 3])


def test_buffer_overwrites_old_samples():
    """Verify that old samples are overwritten when the buffer is full."""
    buffer = AudioRingBuffer(5)

    buffer.push(np.array([1, 2, 3], dtype=np.float32))

    buffer.push(np.array([4, 5, 6], dtype=np.float32))

    result = buffer.read_latest(5)

    np.testing.assert_array_equal(result, [2, 3, 4, 5, 6])


def test_buffer_wraps_correctly():
    """Verify that samples wrap around when the buffer capacity is exceeded."""
    buffer = AudioRingBuffer(5)

    buffer.push(np.array([1, 2, 3, 4]))
    buffer.push(np.array([5, 6]))

    result = buffer.read_latest(5)

    np.testing.assert_array_equal(result, [2, 3, 4, 5, 6])


def test_read_with_zero_padding():
    """Verify that reading fewer samples than available zero-pads the result."""
    buffer = AudioRingBuffer(5)

    buffer.push(np.array([4, 5]))

    result = buffer.read_latest(4, pad=True)

    np.testing.assert_array_equal(result, [0, 0, 4, 5])


def test_invalid_capacity():
    """Verify that a non-positive buffer capacity is rejected."""
    with pytest.raises(ValueError):
        AudioRingBuffer(0)


def test_invalid_read_size():
    """Verify that a non-positive read size is rejected."""
    buffer = AudioRingBuffer(5)

    with pytest.raises(ValueError):
        buffer.read_latest(0)


def test_clear():
    """Verify that clearing the buffer removes all samples."""
    buffer = AudioRingBuffer(5)

    buffer.push(np.array([1, 2, 3]))
    buffer.clear()

    assert buffer.size == 0
    assert buffer.read_latest(1) is None
