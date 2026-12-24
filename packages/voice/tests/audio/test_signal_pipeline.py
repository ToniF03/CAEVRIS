
"""Integration tests for the CAEVRIS audio activity pipeline."""

from caevris_voice.audio.activity import ActivityState
from caevris_voice.audio.adaptive_activity import (
    AdaptiveAudioActivityDetector,
)
from caevris_voice.audio.monitor import AudioMonitor

from caevris_voice.audio.signal_generator import (
    generate_speech_like_signal,
    generate_white_noise,
    split_into_blocks,
)


def process_audio(
    audio_blocks,
    monitor: AudioMonitor,
    detector: AdaptiveAudioActivityDetector,
):
    """Process audio blocks through the monitor and adaptive VAD."""
    results = []

    for block in audio_blocks:
        metrics = monitor.analyze(block)
        result = detector.process(metrics)
        results.append(result)

    return results


def test_speech_activation_and_deactivation():
    """Verify that the pipeline detects speech and subsequent silence."""
    sample_rate = 16_000
    block_size = 320

    monitor = AudioMonitor()
    detector = AdaptiveAudioActivityDetector(
        sample_rate=sample_rate,
        calibration_duration=1.0,
    )

    # Phase 1: Calibrate using one second of background noise.
    background = generate_white_noise(
        duration=1.0,
        dbfs=-50.0,
        sample_rate=sample_rate,
        seed=42,
    )

    calibration_blocks = split_into_blocks(background, block_size)

    calibration_results = process_audio(
        calibration_blocks,
        monitor,
        detector,
    )

    assert all(
        result.state == ActivityState.IDLE
        for result in calibration_results
    )

    # Phase 2: Introduce a speech-like signal.
    speech = generate_speech_like_signal(
        duration=0.8,
        dbfs=-20.0,
        sample_rate=sample_rate,
    )

    speech_blocks = split_into_blocks(speech, block_size)

    speech_results = process_audio(
        speech_blocks,
        monitor,
        detector,
    )

    assert any(
        result.speech_started
        for result in speech_results
    ), "The detector did not recognize the start of speech."

    assert speech_results[-1].state == ActivityState.ACTIVE

    # Phase 3: Return to background noise.
    silence = generate_white_noise(
        duration=0.8,
        dbfs=-50.0,
        sample_rate=sample_rate,
        seed=43,
    )

    silence_blocks = split_into_blocks(silence, block_size)

    silence_results = process_audio(
        silence_blocks,
        monitor,
        detector,
    )

    assert any(
        result.speech_ended
        for result in silence_results
    ), "The detector did not recognize the end of speech."

    assert silence_results[-1].state == ActivityState.IDLE
