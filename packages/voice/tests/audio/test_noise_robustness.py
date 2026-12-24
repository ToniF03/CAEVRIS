
"""Robustness tests for the adaptive audio activity detector."""

from caevris_voice.audio.adaptive_activity import (
    AdaptiveAudioActivityDetector,
)
from caevris_voice.audio.monitor import AudioMonitor

from caevris_voice.audio.signal_generator import (
    generate_white_noise,
    split_into_blocks,
)


SAMPLE_RATE = 16_000
BLOCK_SIZE = 320


def create_detector():
    """Create a fresh monitor and adaptive detector for a test."""
    monitor = AudioMonitor()

    detector = AdaptiveAudioActivityDetector(
        sample_rate=SAMPLE_RATE,
        calibration_duration=1.0,
    )

    return monitor, detector


def process_blocks(blocks, monitor, detector):
    """Process audio blocks and return all activity detection results."""
    results = []

    for block in blocks:
        metrics = monitor.analyze(block)
        result = detector.process(metrics)
        results.append(result)

    return results


def generate_noise_blocks(duration, dbfs, seed):
    """Generate deterministic background noise split into audio blocks."""
    audio = generate_white_noise(
        duration=duration,
        dbfs=dbfs,
        sample_rate=SAMPLE_RATE,
        seed=seed,
    )

    return split_into_blocks(audio, BLOCK_SIZE)


def calibrate_detector(monitor, detector):
    """Calibrate the detector using one second of quiet background noise."""
    calibration = generate_noise_blocks(
        duration=1.0,
        dbfs=-50.0,
        seed=1,
    )

    return process_blocks(calibration, monitor, detector)


def test_single_loud_transient_does_not_activate_vad():
    """Verify that one short loud noise does not trigger speech detection."""
    monitor, detector = create_detector()
    calibrate_detector(monitor, detector)

    # Simulate one loud 20 ms transient.
    impulse = generate_noise_blocks(
        duration=0.02,
        dbfs=-12.0,
        seed=2,
    )

    impulse_results = process_blocks(impulse, monitor, detector)

    # Follow the transient with quiet background noise.
    background = generate_noise_blocks(
        duration=0.5,
        dbfs=-50.0,
        seed=3,
    )

    background_results = process_blocks(
        background,
        monitor,
        detector,
    )

    all_results = impulse_results + background_results

    assert not any(
        result.speech_started
        for result in all_results
    ), "A single transient incorrectly triggered speech detection."



def test_repeated_short_impulses_do_not_activate_vad():
    """Verify that separated short impulses do not accumulate into speech."""
    monitor, detector = create_detector()
    calibrate_detector(monitor, detector)

    results = []

    for index in range(10):
        impulse = generate_noise_blocks(
            duration=0.02,
            dbfs=-12.0,
            seed=100 + index,
        )

        results.extend(
            process_blocks(impulse, monitor, detector)
        )

        pause = generate_noise_blocks(
            duration=0.1,
            dbfs=-50.0,
            seed=200 + index,
        )

        results.extend(
            process_blocks(pause, monitor, detector)
        )

    assert not any(
        result.speech_started
        for result in results
    ), "Repeated short impulses incorrectly triggered speech detection."



def test_gradually_increasing_background_does_not_trigger_vad():
    """Verify that the adaptive noise floor follows slowly increasing noise."""
    monitor, detector = create_detector()
    calibrate_detector(monitor, detector)

    results = []

    # Increase background noise gradually from -50 to -42 dBFS.
    levels = [
        -50.0 + (index * 8.0 / 149)
        for index in range(150)
    ]

    for index, level in enumerate(levels):
        block = generate_noise_blocks(
            duration=0.02,
            dbfs=level,
            seed=300 + index,
        )

        results.extend(
            process_blocks(block, monitor, detector)
        )

    assert not any(
        result.speech_started
        for result in results
    ), "Gradually increasing background noise triggered speech detection."



def test_fluctuating_background_does_not_cause_state_flapping():
    """Verify that moderate background fluctuations do not cause false activation."""
    monitor, detector = create_detector()
    calibrate_detector(monitor, detector)

    results = []

    noise_levels = [-50.0, -46.0, -48.0, -43.0, -47.0]

    for index, level in enumerate(noise_levels):
        blocks = generate_noise_blocks(
            duration=0.4,
            dbfs=level,
            seed=400 + index,
        )

        results.extend(
            process_blocks(blocks, monitor, detector)
        )

    assert not any(
        result.speech_started
        for result in results
    ), "Fluctuating background noise triggered speech detection."

