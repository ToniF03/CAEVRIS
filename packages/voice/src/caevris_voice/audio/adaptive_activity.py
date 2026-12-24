"""Adaptive voice activity detection with robust background noise tracking."""

from statistics import median

from caevris_voice.audio.activity import (
    ActivityResult,
    ActivityState,
    AudioActivityDetector,
)
from caevris_voice.audio.monitor import AudioMetrics
from caevris_voice.audio.noise_floor import NoiseFloorEstimator


class AdaptiveAudioActivityDetector:
    """Combine noise estimation with temporal voice activity detection."""

    def __init__(
        self,
        sample_rate: int = 16000,
        calibration_duration: float = 1.0,
        noise_alpha: float = 0.05,
        start_margin_db: float = 12.0,
        stop_margin_db: float = 6.0,
        noise_alpha_up: float = 0.001,
        noise_max_rise_db: float = 12.0,
    ) -> None:
        """Initialize adaptive voice activity detection.

        Args:
            sample_rate: Audio sample rate in samples per second.
            calibration_duration: Duration of initial noise calibration.
            noise_alpha: Adaptation factor for measurements below the
                current noise estimate.
            start_margin_db: Required distance above the noise floor to
                start speech detection.
            stop_margin_db: Distance above the noise floor used to detect
                the end of speech.
            noise_alpha_up: Slower adaptation factor for measurements above
                the current noise estimate.
            noise_max_rise_db: Maximum upward measurement step relative to
                the current noise estimate.

        Raises:
            ValueError: If configuration values are invalid.
        """
        if sample_rate <= 0:
            raise ValueError("Sample rate must be positive.")
        if calibration_duration <= 0:
            raise ValueError("Calibration duration must be positive.")
        if start_margin_db <= stop_margin_db:
            raise ValueError(
                "Start margin must be greater than stop margin."
            )
        if stop_margin_db < 3.0:
            raise ValueError("Stop margin must be at least 3 dB.")

        self.sample_rate = sample_rate
        self.calibration_duration = calibration_duration
        self.start_margin_db = start_margin_db
        self.stop_margin_db = stop_margin_db
        self.noise_alpha = noise_alpha
        self.noise_alpha_up = noise_alpha_up
        self.noise_max_rise_db = noise_max_rise_db

        # Validate estimator-specific settings immediately.
        self.noise_estimator = NoiseFloorEstimator(
            alpha=noise_alpha,
            alpha_up=noise_alpha_up,
            max_rise_db=noise_max_rise_db,
        )
        self.detector = AudioActivityDetector(sample_rate=sample_rate)

        self._calibration_levels: list[float] = []
        self._calibration_samples = 0

        self._start_threshold_dbfs = -40.0
        self._stop_threshold_dbfs = -48.0

    @property
    def is_calibrated(self) -> bool:
        """Return whether initial noise calibration is complete."""
        return self.noise_estimator.is_initialized

    @property
    def calibration_progress(self) -> float:
        """Return calibration progress between zero and one."""
        required_samples = int(
            self.calibration_duration * self.sample_rate
        )
        return min(1.0, self._calibration_samples / required_samples)

    @property
    def noise_floor_dbfs(self) -> float | None:
        """Return the current estimated background noise level."""
        return self.noise_estimator.noise_floor_dbfs

    @property
    def start_threshold_dbfs(self) -> float:
        """Return the currently active speech start threshold."""
        return self._start_threshold_dbfs

    @property
    def stop_threshold_dbfs(self) -> float:
        """Return the currently active speech stop threshold."""
        return self._stop_threshold_dbfs

    def _create_noise_estimator(
        self,
        initial_noise_floor_dbfs: float | None = None,
    ) -> NoiseFloorEstimator:
        """Create an estimator using this detector's configured parameters."""
        return NoiseFloorEstimator(
            alpha=self.noise_alpha,
            initial_noise_floor_dbfs=initial_noise_floor_dbfs,
            alpha_up=self.noise_alpha_up,
            max_rise_db=self.noise_max_rise_db,
        )

    def _calibrate(self, metrics: AudioMetrics) -> None:
        """Collect initial measurements and initialize the noise estimator."""
        self._calibration_levels.append(metrics.dbfs)
        self._calibration_samples += metrics.sample_count

        required_samples = int(
            self.calibration_duration * self.sample_rate
        )
        if self._calibration_samples < required_samples:
            return

        measured_floor = median(self._calibration_levels)

        # Keep the initial estimate within a practical operating range.
        measured_floor = max(-90.0, min(-20.0, measured_floor))

        self.noise_estimator = self._create_noise_estimator(
            initial_noise_floor_dbfs=measured_floor,
        )
        self._update_thresholds()

    def _update_thresholds(self) -> None:
        """Calculate bounded speech thresholds from the noise floor."""
        noise_floor = self.noise_floor_dbfs
        if noise_floor is None:
            return

        start = noise_floor + self.start_margin_db
        stop = noise_floor + self.stop_margin_db

        # Preserve the current operating bounds for this evaluation round.
        self._start_threshold_dbfs = min(-25.0, max(-50.0, start))
        self._stop_threshold_dbfs = min(
            self._start_threshold_dbfs - 3.0,
            max(-60.0, stop),
        )

        self.detector.set_thresholds(
            start_threshold_dbfs=self._start_threshold_dbfs,
            stop_threshold_dbfs=self._stop_threshold_dbfs,
        )

    def process(self, metrics: AudioMetrics) -> ActivityResult:
        """Process an audio block using adaptive detection thresholds.

        During initial calibration, no speech events are emitted. After
        calibration, noise estimation is permitted only while the activity
        detector is fully idle and the current block remains below the speech
        start threshold. The estimator itself applies slower upward tracking
        and limits the influence of individual loud blocks.

        Args:
            metrics: Audio measurements for the current block.

        Returns:
            The current activity state and transition events.

        Raises:
            ValueError: If the audio block contains no samples.
        """
        if metrics.sample_count <= 0:
            raise ValueError("Audio block must contain samples.")

        if not self.is_calibrated:
            self._calibrate(metrics)
            return ActivityResult(
                state=ActivityState.IDLE,
                is_speech=False,
                speech_started=False,
                speech_ended=False,
            )

        self._update_thresholds()
        result = self.detector.process(metrics)

        # STARTING, ACTIVE, and STOPPING are all protected from noise updates.
        if (
            result.state == ActivityState.IDLE
            and metrics.dbfs < self.start_threshold_dbfs
        ):
            self.noise_estimator.update(
                dbfs=metrics.dbfs,
                speech_active=False,
            )
            self._update_thresholds()

        return result

    def reset(self) -> None:
        """Reset calibration, noise estimation, and activity detection."""
        self.noise_estimator.reset()
        self.detector.reset()

        self._calibration_levels.clear()
        self._calibration_samples = 0

        self._start_threshold_dbfs = -40.0
        self._stop_threshold_dbfs = -48.0
