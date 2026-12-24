"""Feature-based voice activity detection for CAEVRIS."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from caevris_voice.audio.activity import ActivityResult, ActivityState
from caevris_voice.audio.features.acoustic import AcousticFeatureResult


@dataclass(frozen=True, slots=True)
class FeatureVADCalibration:
    """Store noise statistics used to configure feature-based VAD."""

    noise_floor_dbfs: float
    noise_zcr_p95: float
    start_threshold_dbfs: float
    stop_threshold_dbfs: float
    whisper_threshold_dbfs: float


@dataclass(frozen=True, slots=True)
class FeatureVADFrameDiagnostic:
    """Capture the feature decisions and state transition for one audio frame."""

    rms_dbfs: float
    zcr: float
    energy_candidate: bool
    whisper_candidate: bool
    candidate: bool
    state: ActivityState
    is_speech: bool
    speech_started: bool
    speech_ended: bool


class FeatureBasedActivityDetector:
    """Detect speech using calibrated energy and a high-ZCR whisper path.

    The detector processes frame-level acoustic features. Energy is the
    primary activity signal. A secondary zero-crossing-rate path can admit
    quieter, noise-like speech when it is sufficiently above the calibrated
    background level. Temporal hysteresis rejects isolated short events.

    This is an experimental, rule-based detector rather than a trained
    speech classifier. Its thresholds must be calibrated using a representative
    segment containing background noise but no speech.
    """

    def __init__(
        self,
        *,
        hop_length_ms: float = 10.0,
        start_margin_db: float = 12.0,
        stop_margin_db: float = 6.0,
        whisper_margin_db: float = 8.0,
        zcr_margin: float = 0.08,
        min_speech_duration: float = 0.15,
        min_silence_duration: float = 0.5,
    ) -> None:
        """Initialize timing and feature thresholds.

        Args:
            hop_length_ms: Time between consecutive feature frames.
            start_margin_db: Energy margin above the measured noise floor
                required for ordinary speech detection.
            stop_margin_db: Energy margin above noise used for the release
                threshold.
            whisper_margin_db: Lower energy margin for the high-ZCR path.
            zcr_margin: Required increase above the calibrated noise ZCR
                95th percentile for the whisper path.
            min_speech_duration: Consecutive candidate duration required to
                confirm speech.
            min_silence_duration: Consecutive non-candidate duration required
                to end speech.

        Raises:
            ValueError: If a duration or margin is invalid.
        """
        values = (
            hop_length_ms,
            start_margin_db,
            stop_margin_db,
            whisper_margin_db,
            zcr_margin,
            min_speech_duration,
            min_silence_duration,
        )
        if not all(np.isfinite(value) for value in values):
            raise ValueError("All detector parameters must be finite.")
        if hop_length_ms <= 0 or min_speech_duration <= 0 or min_silence_duration <= 0:
            raise ValueError("Frame hop and detection durations must be positive.")
        if start_margin_db <= stop_margin_db:
            raise ValueError("Start margin must exceed stop margin.")
        if whisper_margin_db <= 0 or zcr_margin < 0:
            raise ValueError("Whisper margin must be positive and ZCR margin non-negative.")

        self.hop_length_seconds = hop_length_ms / 1000.0
        self.start_margin_db = start_margin_db
        self.stop_margin_db = stop_margin_db
        self.whisper_margin_db = whisper_margin_db
        self.zcr_margin = zcr_margin
        self.min_speech_duration = min_speech_duration
        self.min_silence_duration = min_silence_duration

        self.calibration: FeatureVADCalibration | None = None
        self.state = ActivityState.IDLE
        self._speech_duration = 0.0
        self._silence_duration = 0.0

    @property
    def is_calibrated(self) -> bool:
        """Return whether a background-noise calibration is available."""
        return self.calibration is not None

    def calibrate(self, noise_features: AcousticFeatureResult) -> FeatureVADCalibration:
        """Calibrate thresholds from a feature result containing noise only.

        The 90th percentile of frame RMS defines the noise floor. The 95th
        percentile of zero-crossing rate defines the background ZCR boundary.
        Calibration data must not contain speech.

        Args:
            noise_features: Acoustic features extracted from a noise-only
                recording, ideally several seconds long.

        Returns:
            The thresholds and noise statistics selected for this detector.

        Raises:
            ValueError: If calibration features are empty or invalid.
        """
        rms = np.asarray(noise_features.rms, dtype=np.float64)
        zcr = np.asarray(noise_features.zero_crossing_rate, dtype=np.float64)
        if rms.ndim != 1 or zcr.ndim != 1 or rms.size == 0 or rms.size != zcr.size:
            raise ValueError("Calibration requires matching, non-empty feature arrays.")
        if not np.all(np.isfinite(rms)) or not np.all(np.isfinite(zcr)):
            raise ValueError("Calibration features must be finite.")
        if np.any(rms < 0) or np.any((zcr < 0) | (zcr > 1)):
            raise ValueError("Calibration RMS or ZCR values are outside valid ranges.")

        rms_dbfs = 20.0 * np.log10(np.maximum(rms, 1e-12))
        noise_floor = float(np.percentile(rms_dbfs, 90))
        noise_zcr_p95 = float(np.percentile(zcr, 95))

        self.calibration = FeatureVADCalibration(
            noise_floor_dbfs=noise_floor,
            noise_zcr_p95=noise_zcr_p95,
            start_threshold_dbfs=noise_floor + self.start_margin_db,
            stop_threshold_dbfs=noise_floor + self.stop_margin_db,
            whisper_threshold_dbfs=noise_floor + self.whisper_margin_db,
        )
        self.reset()
        return self.calibration

    def _validate_features(self, features: AcousticFeatureResult) -> tuple[NDArray, ...]:
        """Validate and normalize frame feature arrays before processing."""
        arrays = (
            np.asarray(features.rms, dtype=np.float64),
            np.asarray(features.zero_crossing_rate, dtype=np.float64),
            np.asarray(features.spectral_centroid, dtype=np.float64),
            np.asarray(features.spectral_flatness, dtype=np.float64),
            np.asarray(features.spectral_flux, dtype=np.float64),
        )
        lengths = {array.size for array in arrays}
        if any(array.ndim != 1 for array in arrays) or len(lengths) != 1:
            raise ValueError("All acoustic feature arrays must be matching 1D arrays.")
        if not arrays[0].size:
            raise ValueError("At least one feature frame is required.")
        if any(not np.all(np.isfinite(array)) for array in arrays):
            raise ValueError("Acoustic features must contain only finite values.")
        if np.any(arrays[0] < 0):
            raise ValueError("RMS values must be non-negative.")
        if np.any((arrays[1] < 0) | (arrays[1] > 1)):
            raise ValueError("Zero-crossing rates must be between zero and one.")
        if np.any(arrays[2] < 0) or np.any((arrays[3] < 0) | (arrays[3] > 1)):
            raise ValueError("Centroid or flatness values are outside valid ranges.")
        if np.any(arrays[4] < 0):
            raise ValueError("Spectral flux must be non-negative.")
        return arrays

    def process(self, features: AcousticFeatureResult) -> list[ActivityResult]:
        """Process feature frames and return one activity result per frame.

        This compatibility method delegates to :meth:`process_with_diagnostics`
        and discards the diagnostic metadata.

        Args:
            features: Acoustic features for consecutive audio frames.

        Returns:
            Activity results in the same order as the input frames.

        Raises:
            RuntimeError: If calibration has not been performed.
            ValueError: If feature arrays are invalid.
        """
        diagnostics = self.process_with_diagnostics(features)
        return [
            ActivityResult(
                state=item.state,
                is_speech=item.is_speech,
                speech_started=item.speech_started,
                speech_ended=item.speech_ended,
            )
            for item in diagnostics
        ]

    def process_with_diagnostics(
        self, features: AcousticFeatureResult
    ) -> list[FeatureVADFrameDiagnostic]:
        """Process feature frames and retain the decision path for each frame.

        The energy and whisper rules are evaluated independently. This makes
        overlapping triggers visible instead of attributing every accepted
        frame to only one rule.

        Args:
            features: Acoustic features for consecutive audio frames.

        Returns:
            One diagnostic record for every input frame.

        Raises:
            RuntimeError: If calibration has not been performed.
            ValueError: If feature arrays are invalid.
        """
        if self.calibration is None:
            raise RuntimeError("Call calibrate() with a noise-only recording first.")

        rms, zcr, _centroid, _flatness, _flux = self._validate_features(features)
        diagnostics: list[FeatureVADFrameDiagnostic] = []
        calibration = self.calibration

        for frame_rms, frame_zcr in zip(rms, zcr, strict=True):
            level_dbfs = 20.0 * np.log10(max(float(frame_rms), 1e-12))
            energy_candidate = bool(level_dbfs >= calibration.start_threshold_dbfs)
            whisper_candidate = bool(
                level_dbfs >= calibration.whisper_threshold_dbfs
                and frame_zcr >= calibration.noise_zcr_p95 + self.zcr_margin
            )
            candidate = energy_candidate or whisper_candidate
            result = self._advance_state(candidate)
            diagnostics.append(
                FeatureVADFrameDiagnostic(
                    rms_dbfs=float(level_dbfs),
                    zcr=float(frame_zcr),
                    energy_candidate=energy_candidate,
                    whisper_candidate=whisper_candidate,
                    candidate=bool(candidate),
                    state=result.state,
                    is_speech=result.is_speech,
                    speech_started=result.speech_started,
                    speech_ended=result.speech_ended,
                )
            )

        return diagnostics

    def _advance_state(self, candidate: bool) -> ActivityResult:
        """Advance temporal hysteresis for one feature frame."""
        speech_started = False
        speech_ended = False
        frame_duration = self.hop_length_seconds

        if self.state == ActivityState.IDLE:
            if candidate:
                self.state = ActivityState.STARTING
                self._speech_duration = frame_duration
                if self._speech_duration >= self.min_speech_duration:
                    self.state = ActivityState.ACTIVE
                    speech_started = True

        elif self.state == ActivityState.STARTING:
            if candidate:
                self._speech_duration += frame_duration
                if self._speech_duration >= self.min_speech_duration:
                    self.state = ActivityState.ACTIVE
                    speech_started = True
            else:
                self.state = ActivityState.IDLE
                self._speech_duration = 0.0

        elif self.state == ActivityState.ACTIVE:
            if not candidate:
                self.state = ActivityState.STOPPING
                self._silence_duration = frame_duration
                if self._silence_duration >= self.min_silence_duration:
                    self.state = ActivityState.IDLE
                    speech_ended = True
                    self._reset_durations()

        elif self.state == ActivityState.STOPPING:
            if candidate:
                self.state = ActivityState.ACTIVE
                self._silence_duration = 0.0
            else:
                self._silence_duration += frame_duration
                if self._silence_duration >= self.min_silence_duration:
                    self.state = ActivityState.IDLE
                    speech_ended = True
                    self._reset_durations()

        is_speech = self.state in (ActivityState.ACTIVE, ActivityState.STOPPING)
        return ActivityResult(
            state=self.state,
            is_speech=is_speech,
            speech_started=speech_started,
            speech_ended=speech_ended,
        )

    def reset(self) -> None:
        """Reset temporal state while retaining the learned noise calibration."""
        self.state = ActivityState.IDLE
        self._reset_durations()

    def _reset_durations(self) -> None:
        """Clear accumulated candidate and silence durations."""
        self._speech_duration = 0.0
        self._silence_duration = 0.0
