"""Analyze audio files to extract musical characteristics (BPM, key, rhythm, spectrum)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Final

import librosa
import numpy as np
import soundfile as sf

from engine.composition.theory import SCALE_INTERVALS

# ---------------------------------------------------------------------------
# Krumhansl-Schmuckler key profiles
# ---------------------------------------------------------------------------

# Correlation weights for each pitch class (C, C#, D, ..., B) in major/minor.
# From Krumhansl & Kessler (1982).
_KS_MAJOR: Final[np.ndarray] = np.array(
    [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]
)
_KS_MINOR: Final[np.ndarray] = np.array(
    [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]
)

_NOTE_NAMES: Final[list[str]] = [
    "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B",
]


# ---------------------------------------------------------------------------
# SongProfile dataclass
# ---------------------------------------------------------------------------

@dataclass
class SongProfile:
    """Complete analysis of a song's musical characteristics."""

    file_path: str
    bpm: float
    key: str                          # e.g. "C minor", "F# major"
    scale: str                        # e.g. "minor", "harmonic_minor"
    time_signature: tuple[int, int]   # e.g. (4, 4)
    duration_sec: float

    # Spectral characteristics
    brightness: float                 # 0-1, how bright/dark the overall mix is
    energy: float                     # 0-1, RMS energy level

    # Rhythm analysis
    beat_positions: list[float]       # beat times in seconds
    downbeat_positions: list[float]   # downbeat times
    swing_amount: float               # 0-1, how much swing

    # Tonal analysis
    chroma_profile: np.ndarray        # 12-bin chroma distribution
    dominant_notes: list[str]         # most prominent pitch classes

    # For reproduction
    suggested_root: int               # MIDI note for root
    suggested_scale: str              # scale name for our engine
    suggested_bpm: float              # cleaned up BPM


# ---------------------------------------------------------------------------
# SongAnalyzer
# ---------------------------------------------------------------------------

class SongAnalyzer:
    """Analyze audio files to extract musical characteristics."""

    def __init__(self, sample_rate: int = 44100) -> None:
        self.sample_rate = sample_rate

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def analyze(self, audio_path: str) -> SongProfile:
        """Full analysis of an audio file. Returns SongProfile."""
        audio, sr = librosa.load(audio_path, sr=self.sample_rate, mono=True)
        duration_sec = float(len(audio) / sr)

        bpm = self.detect_bpm(audio, sr)
        key_name, scale_type = self.detect_key(audio, sr)
        rhythm = self.analyze_rhythm(audio, sr, bpm)
        spectrum = self.analyze_spectrum(audio, sr)

        # Build chroma profile (mean across time)
        chroma = librosa.feature.chroma_cqt(y=audio, sr=sr)
        chroma_profile = chroma.mean(axis=1)  # shape (12,)
        chroma_profile = chroma_profile / (chroma_profile.max() + 1e-10)

        # Dominant notes: top 4 pitch classes
        top_indices = np.argsort(chroma_profile)[::-1][:4]
        dominant_notes = [_NOTE_NAMES[i] for i in top_indices]

        # Suggested engine params
        suggested_root = self._key_to_midi(key_name)
        suggested_scale = self._match_engine_scale(scale_type)
        suggested_bpm = self._clean_bpm(bpm)

        # Estimate time signature (simple heuristic: default 4/4)
        time_signature = self._estimate_time_signature(
            rhythm["beat_positions"], rhythm["downbeat_positions"]
        )

        return SongProfile(
            file_path=audio_path,
            bpm=bpm,
            key=f"{key_name} {scale_type}",
            scale=scale_type,
            time_signature=time_signature,
            duration_sec=duration_sec,
            brightness=spectrum["brightness"],
            energy=spectrum["energy"],
            beat_positions=rhythm["beat_positions"],
            downbeat_positions=rhythm["downbeat_positions"],
            swing_amount=rhythm["swing_amount"],
            chroma_profile=chroma_profile,
            dominant_notes=dominant_notes,
            suggested_root=suggested_root,
            suggested_scale=suggested_scale,
            suggested_bpm=suggested_bpm,
        )

    # ------------------------------------------------------------------
    # BPM detection
    # ------------------------------------------------------------------

    def detect_bpm(self, audio: np.ndarray, sr: int) -> float:
        """Detect BPM using librosa beat tracking."""
        # Use both methods for robustness
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            tempo_estimate = librosa.beat.tempo(y=audio, sr=sr)
        tempo_val = float(tempo_estimate[0]) if hasattr(tempo_estimate, '__len__') else float(tempo_estimate)

        # Also get from beat_track for a second opinion
        tempo_bt, _ = librosa.beat.beat_track(y=audio, sr=sr)
        tempo_bt_val = float(tempo_bt[0]) if hasattr(tempo_bt, '__len__') else float(tempo_bt)

        # Average the two, weighted toward beat_track
        bpm = 0.4 * tempo_val + 0.6 * tempo_bt_val
        return round(bpm, 2)

    # ------------------------------------------------------------------
    # Key detection (Krumhansl-Schmuckler)
    # ------------------------------------------------------------------

    def detect_key(self, audio: np.ndarray, sr: int) -> tuple[str, str]:
        """Detect musical key and scale.

        Returns (key_name, scale_type) e.g. ("C", "minor")
        Uses Krumhansl-Schmuckler key-finding algorithm on chroma features.
        """
        chroma = librosa.feature.chroma_cqt(y=audio, sr=sr)
        chroma_avg = chroma.mean(axis=1)  # (12,)

        best_corr = -np.inf
        best_key = 0
        best_mode = "major"

        for shift in range(12):
            rotated = np.roll(chroma_avg, -shift)
            corr_major = float(np.corrcoef(rotated, _KS_MAJOR)[0, 1])
            corr_minor = float(np.corrcoef(rotated, _KS_MINOR)[0, 1])

            if corr_major > best_corr:
                best_corr = corr_major
                best_key = shift
                best_mode = "major"
            if corr_minor > best_corr:
                best_corr = corr_minor
                best_key = shift
                best_mode = "minor"

        return _NOTE_NAMES[best_key], best_mode

    # ------------------------------------------------------------------
    # Rhythm analysis
    # ------------------------------------------------------------------

    def analyze_rhythm(self, audio: np.ndarray, sr: int, bpm: float) -> dict:
        """Analyze rhythmic characteristics: swing, beat positions."""
        _, beat_frames = librosa.beat.beat_track(y=audio, sr=sr, bpm=bpm)
        beat_times = librosa.frames_to_time(beat_frames, sr=sr).tolist()

        # Estimate downbeats: group beats into bars of 4
        downbeat_times: list[float] = []
        if len(beat_times) >= 4:
            for i in range(0, len(beat_times), 4):
                downbeat_times.append(beat_times[i])
        elif beat_times:
            downbeat_times = [beat_times[0]]

        # Swing detection: measure deviation of even-numbered beats
        swing_amount = self._compute_swing(beat_times, bpm)

        return {
            "beat_positions": beat_times,
            "downbeat_positions": downbeat_times,
            "swing_amount": swing_amount,
        }

    def _compute_swing(self, beat_times: list[float], bpm: float) -> float:
        """Measure swing as deviation of offbeats from a perfectly even grid.

        Returns 0.0 for straight timing, approaching 1.0 for heavy swing.
        """
        if len(beat_times) < 4:
            return 0.0

        beat_period = 60.0 / bpm
        deviations: list[float] = []

        for i in range(1, len(beat_times) - 1, 2):
            # Even-numbered beats (0-indexed offbeats) relative to neighbours
            expected = (beat_times[i - 1] + beat_times[i + 1]) / 2.0
            actual = beat_times[i]
            deviation = abs(actual - expected) / beat_period
            deviations.append(deviation)

        if not deviations:
            return 0.0

        # Scale to 0-1 range (typical max deviation ~ 0.33 for full triplet swing)
        raw_swing = float(np.mean(deviations))
        return float(np.clip(raw_swing / 0.33, 0.0, 1.0))

    # ------------------------------------------------------------------
    # Spectral analysis
    # ------------------------------------------------------------------

    def analyze_spectrum(self, audio: np.ndarray, sr: int) -> dict:
        """Analyze spectral characteristics: brightness, energy."""
        # Brightness: normalized spectral centroid
        centroid = librosa.feature.spectral_centroid(y=audio, sr=sr)
        mean_centroid = float(centroid.mean())
        # Normalize: typical range 500-8000 Hz -> 0-1
        brightness = float(np.clip((mean_centroid - 500) / 7500, 0.0, 1.0))

        # Energy: RMS
        rms = librosa.feature.rms(y=audio)
        mean_rms = float(rms.mean())
        # Normalize: typical RMS for music ~ 0.01 to 0.3
        energy = float(np.clip(mean_rms / 0.3, 0.0, 1.0))

        return {
            "brightness": round(brightness, 4),
            "energy": round(energy, 4),
        }

    # ------------------------------------------------------------------
    # Engine parameter suggestion
    # ------------------------------------------------------------------

    def suggest_engine_params(self, profile: SongProfile) -> dict:
        """Convert analysis into engine parameters.

        Returns dict with keys like:
        - root: MIDI note
        - scale: scale name from engine.composition.theory
        - bpm: float
        - darkness: 0-1 parameter for melody generator
        - suggested_808_decay: ms
        """
        darkness = 1.0 - profile.brightness

        # 808 decay heuristic: slower BPM => longer decay, more energy => longer
        base_decay_ms = 600.0
        bpm_factor = 140.0 / max(profile.suggested_bpm, 60.0)
        energy_factor = 0.5 + profile.energy * 0.5
        suggested_808_decay = base_decay_ms * bpm_factor * energy_factor

        # Velocity range based on energy
        velocity_range = (
            max(60, int(80 * profile.energy)),
            min(127, int(100 + 27 * profile.energy)),
        )

        return {
            "root": profile.suggested_root,
            "scale": profile.suggested_scale,
            "bpm": profile.suggested_bpm,
            "darkness": round(darkness, 3),
            "suggested_808_decay": round(suggested_808_decay, 1),
            "swing": round(profile.swing_amount, 3),
            "velocity_range": velocity_range,
            "time_signature": profile.time_signature,
            "key_label": profile.key,
            "dominant_notes": profile.dominant_notes,
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _key_to_midi(key_name: str) -> int:
        """Convert a key name like 'C' or 'F#' to a MIDI note in octave 3 (48-59)."""
        idx = _NOTE_NAMES.index(key_name)
        return 48 + idx  # C3 = 48

    @staticmethod
    def _match_engine_scale(scale_type: str) -> str:
        """Map a detected scale type to the best matching engine scale name."""
        # Direct match
        if scale_type in SCALE_INTERVALS:
            return scale_type

        # Fallback mappings
        mapping = {
            "natural_minor": "minor",
            "aeolian": "minor",
            "ionian": "major",
        }
        return mapping.get(scale_type, "minor")

    @staticmethod
    def _clean_bpm(bpm: float) -> float:
        """Snap BPM to a reasonable value.

        If the detected BPM is very low, try doubling it.
        If very high, try halving. Prefer common trap/hip-hop range.
        """
        # Normalise to the 60-200 range
        cleaned = bpm
        while cleaned < 60:
            cleaned *= 2
        while cleaned > 200:
            cleaned /= 2

        # Round to nearest 0.5
        return round(cleaned * 2) / 2

    @staticmethod
    def _estimate_time_signature(
        beat_positions: list[float],
        downbeat_positions: list[float],
    ) -> tuple[int, int]:
        """Estimate time signature from beat and downbeat positions."""
        if len(downbeat_positions) < 2 or len(beat_positions) < 2:
            return (4, 4)

        # Count beats between consecutive downbeats
        beats_per_bar_counts: list[int] = []
        for i in range(len(downbeat_positions) - 1):
            db_start = downbeat_positions[i]
            db_end = downbeat_positions[i + 1]
            count = sum(
                1 for bt in beat_positions if db_start <= bt < db_end
            )
            if count > 0:
                beats_per_bar_counts.append(count)

        if not beats_per_bar_counts:
            return (4, 4)

        # Most common beats-per-bar
        from collections import Counter
        most_common = Counter(beats_per_bar_counts).most_common(1)[0][0]

        if most_common in (3, 6):
            return (3, 4)
        elif most_common in (2,):
            return (2, 4)
        else:
            return (4, 4)
