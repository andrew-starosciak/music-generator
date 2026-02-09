"""Extract individual drum hits from a drum or percussive audio stem.

Uses librosa's onset detection to locate transients, slices the audio at
each onset, classifies each hit by spectral features (kick / snare / hi-hat /
perc), and exports them as normalised WAV files organised into a sample kit
compatible with :class:`~engine.synthesis.sample_player.SampleDrumKit`.

Usage::

    extractor = DrumExtractor(sample_rate=44100)
    hits = extractor.extract_hits("drums_stem.wav")
    kit_json = extractor.save_kit(hits, "output/extracted_kit")
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf


# ---------------------------------------------------------------------------
# DrumHit dataclass
# ---------------------------------------------------------------------------


@dataclass
class DrumHit:
    """A single extracted drum hit.

    Attributes
    ----------
    audio:
        The hit's audio waveform (mono, float32).
    onset_time:
        Onset position in seconds within the source file.
    category:
        Classified drum type: ``"kick"``, ``"snare"``, ``"hihat"``, or
        ``"perc"``.
    confidence:
        Classification confidence in [0, 1].
    spectral_centroid:
        Mean spectral centroid of the hit in Hz (used for brightness
        classification).
    """

    audio: np.ndarray
    onset_time: float
    category: str
    confidence: float
    spectral_centroid: float


# ---------------------------------------------------------------------------
# DrumExtractor
# ---------------------------------------------------------------------------


class DrumExtractor:
    """Extract individual drum hits from a drum / percussive audio stem.

    Parameters
    ----------
    sample_rate:
        Sample rate used for loading and saving audio.
    """

    def __init__(self, sample_rate: int = 44100) -> None:
        self.sample_rate = sample_rate

    # -- public API --------------------------------------------------------

    def extract_hits(
        self,
        audio_path: str,
        min_duration_ms: float = 20.0,
        max_duration_ms: float = 2000.0,
    ) -> list[DrumHit]:
        """Extract individual drum hits using onset detection.

        Algorithm:

        1. Detect onsets with ``librosa.onset.onset_detect``.
        2. Slice audio from each onset to the next onset (or
           *max_duration_ms*, whichever is shorter).
        3. Trim trailing silence from each slice.
        4. Discard slices shorter than *min_duration_ms*.
        5. Classify each hit by spectral features.

        Parameters
        ----------
        audio_path:
            Path to a WAV file (typically a drum / percussive stem).
        min_duration_ms:
            Minimum hit length in milliseconds.  Shorter slices are
            discarded as noise.
        max_duration_ms:
            Maximum hit length in milliseconds.  Slices are truncated to
            this length.

        Returns
        -------
        list[DrumHit]
            Extracted and classified drum hits, sorted by onset time.
        """
        audio_path_obj = Path(audio_path).resolve()
        if not audio_path_obj.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        # Load audio as mono at the target sample rate.
        y, sr = librosa.load(
            str(audio_path_obj), sr=self.sample_rate, mono=True
        )

        # -- Onset detection -------------------------------------------------
        onset_frames = librosa.onset.onset_detect(
            y=y,
            sr=sr,
            units="samples",
            backtrack=True,
            hop_length=512,
        )

        if len(onset_frames) == 0:
            return []

        min_samples = int(min_duration_ms / 1000.0 * sr)
        max_samples = int(max_duration_ms / 1000.0 * sr)

        hits: list[DrumHit] = []

        for i, onset_sample in enumerate(onset_frames):
            # Determine end of this slice.
            if i + 1 < len(onset_frames):
                next_onset = int(onset_frames[i + 1])
                end_sample = min(onset_sample + max_samples, next_onset)
            else:
                end_sample = min(onset_sample + max_samples, len(y))

            segment = y[onset_sample:end_sample]

            if len(segment) < min_samples:
                continue

            # Trim trailing silence.
            trimmed, trim_indices = librosa.effects.trim(
                segment, top_db=30
            )

            if len(trimmed) < min_samples:
                continue

            # Truncate to max duration after trimming.
            if len(trimmed) > max_samples:
                trimmed = trimmed[:max_samples]

            # Classify the hit.
            category, confidence = self.classify_hit(trimmed, sr)

            # Compute spectral centroid for the hit.
            sc = librosa.feature.spectral_centroid(y=trimmed, sr=sr)
            mean_centroid = float(np.mean(sc))

            onset_time_sec = float(onset_sample) / sr

            hits.append(
                DrumHit(
                    audio=trimmed.astype(np.float32),
                    onset_time=onset_time_sec,
                    category=category,
                    confidence=confidence,
                    spectral_centroid=mean_centroid,
                )
            )

        return hits

    # -- classification ----------------------------------------------------

    def classify_hit(
        self,
        audio: np.ndarray,
        sr: int,
    ) -> tuple[str, float]:
        """Classify a drum hit by its spectral characteristics.

        Heuristics:

        - **Kick**: low spectral centroid (<300 Hz), high energy below
          200 Hz (low-frequency energy ratio > 0.5).
        - **Snare**: mid centroid (300--2000 Hz), broadband noise (high
          spectral bandwidth).
        - **Hi-hat**: high centroid (>3000 Hz), typically short, metallic
          timbre.
        - **Perc**: everything else.

        Parameters
        ----------
        audio:
            Mono audio waveform of the hit (float32).
        sr:
            Sample rate.

        Returns
        -------
        tuple[str, float]
            ``(category, confidence)`` where *category* is one of
            ``"kick"``, ``"snare"``, ``"hihat"``, ``"perc"`` and
            *confidence* is in [0, 1].
        """
        if len(audio) == 0:
            return "perc", 0.0

        # -- Spectral centroid -----------------------------------------------
        sc = librosa.feature.spectral_centroid(y=audio, sr=sr)
        mean_centroid = float(np.mean(sc))

        # -- Spectral bandwidth ----------------------------------------------
        sb = librosa.feature.spectral_bandwidth(y=audio, sr=sr)
        mean_bandwidth = float(np.mean(sb))

        # -- Low-frequency energy ratio --------------------------------------
        lf_ratio = self._low_freq_energy_ratio(audio, sr, cutoff_hz=200.0)

        # -- Duration in seconds ---------------------------------------------
        duration_s = len(audio) / sr

        # -- Classification logic --------------------------------------------
        # Kick: low centroid, high low-frequency energy.
        if mean_centroid < 300.0 and lf_ratio > 0.5:
            confidence = min(1.0, lf_ratio * 0.6 + (1.0 - mean_centroid / 300.0) * 0.4)
            return "kick", float(np.clip(confidence, 0.0, 1.0))

        # Also catch kicks with slightly higher centroid but very dominant
        # low-frequency content.
        if mean_centroid < 500.0 and lf_ratio > 0.65:
            confidence = lf_ratio * 0.7
            return "kick", float(np.clip(confidence, 0.0, 1.0))

        # Hi-hat: high centroid, typically short.
        if mean_centroid > 3000.0:
            confidence = min(1.0, (mean_centroid - 3000.0) / 5000.0 * 0.5 + 0.5)
            # Boost confidence for short hits (closed hats).
            if duration_s < 0.15:
                confidence = min(1.0, confidence + 0.1)
            return "hihat", float(np.clip(confidence, 0.0, 1.0))

        # Snare: mid centroid, broadband.
        if 300.0 <= mean_centroid <= 2000.0 and mean_bandwidth > 1500.0:
            centroid_score = 1.0 - abs(mean_centroid - 1000.0) / 1000.0
            bandwidth_score = min(1.0, mean_bandwidth / 3000.0)
            confidence = centroid_score * 0.5 + bandwidth_score * 0.5
            return "snare", float(np.clip(confidence, 0.0, 1.0))

        # Snare with higher centroid but still broadband.
        if 2000.0 < mean_centroid <= 3000.0 and mean_bandwidth > 2000.0:
            confidence = min(1.0, mean_bandwidth / 4000.0) * 0.6
            return "snare", float(np.clip(confidence, 0.0, 1.0))

        # Default: perc.
        confidence = 0.4  # moderate confidence for catch-all
        return "perc", confidence

    # -- saving / export ---------------------------------------------------

    def save_kit(
        self,
        hits: list[DrumHit],
        output_dir: str,
        max_per_category: int = 5,
    ) -> Path:
        """Save extracted hits as a sample kit.

        Organises files by category, saves each as a normalised WAV file,
        and writes a ``kit.json`` in the extended format expected by
        :class:`~engine.synthesis.sample_player.SampleDrumKit`.

        Parameters
        ----------
        hits:
            List of extracted drum hits to save.
        output_dir:
            Directory in which to write the kit files.
        max_per_category:
            Maximum number of hits to save per category.  The hits with the
            highest confidence are kept.

        Returns
        -------
        Path
            Path to the generated ``kit.json`` file.
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        # Group by category, sort by confidence descending.
        by_category: dict[str, list[DrumHit]] = {}
        for h in hits:
            by_category.setdefault(h.category, []).append(h)
        for cat_hits in by_category.values():
            cat_hits.sort(key=lambda h: h.confidence, reverse=True)

        # MIDI note mapping for each category.
        # Uses standard GM drum note assignments.
        _CATEGORY_NOTES: dict[str, list[int]] = {
            "kick": [36, 35],
            "snare": [38, 40, 37],
            "hihat": [42, 44, 46],
            "perc": [39, 56, 48, 45, 41],
        }

        samples_config: dict[str, dict] = {}
        choke_groups: dict[str, list[int]] = {"hihats": []}
        saved_files: list[str] = []

        for category, cat_hits in by_category.items():
            selected = cat_hits[:max_per_category]
            available_notes = _CATEGORY_NOTES.get(category, [39])

            for idx, hit in enumerate(selected):
                # File name: category_N.wav
                filename = f"{category}_{idx}.wav"
                filepath = output_path / filename

                # Normalize to -1 dBFS.
                audio_norm = self._normalize_peak(hit.audio, target_db=-1.0)
                sf.write(str(filepath), audio_norm, self.sample_rate)
                saved_files.append(filename)

                # Assign to a MIDI note.
                if idx < len(available_notes):
                    note_num = available_notes[idx]
                else:
                    # Overflow: assign unused notes starting from 60.
                    note_num = 60 + len(samples_config)

                entry: dict = {
                    "file": filename,
                    "root_note": None,
                    "gain_db": 0.0,
                }

                # Hi-hat choke group.
                if category == "hihat":
                    entry["choke_group"] = "hihats"
                    choke_groups["hihats"].append(note_num)

                samples_config[str(note_num)] = entry

        # Remove empty choke groups.
        choke_groups = {k: v for k, v in choke_groups.items() if v}

        # Build kit.json.
        kit_data: dict = {
            "format": "extended",
            "choke_groups": choke_groups,
            "samples": samples_config,
        }

        kit_json_path = output_path / "kit.json"
        with open(kit_json_path, "w") as f:
            json.dump(kit_data, f, indent=2)

        return kit_json_path

    def export_best_hits(
        self,
        hits: list[DrumHit],
        output_dir: str,
    ) -> dict[str, Path]:
        """Export the single best (highest confidence) hit per category.

        Parameters
        ----------
        hits:
            List of extracted drum hits.
        output_dir:
            Directory in which to write the WAV files.

        Returns
        -------
        dict[str, Path]
            Mapping from category name to the saved WAV file path.
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        # Find best hit per category.
        best: dict[str, DrumHit] = {}
        for h in hits:
            if h.category not in best or h.confidence > best[h.category].confidence:
                best[h.category] = h

        result: dict[str, Path] = {}
        for category, hit in best.items():
            filepath = output_path / f"{category}.wav"
            audio_norm = self._normalize_peak(hit.audio, target_db=-1.0)
            sf.write(str(filepath), audio_norm, self.sample_rate)
            result[category] = filepath

        return result

    # -- helpers -----------------------------------------------------------

    @staticmethod
    def _normalize_peak(
        audio: np.ndarray,
        target_db: float = -1.0,
    ) -> np.ndarray:
        """Peak-normalize audio to *target_db* dBFS.

        Parameters
        ----------
        audio:
            Input waveform.
        target_db:
            Target peak level in dB (e.g. -1.0 for -1 dBFS).

        Returns
        -------
        np.ndarray
            Normalized audio (float32).
        """
        peak = float(np.max(np.abs(audio)))
        if peak == 0.0:
            return audio.astype(np.float32)
        target_lin = 10.0 ** (target_db / 20.0)
        return (audio * (target_lin / peak)).astype(np.float32)

    @staticmethod
    def _low_freq_energy_ratio(
        audio: np.ndarray,
        sr: int,
        cutoff_hz: float = 200.0,
    ) -> float:
        """Compute the ratio of energy below *cutoff_hz* to total energy.

        Uses the magnitude spectrum (FFT).

        Parameters
        ----------
        audio:
            Mono waveform.
        sr:
            Sample rate.
        cutoff_hz:
            Frequency boundary in Hz.

        Returns
        -------
        float
            Ratio in [0, 1].
        """
        if len(audio) == 0:
            return 0.0

        spectrum = np.abs(np.fft.rfft(audio))
        freqs = np.fft.rfftfreq(len(audio), d=1.0 / sr)
        total_energy = float(np.sum(spectrum ** 2))
        if total_energy == 0.0:
            return 0.0

        low_mask = freqs <= cutoff_hz
        low_energy = float(np.sum(spectrum[low_mask] ** 2))
        return low_energy / total_energy
