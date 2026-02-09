"""Sample-based playback engine for drum kits and one-shot sounds.

Loads WAV files (mono or stereo, any sample rate), provides pitch shifting
via resampling, velocity-responsive playback with volume scaling, one-shot
and looping modes, and amplitude envelopes for fade-in/out.

The :class:`SampleDrumKit` maps MIDI note numbers to loaded samples and
renders patterns identically to the synthesised :class:`~engine.synthesis.drums.DrumKit`.

Supports choke groups (e.g. closed hi-hat silencing open hi-hat) and an
extended JSON kit format with per-sample gain, decay, and choke group
assignments.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np
import soundfile as sf
from scipy import signal as scipy_signal

from engine.core.types import AudioArray, Note


# ---------------------------------------------------------------------------
# SamplePlayer -- single-sample loader and playback engine
# ---------------------------------------------------------------------------


@dataclass
class SamplePlayer:
    """Loads a WAV file and plays it back with pitch shifting, velocity
    scaling, looping, and amplitude envelope.

    Parameters
    ----------
    file_path:
        Path to a WAV file.  Loaded eagerly on construction.
    root_note:
        The MIDI note at which the sample plays at its original pitch.
        Used for pitch-shifting calculations.
    loop:
        If ``True``, the sample loops indefinitely.  If ``False`` (default),
        it plays once and stops (one-shot mode).
    fade_in:
        Fade-in time in seconds applied at the start of playback.
    fade_out:
        Fade-out time in seconds applied at the end of the rendered region.
    """

    file_path: Path
    root_note: int = 60
    loop: bool = False
    fade_in: float = 0.0
    fade_out: float = 0.005
    _data: AudioArray = field(init=False, repr=False)
    _native_sr: int = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.file_path = Path(self.file_path)
        data, sr = sf.read(str(self.file_path), dtype="float32", always_2d=False)
        # Ensure mono: if stereo, average channels.
        if data.ndim == 2:
            data = np.mean(data, axis=1).astype(np.float32)
        self._data = data
        self._native_sr = int(sr)

    # -- core playback --------------------------------------------------------

    def render(
        self,
        num_samples: int,
        sample_rate: int,
        pitch_shift_semitones: float = 0.0,
        velocity: int = 127,
    ) -> AudioArray:
        """Render the sample into a buffer of *num_samples* length.

        Parameters
        ----------
        num_samples:
            Desired output length in samples.
        sample_rate:
            Target sample rate in Hz.
        pitch_shift_semitones:
            Pitch shift amount in semitones (positive = higher, negative =
            lower).  Implemented via resampling (repitch).
        velocity:
            MIDI velocity (0--127).  Scales output amplitude.

        Returns
        -------
        AudioArray
            ``(num_samples,)`` float32 rendered audio.
        """
        # --- resample to target sample rate if needed --------------------------
        audio = self._data.copy()
        if self._native_sr != sample_rate:
            # Resample from native SR to target SR.
            num_resampled = int(round(len(audio) * sample_rate / self._native_sr))
            if num_resampled > 0:
                audio = scipy_signal.resample(audio, num_resampled).astype(np.float32)
            else:
                audio = np.empty(0, dtype=np.float32)

        # --- pitch shifting via resampling (repitch) ---------------------------
        if pitch_shift_semitones != 0.0:
            ratio = 2.0 ** (pitch_shift_semitones / 12.0)
            # To pitch up by `ratio`, we need fewer source samples to fill the
            # same duration, so we resample to len/ratio then play at original rate.
            new_len = int(round(len(audio) / ratio))
            if new_len > 0:
                audio = scipy_signal.resample(audio, new_len).astype(np.float32)
            else:
                audio = np.empty(0, dtype=np.float32)

        # --- loop or one-shot --------------------------------------------------
        if len(audio) == 0:
            return np.zeros(num_samples, dtype=np.float32)

        if self.loop:
            # Tile the sample to fill the requested length.
            repeats = (num_samples // len(audio)) + 2
            audio = np.tile(audio, repeats)[:num_samples]
        else:
            # One-shot: pad or truncate.
            if len(audio) >= num_samples:
                audio = audio[:num_samples]
            else:
                audio = np.pad(audio, (0, num_samples - len(audio)),
                               mode="constant").astype(np.float32)

        # --- amplitude envelope (fade in / fade out) ---------------------------
        audio = self._apply_fades(audio, sample_rate)

        # --- velocity scaling --------------------------------------------------
        vel_scale = float(np.clip(velocity, 0, 127)) / 127.0
        # Use a slight power curve for more natural dynamics.
        vel_scale = vel_scale ** 1.5
        audio = audio * vel_scale

        return audio.astype(np.float32)

    def _apply_fades(self, audio: AudioArray, sample_rate: int) -> AudioArray:
        """Apply fade-in and fade-out amplitude envelopes."""
        n = len(audio)
        if n == 0:
            return audio

        audio = audio.copy()

        # Fade in.
        if self.fade_in > 0.0:
            fade_in_samples = min(int(self.fade_in * sample_rate), n)
            if fade_in_samples > 0:
                ramp = np.linspace(0.0, 1.0, fade_in_samples, dtype=np.float32)
                audio[:fade_in_samples] *= ramp

        # Fade out.
        if self.fade_out > 0.0:
            fade_out_samples = min(int(self.fade_out * sample_rate), n)
            if fade_out_samples > 0:
                # Find the last non-zero sample to apply fade-out near the end
                # of actual content, not the zero-padded tail.
                ramp = np.linspace(1.0, 0.0, fade_out_samples, dtype=np.float32)
                audio[n - fade_out_samples:] *= ramp

        return audio

    @property
    def duration(self) -> float:
        """Duration of the loaded sample in seconds at native sample rate."""
        return len(self._data) / self._native_sr

    @property
    def native_sample_rate(self) -> int:
        """The original sample rate of the loaded WAV file."""
        return self._native_sr


# ---------------------------------------------------------------------------
# SampleDrumKit -- maps MIDI notes to SamplePlayer instances
# ---------------------------------------------------------------------------

# Default GM drum mapping: note number -> sample file stem.
_DEFAULT_NOTE_MAP: dict[int, str] = {
    35: "kick_808",
    36: "kick_808",
    37: "rimshot",
    38: "snare",
    39: "clap",
    40: "snare",
    41: "tom_low",
    42: "hihat_closed",
    43: "tom_low",
    44: "hihat_closed",
    45: "tom_mid",
    46: "hihat_open",
    47: "tom_mid",
    48: "tom_high",
    49: "hihat_open",
    50: "tom_high",
    51: "hihat_closed",
    56: "cowbell",
}


_DEFAULT_CHOKE_GROUPS: dict[str, set[int]] = {
    "hihats": {42, 44, 46},
}


class SampleDrumKit:
    """Maps MIDI note numbers to :class:`SamplePlayer` instances for
    sample-based drum playback.

    Can be loaded from a directory of WAV files or constructed manually.

    Parameters
    ----------
    sample_rate:
        Output sample rate for rendered audio.
    """

    def __init__(self, sample_rate: int = 44100) -> None:
        self._sample_rate = sample_rate
        self.samples: dict[int, SamplePlayer] = {}
        self.choke_groups: dict[str, set[int]] = {}
        self._gain_db: dict[int, float] = {}
        self._decay_ms: dict[int, float] = {}
        self._directory: Path | None = None
        self._note_map: dict[int, str] | None = None
        self._kit_json_config: dict | None = None

    # -- construction helpers --------------------------------------------------

    @classmethod
    def from_directory(
        cls,
        directory: str | Path,
        sample_rate: int = 44100,
        note_map: dict[int, str] | None = None,
    ) -> "SampleDrumKit":
        """Load a drum kit from a directory of WAV files.

        The directory should contain files like ``kick_808.wav``,
        ``snare.wav``, ``hihat_closed.wav``, etc.  A mapping JSON file
        named ``kit.json`` is used if present; otherwise the default
        General MIDI mapping is applied.

        Supports two JSON formats:

        **Simple format** (backward compatible)::

            {"36": "kick_808", "42": "hihat_closed", ...}

        **Extended format** (with choke groups, gain, decay)::

            {
              "format": "extended",
              "choke_groups": {"hihats": [42, 44, 46]},
              "samples": {
                "36": {"file": "kick_808.wav", "root_note": null, "gain_db": 0.0},
                "42": {"file": "hihat_closed.wav", "gain_db": -2.0, "choke_group": "hihats"}
              }
            }

        Parameters
        ----------
        directory:
            Path to the directory containing WAV files.
        sample_rate:
            Target output sample rate.
        note_map:
            Optional custom mapping from MIDI note numbers to file stems.
            If ``None``, uses the default GM drum map or ``kit.json``.

        Returns
        -------
        SampleDrumKit
            A kit with samples loaded from the directory.
        """
        directory = Path(directory)
        kit = cls(sample_rate=sample_rate)
        kit._directory = directory

        # Try loading custom mapping from kit.json.
        kit_json = directory / "kit.json"
        extended = False
        choke_groups_from_json: dict[str, set[int]] = {}
        gain_db_map: dict[int, float] = {}
        decay_ms_map: dict[int, float] = {}

        if note_map is None and kit_json.exists():
            with open(kit_json) as f:
                raw = json.load(f)
            kit._kit_json_config = raw

            if raw.get("format") == "extended":
                # ---- Extended format ----
                extended = True
                note_map = {}

                # Parse choke groups.
                for group_name, members in raw.get("choke_groups", {}).items():
                    choke_groups_from_json[group_name] = set(int(m) for m in members)

                # Parse per-sample entries.
                for note_str, entry in raw.get("samples", {}).items():
                    note_num = int(note_str)
                    file_val = entry.get("file", "")
                    # Strip .wav extension to get stem for lookup.
                    stem = file_val.rsplit(".", 1)[0] if "." in file_val else file_val
                    note_map[note_num] = stem

                    if entry.get("gain_db") is not None:
                        gain_db_map[note_num] = float(entry["gain_db"])

                    if entry.get("decay_ms") is not None:
                        decay_ms_map[note_num] = float(entry["decay_ms"])

                    # Per-sample choke_group adds to choke groups dict.
                    cg = entry.get("choke_group")
                    if cg is not None:
                        choke_groups_from_json.setdefault(cg, set()).add(note_num)
            else:
                # ---- Simple (legacy) format ----
                note_map = {int(k): v for k, v in raw.items()}

        if note_map is None:
            note_map = _DEFAULT_NOTE_MAP

        kit._note_map = dict(note_map)

        # Build an index of available files (stem -> Path).
        available: dict[str, Path] = {}
        for wav_file in directory.glob("*.wav"):
            available[wav_file.stem] = wav_file

        # Map notes to samples.
        for note_num, stem in note_map.items():
            if stem in available:
                player = SamplePlayer(
                    file_path=available[stem],
                    root_note=note_num,
                    loop=False,
                    fade_in=0.0,
                    fade_out=0.003,
                )
                kit.samples[note_num] = player

        # Store per-sample metadata.
        kit._gain_db = gain_db_map
        kit._decay_ms = decay_ms_map

        # Choke groups: use JSON-defined groups if available, otherwise defaults.
        if choke_groups_from_json:
            kit.choke_groups = choke_groups_from_json
        else:
            kit.choke_groups = {
                name: members.copy() for name, members in _DEFAULT_CHOKE_GROUPS.items()
            }

        return kit

    def add_sample(self, note: int, player: SamplePlayer) -> None:
        """Map a MIDI note number to a :class:`SamplePlayer`.

        Parameters
        ----------
        note:
            MIDI note number (0--127).
        player:
            The sample player to use for this note.
        """
        self.samples[note] = player

    # -- hot reload ------------------------------------------------------------

    def reload(self) -> None:
        """Re-read all WAV files from disk without creating a new instance.

        Useful for swapping samples during iteration: replace WAV files on
        disk, then call ``kit.reload()`` to pick up the changes.  The note
        mapping, choke groups, gain/decay settings, and sample rate are
        preserved.

        Raises
        ------
        RuntimeError
            If the kit was not loaded from a directory (no path stored).
        """
        if self._directory is None:
            raise RuntimeError(
                "Cannot reload: kit was not loaded from a directory."
            )

        # Rebuild available file index.
        available: dict[str, Path] = {}
        for wav_file in self._directory.glob("*.wav"):
            available[wav_file.stem] = wav_file

        # Re-read kit.json if it exists (picks up mapping changes too).
        kit_json = self._directory / "kit.json"
        if kit_json.exists():
            with open(kit_json) as f:
                raw = json.load(f)
            self._kit_json_config = raw

            if raw.get("format") == "extended":
                note_map: dict[int, str] = {}
                choke_groups: dict[str, set[int]] = {}
                gain_db: dict[int, float] = {}
                decay_ms: dict[int, float] = {}

                for group_name, members in raw.get("choke_groups", {}).items():
                    choke_groups[group_name] = set(int(m) for m in members)

                for note_str, entry in raw.get("samples", {}).items():
                    note_num = int(note_str)
                    file_val = entry.get("file", "")
                    stem = file_val.rsplit(".", 1)[0] if "." in file_val else file_val
                    note_map[note_num] = stem

                    if entry.get("gain_db") is not None:
                        gain_db[note_num] = float(entry["gain_db"])
                    if entry.get("decay_ms") is not None:
                        decay_ms[note_num] = float(entry["decay_ms"])

                    cg = entry.get("choke_group")
                    if cg is not None:
                        choke_groups.setdefault(cg, set()).add(note_num)

                self._note_map = note_map
                self._gain_db = gain_db
                self._decay_ms = decay_ms
                if choke_groups:
                    self.choke_groups = choke_groups
            else:
                self._note_map = {int(k): v for k, v in raw.items()}

        # Reload SamplePlayer instances for every mapped note.
        note_map = self._note_map or _DEFAULT_NOTE_MAP
        new_samples: dict[int, SamplePlayer] = {}
        for note_num, stem in note_map.items():
            if stem in available:
                player = SamplePlayer(
                    file_path=available[stem],
                    root_note=note_num,
                    loop=False,
                    fade_in=0.0,
                    fade_out=0.003,
                )
                new_samples[note_num] = player
        self.samples = new_samples

    # -- rendering -------------------------------------------------------------

    def render_hit(
        self,
        note: int,
        velocity: int = 100,
        sample_rate: int | None = None,
        pitch_shift_semitones: float = 0.0,
        num_samples: int | None = None,
    ) -> AudioArray:
        """Render a single drum hit for the given MIDI note.

        Applies per-sample ``gain_db`` and ``decay_ms`` settings from the
        kit configuration if present.

        Parameters
        ----------
        note:
            MIDI note number selecting the drum sound.
        velocity:
            Hit velocity (0--127).
        sample_rate:
            Output sample rate.  Defaults to the kit's sample rate.
        pitch_shift_semitones:
            Optional pitch shift in semitones.
        num_samples:
            Desired output length.  If ``None``, uses the full sample
            length.

        Returns
        -------
        AudioArray
            Rendered drum hit audio, or silence for unmapped notes.
        """
        sr = sample_rate or self._sample_rate

        if note not in self.samples:
            return np.zeros(num_samples or sr, dtype=np.float32)

        player = self.samples[note]

        if num_samples is None:
            # Use the natural sample length at the target sample rate.
            num_samples = int(player.duration * sr) + 1

        audio = player.render(
            num_samples=num_samples,
            sample_rate=sr,
            pitch_shift_semitones=pitch_shift_semitones,
            velocity=velocity,
        )

        # Apply per-sample gain offset (dB).
        if note in self._gain_db:
            gain_linear = 10.0 ** (self._gain_db[note] / 20.0)
            audio = audio * gain_linear

        # Apply per-sample decay truncation (ms).
        if note in self._decay_ms:
            decay_samples = int(self._decay_ms[note] / 1000.0 * sr)
            if decay_samples < len(audio):
                # Fade out over 5ms at the decay point, then silence.
                fade_len = min(int(0.005 * sr), decay_samples)
                if fade_len > 0:
                    ramp = np.linspace(1.0, 0.0, fade_len, dtype=np.float32)
                    audio[decay_samples - fade_len : decay_samples] *= ramp
                audio[decay_samples:] = 0.0

        return audio.astype(np.float32)

    def _find_choke_group(self, note: int) -> str | None:
        """Return the choke group name that *note* belongs to, or ``None``."""
        for group_name, members in self.choke_groups.items():
            if note in members:
                return group_name
        return None

    def render_pattern(
        self,
        notes: Sequence[Note],
        total_samples: int,
        bpm: float,
    ) -> AudioArray:
        """Render a full drum pattern by placing sample hits into a buffer.

        Implements choke-group behaviour: when a note belonging to a choke
        group triggers, any audio from *other* notes in the same group that
        is still sounding at that point is faded out with a fast 2 ms
        cosine fade.

        Identical interface to :meth:`~engine.synthesis.drums.DrumKit.render_pattern`.

        Parameters
        ----------
        notes:
            Sequence of drum note events.
        total_samples:
            Length of the output buffer in samples.
        bpm:
            Tempo in beats per minute.

        Returns
        -------
        AudioArray
            ``(total_samples,)`` float32 mixed drum pattern.
        """
        out = np.zeros(total_samples, dtype=np.float64)
        beats_to_seconds = 60.0 / bpm

        # Sort notes by onset time so choke processing works chronologically.
        sorted_notes = sorted(notes, key=lambda n: n.start)

        # Per-note separate buffers so choke groups can selectively silence
        # audio from specific notes.  Maps note_number -> list of
        # (start_sample, end_sample) regions in `out` for active hits.
        # We render each note into its own layer, then apply chokes, then
        # sum into `out`.
        #
        # For efficiency we use a per-pitch-number layer buffer.
        layers: dict[int, np.ndarray] = {}

        # Track active hit regions per pitch for choke processing.
        # Each entry: (start_sample, end_sample) of audio placed.
        active_regions: dict[int, list[tuple[int, int]]] = {}

        fade_ms = 2.0  # choke fade-out duration in ms
        fade_samples = max(1, int(fade_ms / 1000.0 * self._sample_rate))

        for n in sorted_notes:
            start_sample = int(n.start * beats_to_seconds * self._sample_rate)
            if start_sample >= total_samples:
                continue

            hit_duration_sec = n.duration * beats_to_seconds
            hit_samples = int(hit_duration_sec * self._sample_rate)
            hit_samples = min(hit_samples, total_samples - start_sample)
            if hit_samples <= 0:
                continue

            hit = self.render_hit(n.pitch, n.velocity, num_samples=hit_samples)
            end_sample = start_sample + len(hit)
            end_sample = min(end_sample, total_samples)
            copy_n = end_sample - start_sample
            if copy_n <= 0:
                continue

            # ---- Choke group processing ----
            choke_group = self._find_choke_group(n.pitch)
            if choke_group is not None:
                # Fade out audio from other notes in the same choke group
                # that overlap at this hit's start_sample.
                for other_pitch in self.choke_groups[choke_group]:
                    if other_pitch == n.pitch:
                        continue
                    if other_pitch not in layers:
                        continue
                    layer = layers[other_pitch]
                    for region_start, region_end in active_regions.get(other_pitch, []):
                        # Does this region overlap with the choke point?
                        if region_end <= start_sample:
                            continue  # already ended before choke
                        if region_start >= start_sample:
                            continue  # starts at or after choke (shouldn't happen in sorted order, but safe)

                        # Apply fast fade-out starting at start_sample.
                        fade_end = min(start_sample + fade_samples, region_end, total_samples)
                        fade_n = fade_end - start_sample
                        if fade_n > 0:
                            ramp = np.linspace(1.0, 0.0, fade_n, dtype=np.float64)
                            layer[start_sample:fade_end] *= ramp
                        # Silence everything after the fade.
                        if fade_end < region_end:
                            silence_end = min(region_end, total_samples)
                            layer[fade_end:silence_end] = 0.0

            # ---- Place the hit into a per-pitch layer ----
            if n.pitch not in layers:
                layers[n.pitch] = np.zeros(total_samples, dtype=np.float64)
            layers[n.pitch][start_sample:end_sample] += hit[:copy_n].astype(np.float64)

            # Track region for future choke processing.
            active_regions.setdefault(n.pitch, []).append((start_sample, end_sample))

        # Sum all layers into the output buffer.
        for layer in layers.values():
            out += layer

        # Soft limit to prevent clipping from overlapping hits.
        peak = np.max(np.abs(out))
        if peak > 1.0:
            out = np.tanh(out / peak * 1.5) / np.tanh(1.5)

        return out.astype(np.float32)
