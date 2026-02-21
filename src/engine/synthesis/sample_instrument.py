"""Multisampled instrument playback engine.

Loads a directory of WAV samples with an ``instrument.json`` manifest
describing zones (root note, range) and renders melodic patterns by
selecting the closest zone and pitch-shifting via resampling.

The :class:`SampleInstrument` follows the same ``render_pattern`` interface
as :class:`~engine.synthesis.sample_player.SampleDrumKit` and
:class:`~engine.synthesis.drums.DrumKit`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np
from scipy import signal as scipy_signal

from engine.core.types import AudioArray, Note
from engine.synthesis.sample_player import SamplePlayer


@dataclass
class Zone:
    """A single sample zone within a :class:`SampleInstrument`.

    Each zone covers a range of MIDI notes and plays back from a WAV
    file rooted at *root_note*.  When a requested pitch falls within
    the zone's range, the sample is repitched accordingly.
    """

    player: SamplePlayer
    root_note: int
    low_note: int = 0
    high_note: int = 127
    loop: bool = False


class SampleInstrument:
    """Multisampled instrument that maps zones to pitch ranges.

    Loaded from a directory containing WAV files and an
    ``instrument.json`` manifest::

        {
          "name": "Piano",
          "zones": [
            {
              "file": "piano_C3.wav",
              "root_note": 48,
              "low_note": 0,
              "high_note": 54
            },
            {
              "file": "piano_C4.wav",
              "root_note": 60,
              "low_note": 55,
              "high_note": 127
            }
          ],
          "attack": 0.005,
          "release": 0.05,
          "loop": false
        }

    For single-sample instruments, a minimal manifest suffices::

        {
          "name": "Sax",
          "zones": [
            {"file": "alto_sax_C4.wav", "root_note": 60}
          ]
        }

    Parameters
    ----------
    sample_rate:
        Output sample rate for rendered audio.
    """

    def __init__(self, sample_rate: int = 44100) -> None:
        self._sample_rate = sample_rate
        self.name: str = ""
        self.zones: list[Zone] = []
        self.attack: float = 0.005  # seconds
        self.release: float = 0.05  # seconds
        self._directory: Path | None = None

    @classmethod
    def from_directory(
        cls,
        directory: str | Path,
        sample_rate: int = 44100,
    ) -> "SampleInstrument":
        """Load a multisampled instrument from a directory.

        The directory must contain an ``instrument.json`` manifest and
        the WAV files it references.

        Parameters
        ----------
        directory:
            Path to the instrument directory.
        sample_rate:
            Target output sample rate.

        Returns
        -------
        SampleInstrument
            A loaded instrument ready for rendering.

        Raises
        ------
        FileNotFoundError
            If the directory or manifest is missing.
        """
        directory = Path(directory)
        manifest_path = directory / "instrument.json"
        if not manifest_path.exists():
            raise FileNotFoundError(
                f"No instrument.json found in {directory}"
            )

        with open(manifest_path) as f:
            raw = json.load(f)

        inst = cls(sample_rate=sample_rate)
        inst._directory = directory
        inst.name = raw.get("name", directory.name)
        inst.attack = float(raw.get("attack", 0.005))
        inst.release = float(raw.get("release", 0.05))

        default_loop = bool(raw.get("loop", False))

        for zone_def in raw.get("zones", []):
            file_name = zone_def["file"]
            file_path = directory / file_name
            if not file_path.exists():
                continue

            root = int(zone_def.get("root_note", 60))
            loop = bool(zone_def.get("loop", default_loop))

            player = SamplePlayer(
                file_path=file_path,
                root_note=root,
                loop=loop,
                fade_in=0.0,
                fade_out=0.003,
            )

            zone = Zone(
                player=player,
                root_note=root,
                low_note=int(zone_def.get("low_note", 0)),
                high_note=int(zone_def.get("high_note", 127)),
                loop=loop,
            )
            inst.zones.append(zone)

        return inst

    def reload(self) -> None:
        """Re-read all WAV files from disk without creating a new instance."""
        if self._directory is None:
            raise RuntimeError(
                "Cannot reload: instrument was not loaded from a directory."
            )
        reloaded = SampleInstrument.from_directory(
            self._directory, self._sample_rate
        )
        self.name = reloaded.name
        self.zones = reloaded.zones
        self.attack = reloaded.attack
        self.release = reloaded.release

    def _find_zone(self, pitch: int) -> Zone | None:
        """Find the best zone for a given MIDI pitch.

        First checks for zones whose range covers the pitch, picking
        the one with the closest root_note.  If no zone covers the
        pitch, falls back to the zone with the closest root_note
        globally.
        """
        if not self.zones:
            return None

        # Prefer zones that contain the pitch in their range
        covering = [
            z for z in self.zones
            if z.low_note <= pitch <= z.high_note
        ]

        if covering:
            return min(covering, key=lambda z: abs(z.root_note - pitch))

        # Fallback: closest root_note regardless of range
        return min(self.zones, key=lambda z: abs(z.root_note - pitch))

    def render_note(
        self,
        pitch: int,
        num_samples: int,
        velocity: int = 100,
    ) -> AudioArray:
        """Render a single note at the given MIDI pitch.

        Parameters
        ----------
        pitch:
            MIDI note number (0--127).
        num_samples:
            Desired output length in samples.
        velocity:
            MIDI velocity (0--127).

        Returns
        -------
        AudioArray
            ``(num_samples,)`` float32 audio.
        """
        zone = self._find_zone(pitch)
        if zone is None:
            return np.zeros(num_samples, dtype=np.float32)

        pitch_shift = pitch - zone.root_note
        audio = zone.player.render(
            num_samples=num_samples,
            sample_rate=self._sample_rate,
            pitch_shift_semitones=float(pitch_shift),
            velocity=velocity,
        )

        # Apply ADSR-style envelope (attack + release)
        audio = self._apply_envelope(audio, num_samples)

        return audio.astype(np.float32)

    def _apply_envelope(self, audio: AudioArray, num_samples: int) -> AudioArray:
        """Apply attack/release envelope to rendered audio."""
        n = len(audio)
        if n == 0:
            return audio

        audio = audio.copy()
        sr = self._sample_rate

        # Attack ramp
        att_samples = min(int(self.attack * sr), n)
        if att_samples > 1:
            ramp = np.linspace(0.0, 1.0, att_samples, dtype=np.float32)
            audio[:att_samples] *= ramp

        # Release ramp — apply at the end of the buffer
        rel_samples = min(int(self.release * sr), n)
        if rel_samples > 1:
            ramp = np.linspace(1.0, 0.0, rel_samples, dtype=np.float32)
            audio[n - rel_samples:] *= ramp

        return audio

    def render_pattern(
        self,
        notes: Sequence[Note],
        total_samples: int,
        bpm: float,
    ) -> AudioArray:
        """Render a pattern of notes into a single buffer.

        Same interface as
        :meth:`~engine.synthesis.sample_player.SampleDrumKit.render_pattern`.

        Each note renders into the remaining buffer space from its start
        position so the sample's natural decay rings out fully.

        Parameters
        ----------
        notes:
            Sequence of note events with pitch, velocity, start, duration.
        total_samples:
            Length of the output buffer in samples.
        bpm:
            Tempo in beats per minute.

        Returns
        -------
        AudioArray
            ``(total_samples,)`` float32 mixed audio.
        """
        out = np.zeros(total_samples, dtype=np.float64)
        beats_to_sec = 60.0 / bpm

        for note in notes:
            start = int(note.start * beats_to_sec * self._sample_rate)
            if start >= total_samples:
                continue

            # Render into all remaining buffer so the sample rings out
            remaining = total_samples - start
            audio = self.render_note(note.pitch, remaining, note.velocity)
            n = min(len(audio), remaining)
            out[start:start + n] += audio[:n].astype(np.float64)

        # Soft-limit overlapping notes
        peak = np.max(np.abs(out))
        if peak > 1.0:
            out = np.tanh(out / peak * 1.5) / np.tanh(1.5)

        return out.astype(np.float32)
