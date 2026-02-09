"""Multi-layer synthesis engine orchestrator.

Manages multiple synthesis layers (sub, mid, top, etc.), each with its
own frequency range, gain, and pan settings.  Renders note patterns into
audio through configurable oscillator/distortion/envelope pipelines.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from engine.core.config import EngineConfig
from engine.core.types import (
    AudioArray,
    AudioBuffer,
    FrequencyRange,
    MID_BASS_RANGE,
    Note,
    Pattern,
    SUB_RANGE,
    TOP_RANGE,
)
from engine.synthesis.oscillators import (
    midi_to_hz,
    render_fm,
    render_saw,
    render_sine,
    render_supersaw,
)
from engine.synthesis.envelope import (
    ADSREnvelope,
    SUB_BASS,
    BASS_PLUCK,
    render_adsr,
    apply_envelope,
)
from engine.synthesis.waveshaping import (
    multiband_distortion,
    tube_saturation,
)


# ---------------------------------------------------------------------------
# SynthLayer -- descriptor for a single synthesis voice / band
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class SynthLayer:
    """A single layer in a multi-band synthesis stack.

    Parameters
    ----------
    name:
        Unique human-readable identifier for the layer.
    frequency_range:
        The frequency band this layer is responsible for.
    gain_db:
        Gain applied to this layer in decibels (0 dB = unity).
    pan:
        Stereo pan position: -1.0 (hard left) to 1.0 (hard right),
        0.0 = centre.
    mute:
        When *True* the layer produces silence during rendering.
    """

    name: str
    frequency_range: FrequencyRange
    gain_db: float = 0.0
    pan: float = 0.0
    mute: bool = False


# ---------------------------------------------------------------------------
# SynthEngine -- multi-layer orchestrator
# ---------------------------------------------------------------------------


class SynthEngine:
    """Orchestrates multiple :class:`SynthLayer` instances.

    Parameters
    ----------
    config:
        Engine-wide configuration (sample rate, BPM, etc.).
    """

    def __init__(self, config: EngineConfig) -> None:
        self._config = config
        self._layers: dict[str, SynthLayer] = {}

    # -- layer management ------------------------------------------------------

    def add_layer(self, layer: SynthLayer) -> None:
        """Register a synthesis layer.

        Parameters
        ----------
        layer:
            The layer to add.  Its *name* must be unique within this engine.

        Raises
        ------
        ValueError
            If a layer with the same name already exists.
        """
        if layer.name in self._layers:
            raise ValueError(
                f"Layer '{layer.name}' already exists. "
                "Remove it first or choose a different name."
            )
        self._layers[layer.name] = layer

    def remove_layer(self, name: str) -> None:
        """Remove a layer by name.

        Parameters
        ----------
        name:
            Name of the layer to remove.

        Raises
        ------
        KeyError
            If no layer with the given name is registered.
        """
        try:
            del self._layers[name]
        except KeyError:
            raise KeyError(
                f"No layer named '{name}'. "
                f"Available: {list(self._layers)}"
            ) from None

    def get_layer(self, name: str) -> SynthLayer:
        """Look up a layer by name.

        Parameters
        ----------
        name:
            Name of the desired layer.

        Returns
        -------
        SynthLayer

        Raises
        ------
        KeyError
            If no layer with the given name is registered.
        """
        try:
            return self._layers[name]
        except KeyError:
            raise KeyError(
                f"No layer named '{name}'. "
                f"Available: {list(self._layers)}"
            ) from None

    @property
    def layers(self) -> list[SynthLayer]:
        """Return all registered layers in insertion order."""
        return list(self._layers.values())

    # -- factory ---------------------------------------------------------------

    @classmethod
    def create_bass_stack(cls, config: EngineConfig) -> SynthEngine:
        """Create a standard three-layer bass synthesis stack.

        Layers
        ------
        sub   : 30--80 Hz,   0 dB
        mid   : 80--400 Hz, -3 dB
        top   : 400--20 000 Hz, -6 dB

        Parameters
        ----------
        config:
            Engine-wide configuration.

        Returns
        -------
        SynthEngine
            A new engine pre-populated with three layers.
        """
        engine = cls(config)
        engine.add_layer(
            SynthLayer(name="sub", frequency_range=FrequencyRange(30, 80), gain_db=0.0)
        )
        engine.add_layer(
            SynthLayer(name="mid", frequency_range=FrequencyRange(80, 400), gain_db=-3.0)
        )
        engine.add_layer(
            SynthLayer(
                name="top", frequency_range=FrequencyRange(400, 20000), gain_db=-6.0
            )
        )
        return engine

    # -- note rendering --------------------------------------------------------

    def _render_note(
        self,
        note: Note,
        num_samples: int,
        render_fn: Callable[[float, int, int], tuple[AudioArray, float]],
        envelope: ADSREnvelope,
    ) -> AudioArray:
        """Render a single note into a buffer of *num_samples* length."""
        sr = self._config.sample_rate
        beats_to_sec = 60.0 / self._config.bpm

        start_sample = int(note.start * beats_to_sec * sr)
        note_duration_sec = note.duration * beats_to_sec
        note_samples = int(note_duration_sec * sr)

        if note_samples <= 0 or start_sample >= num_samples:
            return np.zeros(num_samples, dtype=np.float32)

        freq = midi_to_hz(note.pitch)
        audio, _ = render_fn(freq, note_samples, sr)

        # Apply envelope
        env = render_adsr(envelope, note_duration_sec, sr)
        audio = apply_envelope(audio, env)

        # Velocity scaling
        vel_scale = note.velocity / 127.0
        audio = audio * vel_scale

        # Place into output buffer
        out = np.zeros(num_samples, dtype=np.float32)
        end_sample = min(start_sample + len(audio), num_samples)
        copy_len = end_sample - start_sample
        if copy_len > 0:
            out[start_sample:end_sample] = audio[:copy_len]

        return out

    # -- rendering -------------------------------------------------------------

    def render_layers(
        self,
        patterns: dict[str, Pattern],
        duration_beats: float,
    ) -> dict[str, AudioBuffer]:
        """Render each layer's pattern into an :class:`AudioBuffer`.

        Uses the built-in oscillator bank and waveshaping engine to
        produce audio for each layer:

        - **sub**: Pure sine with light tube saturation
        - **mid**: SuperSaw through multiband distortion
        - **top**: FM synthesis for metallic/harmonic presence

        Custom render functions can be assigned via :attr:`SynthLayer`
        subclassing or by calling :meth:`render_pattern` directly.

        Parameters
        ----------
        patterns:
            Mapping of layer name to the note pattern to render.
        duration_beats:
            Total duration to render in beats.

        Returns
        -------
        dict[str, AudioBuffer]
            A mapping of layer name to its rendered audio.
        """
        sr = self._config.sample_rate
        num_samples = int(duration_beats * self._config.samples_per_beat)
        results: dict[str, AudioBuffer] = {}

        # Default render functions and envelopes per layer name
        layer_configs: dict[str, tuple[
            Callable[[float, int, int], tuple[AudioArray, float]],
            ADSREnvelope,
        ]] = {
            "sub": (
                lambda f, n, sr: render_sine(f, n, sr),
                SUB_BASS,
            ),
            "mid": (
                lambda f, n, sr: render_supersaw(f, n, sr, num_voices=7, detune_amount=0.3),
                BASS_PLUCK,
            ),
            "top": (
                lambda f, n, sr: render_fm(f, f * 2, mod_index=6.0, num_samples=n, sample_rate=sr),
                ADSREnvelope(attack=0.005, decay=0.1, sustain=0.5, release=0.15),
            ),
        }

        for name, layer in self._layers.items():
            if layer.mute:
                data = np.zeros(num_samples, dtype=np.float32)
                results[name] = AudioBuffer(data=data, sample_rate=sr)
                continue

            pattern = patterns.get(name, [])
            render_fn, envelope = layer_configs.get(
                name,
                (lambda f, n, sr: render_saw(f, n, sr), BASS_PLUCK),
            )

            # Render and sum all notes in the pattern
            mix = np.zeros(num_samples, dtype=np.float64)
            for note in pattern:
                rendered = self._render_note(note, num_samples, render_fn, envelope)
                mix += rendered.astype(np.float64)

            data = mix.astype(np.float32)

            # Per-layer processing
            if name == "sub":
                data = tube_saturation(data, drive=1.5)
            elif name == "mid":
                data = multiband_distortion(
                    data, sr,
                    sub_drive=1.0, mid_drive=8.0, top_drive=4.0,
                )
            elif name == "top":
                data = multiband_distortion(
                    data, sr,
                    sub_drive=0.5, mid_drive=3.0, top_drive=6.0,
                )

            # Apply layer gain
            gain_linear = self.db_to_linear(layer.gain_db)
            data = data * gain_linear

            results[name] = AudioBuffer(data=data, sample_rate=sr)

        return results

    # -- utility ---------------------------------------------------------------

    @staticmethod
    def db_to_linear(db: float) -> float:
        """Convert a decibel value to a linear amplitude multiplier.

        Parameters
        ----------
        db:
            Gain in decibels.

        Returns
        -------
        float
            Corresponding linear amplitude (always >= 0).
        """
        return 10.0 ** (db / 20.0)

    @staticmethod
    def linear_to_db(linear: float) -> float:
        """Convert a linear amplitude multiplier to decibels.

        Parameters
        ----------
        linear:
            Linear amplitude (must be > 0).

        Returns
        -------
        float
            Corresponding value in decibels.

        Raises
        ------
        ValueError
            If *linear* is not positive.
        """
        if linear <= 0:
            raise ValueError(
                f"linear amplitude must be positive, got {linear}"
            )
        return 20.0 * math.log10(linear)
