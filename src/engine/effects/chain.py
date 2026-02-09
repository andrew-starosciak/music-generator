"""Pedalboard-based effects chain builder.

Provides a fluent API for constructing audio effect chains using
Spotify's ``pedalboard`` library, with factory presets for common
signal paths (wobble bass, master bus, etc.).
"""

from __future__ import annotations

import pedalboard

from engine.core.types import AudioArray, AudioBuffer


class EffectsChain:
    """A mutable, ordered chain of audio effects backed by :pypi:`pedalboard`.

    All ``add_*`` methods return *self* so calls can be chained fluently::

        chain = (
            EffectsChain(44100)
            .add_highpass(cutoff_hz=60.0)
            .add_compressor(threshold_db=-18.0)
            .add_limiter()
        )
        out = chain.process(buf)

    Parameters
    ----------
    sample_rate:
        Sample rate in Hz used when processing audio through the chain.
    """

    def __init__(self, sample_rate: int = 44100) -> None:
        self.sample_rate: int = sample_rate
        self._board: pedalboard.Pedalboard = pedalboard.Pedalboard()

    # -- filter effects --------------------------------------------------------

    def add_ladder_filter(
        self,
        cutoff_hz: float = 1000.0,
        resonance: float = 0.5,
        mode: str = "lowpass",
    ) -> "EffectsChain":
        """Add a :class:`pedalboard.LadderFilter` to the chain.

        Parameters
        ----------
        cutoff_hz:
            Filter cutoff frequency in Hz.
        resonance:
            Filter resonance (Q) in the range 0.0 -- 1.0.
        mode:
            One of ``"lowpass"``, ``"highpass"``, ``"bandpass"``.
        """
        mode_map: dict[str, pedalboard.LadderFilter.Mode] = {
            "lowpass": pedalboard.LadderFilter.Mode.LPF12,
            "highpass": pedalboard.LadderFilter.Mode.HPF12,
            "bandpass": pedalboard.LadderFilter.Mode.BPF12,
        }
        resolved_mode = mode_map.get(mode.lower())
        if resolved_mode is None:
            raise ValueError(
                f"Unknown LadderFilter mode {mode!r}. "
                f"Expected one of {list(mode_map)}"
            )
        self._board.append(
            pedalboard.LadderFilter(
                cutoff_hz=cutoff_hz,
                resonance=resonance,
                mode=resolved_mode,
            )
        )
        return self

    def add_highpass(self, cutoff_hz: float = 30.0) -> "EffectsChain":
        """Add a :class:`pedalboard.HighpassFilter`."""
        self._board.append(pedalboard.HighpassFilter(cutoff_frequency_hz=cutoff_hz))
        return self

    def add_lowpass(self, cutoff_hz: float = 20000.0) -> "EffectsChain":
        """Add a :class:`pedalboard.LowpassFilter`."""
        self._board.append(pedalboard.LowpassFilter(cutoff_frequency_hz=cutoff_hz))
        return self

    # -- dynamics --------------------------------------------------------------

    def add_compressor(
        self,
        threshold_db: float = -20.0,
        ratio: float = 4.0,
        attack_ms: float = 5.0,
        release_ms: float = 100.0,
    ) -> "EffectsChain":
        """Add a :class:`pedalboard.Compressor`."""
        self._board.append(
            pedalboard.Compressor(
                threshold_db=threshold_db,
                ratio=ratio,
                attack_ms=attack_ms,
                release_ms=release_ms,
            )
        )
        return self

    def add_limiter(
        self,
        threshold_db: float = -1.0,
        release_ms: float = 100.0,
    ) -> "EffectsChain":
        """Add a :class:`pedalboard.Limiter`."""
        self._board.append(
            pedalboard.Limiter(
                threshold_db=threshold_db,
                release_ms=release_ms,
            )
        )
        return self

    # -- distortion / saturation -----------------------------------------------

    def add_distortion(self, drive_db: float = 20.0) -> "EffectsChain":
        """Add a :class:`pedalboard.Distortion`."""
        self._board.append(pedalboard.Distortion(drive_db=drive_db))
        return self

    # -- spatial / reverb ------------------------------------------------------

    def add_reverb(
        self,
        room_size: float = 0.5,
        damping: float = 0.5,
        wet_level: float = 0.3,
    ) -> "EffectsChain":
        """Add a :class:`pedalboard.Reverb`."""
        self._board.append(
            pedalboard.Reverb(
                room_size=room_size,
                damping=damping,
                wet_level=wet_level,
            )
        )
        return self

    def add_convolution(self, impulse_response_path: str) -> "EffectsChain":
        """Add a :class:`pedalboard.Convolution` reverb loaded from an IR file.

        Parameters
        ----------
        impulse_response_path:
            Path to an impulse-response audio file (WAV, FLAC, etc.).
        """
        self._board.append(
            pedalboard.Convolution(impulse_response_filename=impulse_response_path)
        )
        return self

    # -- gain / utility --------------------------------------------------------

    def add_gain(self, gain_db: float = 0.0) -> "EffectsChain":
        """Add a :class:`pedalboard.Gain` stage."""
        self._board.append(pedalboard.Gain(gain_db=gain_db))
        return self

    # -- external plugins ------------------------------------------------------

    def add_vst3(
        self,
        plugin_path: str,
        parameter_values: dict[str, float] | None = None,
    ) -> "EffectsChain":
        """Load an external VST3 plugin into the chain.

        Parameters
        ----------
        plugin_path:
            Filesystem path to the ``.vst3`` bundle.
        parameter_values:
            Optional mapping of parameter names to float values to apply
            after loading the plugin.
        """
        plugin = pedalboard.load_plugin(plugin_path)
        if parameter_values is not None:
            for name, value in parameter_values.items():
                setattr(plugin, name, value)
        self._board.append(plugin)
        return self

    # -- processing ------------------------------------------------------------

    def process(self, audio: AudioBuffer) -> AudioBuffer:
        """Run *audio* through every effect in the chain and return a new buffer.

        Parameters
        ----------
        audio:
            Input :class:`AudioBuffer` to process.

        Returns
        -------
        AudioBuffer
            A new buffer containing the processed audio at the same sample rate.
        """
        processed: AudioArray = self._board(
            audio.data,
            sample_rate=audio.sample_rate,
        )
        return AudioBuffer(data=processed, sample_rate=audio.sample_rate)

    # -- chain management ------------------------------------------------------

    def reset(self) -> "EffectsChain":
        """Remove all effects from the chain."""
        self._board = pedalboard.Pedalboard()
        return self

    def __len__(self) -> int:
        """Return the number of effects currently in the chain."""
        return len(self._board)


# ---------------------------------------------------------------------------
# Factory presets
# ---------------------------------------------------------------------------

def wobble_bass_chain(
    sample_rate: int = 44100,
    cutoff: float = 1000.0,
    resonance: float = 0.7,
) -> EffectsChain:
    """Create an :class:`EffectsChain` tuned for wobble bass.

    The chain consists of a resonant ladder filter feeding into
    mild distortion for additional harmonics.

    Parameters
    ----------
    sample_rate:
        Sample rate in Hz.
    cutoff:
        LadderFilter cutoff frequency in Hz.
    resonance:
        LadderFilter resonance (0.0 -- 1.0).
    """
    return (
        EffectsChain(sample_rate)
        .add_ladder_filter(cutoff_hz=cutoff, resonance=resonance, mode="lowpass")
        .add_distortion(drive_db=15.0)
    )


def master_chain(sample_rate: int = 44100) -> EffectsChain:
    """Create a basic mastering :class:`EffectsChain`.

    The chain applies a high-pass rumble filter, gentle bus compression,
    and a brickwall limiter.
    """
    return (
        EffectsChain(sample_rate)
        .add_highpass(cutoff_hz=30.0)
        .add_compressor(threshold_db=-10.0, ratio=3.0)
        .add_limiter(threshold_db=-1.0)
    )
