"""DawDreamer-based VST instrument and effect hosting.

Provides a high-level interface for loading VST2/VST3 plugins, sending
MIDI patterns, and rendering audio through a processor graph.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from engine.core.config import EngineConfig
from engine.core.types import AudioArray, AudioBuffer, Note, Pattern

# dawdreamer is an optional dependency -- degrade gracefully when absent.
try:
    import dawdreamer as daw

    _HAS_DAWDREAMER = True
except ImportError:  # pragma: no cover
    daw = None  # type: ignore[assignment]
    _HAS_DAWDREAMER = False


def _require_dawdreamer() -> None:
    """Raise a clear error when dawdreamer is not installed."""
    if not _HAS_DAWDREAMER:
        raise RuntimeError(
            "dawdreamer is required for VST hosting but is not installed. "
            "Install it with:  pip install dawdreamer"
        )


class VSTHost:
    """Load VST instruments / effects and render audio via DawDreamer.

    Parameters
    ----------
    config:
        Engine configuration providing sample rate, buffer size, and BPM.
    """

    def __init__(self, config: EngineConfig) -> None:
        _require_dawdreamer()

        self._config = config
        self._engine: Any = daw.RenderEngine(
            sample_rate=config.sample_rate,
            block_size=config.buffer_size,
        )
        self._processors: dict[str, Any] = {}

    # -- plugin loading --------------------------------------------------------

    def load_instrument(self, plugin_path: str, name: str = "synth") -> str:
        """Load a VST instrument plugin.

        Parameters
        ----------
        plugin_path:
            Filesystem path to the VST plugin (.dll / .vst3 / .component).
        name:
            Unique name to reference this processor in the graph.

        Returns
        -------
        str
            The processor name used for later lookups.
        """
        processor = self._engine.make_plugin_processor(name, plugin_path)
        self._processors[name] = processor
        return name

    def load_effect(self, plugin_path: str, name: str = "effect") -> str:
        """Load a VST effect plugin.

        Parameters
        ----------
        plugin_path:
            Filesystem path to the VST plugin.
        name:
            Unique name to reference this processor in the graph.

        Returns
        -------
        str
            The processor name used for later lookups.
        """
        processor = self._engine.make_plugin_processor(name, plugin_path)
        self._processors[name] = processor
        return name

    # -- parameter access ------------------------------------------------------

    def set_parameter(
        self, processor_name: str, param_index: int, value: float
    ) -> None:
        """Set a plugin parameter by index.

        Parameters
        ----------
        processor_name:
            Name of a previously-loaded processor.
        param_index:
            Zero-based index of the parameter.
        value:
            New value, typically in the 0.0--1.0 range.
        """
        proc = self._get_processor(processor_name)
        proc.set_parameter(param_index, value)

    def get_parameter_names(self, processor_name: str) -> list[str]:
        """Return all parameter names for the given processor.

        Parameters
        ----------
        processor_name:
            Name of a previously-loaded processor.

        Returns
        -------
        list[str]
            Ordered list of parameter display names.
        """
        proc = self._get_processor(processor_name)
        desc = proc.get_plugin_parameters_description()
        return [p["name"] for p in desc]

    # -- rendering -------------------------------------------------------------

    def render_pattern(
        self,
        pattern: Pattern,
        duration_beats: float | None = None,
    ) -> AudioBuffer:
        """Render a note pattern through the loaded instrument.

        MIDI note events are constructed from the *pattern* and sent to the
        first instrument processor.  The engine is then rendered for the
        requested duration.

        Parameters
        ----------
        pattern:
            Sequence of :class:`Note` objects to play.
        duration_beats:
            Total render length in beats.  When *None* the duration is
            inferred from the latest note-off in the pattern.

        Returns
        -------
        AudioBuffer
            Rendered stereo (or mono) audio at the engine's sample rate.
        """
        if not pattern:
            # Nothing to render -- return silence.
            num_samples = 0
            if duration_beats is not None:
                num_samples = self._beats_to_samples(duration_beats)
            data = np.zeros(
                (self._config.channels, num_samples), dtype=np.float32
            )
            return AudioBuffer(data=data, sample_rate=self._config.sample_rate)

        # Determine render duration in seconds.
        if duration_beats is None:
            duration_beats = max(note.start + note.duration for note in pattern)
        duration_seconds = self._beats_to_seconds(duration_beats)

        # Find the instrument processor (first one loaded, or explicit).
        instrument = self._first_instrument()

        # Build MIDI messages: (start_sec, duration_sec, pitch, velocity)
        instrument.clear_midi()
        for note in pattern:
            start_sec = self._beats_to_seconds(note.start)
            dur_sec = self._beats_to_seconds(note.duration)
            instrument.add_midi_note(
                note.pitch,
                note.velocity,
                start_sec,
                dur_sec,
            )

        # Render the full graph.
        self._engine.render(duration_seconds)

        audio: AudioArray = instrument.get_audio().astype(np.float32)
        return AudioBuffer(data=audio, sample_rate=self._config.sample_rate)

    def render_audio(
        self, input_buffer: AudioBuffer, effect_name: str
    ) -> AudioBuffer:
        """Process an existing audio buffer through a loaded effect.

        Parameters
        ----------
        input_buffer:
            The source audio to process.
        effect_name:
            Name of a previously-loaded effect processor.

        Returns
        -------
        AudioBuffer
            The processed audio at the same sample rate.
        """
        effect = self._get_processor(effect_name)
        duration_seconds = input_buffer.duration

        # Load the input audio into the effect processor.
        effect.set_input(input_buffer.data)

        self._engine.render(duration_seconds)

        audio: AudioArray = effect.get_audio().astype(np.float32)
        return AudioBuffer(data=audio, sample_rate=self._config.sample_rate)

    # -- graph wiring ----------------------------------------------------------

    def build_graph(self, connections: list[tuple[str, str]]) -> None:
        """Wire processors together in the DawDreamer DAG.

        Parameters
        ----------
        connections:
            List of ``(source_name, destination_name)`` pairs describing
            the signal flow.  The final destination is typically the engine
            graph output.
        """
        graph_list: list[tuple[Any, list[str]]] = []

        # Collect every processor that appears as a destination.
        destinations: set[str] = {dst for _, dst in connections}
        sources: set[str] = {src for src, _ in connections}

        # Build adjacency: destination -> [source, ...]
        adjacency: dict[str, list[str]] = {}
        for src, dst in connections:
            adjacency.setdefault(dst, []).append(src)

        # The "output" nodes are destinations that are never themselves a source
        # feeding into another destination -- i.e. the terminal nodes.
        terminal_names = destinations - sources

        # Construct the graph tuples DawDreamer expects.
        for dst_name, src_names in adjacency.items():
            dst_proc = self._get_processor(dst_name)
            graph_list.append((dst_proc, src_names))

        # For processors with no inbound connections, add them standalone.
        all_named = sources | destinations
        for name in all_named:
            if name not in adjacency:
                proc = self._get_processor(name)
                graph_list.append((proc, []))

        self._engine.load_graph(graph_list)

    # -- internal helpers ------------------------------------------------------

    def _get_processor(self, name: str) -> Any:
        """Look up a processor by name, raising on miss."""
        try:
            return self._processors[name]
        except KeyError:
            raise KeyError(
                f"No processor named '{name}'. "
                f"Available: {list(self._processors)}"
            ) from None

    def _first_instrument(self) -> Any:
        """Return the first registered processor (convenience)."""
        if not self._processors:
            raise RuntimeError("No processors have been loaded.")
        return next(iter(self._processors.values()))

    def _beats_to_seconds(self, beats: float) -> float:
        """Convert a beat count to seconds using the configured BPM."""
        return beats * 60.0 / self._config.bpm

    def _beats_to_samples(self, beats: float) -> int:
        """Convert a beat count to a sample count."""
        return int(beats * self._config.samples_per_beat)
