"""Song arrangement system for structuring electronic music.

Provides data structures for defining song sections (intro, build, drop,
breakdown, etc.), transitions between them, and a top-level
:class:`Arrangement` that manages the full timeline.  Includes audio
renderers for common transition effects (risers, impacts, fills, reverse
crashes) and factory functions for standard song structures.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np

from engine.core.config import EngineConfig
from engine.core.types import AudioArray, Note
from engine.synthesis.envelope import ADSREnvelope, render_adsr
from engine.synthesis.oscillators import render_sine, render_white_noise


# ---------------------------------------------------------------------------
# Section types
# ---------------------------------------------------------------------------


class SectionType(StrEnum):
    """Recognised song-section archetypes."""

    INTRO = "intro"
    VERSE = "verse"
    BUILD = "build"
    DROP = "drop"
    BREAKDOWN = "breakdown"
    OUTRO = "outro"
    FILL = "fill"
    TRANSITION = "transition"


# ---------------------------------------------------------------------------
# Section
# ---------------------------------------------------------------------------


@dataclass
class Section:
    """A named section of a song arrangement.

    Parameters
    ----------
    name:
        Unique identifier (e.g. ``"drop_1"``, ``"intro"``).
    section_type:
        What kind of section this is.
    bars:
        Length in bars.
    patterns:
        Dict mapping track name to note pattern for this section.
    intensity:
        Energy level 0.0--1.0 (drives dynamics, filtering, etc.).
    tempo_mult:
        Tempo multiplier (1.0 = base BPM, 0.5 = half-time, 2.0 = double-time).
    """

    name: str
    section_type: SectionType
    bars: int
    patterns: dict[str, list[Note]] = field(default_factory=dict)
    intensity: float = 0.5
    tempo_mult: float = 1.0


# ---------------------------------------------------------------------------
# Transition
# ---------------------------------------------------------------------------


@dataclass
class Transition:
    """Describes how to transition between two sections.

    Parameters
    ----------
    transition_type:
        ``"cut"`` (instant), ``"crossfade"``, ``"riser"``, ``"impact"``,
        ``"fill"``.
    duration_beats:
        Length of the transition in beats.
    """

    transition_type: str = "cut"
    duration_beats: float = 4.0


# ---------------------------------------------------------------------------
# Arrangement
# ---------------------------------------------------------------------------


class Arrangement:
    """A complete song structure as an ordered list of sections with transitions.

    Tracks the full timeline and can render transitions, automate intensity,
    and produce the final section ordering.

    Parameters
    ----------
    config:
        Engine configuration (BPM, sample rate, time signature).
    """

    def __init__(self, config: EngineConfig) -> None:
        self._config = config
        self._sections: list[tuple[Section, Transition | None]] = []

    # -- mutators -----------------------------------------------------------

    def add_section(
        self,
        section: Section,
        transition: Transition | None = None,
    ) -> None:
        """Append a section to the arrangement.

        Parameters
        ----------
        section:
            The section to add.
        transition:
            Describes how to get *to* this section from the previous one.
            ``None`` implies a hard cut.
        """
        self._sections.append((section, transition))

    def insert_section(
        self,
        index: int,
        section: Section,
        transition: Transition | None = None,
    ) -> None:
        """Insert a section at a specific position.

        Parameters
        ----------
        index:
            Position in the section list (0-based).
        section:
            The section to insert.
        transition:
            Transition descriptor for arriving at this section.
        """
        self._sections.insert(index, (section, transition))

    def remove_section(self, name: str) -> None:
        """Remove a section by name.

        Parameters
        ----------
        name:
            The unique name of the section to remove.

        Raises
        ------
        KeyError
            If no section with the given *name* exists.
        """
        for i, (sec, _trans) in enumerate(self._sections):
            if sec.name == name:
                self._sections.pop(i)
                return
        raise KeyError(f"No section named {name!r} in the arrangement")

    # -- read-only properties -----------------------------------------------

    @property
    def sections(self) -> list[Section]:
        """All sections in order."""
        return [sec for sec, _trans in self._sections]

    @property
    def total_bars(self) -> int:
        """Total number of bars across all sections."""
        return sum(sec.bars for sec, _trans in self._sections)

    @property
    def total_beats(self) -> float:
        """Total beats across all sections, accounting for time signature."""
        beats_per_bar = self._config.time_signature[0]
        return sum(
            sec.bars * beats_per_bar / sec.tempo_mult
            for sec, _trans in self._sections
        )

    @property
    def total_samples(self) -> int:
        """Total samples for the full arrangement."""
        beats_per_bar = self._config.time_signature[0]
        total = 0.0
        for sec, _trans in self._sections:
            section_beats = sec.bars * beats_per_bar
            # tempo_mult scales playback speed: higher mult = fewer samples
            section_samples = section_beats * self._config.samples_per_beat / sec.tempo_mult
            total += section_samples
        return int(round(total))

    # -- timeline -----------------------------------------------------------

    def get_timeline(self) -> list[dict]:
        """Return a timeline showing each section's start/end in beats and samples.

        Returns
        -------
        list[dict]
            Each dict contains:

            - ``name`` -- section name
            - ``section_type`` -- :class:`SectionType` value
            - ``start_beat`` -- start position in beats
            - ``end_beat`` -- end position in beats
            - ``start_sample`` -- start position in samples
            - ``end_sample`` -- end position in samples
            - ``bars`` -- section length in bars
            - ``intensity`` -- energy level 0.0--1.0
        """
        beats_per_bar = self._config.time_signature[0]
        timeline: list[dict] = []
        current_beat = 0.0
        current_sample = 0.0

        for sec, _trans in self._sections:
            section_beats = sec.bars * beats_per_bar / sec.tempo_mult
            section_samples = sec.bars * beats_per_bar * self._config.samples_per_beat / sec.tempo_mult

            end_beat = current_beat + section_beats
            end_sample = current_sample + section_samples

            timeline.append({
                "name": sec.name,
                "section_type": sec.section_type,
                "start_beat": current_beat,
                "end_beat": end_beat,
                "start_sample": int(round(current_sample)),
                "end_sample": int(round(end_sample)),
                "bars": sec.bars,
                "intensity": sec.intensity,
            })

            current_beat = end_beat
            current_sample = end_sample

        return timeline

    # -- intensity curve ----------------------------------------------------

    def get_intensity_curve(self, num_samples: int) -> AudioArray:
        """Generate a per-sample intensity curve for the full arrangement.

        Smoothly interpolates between section intensity values using
        cosine interpolation at section boundaries.  Useful for automating
        filter cutoff, distortion drive, reverb send, etc.

        Parameters
        ----------
        num_samples:
            Length of the output array.  Typically :attr:`total_samples`,
            but any length is accepted (the curve is stretched/compressed
            to fit).

        Returns
        -------
        AudioArray
            Float32 array in [0, 1] range with shape ``(num_samples,)``.
        """
        if not self._sections:
            return np.zeros(num_samples, dtype=np.float32)

        total = self.total_samples
        if total == 0:
            return np.full(num_samples, self._sections[0][0].intensity, dtype=np.float32)

        # Build a step-wise intensity map at arrangement resolution, then
        # resample to the requested num_samples.
        timeline = self.get_timeline()
        curve = np.empty(num_samples, dtype=np.float32)

        for entry in timeline:
            # Map section sample range into the output array
            start_frac = entry["start_sample"] / total
            end_frac = entry["end_sample"] / total
            idx_start = int(round(start_frac * num_samples))
            idx_end = int(round(end_frac * num_samples))
            idx_start = max(0, min(num_samples, idx_start))
            idx_end = max(0, min(num_samples, idx_end))
            curve[idx_start:idx_end] = entry["intensity"]

        # Smooth the step transitions with a cosine window.
        # Kernel size proportional to arrangement length; at least 1 sample.
        smooth_width = max(1, num_samples // 200)
        if smooth_width > 1:
            kernel = np.hanning(smooth_width * 2 + 1).astype(np.float32)
            kernel /= kernel.sum()
            curve = np.convolve(curve, kernel, mode="same").astype(np.float32)

        return np.clip(curve, 0.0, 1.0).astype(np.float32)

    # -- pattern flattening -------------------------------------------------

    def flatten_patterns(self, track_name: str) -> list[Note]:
        """Collect all notes for a given track across all sections.

        Note start times are offset to their absolute position in the
        arrangement so the returned list represents the full song timeline
        for this track.

        Parameters
        ----------
        track_name:
            The track key to look up in each section's ``patterns`` dict.

        Returns
        -------
        list[Note]
            A single flat list of :class:`Note` objects with correct
            absolute start times, sorted by ``(start, pitch)``.
        """
        beats_per_bar = self._config.time_signature[0]
        result: list[Note] = []
        current_beat = 0.0

        for sec, _trans in self._sections:
            section_beats = sec.bars * beats_per_bar

            if track_name in sec.patterns:
                for note in sec.patterns[track_name]:
                    result.append(
                        Note(
                            pitch=note.pitch,
                            velocity=note.velocity,
                            start=note.start + current_beat,
                            duration=note.duration,
                            channel=note.channel,
                        )
                    )

            current_beat += section_beats

        result.sort(key=lambda n: (n.start, n.pitch))
        return result

    # -- dunder helpers -----------------------------------------------------

    def __len__(self) -> int:
        """Number of sections."""
        return len(self._sections)

    def __repr__(self) -> str:
        names = [sec.name for sec, _ in self._sections]
        return (
            f"Arrangement(sections={names}, "
            f"total_bars={self.total_bars}, "
            f"bpm={self._config.bpm})"
        )


# ---------------------------------------------------------------------------
# Transition renderers
# ---------------------------------------------------------------------------


def render_riser(
    duration_beats: float,
    config: EngineConfig,
    start_freq: float = 200.0,
    end_freq: float = 8000.0,
) -> AudioArray:
    """Render a noise-based riser/sweep for building tension.

    White noise filtered through a sweeping bandpass that moves from
    *start_freq* to *end_freq*.  Volume crescendos from silence to full.
    Classic pre-drop tension builder.

    Parameters
    ----------
    duration_beats:
        Length of the riser in beats.
    config:
        Engine configuration for sample rate and BPM.
    start_freq:
        Starting centre frequency of the bandpass sweep in Hz.
    end_freq:
        Ending centre frequency of the bandpass sweep in Hz.

    Returns
    -------
    AudioArray
        Mono float32 array with the rendered riser.
    """
    num_samples = int(round(duration_beats * config.samples_per_beat))
    if num_samples <= 0:
        return np.empty(0, dtype=np.float32)

    sr = config.sample_rate

    # Generate white noise as source material.
    noise = render_white_noise(num_samples)

    # Frequency sweep from start_freq to end_freq (exponential).
    t = np.linspace(0.0, 1.0, num_samples, dtype=np.float64)
    freq_sweep = start_freq * np.power(end_freq / start_freq, t)

    # Simple resonant bandpass via biquad filter applied per-block.
    # We process in small blocks and update coefficients per block.
    block_size = max(1, sr // 100)  # ~10 ms blocks
    q = 4.0  # resonance -- tight sweep
    output = np.zeros(num_samples, dtype=np.float64)

    # Biquad state
    x1 = x2 = y1 = y2 = 0.0

    for start in range(0, num_samples, block_size):
        end = min(start + block_size, num_samples)
        mid = (start + end) // 2
        fc = float(freq_sweep[mid])

        # Clamp fc to safe range for biquad stability.
        fc = max(20.0, min(fc, sr * 0.45))
        omega = 2.0 * math.pi * fc / sr
        sin_w = math.sin(omega)
        cos_w = math.cos(omega)
        alpha = sin_w / (2.0 * q)

        # Bandpass coefficients (constant skirt gain, peak at 0 dB).
        b0 = alpha
        b1 = 0.0
        b2 = -alpha
        a0 = 1.0 + alpha
        a1 = -2.0 * cos_w
        a2 = 1.0 - alpha

        # Normalise
        b0 /= a0
        b1 /= a0
        b2 /= a0
        a1 /= a0
        a2 /= a0

        for i in range(start, end):
            x0 = float(noise[i])
            y0 = b0 * x0 + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
            x2 = x1
            x1 = x0
            y2 = y1
            y1 = y0
            output[i] = y0

    # Apply volume crescendo (exponential ramp from near-silence to full).
    amplitude = np.power(t, 2.0)  # quadratic ramp: silence -> loud
    output *= amplitude

    # Normalise peak to [-1, 1].
    peak = np.max(np.abs(output))
    if peak > 0.0:
        output /= peak

    return output.astype(np.float32)


def render_impact(
    config: EngineConfig,
    freq: float = 40.0,
    decay: float = 1.5,
) -> AudioArray:
    """Render an impact/hit for the start of a drop.

    Low sine hit with a quick pitch sweep (``freq*4`` -> *freq*) plus a
    noise burst.  Long reverb-like tail.  The boom at the top of a drop.

    Parameters
    ----------
    config:
        Engine configuration.
    freq:
        Target frequency in Hz for the low-end body.
    decay:
        Decay time in seconds for the tail.

    Returns
    -------
    AudioArray
        Mono float32 array with the rendered impact.
    """
    sr = config.sample_rate
    num_samples = int(round(decay * sr))
    if num_samples <= 0:
        return np.empty(0, dtype=np.float32)

    t = np.arange(num_samples, dtype=np.float64) / sr

    # Pitch sweep: start at freq*4, exponentially decay to freq.
    # Use a fast exponential decay for the pitch envelope.
    pitch_env = freq + freq * 3.0 * np.exp(-30.0 * t)

    # Render the sine with the pitch sweep by accumulating instantaneous
    # phase.
    phase = np.cumsum(pitch_env / sr)
    sine_body = np.sin(2.0 * np.pi * phase)

    # Amplitude envelope: fast exponential decay.
    amp_env = np.exp(-3.0 * t / decay)

    # Noise burst (very short transient for attack).
    noise = render_white_noise(num_samples)
    noise_env = np.exp(-40.0 * t)  # extremely fast decay

    # Mix: heavy on the sine body, light noise transient.
    output = sine_body * amp_env * 0.8 + noise.astype(np.float64) * noise_env * 0.3

    # Normalise.
    peak = np.max(np.abs(output))
    if peak > 0.0:
        output /= peak

    return output.astype(np.float32)


def render_pitch_riser(
    duration_beats: float,
    config: EngineConfig,
    start_freq: float = 60.0,
    end_freq: float = 400.0,
) -> AudioArray:
    """Render a sine-based pitch riser that sweeps upward.

    Exponential pitch sweep from *start_freq* to *end_freq* with quadratic
    amplitude crescendo.  Layered on top of the noise riser for extra
    tension before a drop.

    Parameters
    ----------
    duration_beats:
        Length of the riser in beats.
    config:
        Engine configuration for sample rate and BPM.
    start_freq:
        Starting frequency in Hz.
    end_freq:
        Ending frequency in Hz.

    Returns
    -------
    AudioArray
        Mono float32 array with the rendered pitch riser.
    """
    num_samples = int(round(duration_beats * config.samples_per_beat))
    if num_samples <= 0:
        return np.empty(0, dtype=np.float32)

    sr = config.sample_rate
    t = np.linspace(0.0, 1.0, num_samples, dtype=np.float64)

    # Exponential frequency sweep
    freq_sweep = start_freq * np.power(end_freq / start_freq, t)

    # Phase accumulation for smooth pitch sweep
    phase = np.cumsum(freq_sweep / sr)
    output = np.sin(2.0 * np.pi * phase)

    # Quadratic amplitude crescendo (same curve as noise riser)
    amplitude = np.power(t, 2.0)
    output *= amplitude

    # Normalise peak to [-1, 1].
    peak = np.max(np.abs(output))
    if peak > 0.0:
        output /= peak

    return output.astype(np.float32)


def render_downlifter(
    duration_beats: float,
    config: EngineConfig,
    start_freq: float = 6000.0,
    end_freq: float = 200.0,
) -> AudioArray:
    """Render a downlifter — reverse of a riser, placed at drop start.

    White noise through a resonant bandpass sweeping from *start_freq*
    down to *end_freq* with a decrescendo envelope.

    Parameters
    ----------
    duration_beats:
        Length of the downlifter in beats (typically 2-4 beats).
    config:
        Engine configuration for sample rate and BPM.
    start_freq:
        Starting centre frequency in Hz (high).
    end_freq:
        Ending centre frequency in Hz (low).

    Returns
    -------
    AudioArray
        Mono float32 array with the rendered downlifter.
    """
    num_samples = int(round(duration_beats * config.samples_per_beat))
    if num_samples <= 0:
        return np.empty(0, dtype=np.float32)

    sr = config.sample_rate

    # White noise source
    noise = render_white_noise(num_samples)

    # Frequency sweep from start_freq down to end_freq (exponential)
    t = np.linspace(0.0, 1.0, num_samples, dtype=np.float64)
    freq_sweep = start_freq * np.power(end_freq / start_freq, t)

    # Bandpass filter via biquad, same per-block approach as render_riser
    block_size = max(1, sr // 100)  # ~10 ms blocks
    q = 4.0
    output = np.zeros(num_samples, dtype=np.float64)

    x1 = x2 = y1 = y2 = 0.0

    for start in range(0, num_samples, block_size):
        end = min(start + block_size, num_samples)
        mid = (start + end) // 2
        fc = float(freq_sweep[mid])
        fc = max(20.0, min(fc, sr * 0.45))
        omega = 2.0 * math.pi * fc / sr
        sin_w = math.sin(omega)
        cos_w = math.cos(omega)
        alpha = sin_w / (2.0 * q)

        b0 = alpha
        b1 = 0.0
        b2 = -alpha
        a0 = 1.0 + alpha
        a1 = -2.0 * cos_w
        a2 = 1.0 - alpha

        b0 /= a0
        b1 /= a0
        b2 /= a0
        a1 /= a0
        a2 /= a0

        for i in range(start, end):
            x0 = float(noise[i])
            y0 = b0 * x0 + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
            x2 = x1
            x1 = x0
            y2 = y1
            y1 = y0
            output[i] = y0

    # Decrescendo: (1-t)**1.5
    amplitude = np.power(1.0 - t, 1.5)
    output *= amplitude

    # Normalise
    peak = np.max(np.abs(output))
    if peak > 0.0:
        output /= peak

    return output.astype(np.float32)


def render_fill(
    duration_beats: float,
    config: EngineConfig,
    pitch: int = 36,
    density: str = "medium",
) -> AudioArray:
    """Render a drum fill for transitions.

    Parameters
    ----------
    duration_beats:
        Length of the fill in beats.
    config:
        Engine configuration.
    pitch:
        MIDI note number for the fill hits (converted to Hz internally).
    density:
        ``"light"`` (quarter notes), ``"medium"`` (eighth notes),
        ``"heavy"`` (sixteenth notes with accents).

    Returns
    -------
    AudioArray
        Mono float32 array with the rendered fill.  Hits accelerate
        towards the end of the fill for a classic pre-section push.
    """
    from engine.synthesis.oscillators import midi_to_hz

    num_samples = int(round(duration_beats * config.samples_per_beat))
    if num_samples <= 0:
        return np.empty(0, dtype=np.float32)

    sr = config.sample_rate
    hit_freq = midi_to_hz(pitch)

    # Determine step size based on density.
    density_map = {"light": 1.0, "medium": 0.5, "heavy": 0.25}
    if density not in density_map:
        raise ValueError(
            f"Unknown density {density!r}. Must be one of {sorted(density_map)}"
        )
    step_beats = density_map[density]

    # Build hit positions in samples.  Accelerate towards the end by
    # compressing the inter-hit interval.
    total_beats = duration_beats
    positions: list[int] = []
    velocities: list[float] = []

    beat = 0.0
    current_step = step_beats
    while beat < total_beats:
        sample_pos = int(round(beat * config.samples_per_beat))
        if sample_pos < num_samples:
            positions.append(sample_pos)
            # Velocity ramps up towards the end.
            progress = beat / total_beats
            vel = 0.5 + 0.5 * progress
            velocities.append(vel)
        # Accelerate: gradually halve the step size over the fill.
        progress = beat / total_beats
        current_step = step_beats * max(0.25, 1.0 - 0.6 * progress)
        beat += current_step

    # Render each hit as a short sine with fast decay.
    output = np.zeros(num_samples, dtype=np.float64)
    hit_duration_samples = min(int(0.08 * sr), num_samples)  # ~80 ms per hit

    for pos, vel in zip(positions, velocities):
        remaining = num_samples - pos
        hit_len = min(hit_duration_samples, remaining)
        if hit_len <= 0:
            continue

        # Simple decaying sine hit.
        hit_t = np.arange(hit_len, dtype=np.float64) / sr
        hit_audio = np.sin(2.0 * np.pi * hit_freq * hit_t)
        hit_env = np.exp(-50.0 * hit_t)  # fast decay
        hit_audio *= hit_env * vel

        output[pos : pos + hit_len] += hit_audio

    # Normalise.
    peak = np.max(np.abs(output))
    if peak > 0.0:
        output /= peak

    return output.astype(np.float32)


def render_reverse_crash(
    duration_beats: float,
    config: EngineConfig,
) -> AudioArray:
    """Render a reverse crash cymbal (noise with reverse envelope).

    Filtered noise with a backwards amplitude envelope (silence -> loud).
    Classic transition effect.

    Parameters
    ----------
    duration_beats:
        Length in beats.
    config:
        Engine configuration.

    Returns
    -------
    AudioArray
        Mono float32 array with the rendered reverse crash.
    """
    num_samples = int(round(duration_beats * config.samples_per_beat))
    if num_samples <= 0:
        return np.empty(0, dtype=np.float32)

    sr = config.sample_rate

    # Generate white noise.
    noise = render_white_noise(num_samples).astype(np.float64)

    # Simple high-pass-ish colouring: first-order difference filter to
    # emphasise high frequencies like a cymbal.
    coloured = np.empty(num_samples, dtype=np.float64)
    coloured[0] = noise[0]
    for i in range(1, num_samples):
        coloured[i] = noise[i] - 0.95 * noise[i - 1]

    # Reverse envelope: exponential ramp from silence to full.
    t = np.linspace(0.0, 1.0, num_samples, dtype=np.float64)
    envelope = np.power(t, 3.0)  # cubic ramp for a smooth swell

    output = coloured * envelope

    # Normalise.
    peak = np.max(np.abs(output))
    if peak > 0.0:
        output /= peak

    return output.astype(np.float32)


# ---------------------------------------------------------------------------
# Factory functions for common arrangements
# ---------------------------------------------------------------------------


def create_dubstep_arrangement(config: EngineConfig) -> Arrangement:
    """Create a standard dubstep song structure.

    Layout::

        intro (8 bars, intensity=0.3)
        -> build (8 bars, intensity=0.6)
        -> drop (16 bars, intensity=1.0)
        -> breakdown (8 bars, intensity=0.4)
        -> drop_2 (16 bars, intensity=1.0)
        -> outro (8 bars, intensity=0.2)

    Patterns are empty -- the caller fills them in.

    Transitions:

    - riser before drops
    - cut to breakdown
    - crossfade to outro

    Parameters
    ----------
    config:
        Engine configuration.

    Returns
    -------
    Arrangement
        A fully structured (but pattern-empty) dubstep arrangement.
    """
    arr = Arrangement(config)
    beats_per_bar = config.time_signature[0]

    arr.add_section(
        Section(name="intro", section_type=SectionType.INTRO, bars=8, intensity=0.3),
        transition=None,
    )
    arr.add_section(
        Section(name="build", section_type=SectionType.BUILD, bars=8, intensity=0.6),
        transition=Transition(transition_type="crossfade", duration_beats=beats_per_bar),
    )
    arr.add_section(
        Section(name="drop", section_type=SectionType.DROP, bars=16, intensity=1.0),
        transition=Transition(transition_type="riser", duration_beats=beats_per_bar * 2),
    )
    arr.add_section(
        Section(name="breakdown", section_type=SectionType.BREAKDOWN, bars=8, intensity=0.4),
        transition=Transition(transition_type="cut", duration_beats=0.0),
    )
    arr.add_section(
        Section(name="drop_2", section_type=SectionType.DROP, bars=16, intensity=1.0),
        transition=Transition(transition_type="riser", duration_beats=beats_per_bar * 2),
    )
    arr.add_section(
        Section(name="outro", section_type=SectionType.OUTRO, bars=8, intensity=0.2),
        transition=Transition(transition_type="crossfade", duration_beats=beats_per_bar * 2),
    )

    return arr


def create_simple_drop(config: EngineConfig, bars: int = 16) -> Arrangement:
    """Create a minimal intro -> drop arrangement.

    Layout::

        intro (4 bars, intensity=0.3) -> drop (bars, intensity=1.0)

    A riser transition leads into the drop.

    Parameters
    ----------
    config:
        Engine configuration.
    bars:
        Number of bars for the drop section.

    Returns
    -------
    Arrangement
        A two-section arrangement with a riser transition.
    """
    beats_per_bar = config.time_signature[0]
    arr = Arrangement(config)

    arr.add_section(
        Section(name="intro", section_type=SectionType.INTRO, bars=4, intensity=0.3),
        transition=None,
    )
    arr.add_section(
        Section(name="drop", section_type=SectionType.DROP, bars=bars, intensity=1.0),
        transition=Transition(transition_type="riser", duration_beats=beats_per_bar * 2),
    )

    return arr
