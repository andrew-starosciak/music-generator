"""Melodic 808 bass synthesizer for dark trap production.

Provides a fully configurable two-oscillator 808 bass engine with pitch
envelope, long exponential tail decay, portamento/glide between notes,
multiband saturation, sidechain ducking, and mono-below-120-Hz enforcement.
Designed for the SAINt JHN / Metro Boomin / Southside aesthetic where the
808 carries the entire low end and *must* feel physical.

Factory presets cover the main 808 archetypes: dark trap (long booming tail),
bouncy (short snappy bend), and sub-heavy (minimal harmonics, maximum chest
rattle).
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from scipy import signal as scipy_signal

from engine.core.types import AudioArray, Note
from engine.synthesis.oscillators import midi_to_hz, render_sine
from engine.synthesis.envelope import ADSREnvelope, render_adsr, apply_envelope
from engine.synthesis.waveshaping import tube_saturation, multiband_distortion
from engine.synthesis.filters import portamento


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _exp_decay(num_samples: int, decay_seconds: float, sample_rate: int) -> AudioArray:
    """Generate an exponential decay envelope from 1.0 towards 0.

    Parameters
    ----------
    num_samples:
        Length of the output array.
    decay_seconds:
        Time constant -- amplitude drops to ~-60 dB after roughly
        *decay_seconds* seconds.
    sample_rate:
        Sample rate in Hz.

    Returns
    -------
    AudioArray
        ``(num_samples,)`` float32 array decaying from 1.0.
    """
    if num_samples <= 0:
        return np.empty(0, dtype=np.float32)
    if decay_seconds <= 0:
        return np.zeros(num_samples, dtype=np.float32)
    t = np.arange(num_samples, dtype=np.float64) / sample_rate
    # -60 dB ~ exp(-6.9) so tau = decay / 6.9
    tau = decay_seconds / 6.9
    env = np.exp(-t / tau)
    return env.astype(np.float32)


def _highpass(
    audio: AudioArray,
    cutoff_hz: float,
    sample_rate: int,
    order: int = 2,
) -> AudioArray:
    """Apply a Butterworth highpass filter.

    Parameters
    ----------
    audio:
        Input signal.
    cutoff_hz:
        Cutoff frequency in Hz.
    sample_rate:
        Sample rate in Hz.
    order:
        Filter order.

    Returns
    -------
    AudioArray
        Highpass-filtered signal.
    """
    nyq = sample_rate / 2.0
    norm = min(max(cutoff_hz / nyq, 1e-6), 1.0 - 1e-6)
    sos = scipy_signal.butter(order, norm, btype="high", output="sos")
    return scipy_signal.sosfilt(sos, audio).astype(np.float32)


def _lowpass(
    audio: AudioArray,
    cutoff_hz: float,
    sample_rate: int,
    order: int = 2,
) -> AudioArray:
    """Apply a Butterworth lowpass filter.

    Parameters
    ----------
    audio:
        Input signal.
    cutoff_hz:
        Cutoff frequency in Hz.
    sample_rate:
        Sample rate in Hz.
    order:
        Filter order.

    Returns
    -------
    AudioArray
        Lowpass-filtered signal.
    """
    nyq = sample_rate / 2.0
    norm = min(max(cutoff_hz / nyq, 1e-6), 1.0 - 1e-6)
    sos = scipy_signal.butter(order, norm, btype="low", output="sos")
    return scipy_signal.sosfilt(sos, audio).astype(np.float32)


def _linkwitz_riley_split(
    audio: AudioArray,
    cutoff: float,
    sample_rate: int,
) -> tuple[AudioArray, AudioArray]:
    """Split *audio* into low and high bands at *cutoff* Hz.

    Uses a Linkwitz-Riley 4th-order (LR4 / 24 dB/oct) crossover:
    a 2nd-order Butterworth applied twice (forward only via sosfilt).

    Parameters
    ----------
    audio:
        Input signal.
    cutoff:
        Crossover frequency in Hz.
    sample_rate:
        Sample rate in Hz.

    Returns
    -------
    (low, high)
        Two float32 arrays of the same length as *audio*.
    """
    normalised = cutoff / (sample_rate / 2.0)
    normalised = min(max(normalised, 1e-6), 1.0 - 1e-6)

    sos_lp = scipy_signal.butter(2, normalised, btype="low", output="sos")
    sos_hp = scipy_signal.butter(2, normalised, btype="high", output="sos")

    # Apply twice for LR4 (24 dB/oct, flat summed magnitude).
    low = scipy_signal.sosfilt(sos_lp, audio)
    low = scipy_signal.sosfilt(sos_lp, low).astype(np.float32)

    high = scipy_signal.sosfilt(sos_hp, audio)
    high = scipy_signal.sosfilt(sos_hp, high).astype(np.float32)

    return low, high


# ---------------------------------------------------------------------------
# Bass808 -- melodic 808 bass synthesizer
# ---------------------------------------------------------------------------


class Bass808:
    """Melodic 808 bass synthesizer for dark trap production.

    Two-oscillator architecture with pitch envelope, long tail decay,
    portamento/glide, multiband saturation, and mono-below-120Hz enforcement.
    Designed for the SAINt JHN / Metro Boomin / Southside aesthetic.

    The sonic character comes from layering a fundamental sine oscillator
    with a second oscillator one octave up (with slight analog detune) to
    add harmonic body that translates on small speakers.  A fast
    exponential pitch envelope on the attack provides the signature 808
    "thump", while tube saturation and multiband distortion add warmth
    and presence without muddying the sub.

    Parameters
    ----------
    sample_rate:
        Sample rate in Hz.

    Examples
    --------
    Render a single 808 note at E1::

        bass = Bass808(sample_rate=44100)
        audio = bass.render_note(freq_hz=41.2, duration_sec=2.0)

    Render a melodic 808 pattern with glide::

        from engine.core.types import Note
        notes = [
            Note(pitch=28, velocity=120, start=0.0, duration=2.0),
            Note(pitch=31, velocity=110, start=2.0, duration=2.0),
            Note(pitch=33, velocity=115, start=4.0, duration=4.0),
        ]
        bass = preset_dark_trap()
        pattern = bass.render_pattern(notes, total_samples=44100*8, bpm=140)
    """

    def __init__(self, sample_rate: int = 44100) -> None:
        self.sample_rate: int = sample_rate

        # -- Oscillator parameters ---------------------------------------------
        self.osc2_octave: float = 1.0
        """Oscillator 2 pitch offset in octaves above the fundamental."""
        self.osc2_detune_cents: float = -7.0
        """Oscillator 2 detune in cents (slight analog drift)."""
        self.osc2_mix: float = 0.30
        """Oscillator 2 level relative to oscillator 1 (0.0--1.0)."""

        # -- Pitch envelope ----------------------------------------------------
        self.pitch_env_semitones: float = 3.0
        """Pitch envelope depth in semitones above the target frequency."""
        self.pitch_env_decay_ms: float = 40.0
        """Pitch envelope decay time in milliseconds."""

        # -- Amplitude envelope ------------------------------------------------
        self.amp_decay_ms: float = 1000.0
        """Main amplitude decay time in milliseconds (the 808 tail length)."""
        self.amp_release_ms: float = 100.0
        """Amplitude release time in milliseconds after note-off."""

        # -- Processing --------------------------------------------------------
        self.saturation_drive: float = 2.0
        """Tube saturation drive amount."""
        self.glide_time_ms: float = 80.0
        """Portamento glide time in milliseconds between notes."""
        self.sub_mono_freq: float = 120.0
        """Frequency below which the signal is summed to mono (Hz)."""

    # ------------------------------------------------------------------
    # render_note -- single 808 note
    # ------------------------------------------------------------------

    def render_note(self, freq_hz: float, duration_sec: float) -> AudioArray:
        """Render a single 808 bass note.

        Parameters
        ----------
        freq_hz:
            Fundamental frequency in Hz.
        duration_sec:
            Total note duration in seconds (including decay tail).

        Returns
        -------
        AudioArray
            ``(num_samples,)`` float32 808 bass note.

        Notes
        -----
        Signal flow:

        1. **Pitch envelope** -- exponential sweep from
           ``freq * 2^(pitch_env_semitones/12)`` down to *freq* over
           *pitch_env_decay_ms*.
        2. **Oscillator 1** -- sine following pitch-enveloped frequency
           via cumulative phase integration.
        3. **Oscillator 2** -- sine at ``freq * 2^osc2_octave *
           2^(osc2_detune_cents/1200)``, also following the pitch
           envelope proportionally.
        4. **Mix** -- ``osc1 * 1.0 + osc2 * osc2_mix``.
        5. **Amplitude envelope** -- A=0, D=amp_decay_ms, S=0,
           R=amp_release_ms with exponential curve.
        6. **Processing chain** -- HP@28 Hz, tube saturation, multiband
           distortion (clean sub / dirty mids / gentle top), LP@8000 Hz.
        """
        sr = self.sample_rate
        num_samples = int(round(duration_sec * sr))
        if num_samples <= 0:
            return np.empty(0, dtype=np.float32)

        # -- 1. Pitch envelope ------------------------------------------------
        # Start frequency: pitch shifted up by pitch_env_semitones
        start_freq = freq_hz * (2.0 ** (self.pitch_env_semitones / 12.0))
        decay_samples = int(round(self.pitch_env_decay_ms / 1000.0 * sr))
        decay_samples = max(1, min(decay_samples, num_samples))

        # Build per-sample frequency array with exponential decay to target
        freq_array = np.full(num_samples, freq_hz, dtype=np.float64)
        if decay_samples > 0 and self.pitch_env_semitones > 0.0:
            t_decay = np.arange(decay_samples, dtype=np.float64) / sr
            # Exponential decay: tau chosen so envelope reaches ~5% of
            # overshoot by end of decay window (-3 tau ~ 95% settled).
            tau = (self.pitch_env_decay_ms / 1000.0) / 3.0
            if tau > 0.0:
                pitch_env = freq_hz + (start_freq - freq_hz) * np.exp(-t_decay / tau)
                freq_array[:decay_samples] = pitch_env

        # -- 2. Oscillator 1 -- sine via phase integration -------------------
        phase_inc_1 = freq_array / sr  # per-sample phase increment
        phase_acc_1 = np.cumsum(phase_inc_1)
        osc1 = np.sin(2.0 * np.pi * phase_acc_1).astype(np.float64)

        # -- 3. Oscillator 2 -- octave up + detune, following pitch env ------
        osc2_ratio = (2.0 ** self.osc2_octave) * (2.0 ** (self.osc2_detune_cents / 1200.0))
        freq_array_2 = freq_array * osc2_ratio
        phase_inc_2 = freq_array_2 / sr
        phase_acc_2 = np.cumsum(phase_inc_2)
        osc2 = np.sin(2.0 * np.pi * phase_acc_2).astype(np.float64)

        # -- 4. Mix oscillators -----------------------------------------------
        mixed = (osc1 * 1.0 + osc2 * self.osc2_mix).astype(np.float64)
        # Normalise peak to prevent clipping before processing
        mix_peak = np.max(np.abs(mixed))
        if mix_peak > 0.0:
            mixed /= mix_peak

        # -- 5. Amplitude envelope: A=0, D=amp_decay_ms, S=0, R=amp_release_ms
        # Use exponential decay for the natural 808 tail.
        amp_env = _exp_decay(num_samples, self.amp_decay_ms / 1000.0, sr)

        # Apply a very short release fade at the end to prevent clicks
        release_samples = int(round(self.amp_release_ms / 1000.0 * sr))
        release_samples = min(release_samples, num_samples)
        if release_samples > 1:
            release_curve = np.linspace(1.0, 0.0, release_samples, dtype=np.float64)
            # Apply release only if it falls below the natural decay level
            tail_start = num_samples - release_samples
            amp_env[tail_start:] = np.minimum(
                amp_env[tail_start:].astype(np.float64),
                amp_env[tail_start].astype(np.float64) * release_curve,
            ).astype(np.float32)

        mixed = (mixed * amp_env.astype(np.float64)).astype(np.float32)

        # -- 6. Processing chain ----------------------------------------------
        # 6a. Highpass at 28 Hz -- remove DC and ultra-sub rumble
        mixed = _highpass(mixed, 28.0, sr, order=2)

        # 6b. Tube saturation for harmonic warmth
        if self.saturation_drive > 0.0:
            mixed = tube_saturation(mixed, drive=self.saturation_drive)

        # 6c. Multiband distortion: clean sub, dirty mids, gentle top
        mixed = multiband_distortion(
            mixed,
            sample_rate=sr,
            sub_drive=1.2,
            mid_drive=3.0,
            top_drive=1.5,
            sub_type="tube",
            mid_type="soft_clip",
            top_type="tube",
            crossover_low=80.0,
            crossover_high=400.0,
        )

        # 6d. Lowpass at 8000 Hz -- tame harsh harmonics from saturation
        mixed = _lowpass(mixed, 8000.0, sr, order=2)

        return mixed

    # ------------------------------------------------------------------
    # render_pattern -- full 808 pattern with portamento
    # ------------------------------------------------------------------

    def render_pattern(
        self,
        notes: Sequence[Note],
        total_samples: int,
        bpm: float,
    ) -> AudioArray:
        """Render a full melodic 808 pattern with portamento glide.

        Parameters
        ----------
        notes:
            Sequence of :class:`~engine.core.types.Note` events.  The
            ``pitch`` field is interpreted as a MIDI note number and
            converted to Hz.  ``start`` and ``duration`` are in beats.
        total_samples:
            Total output buffer length in samples.
        bpm:
            Tempo in beats per minute.

        Returns
        -------
        AudioArray
            ``(total_samples,)`` float32 mixed 808 pattern.

        Notes
        -----
        Signal flow:

        1. Sort notes by start time.
        2. Generate per-sample frequency array via
           :func:`~engine.synthesis.filters.portamento` with
           ``glide_time_ms / 1000``.
        3. For each note, calculate sample boundaries, render with
           pitch envelope on top of the portamento frequency, apply
           per-note amplitude envelope scaled by velocity.
        4. Apply the full processing chain to the entire buffer.
        5. Enforce mono below ``sub_mono_freq`` for phase coherence.
        """
        sr = self.sample_rate
        if total_samples <= 0:
            return np.empty(0, dtype=np.float32)

        if not notes:
            return np.zeros(total_samples, dtype=np.float32)

        # -- 1. Sort notes by start time --------------------------------------
        sorted_notes = sorted(notes, key=lambda n: n.start)
        beats_to_seconds = 60.0 / bpm

        # -- 2. Generate portamento frequency array ---------------------------
        glide_time_sec = self.glide_time_ms / 1000.0
        porta_freq = portamento(
            notes=sorted_notes,
            glide_time=glide_time_sec,
            total_samples=total_samples,
            sample_rate=sr,
            bpm=bpm,
            curve="exponential",
        )
        porta_freq_f64 = porta_freq.astype(np.float64)

        # -- 3. Per-note rendering with pitch envelope + amplitude ------------
        output = np.zeros(total_samples, dtype=np.float64)

        for note in sorted_notes:
            freq_hz = midi_to_hz(note.pitch)
            start_sample = int(note.start * beats_to_seconds * sr)
            end_sample = int(note.end * beats_to_seconds * sr)
            # Extend to cover the full decay tail
            tail_samples = int(self.amp_decay_ms / 1000.0 * sr)
            end_sample = min(end_sample + tail_samples, total_samples)

            if start_sample >= total_samples or start_sample >= end_sample:
                continue

            note_len = end_sample - start_sample

            # -- Pitch envelope on top of portamento frequency ----------------
            # The portamento provides the glide between notes; the pitch
            # envelope adds the initial "thump" bend on each note attack.
            note_freq = porta_freq_f64[start_sample:end_sample].copy()

            start_freq_ratio = 2.0 ** (self.pitch_env_semitones / 12.0)
            decay_samples = int(round(self.pitch_env_decay_ms / 1000.0 * sr))
            decay_samples = max(1, min(decay_samples, note_len))

            if self.pitch_env_semitones > 0.0 and decay_samples > 0:
                t_decay = np.arange(decay_samples, dtype=np.float64) / sr
                tau = (self.pitch_env_decay_ms / 1000.0) / 3.0
                if tau > 0.0:
                    # Multiplicative pitch envelope: ratio decays from
                    # start_freq_ratio to 1.0
                    pitch_mult = 1.0 + (start_freq_ratio - 1.0) * np.exp(-t_decay / tau)
                    note_freq[:decay_samples] *= pitch_mult

            # -- Oscillator 1: sine via phase integration ---------------------
            phase_inc_1 = note_freq / sr
            phase_acc_1 = np.cumsum(phase_inc_1)
            osc1 = np.sin(2.0 * np.pi * phase_acc_1)

            # -- Oscillator 2: octave up + detune -----------------------------
            osc2_ratio = (
                (2.0 ** self.osc2_octave)
                * (2.0 ** (self.osc2_detune_cents / 1200.0))
            )
            note_freq_2 = note_freq * osc2_ratio
            phase_inc_2 = note_freq_2 / sr
            phase_acc_2 = np.cumsum(phase_inc_2)
            osc2 = np.sin(2.0 * np.pi * phase_acc_2)

            # -- Mix oscillators ----------------------------------------------
            note_audio = osc1 + osc2 * self.osc2_mix

            # -- Amplitude envelope -------------------------------------------
            amp_env = _exp_decay(note_len, self.amp_decay_ms / 1000.0, sr)

            # Apply release fade at the end
            release_samples = int(round(self.amp_release_ms / 1000.0 * sr))
            release_samples = min(release_samples, note_len)
            if release_samples > 1:
                release_curve = np.linspace(
                    1.0, 0.0, release_samples, dtype=np.float64,
                )
                tail_start = note_len - release_samples
                env_tail = amp_env[tail_start:].astype(np.float64)
                amp_env[tail_start:] = np.minimum(
                    env_tail,
                    float(amp_env[tail_start]) * release_curve,
                ).astype(np.float32)

            note_audio *= amp_env.astype(np.float64)

            # -- Velocity scaling ---------------------------------------------
            vel_scale = float(np.clip(note.velocity, 0, 127)) / 127.0
            note_audio *= vel_scale

            # -- Place into output buffer -------------------------------------
            output[start_sample:end_sample] += note_audio

        # -- 4. Apply full processing chain to the entire buffer --------------
        output_f32 = output.astype(np.float32)

        # 4a. Highpass at 28 Hz
        output_f32 = _highpass(output_f32, 28.0, sr, order=2)

        # 4b. Tube saturation
        if self.saturation_drive > 0.0:
            output_f32 = tube_saturation(output_f32, drive=self.saturation_drive)

        # 4c. Multiband distortion
        output_f32 = multiband_distortion(
            output_f32,
            sample_rate=sr,
            sub_drive=1.2,
            mid_drive=3.0,
            top_drive=1.5,
            sub_type="tube",
            mid_type="soft_clip",
            top_type="tube",
            crossover_low=80.0,
            crossover_high=400.0,
        )

        # 4d. Lowpass at 8000 Hz
        output_f32 = _lowpass(output_f32, 8000.0, sr, order=2)

        # -- 5. Mono enforcement below sub_mono_freq --------------------------
        output_f32 = self._enforce_sub_mono(output_f32)

        return output_f32

    # ------------------------------------------------------------------
    # render_with_kick -- 808 with sidechain ducking
    # ------------------------------------------------------------------

    def render_with_kick(
        self,
        notes: Sequence[Note],
        kick_pattern: Sequence[Note],
        total_samples: int,
        bpm: float,
        duck_db: float = -6.0,
    ) -> AudioArray:
        """Render 808 pattern with automatic sidechain ducking against kick.

        Creates space for the kick drum by applying envelope-following
        sidechain compression to the 808 at each kick hit.

        Parameters
        ----------
        notes:
            808 bass note events.
        kick_pattern:
            Kick drum trigger events.  Only ``start`` (beat position) is
            used; pitch and duration are ignored.
        total_samples:
            Total output buffer length in samples.
        bpm:
            Tempo in beats per minute.
        duck_db:
            Amount of gain reduction in dB at kick peaks (negative value).
            Default ``-6.0`` means the 808 drops 6 dB at each kick hit.

        Returns
        -------
        AudioArray
            ``(total_samples,)`` float32 ducked 808 signal.

        Notes
        -----
        Sidechain parameters:

        - **Attack**: 2 ms (fast enough to catch the kick transient).
        - **Release**: 150 ms (smooth enough to avoid pumping artefacts
          while still creating the characteristic volume dip).
        - The duck envelope is generated from the kick triggers and then
          applied as a gain curve to the rendered 808.
        """
        sr = self.sample_rate
        if total_samples <= 0:
            return np.empty(0, dtype=np.float32)

        # -- 1. Render the 808 pattern ----------------------------------------
        bass_audio = self.render_pattern(notes, total_samples, bpm)

        if not kick_pattern:
            return bass_audio

        # -- 2. Generate kick trigger envelope --------------------------------
        beats_to_seconds = 60.0 / bpm
        attack_sec = 0.002   # 2 ms attack
        release_sec = 0.150  # 150 ms release
        attack_samples = max(1, int(attack_sec * sr))
        release_samples = max(1, int(release_sec * sr))

        # Convert duck_db to linear gain reduction
        # duck_db is negative, so duck_gain < 1.0
        duck_gain = 10.0 ** (duck_db / 20.0)
        # The gain curve goes from 1.0 -> duck_gain -> 1.0

        gain_curve = np.ones(total_samples, dtype=np.float64)

        sorted_kicks = sorted(kick_pattern, key=lambda n: n.start)
        for kick in sorted_kicks:
            kick_sample = int(kick.start * beats_to_seconds * sr)
            if kick_sample >= total_samples:
                continue

            # Attack phase: ramp from 1.0 down to duck_gain
            att_end = min(kick_sample + attack_samples, total_samples)
            att_len = att_end - kick_sample
            if att_len > 0:
                ramp_down = np.linspace(1.0, duck_gain, att_len, dtype=np.float64)
                gain_curve[kick_sample:att_end] = np.minimum(
                    gain_curve[kick_sample:att_end], ramp_down,
                )

            # Release phase: ramp from duck_gain back to 1.0
            rel_start = att_end
            rel_end = min(rel_start + release_samples, total_samples)
            rel_len = rel_end - rel_start
            if rel_len > 0:
                # Exponential release for smooth recovery
                t_rel = np.arange(rel_len, dtype=np.float64) / sr
                tau_rel = release_sec / 3.0  # ~95% recovered by end
                ramp_up = duck_gain + (1.0 - duck_gain) * (1.0 - np.exp(-t_rel / tau_rel))
                gain_curve[rel_start:rel_end] = np.minimum(
                    gain_curve[rel_start:rel_end], ramp_up,
                )

        # -- 3. Apply sidechain gain curve to the 808 ------------------------
        ducked = (bass_audio.astype(np.float64) * gain_curve).astype(np.float32)

        return ducked

    # ------------------------------------------------------------------
    # _enforce_sub_mono -- mono below sub_mono_freq
    # ------------------------------------------------------------------

    def _enforce_sub_mono(self, audio: AudioArray) -> AudioArray:
        """Enforce mono coherence below ``sub_mono_freq``.

        For mono signals (which 808s typically are), this applies a
        zero-phase lowpass to the sub region to ensure phase coherence
        and then recombines with the high-passed remainder.  This
        prevents phase cancellation on mono playback systems and
        tightens the sub on large club PAs.

        Parameters
        ----------
        audio:
            Input signal (mono float32).

        Returns
        -------
        AudioArray
            Phase-coherent signal.
        """
        sr = self.sample_rate
        cutoff = self.sub_mono_freq

        # Split into sub and everything-above
        low, high = _linkwitz_riley_split(audio, cutoff, sr)

        # For a mono signal, enforce phase coherence by applying a
        # linear-phase (zero-phase) lowpass to the sub band.  This
        # removes any phase smearing introduced by the processing chain.
        nyq = sr / 2.0
        norm = min(max(cutoff / nyq, 1e-6), 1.0 - 1e-6)
        sos = scipy_signal.butter(2, norm, btype="low", output="sos")

        # Forward-backward filtering (zero phase) for the sub
        # Pad to avoid edge artefacts with short signals
        pad_len = min(3 * (2 * 2 + 1), len(low) - 1)
        if pad_len > 0 and len(low) > pad_len:
            low_coherent = scipy_signal.sosfiltfilt(
                sos, low.astype(np.float64), padlen=pad_len,
            ).astype(np.float32)
        else:
            low_coherent = low

        # Recombine
        return (low_coherent + high).astype(np.float32)


# ---------------------------------------------------------------------------
# Factory presets
# ---------------------------------------------------------------------------


def preset_dark_trap(sample_rate: int = 44100) -> Bass808:
    """Dark trap 808 -- long decay, heavy saturation.

    The signature sound of artists like SAINt JHN, Metro Boomin, and
    Southside.  A long booming tail that sustains under the beat, heavy
    tube saturation for warmth and speaker translation, moderate pitch
    bend for the initial thump, and a smooth 80 ms glide for melodic
    lines.

    Parameters
    ----------
    sample_rate:
        Sample rate in Hz.

    Returns
    -------
    Bass808
        Configured 808 synthesizer.
    """
    b = Bass808(sample_rate)
    b.amp_decay_ms = 1200.0
    b.saturation_drive = 2.5
    b.pitch_env_semitones = 3.0
    b.glide_time_ms = 80.0
    return b


def preset_bouncy(sample_rate: int = 44100) -> Bass808:
    """Bouncy 808 -- shorter decay, more pitch bend.

    A punchier, more rhythmic 808 with a pronounced pitch drop on the
    attack and faster glide.  Suited for uptempo trap and bounce-heavy
    beats where the 808 needs to breathe between hits rather than sustain
    endlessly.

    Parameters
    ----------
    sample_rate:
        Sample rate in Hz.

    Returns
    -------
    Bass808
        Configured 808 synthesizer.
    """
    b = Bass808(sample_rate)
    b.amp_decay_ms = 600.0
    b.pitch_env_semitones = 5.0
    b.pitch_env_decay_ms = 50.0
    b.saturation_drive = 3.0
    b.glide_time_ms = 120.0
    return b


def preset_ultra_sub(sample_rate: int = 44100) -> Bass808:
    """Ultra sub 808 -- pure sine, 6s decay, smooth glide.

    Maximum chest rattle with zero harmonic clutter.  Pure fundamental
    sine wave with a 6-second decay that never seems to end, a subtle
    1-semitone pitch thump on the attack for definition, and a 150 ms
    smooth glide between notes.  No saturation, no second oscillator.
    Designed for deep C1-E1 range on systems with real sub capability.

    Parameters
    ----------
    sample_rate:
        Sample rate in Hz.

    Returns
    -------
    Bass808
        Configured 808 synthesizer.
    """
    b = Bass808(sample_rate)
    b.amp_decay_ms = 6000.0
    b.osc2_mix = 0.0
    b.saturation_drive = 0.0
    b.pitch_env_semitones = 1.0
    b.pitch_env_decay_ms = 15.0
    b.glide_time_ms = 150.0
    return b


def preset_sub_heavy(sample_rate: int = 44100) -> Bass808:
    """Sub-heavy 808 -- minimal harmonics, maximum chest rattle.

    A clean, deep 808 with minimal upper harmonic content.  The
    second oscillator is dialled back, saturation is gentle, and the
    pitch envelope is subtle.  Designed for systems with real sub-bass
    capability (clubs, cars with subs) where you want pure low-end
    weight with no mid-range clutter.

    Parameters
    ----------
    sample_rate:
        Sample rate in Hz.

    Returns
    -------
    Bass808
        Configured 808 synthesizer.
    """
    b = Bass808(sample_rate)
    b.amp_decay_ms = 1500.0
    b.osc2_mix = 0.15
    b.saturation_drive = 1.2
    b.pitch_env_semitones = 2.0
    b.glide_time_ms = 60.0
    return b
