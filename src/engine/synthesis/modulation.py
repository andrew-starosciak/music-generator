"""Modulation routing system for parameter automation.

Provides a modular source->target routing matrix that generates per-sample
control signals for real-time parameter modulation (filter cutoff, drive,
pitch, pan, etc.).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from engine.core.types import AudioArray
from engine.synthesis.envelope import ADSREnvelope, render_adsr
from engine.synthesis.oscillators import render_lfo


# ---------------------------------------------------------------------------
# ModParam -- modulatable parameter enumeration
# ---------------------------------------------------------------------------


class ModParam(StrEnum):
    """Enumeration of parameters that can be targeted by a modulation route.

    Each member maps to a well-known synthesis parameter so that
    :class:`ModMatrix` consumers can look up control signals by semantic
    name rather than opaque strings.
    """

    FILTER_CUTOFF = "filter_cutoff"
    """Filter cutoff frequency in Hz."""

    FILTER_RESONANCE = "filter_resonance"
    """Filter Q / resonance amount."""

    DRIVE = "drive"
    """Distortion drive amount."""

    PITCH = "pitch"
    """Pitch offset in semitones."""

    PAN = "pan"
    """Stereo pan position (-1.0 left, +1.0 right)."""

    VOLUME = "volume"
    """Amplitude multiplier."""

    MOD_INDEX = "mod_index"
    """FM modulation index."""

    RATE = "rate"
    """LFO rate in Hz (for nested modulation)."""


# ---------------------------------------------------------------------------
# ModSource -- control signal generator
# ---------------------------------------------------------------------------


@dataclass
class ModSource:
    """A control signal generator backed by an LFO or an ADSR envelope.

    Parameters
    ----------
    source_type:
        ``"lfo"`` for a low-frequency oscillator or ``"envelope"`` for an
        ADSR envelope.
    shape:
        LFO waveform shape (``"sine"``, ``"saw"``, ``"square"``,
        ``"triangle"``, ``"sample_hold"``) when *source_type* is ``"lfo"``,
        or envelope curve type (``"exponential"``, ``"linear"``) when
        *source_type* is ``"envelope"``.
    rate_hz:
        LFO frequency in Hz.  Ignored when *source_type* is ``"envelope"``.
    depth:
        Modulation depth in the range 0.0--1.0.  Scales the output signal.
    envelope:
        ADSR envelope parameters.  Required when *source_type* is
        ``"envelope"``; ignored for ``"lfo"``.
    phase_offset:
        Initial phase offset in the range 0.0--1.0.  Applied to the LFO
        start phase; ignored for envelopes.
    """

    source_type: str = "lfo"
    shape: str = "sine"
    rate_hz: float = 1.0
    depth: float = 1.0
    envelope: ADSREnvelope | None = None
    phase_offset: float = 0.0

    # -- rendering ---------------------------------------------------------

    def render(
        self,
        num_samples: int,
        sample_rate: int = 44100,
        note_duration: float | None = None,
    ) -> AudioArray:
        """Generate a per-sample control signal.

        Parameters
        ----------
        num_samples:
            Number of output samples.
        sample_rate:
            Sampling rate in Hz.
        note_duration:
            Note duration in seconds.  Required when *source_type* is
            ``"envelope"`` so that the ADSR generator knows how long the
            sustain phase lasts.

        Returns
        -------
        AudioArray
            Float32 array of length *num_samples*.  LFO sources produce a
            bipolar signal in ``[-depth, +depth]``.  Envelope sources
            produce a unipolar signal in ``[0, depth]``.

        Raises
        ------
        ValueError
            If *source_type* is not ``"lfo"`` or ``"envelope"``, or if an
            envelope source is rendered without *note_duration*.
        """
        if self.source_type == "lfo":
            return self._render_lfo(num_samples, sample_rate)
        elif self.source_type == "envelope":
            return self._render_envelope(num_samples, sample_rate, note_duration)
        else:
            raise ValueError(
                f"Unknown source_type {self.source_type!r}. "
                f"Must be 'lfo' or 'envelope'."
            )

    # -- private helpers ---------------------------------------------------

    def _render_lfo(self, num_samples: int, sample_rate: int) -> AudioArray:
        """Render an LFO control signal with optional phase offset."""
        signal, _final_phase = render_lfo(
            rate_hz=self.rate_hz,
            num_samples=num_samples,
            sample_rate=sample_rate,
            shape=self.shape,
            phase=self.phase_offset,
            depth=self.depth,
        )
        return signal

    def _render_envelope(
        self,
        num_samples: int,
        sample_rate: int,
        note_duration: float | None,
    ) -> AudioArray:
        """Render an ADSR envelope control signal, padded/truncated to length."""
        if note_duration is None:
            raise ValueError(
                "note_duration is required when rendering an envelope source."
            )
        if self.envelope is None:
            raise ValueError(
                "ModSource.envelope must be set for source_type='envelope'."
            )

        env = render_adsr(
            envelope=self.envelope,
            note_duration=note_duration,
            sample_rate=sample_rate,
            curve=self.shape,
        )

        # Scale by depth (envelope is in [0, 1], result in [0, depth]).
        env = env * np.float32(self.depth)

        # Pad or truncate to the requested number of samples.
        env_len = len(env)
        if env_len < num_samples:
            env = np.pad(
                env, (0, num_samples - env_len), mode="constant"
            ).astype(np.float32)
        elif env_len > num_samples:
            env = env[:num_samples]

        return env


# ---------------------------------------------------------------------------
# ModRoute -- a single source-to-target routing
# ---------------------------------------------------------------------------


@dataclass
class ModRoute:
    """A single modulation routing that maps a source signal to a target parameter.

    The raw source output is scaled by *amount* and then mapped into the
    ``[min_value, max_value]`` range.

    Parameters
    ----------
    source:
        The :class:`ModSource` that generates the control signal.
    target:
        Which synthesis parameter this route controls.
    amount:
        Scaling factor applied to the source output before range mapping.
        1.0 means full-range modulation; 0.5 halves the effect.
    min_value:
        Minimum output value after range mapping.
    max_value:
        Maximum output value after range mapping.
    bipolar:
        If ``True`` the source range is treated as bipolar and mapped so
        that the midpoint of ``[min_value, max_value]`` corresponds to a
        zero source signal.  If ``False`` the source is treated as unipolar
        and mapped from *min_value* (at source 0) to *max_value* (at source
        peak).
    """

    source: ModSource
    target: ModParam
    amount: float = 1.0
    min_value: float = 0.0
    max_value: float = 1.0
    bipolar: bool = True

    # -- rendering ---------------------------------------------------------

    def render(
        self,
        num_samples: int,
        sample_rate: int = 44100,
        note_duration: float | None = None,
    ) -> AudioArray:
        """Render the mapped control signal for this route.

        Parameters
        ----------
        num_samples:
            Number of output samples.
        sample_rate:
            Sampling rate in Hz.
        note_duration:
            Note duration in seconds (forwarded to envelope sources).

        Returns
        -------
        AudioArray
            Float32 array of length *num_samples* with values in
            ``[min_value, max_value]``.
        """
        raw = self.source.render(num_samples, sample_rate, note_duration)
        raw = raw * np.float32(self.amount)

        if self.bipolar:
            # Source range is [-depth*amount, +depth*amount].
            # Normalise to [-1, 1] then map to [min_value, max_value].
            peak = self.source.depth * abs(self.amount)
            if peak > 0.0:
                normalised = raw / np.float32(peak)
            else:
                normalised = np.zeros(num_samples, dtype=np.float32)
            # Map [-1, +1] -> [min_value, max_value]
            midpoint = np.float32((self.min_value + self.max_value) / 2.0)
            half_range = np.float32((self.max_value - self.min_value) / 2.0)
            mapped = midpoint + normalised * half_range
        else:
            # Source range is [0, depth*amount] (unipolar / envelope).
            peak = self.source.depth * abs(self.amount)
            if peak > 0.0:
                normalised = raw / np.float32(peak)
            else:
                normalised = np.zeros(num_samples, dtype=np.float32)
            # Map [0, 1] -> [min_value, max_value]
            mapped = (
                np.float32(self.min_value)
                + normalised * np.float32(self.max_value - self.min_value)
            )

        return np.clip(mapped, self.min_value, self.max_value).astype(np.float32)


# ---------------------------------------------------------------------------
# ModMatrix -- batch rendering of multiple routes
# ---------------------------------------------------------------------------


class ModMatrix:
    """Collection of named modulation routes with batch rendering.

    The matrix maintains an ordered dictionary of :class:`ModRoute` instances
    keyed by user-defined names.  It can render every route in one call and
    also merge all routes targeting the same :class:`ModParam` into a single
    summed control signal.

    Example
    -------
    ::

        matrix = ModMatrix()
        matrix.add_route("wobble", wobble_lfo(rate_hz=2.0))
        matrix.add_route("vib", vibrato(rate_hz=5.0))

        signals = matrix.render_all(num_samples=44100, sample_rate=44100)
        cutoff_signal = matrix.get_param_signal(
            ModParam.FILTER_CUTOFF, 44100, 44100
        )
    """

    def __init__(self) -> None:
        self._routes: dict[str, ModRoute] = {}

    # -- route management --------------------------------------------------

    def add_route(self, name: str, route: ModRoute) -> None:
        """Register a named modulation route.

        Parameters
        ----------
        name:
            Unique identifier for this route.
        route:
            The :class:`ModRoute` to register.
        """
        self._routes[name] = route

    def remove_route(self, name: str) -> None:
        """Remove a named modulation route.

        Parameters
        ----------
        name:
            Identifier of the route to remove.

        Raises
        ------
        KeyError
            If *name* is not found in the matrix.
        """
        del self._routes[name]

    @property
    def routes(self) -> dict[str, ModRoute]:
        """Return a read-only view of all registered routes."""
        return dict(self._routes)

    # -- rendering ---------------------------------------------------------

    def render_all(
        self,
        num_samples: int,
        sample_rate: int = 44100,
        note_duration: float | None = None,
    ) -> dict[str, AudioArray]:
        """Render every route and return a mapping of name to control signal.

        Parameters
        ----------
        num_samples:
            Number of output samples per route.
        sample_rate:
            Sampling rate in Hz.
        note_duration:
            Note duration in seconds (forwarded to envelope sources).

        Returns
        -------
        dict[str, AudioArray]
            Mapping of route name to its rendered float32 control signal.
        """
        return {
            name: route.render(num_samples, sample_rate, note_duration)
            for name, route in self._routes.items()
        }

    def get_param_signal(
        self,
        param: ModParam,
        num_samples: int,
        sample_rate: int = 44100,
        note_duration: float | None = None,
    ) -> AudioArray:
        """Sum all routes targeting *param* into one combined control signal.

        If no routes target the given parameter an array of zeros is
        returned.

        Parameters
        ----------
        param:
            The :class:`ModParam` to collect signals for.
        num_samples:
            Number of output samples.
        sample_rate:
            Sampling rate in Hz.
        note_duration:
            Note duration in seconds (forwarded to envelope sources).

        Returns
        -------
        AudioArray
            Combined float32 control signal of length *num_samples*.
        """
        combined = np.zeros(num_samples, dtype=np.float32)
        for route in self._routes.values():
            if route.target is param:
                combined = combined + route.render(
                    num_samples, sample_rate, note_duration
                )
        return combined


# ---------------------------------------------------------------------------
# Factory functions -- common modulation presets
# ---------------------------------------------------------------------------


def wobble_lfo(rate_hz: float = 2.0, depth: float = 1.0) -> ModRoute:
    """Create an LFO -> filter cutoff route for wobble bass.

    A sine LFO sweeps the filter cutoff between 100 Hz and 5000 Hz at the
    given rate -- the bread-and-butter dubstep wobble sound.

    Parameters
    ----------
    rate_hz:
        LFO frequency in Hz.
    depth:
        Modulation depth 0.0--1.0.

    Returns
    -------
    ModRoute
        A bipolar route targeting :attr:`ModParam.FILTER_CUTOFF` mapped to
        100--5000 Hz.
    """
    return ModRoute(
        source=ModSource(
            source_type="lfo",
            shape="sine",
            rate_hz=rate_hz,
            depth=depth,
        ),
        target=ModParam.FILTER_CUTOFF,
        amount=1.0,
        min_value=100.0,
        max_value=5000.0,
        bipolar=True,
    )


def sidechain_envelope(
    attack: float = 0.001,
    release: float = 0.15,
) -> ModRoute:
    """Create an envelope -> volume route for sidechain-style pumping.

    The envelope rises quickly and then decays, but the route is
    *inverted* so the volume *dips* on each trigger and recovers --
    mimicking the classic EDM sidechain compression effect.

    Parameters
    ----------
    attack:
        Envelope attack time in seconds.
    release:
        Envelope release time in seconds.

    Returns
    -------
    ModRoute
        A unipolar route targeting :attr:`ModParam.VOLUME` mapped to
        0.0--1.0 (inverted via min/max swap).
    """
    return ModRoute(
        source=ModSource(
            source_type="envelope",
            shape="exponential",
            envelope=ADSREnvelope(
                attack=attack,
                decay=release,
                sustain=0.0,
                release=0.01,
            ),
            depth=1.0,
        ),
        target=ModParam.VOLUME,
        amount=1.0,
        min_value=1.0,
        max_value=0.0,
        bipolar=False,
    )


def vibrato(rate_hz: float = 5.0, depth_semitones: float = 0.5) -> ModRoute:
    """Create an LFO -> pitch route for vibrato.

    A sine LFO modulates pitch symmetrically around the played note by
    +/- *depth_semitones*.

    Parameters
    ----------
    rate_hz:
        LFO frequency in Hz.
    depth_semitones:
        Maximum pitch deviation in semitones.

    Returns
    -------
    ModRoute
        A bipolar route targeting :attr:`ModParam.PITCH` mapped to
        ``[-depth_semitones, +depth_semitones]``.
    """
    return ModRoute(
        source=ModSource(
            source_type="lfo",
            shape="sine",
            rate_hz=rate_hz,
            depth=1.0,
        ),
        target=ModParam.PITCH,
        amount=1.0,
        min_value=-depth_semitones,
        max_value=depth_semitones,
        bipolar=True,
    )


def tremolo(rate_hz: float = 4.0, depth: float = 0.5) -> ModRoute:
    """Create an LFO -> volume route for tremolo.

    A sine LFO modulates the amplitude between ``1.0 - depth`` and
    ``1.0``, producing the characteristic pulsating volume effect.

    Parameters
    ----------
    rate_hz:
        LFO frequency in Hz.
    depth:
        Tremolo depth 0.0--1.0.  At 1.0 the signal fades fully to silence
        on each cycle.

    Returns
    -------
    ModRoute
        A bipolar route targeting :attr:`ModParam.VOLUME` mapped to
        ``[1.0 - depth, 1.0]``.
    """
    return ModRoute(
        source=ModSource(
            source_type="lfo",
            shape="sine",
            rate_hz=rate_hz,
            depth=1.0,
        ),
        target=ModParam.VOLUME,
        amount=1.0,
        min_value=1.0 - depth,
        max_value=1.0,
        bipolar=True,
    )


def filter_envelope(envelope: ADSREnvelope | None = None) -> ModRoute:
    """Create an envelope -> filter cutoff route for plucky filter sweeps.

    A fast-attack, moderate-decay envelope opens the filter and lets it
    close back down -- producing the classic pluck / acid bass sound.

    Parameters
    ----------
    envelope:
        Optional custom :class:`ADSREnvelope`.  If ``None``, a sensible
        default is used (5 ms attack, 200 ms decay, 0.2 sustain, 300 ms
        release).

    Returns
    -------
    ModRoute
        A unipolar route targeting :attr:`ModParam.FILTER_CUTOFF` mapped
        to 200--8000 Hz.
    """
    if envelope is None:
        envelope = ADSREnvelope(
            attack=0.005,
            decay=0.2,
            sustain=0.2,
            release=0.3,
        )

    return ModRoute(
        source=ModSource(
            source_type="envelope",
            shape="exponential",
            envelope=envelope,
            depth=1.0,
        ),
        target=ModParam.FILTER_CUTOFF,
        amount=1.0,
        min_value=200.0,
        max_value=8000.0,
        bipolar=False,
    )


def growl_mod(rate_hz: float = 3.0) -> ModRoute:
    """Create a triangle LFO -> filter cutoff route for growl bass movement.

    A triangle LFO sweeps the filter cutoff between 300 Hz and 3000 Hz
    to create the characteristic mid-range growl heard in neuro and
    dubstep bass design.

    Parameters
    ----------
    rate_hz:
        LFO frequency in Hz.

    Returns
    -------
    ModRoute
        A bipolar route targeting :attr:`ModParam.FILTER_CUTOFF` mapped to
        300--3000 Hz.
    """
    return ModRoute(
        source=ModSource(
            source_type="lfo",
            shape="triangle",
            rate_hz=rate_hz,
            depth=1.0,
        ),
        target=ModParam.FILTER_CUTOFF,
        amount=1.0,
        min_value=300.0,
        max_value=3000.0,
        bipolar=True,
    )
