"""Music theory utilities -- scales, chords, intervals, and frequency conversion.

Provides pure-Python implementations with an optional ``music21`` backend for
advanced analysis.  All pitch values use MIDI note numbers (0--127).
"""

from __future__ import annotations

import math
from typing import Final

from engine.core.types import Note, Pattern

try:
    import music21 as _music21
except ImportError:  # pragma: no cover
    _music21 = None  # type: ignore[assignment]

# ---------------------------------------------------------------------------
# Scale interval maps (semitones from root within a single octave)
# ---------------------------------------------------------------------------

SCALE_INTERVALS: Final[dict[str, list[int]]] = {
    "major":           [0, 2, 4, 5, 7, 9, 11],
    "minor":           [0, 2, 3, 5, 7, 8, 10],
    "minor_pentatonic": [0, 3, 5, 7, 10],
    "major_pentatonic": [0, 2, 4, 7, 9],
    "chromatic":       list(range(12)),
    "blues":           [0, 3, 5, 6, 7, 10],
    "dorian":          [0, 2, 3, 5, 7, 9, 10],
    "phrygian":        [0, 1, 3, 5, 7, 8, 10],
    "lydian":          [0, 2, 4, 6, 7, 9, 11],
    "mixolydian":      [0, 2, 4, 5, 7, 9, 10],
    "locrian":         [0, 1, 3, 5, 6, 8, 10],
    "harmonic_minor":  [0, 2, 3, 5, 7, 8, 11],
    "melodic_minor":   [0, 2, 3, 5, 7, 9, 11],
    "whole_tone":      [0, 2, 4, 6, 8, 10],
}

# ---------------------------------------------------------------------------
# Chord interval maps (semitones from root)
# ---------------------------------------------------------------------------

CHORD_INTERVALS: Final[dict[str, list[int]]] = {
    "major": [0, 4, 7],
    "minor": [0, 3, 7],
    "dim":   [0, 3, 6],
    "aug":   [0, 4, 8],
    "power": [0, 7],
    "sus2":  [0, 2, 7],
    "sus4":  [0, 5, 7],
    "maj7":  [0, 4, 7, 11],
    "min7":  [0, 3, 7, 10],
    "dom7":  [0, 4, 7, 10],
    "dim7":  [0, 3, 6, 9],
}

# ---------------------------------------------------------------------------
# Scale / chord generation
# ---------------------------------------------------------------------------


def scale(root: int, scale_type: str = "minor") -> list[int]:
    """Return all MIDI note numbers in the given scale across the full 0--127 range.

    Parameters
    ----------
    root:
        The root note as a MIDI number.  Only the pitch class (``root % 12``)
        is used; notes are generated across *all* octaves.
    scale_type:
        Key into :data:`SCALE_INTERVALS` (e.g. ``"major"``, ``"minor"``).

    Returns
    -------
    list[int]
        Sorted MIDI note numbers belonging to the scale.

    Raises
    ------
    ValueError
        If *scale_type* is not recognised.
    """
    intervals = SCALE_INTERVALS.get(scale_type)
    if intervals is None:
        raise ValueError(
            f"Unknown scale type {scale_type!r}. "
            f"Available: {', '.join(sorted(SCALE_INTERVALS))}"
        )

    pc = root % 12
    notes: list[int] = []
    for octave_base in range(0, 128, 12):
        for iv in intervals:
            midi = octave_base + pc + iv
            if 0 <= midi <= 127:
                notes.append(midi)

    # Remove duplicates (possible at boundary octaves) and sort.
    return sorted(set(notes))


def chord(root: int, quality: str = "minor") -> list[int]:
    """Return the MIDI note numbers for a chord built on *root*.

    Parameters
    ----------
    root:
        Root MIDI note number (determines the octave of the chord).
    quality:
        Key into :data:`CHORD_INTERVALS` (e.g. ``"major"``, ``"minor"``).

    Returns
    -------
    list[int]
        MIDI note numbers forming the chord, all within 0--127.

    Raises
    ------
    ValueError
        If *quality* is not recognised.
    """
    intervals = CHORD_INTERVALS.get(quality)
    if intervals is None:
        raise ValueError(
            f"Unknown chord quality {quality!r}. "
            f"Available: {', '.join(sorted(CHORD_INTERVALS))}"
        )

    return [root + iv for iv in intervals if 0 <= root + iv <= 127]


# ---------------------------------------------------------------------------
# Roman-numeral chord progressions
# ---------------------------------------------------------------------------

# Map from scale degree (0-indexed) to default chord quality for diatonic scales.
_MAJOR_SCALE_QUALITIES: Final[list[str]] = [
    "major", "minor", "minor", "major", "major", "minor", "dim",
]
_MINOR_SCALE_QUALITIES: Final[list[str]] = [
    "minor", "dim", "major", "minor", "minor", "major", "major",
]

_ROMAN_TO_DEGREE: Final[dict[str, int]] = {
    "i": 0, "ii": 1, "iii": 2, "iv": 3, "v": 4, "vi": 5, "vii": 6,
}


def _parse_roman(numeral: str) -> tuple[int, str | None, int]:
    """Parse a Roman numeral chord symbol into (scale_degree, quality_override).

    Supported formats:
        ``"i"``  -- diatonic chord on degree 1
        ``"IV"`` -- diatonic chord on degree 4
        ``"v7"`` -- dominant 7th on degree 5
        ``"bVI"``-- flat-sixth chord

    Returns the 0-indexed scale degree, an optional explicit quality string
    (or ``None`` to use the diatonic default), and a semitone offset for
    flat/sharp accidentals.
    """
    s = numeral.strip()
    flat = False
    sharp = False

    if s.startswith("b") or s.startswith("♭"):
        flat = True
        s = s[1:]
    elif s.startswith("#") or s.startswith("♯"):
        sharp = True
        s = s[1:]

    # Determine if upper or lower case (upper = major, lower = minor override).
    is_upper = s[0].isupper() if s else False
    lower = s.lower()

    # Extract trailing quality suffix.
    quality_override: str | None = None
    core = lower
    for suffix in ("dim7", "dim", "aug", "maj7", "min7", "dom7", "sus2", "sus4", "7"):
        if lower.endswith(suffix):
            core = lower[: -len(suffix)]
            if suffix == "7":
                quality_override = "dom7"
            else:
                quality_override = suffix
            break

    degree = _ROMAN_TO_DEGREE.get(core)
    if degree is None:
        raise ValueError(f"Cannot parse Roman numeral: {numeral!r}")

    if flat:
        semitone_offset = -1
    elif sharp:
        semitone_offset = 1
    else:
        semitone_offset = 0

    # If no explicit quality suffix, infer from case.
    if quality_override is None:
        if is_upper:
            quality_override = "major"
        else:
            quality_override = "minor"

    return degree, quality_override, semitone_offset


def chord_progression(
    root: int,
    progression: list[str],
    scale_type: str = "minor",
) -> list[list[int]]:
    """Build a chord progression from Roman numeral symbols.

    Parameters
    ----------
    root:
        MIDI note number for the tonic (determines octave as well).
    progression:
        A list of Roman numeral strings, e.g. ``["i", "iv", "v", "i"]``.
    scale_type:
        The underlying scale (used to determine the pitch of each degree).

    Returns
    -------
    list[list[int]]
        A list of chords, each chord being a list of MIDI note numbers.

    Examples
    --------
    >>> chord_progression(60, ["i", "iv", "v"])  # C minor: Cm, Fm, Gm
    [[60, 63, 67], [65, 68, 72], [67, 70, 74]]
    """
    intervals = SCALE_INTERVALS.get(scale_type)
    if intervals is None:
        raise ValueError(
            f"Unknown scale type {scale_type!r}. "
            f"Available: {', '.join(sorted(SCALE_INTERVALS))}"
        )

    # We need a 7-note (heptatonic) scale for Roman numeral analysis.
    # For non-heptatonic scales, pad to 7 using the available intervals.
    if len(intervals) < 7:
        # Fall back to the minor scale for degree mapping.
        degree_intervals = SCALE_INTERVALS["minor"]
    else:
        degree_intervals = intervals

    chords: list[list[int]] = []
    for numeral in progression:
        degree, quality, semitone_offset = _parse_roman(numeral)
        # Calculate the chord root from the scale degree.
        chord_root = root + degree_intervals[degree % len(degree_intervals)] + semitone_offset
        if quality is None:
            quality = "minor"
        chords.append(chord(chord_root, quality))

    return chords


# ---------------------------------------------------------------------------
# Frequency / MIDI conversion
# ---------------------------------------------------------------------------

_A4_MIDI: Final[int] = 69
_A4_FREQ: Final[float] = 440.0


def midi_to_freq(midi_note: int) -> float:
    """Convert a MIDI note number to frequency in Hz (A4 = 440 Hz).

    Parameters
    ----------
    midi_note:
        MIDI note number (0--127).

    Returns
    -------
    float
        Frequency in Hz.
    """
    return _A4_FREQ * (2.0 ** ((midi_note - _A4_MIDI) / 12.0))


def freq_to_midi(freq: float) -> int:
    """Convert a frequency in Hz to the nearest MIDI note number.

    Parameters
    ----------
    freq:
        Frequency in Hz (must be positive).

    Returns
    -------
    int
        Nearest MIDI note number, clamped to 0--127.

    Raises
    ------
    ValueError
        If *freq* is not positive.
    """
    if freq <= 0:
        raise ValueError(f"Frequency must be positive, got {freq}")
    raw = _A4_MIDI + 12.0 * math.log2(freq / _A4_FREQ)
    return max(0, min(127, round(raw)))
