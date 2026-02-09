"""Pattern-based sequencing with Euclidean rhythm support.

Provides functions for building, transforming, and combining :type:`Pattern`
objects in a purely functional style.
"""

from __future__ import annotations

import math
import random

from engine.core.types import Note, Pattern

# ---------------------------------------------------------------------------
# Euclidean rhythm (Bjorklund algorithm)
# ---------------------------------------------------------------------------


def euclidean_rhythm(steps: int, pulses: int, rotation: int = 0) -> list[bool]:
    """Generate a Euclidean rhythm using the Bjorklund algorithm.

    Distributes *pulses* as evenly as possible across *steps*.

    Parameters
    ----------
    steps:
        Total number of steps in the pattern.
    pulses:
        Number of active (``True``) steps.
    rotation:
        Rotate the pattern to the right by this many steps.

    Returns
    -------
    list[bool]
        A boolean list of length *steps* where ``True`` marks a pulse.

    Raises
    ------
    ValueError
        If *pulses* > *steps* or either is negative.

    Examples
    --------
    >>> euclidean_rhythm(8, 3)
    [True, False, False, True, False, False, True, False]
    >>> euclidean_rhythm(8, 5)
    [True, False, True, True, False, True, True, False]
    """
    if steps < 0 or pulses < 0:
        raise ValueError(f"steps and pulses must be non-negative, got steps={steps}, pulses={pulses}")
    if pulses > steps:
        raise ValueError(f"pulses ({pulses}) cannot exceed steps ({steps})")
    if steps == 0:
        return []

    # Bjorklund algorithm -- iteratively distribute remainders.
    if pulses == 0:
        return [False] * steps

    # Build groups: start with `pulses` groups of [True] and `remainder` groups of [False].
    groups: list[list[bool]] = [[True] for _ in range(pulses)]
    remainder: list[list[bool]] = [[False] for _ in range(steps - pulses)]

    while len(remainder) > 1:
        new_groups: list[list[bool]] = []
        while groups and remainder:
            g = groups.pop(0)
            r = remainder.pop(0)
            new_groups.append(g + r)
        # Leftover groups or remainders become the new remainder.
        new_remainder = groups + remainder
        groups = new_groups
        remainder = new_remainder

    # Flatten.
    pattern: list[bool] = []
    for g in groups + remainder:
        pattern.extend(g)

    # Apply rotation.
    if rotation and len(pattern) > 0:
        rotation = rotation % len(pattern)
        pattern = pattern[-rotation:] + pattern[:-rotation]

    return pattern


# ---------------------------------------------------------------------------
# Rhythm -> Note pattern
# ---------------------------------------------------------------------------


def rhythm_to_pattern(
    rhythm: list[bool],
    pitch: int = 36,
    velocity: int = 100,
    step_duration: float = 0.25,
) -> list[Note]:
    """Convert a boolean rhythm list to a :type:`Pattern` of notes.

    Each ``True`` entry produces a note; ``False`` entries are rests.

    Parameters
    ----------
    rhythm:
        Boolean rhythm pattern (e.g. from :func:`euclidean_rhythm`).
    pitch:
        MIDI pitch for all generated notes (default 36 = C2, typical kick).
    velocity:
        Velocity for all generated notes.
    step_duration:
        Duration of each step in beats.

    Returns
    -------
    list[Note]
        Notes placed at the active steps.
    """
    notes: list[Note] = []
    for i, active in enumerate(rhythm):
        if active:
            notes.append(
                Note(
                    pitch=pitch,
                    velocity=velocity,
                    start=i * step_duration,
                    duration=step_duration,
                )
            )
    return notes


# ---------------------------------------------------------------------------
# Pattern combinators
# ---------------------------------------------------------------------------


def repeat_pattern(
    pattern: Pattern,
    times: int,
    offset_beats: float | None = None,
) -> list[Note]:
    """Repeat a pattern *times* times, concatenating copies end-to-end.

    Parameters
    ----------
    pattern:
        The source pattern to repeat.
    times:
        Number of repetitions (must be >= 1).
    offset_beats:
        Beat offset between repetitions.  If ``None``, the offset is
        automatically calculated as the distance from the start of the
        first note to the end of the last note in the pattern.

    Returns
    -------
    list[Note]
        The repeated pattern.

    Raises
    ------
    ValueError
        If *times* < 1.
    """
    if times < 1:
        raise ValueError(f"times must be >= 1, got {times}")
    if not pattern:
        return []

    if offset_beats is None:
        # Auto-detect pattern length: span from earliest start to latest end.
        earliest = min(n.start for n in pattern)
        latest = max(n.end for n in pattern)
        offset_beats = latest - earliest

    result: list[Note] = []
    for rep in range(times):
        shift = rep * offset_beats
        for note in pattern:
            result.append(
                Note(
                    pitch=note.pitch,
                    velocity=note.velocity,
                    start=note.start + shift,
                    duration=note.duration,
                    channel=note.channel,
                )
            )

    return result


def stack_patterns(*patterns: Pattern) -> list[Note]:
    """Layer multiple patterns together, merging notes and sorting by start time.

    Parameters
    ----------
    *patterns:
        Any number of :type:`Pattern` sequences to merge.

    Returns
    -------
    list[Note]
        All notes from all patterns, sorted by ``(start, pitch)``.
    """
    merged: list[Note] = []
    for pat in patterns:
        merged.extend(pat)
    merged.sort(key=lambda n: (n.start, n.pitch))
    return merged


def transpose_pattern(pattern: Pattern, semitones: int) -> list[Note]:
    """Transpose every note in *pattern* by *semitones*.

    Notes whose transposed pitch would fall outside 0--127 are clamped to the
    valid range.

    Parameters
    ----------
    pattern:
        The source pattern.
    semitones:
        Number of semitones to shift (positive = up, negative = down).

    Returns
    -------
    list[Note]
        A new pattern with adjusted pitches.
    """
    result: list[Note] = []
    for note in pattern:
        new_pitch = note.pitch + semitones
        new_pitch = max(0, min(127, new_pitch))
        result.append(
            Note(
                pitch=new_pitch,
                velocity=note.velocity,
                start=note.start,
                duration=note.duration,
                channel=note.channel,
            )
        )
    return result


# ---------------------------------------------------------------------------
# Velocity shaping
# ---------------------------------------------------------------------------


def velocity_curve(
    pattern: Pattern,
    curve: str = "linear",
    min_vel: int = 60,
    max_vel: int = 127,
) -> list[Note]:
    """Apply a velocity curve across the notes in *pattern*.

    The curve maps each note's sequential position to a velocity value between
    *min_vel* and *max_vel*.

    Parameters
    ----------
    pattern:
        Input pattern (order is preserved).
    curve:
        One of:

        ``"linear"``
            Velocity ramps linearly from *min_vel* to *max_vel*.
        ``"exponential"``
            Velocity follows an exponential ramp.
        ``"random"``
            Each note receives a uniformly random velocity in the range.
        ``"accent"``
            Alternating strong / weak beats (odd-indexed notes get *min_vel*,
            even-indexed get *max_vel*).
    min_vel:
        Minimum velocity (clamped to 0--127).
    max_vel:
        Maximum velocity (clamped to 0--127).

    Returns
    -------
    list[Note]
        A new pattern with modified velocities.

    Raises
    ------
    ValueError
        If *curve* is not recognised.
    """
    allowed = {"linear", "exponential", "random", "accent"}
    if curve not in allowed:
        raise ValueError(f"Unknown curve {curve!r}. Choose from {sorted(allowed)}")

    min_vel = max(0, min(127, min_vel))
    max_vel = max(0, min(127, max_vel))

    n = len(pattern)
    if n == 0:
        return []

    result: list[Note] = []
    for i, note in enumerate(pattern):
        t = i / max(n - 1, 1)  # Normalised position 0..1

        if curve == "linear":
            vel = min_vel + t * (max_vel - min_vel)
        elif curve == "exponential":
            vel = min_vel + (math.exp(t) - 1) / (math.e - 1) * (max_vel - min_vel)
        elif curve == "random":
            vel = random.randint(min_vel, max_vel)
        elif curve == "accent":
            vel = max_vel if (i % 2 == 0) else min_vel
        else:
            vel = note.velocity  # Unreachable, but keeps mypy happy.

        vel_int = max(0, min(127, round(vel)))

        result.append(
            Note(
                pitch=note.pitch,
                velocity=vel_int,
                start=note.start,
                duration=note.duration,
                channel=note.channel,
            )
        )

    return result
