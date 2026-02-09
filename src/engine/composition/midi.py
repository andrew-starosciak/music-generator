"""MIDI pattern generation and I/O utilities.

Wraps ``pretty_midi`` to convert between the engine's :class:`Note`/:type:`Pattern`
representation and standard MIDI files.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Union

from engine.core.types import Note, Pattern

try:
    import pretty_midi
except ImportError:  # pragma: no cover
    pretty_midi = None  # type: ignore[assignment]

# ---------------------------------------------------------------------------
# Note name <-> MIDI helpers
# ---------------------------------------------------------------------------

_NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# Mapping that also accepts flats and common enharmonic spellings.
_NAME_TO_PC: dict[str, int] = {
    "C": 0, "B#": 0,
    "C#": 1, "Db": 1,
    "D": 2,
    "D#": 3, "Eb": 3,
    "E": 4, "Fb": 4,
    "F": 5, "E#": 5,
    "F#": 6, "Gb": 6,
    "G": 7,
    "G#": 8, "Ab": 8,
    "A": 9,
    "A#": 10, "Bb": 10,
    "B": 11, "Cb": 11,
}

_NOTE_RE = re.compile(r"^([A-Ga-g][#b]?)(-?\d+)$")


def note_name_to_midi(name: str) -> int:
    """Convert a note name like ``'C4'`` or ``'Eb3'`` to a MIDI note number.

    Uses the convention where C4 = 60 (middle C).

    Raises
    ------
    ValueError
        If *name* cannot be parsed.
    """
    m = _NOTE_RE.match(name.strip())
    if m is None:
        raise ValueError(f"Cannot parse note name: {name!r}")
    letter = m.group(1).capitalize()
    # Handle the case where 'b' in the letter part is a flat sign
    if len(letter) == 2 and letter[1] == "B":
        letter = letter[0] + "b"
    octave = int(m.group(2))
    pc = _NAME_TO_PC.get(letter)
    if pc is None:
        raise ValueError(f"Unknown note letter: {letter!r} in {name!r}")
    midi = (octave + 1) * 12 + pc
    if not 0 <= midi <= 127:
        raise ValueError(f"Resulting MIDI number {midi} out of 0--127 range for {name!r}")
    return midi


def midi_to_note_name(midi: int) -> str:
    """Convert a MIDI note number to a human-readable name (e.g. 60 -> ``'C4'``).

    Raises
    ------
    ValueError
        If *midi* is outside 0--127.
    """
    if not 0 <= midi <= 127:
        raise ValueError(f"MIDI note must be 0--127, got {midi}")
    octave = (midi // 12) - 1
    pc = midi % 12
    return f"{_NOTE_NAMES[pc]}{octave}"


# ---------------------------------------------------------------------------
# Pattern <-> PrettyMIDI conversion
# ---------------------------------------------------------------------------

def _require_pretty_midi() -> None:
    if pretty_midi is None:
        raise ImportError(
            "pretty_midi is required for MIDI I/O. Install it with: pip install pretty_midi"
        )


def pattern_to_midi(
    pattern: Pattern,
    bpm: float = 120.0,
    instrument_program: int = 0,
) -> "pretty_midi.PrettyMIDI":
    """Convert an engine :type:`Pattern` to a :class:`pretty_midi.PrettyMIDI` object.

    Parameters
    ----------
    pattern:
        Sequence of :class:`Note` objects (times in beats).
    bpm:
        Tempo in beats per minute, used to translate beat positions to seconds.
    instrument_program:
        General MIDI program number for the instrument (0 = Acoustic Grand Piano).

    Returns
    -------
    pretty_midi.PrettyMIDI
        A PrettyMIDI object containing a single instrument track with the notes.
    """
    _require_pretty_midi()

    seconds_per_beat = 60.0 / bpm
    pm = pretty_midi.PrettyMIDI(initial_tempo=bpm)
    instrument = pretty_midi.Instrument(program=instrument_program)

    for note in pattern:
        start_sec = note.start * seconds_per_beat
        end_sec = note.end * seconds_per_beat
        midi_note = pretty_midi.Note(
            velocity=note.velocity,
            pitch=note.pitch,
            start=start_sec,
            end=end_sec,
        )
        instrument.notes.append(midi_note)

    pm.instruments.append(instrument)
    return pm


def midi_to_pattern(
    midi: "pretty_midi.PrettyMIDI",
    track: int = 0,
) -> list[Note]:
    """Convert a :class:`pretty_midi.PrettyMIDI` object back to a list of :class:`Note`.

    Parameters
    ----------
    midi:
        A PrettyMIDI object.
    track:
        Index of the instrument track to extract (default 0).

    Returns
    -------
    list[Note]
        Notes with times expressed in beats.
    """
    _require_pretty_midi()

    if not midi.instruments:
        return []
    if track >= len(midi.instruments):
        raise IndexError(
            f"Track {track} requested but MIDI object only has {len(midi.instruments)} track(s)"
        )

    # Determine tempo -- use the initial tempo stored in the tempo change list.
    tempo_times, tempi = midi.get_tempo_changes()
    bpm = float(tempi[0]) if len(tempi) > 0 else 120.0
    seconds_per_beat = 60.0 / bpm

    instrument = midi.instruments[track]
    notes: list[Note] = []

    for mn in instrument.notes:
        start_beats = mn.start / seconds_per_beat
        duration_beats = (mn.end - mn.start) / seconds_per_beat
        # Clamp values to valid ranges.
        velocity = max(0, min(127, mn.velocity))
        pitch = max(0, min(127, mn.pitch))
        if duration_beats <= 0:
            continue
        notes.append(
            Note(
                pitch=pitch,
                velocity=velocity,
                start=start_beats,
                duration=duration_beats,
            )
        )

    notes.sort(key=lambda n: (n.start, n.pitch))
    return notes


# ---------------------------------------------------------------------------
# File I/O convenience
# ---------------------------------------------------------------------------

def save_midi(
    pattern: Pattern,
    path: Union[str, Path],
    bpm: float = 120.0,
    instrument_program: int = 0,
) -> None:
    """Save a :type:`Pattern` to a MIDI file on disk.

    Parameters
    ----------
    pattern:
        The note pattern to save.
    path:
        Destination file path (e.g. ``'output.mid'``).
    bpm:
        Tempo in beats per minute.
    instrument_program:
        General MIDI program number.
    """
    _require_pretty_midi()

    pm = pattern_to_midi(pattern, bpm=bpm, instrument_program=instrument_program)
    pm.write(str(path))


def load_midi(
    path: Union[str, Path],
    track: int = 0,
) -> list[Note]:
    """Load a MIDI file from disk and return the specified track as a list of :class:`Note`.

    Parameters
    ----------
    path:
        Path to the ``.mid`` / ``.midi`` file.
    track:
        Instrument track index to extract.

    Returns
    -------
    list[Note]
        Notes with times in beats.
    """
    _require_pretty_midi()

    pm = pretty_midi.PrettyMIDI(str(path))
    return midi_to_pattern(pm, track=track)


# ---------------------------------------------------------------------------
# Quantisation
# ---------------------------------------------------------------------------

def quantize_pattern(pattern: Pattern, grid: float = 0.25) -> list[Note]:
    """Snap note start times and durations to the nearest grid position.

    Parameters
    ----------
    pattern:
        Input note pattern.
    grid:
        Grid resolution in beats (e.g. 0.25 = sixteenth notes at 4/4).

    Returns
    -------
    list[Note]
        A new pattern with quantised timing.
    """
    if grid <= 0:
        raise ValueError(f"grid must be positive, got {grid}")

    quantised: list[Note] = []
    for note in pattern:
        q_start = round(note.start / grid) * grid
        q_duration = max(grid, round(note.duration / grid) * grid)
        quantised.append(
            Note(
                pitch=note.pitch,
                velocity=note.velocity,
                start=q_start,
                duration=q_duration,
                channel=note.channel,
            )
        )

    quantised.sort(key=lambda n: (n.start, n.pitch))
    return quantised
