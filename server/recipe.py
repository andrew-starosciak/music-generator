"""Pydantic recipe models and generator dispatch for arrangement recipes."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from engine.composition import trap_patterns, melody_gen
from engine.composition.hihat_engine import HiHatEngine
from engine.core.types import Note


# --- Pydantic Models ---


class RecipeGlobal(BaseModel):
    bpm: float = 140.0
    sample_rate: int = 44100
    seed: int = 42
    root_note: int = 48
    scale_type: str = "natural_minor"


class RecipeTrack(BaseModel):
    id: str
    name: str
    type: str  # drums, bass, melody, pad
    patch: str = "drums"
    gain_db: float = 0.0
    pan: float = 0.0
    mute: bool = False
    solo: bool = False


class PatternAlgorithm(BaseModel):
    generator: str
    params: dict[str, Any] = Field(default_factory=dict)


class RecipeTransition(BaseModel):
    type: str = "cut"  # cut, crossfade, riser, impact
    duration_beats: float = 4.0


class RecipeSection(BaseModel):
    id: str
    name: str
    section_type: str = "drop"
    bars: int = 8
    intensity: float = 0.8
    tempo_mult: float = 1.0
    transition: RecipeTransition | None = None
    patterns: dict[str, PatternAlgorithm] = Field(default_factory=dict)


class Recipe(BaseModel):
    version: int = 1
    globals: RecipeGlobal = Field(default_factory=RecipeGlobal)
    tracks: list[RecipeTrack] = Field(default_factory=list)
    sections: list[RecipeSection] = Field(default_factory=list)


# --- Generator Dispatch ---


def _hihat_trap(bars: int, bpb: int, bpm: float, **kwargs: Any) -> list[Note]:
    swing = kwargs.get("swing", 0.15)
    engine = HiHatEngine(bars=bars, bpm=bpm, swing=swing)
    return engine.generate_trap_pattern().all_notes


def _hihat_dark_trap(bars: int, bpb: int, bpm: float, **kwargs: Any) -> list[Note]:
    swing = kwargs.get("swing", 0.15)
    engine = HiHatEngine(bars=bars, bpm=bpm, swing=swing)
    return engine.generate_dark_trap_pattern().all_notes


def _silence(**_: Any) -> list[Note]:
    return []


# --- Progressive / deep bass generators ---

def _four_on_floor(bars: int, bpb: int, **_: Any) -> list[Note]:
    """Classic four-on-the-floor kick."""
    return [
        Note(pitch=36, velocity=110, start=bar * bpb + beat, duration=0.5)
        for bar in range(bars) for beat in range(bpb)
    ]


def _hihat_8th(bars: int, bpb: int, **_: Any) -> list[Note]:
    """Sparse 8th-note hi-hats."""
    return [
        Note(pitch=42, velocity=70 if e % 2 == 0 else 55,
             start=bar * bpb + e * 0.5, duration=0.25)
        for bar in range(bars) for e in range(bpb * 2)
    ]


def _hihat_16th(bars: int, bpb: int, seed: int = 42, **_: Any) -> list[Note]:
    """Full 16th hi-hats with occasional open hats."""
    import numpy as _np
    rng = _np.random.RandomState(seed)
    notes = []
    for bar in range(bars):
        for step in range(bpb * 4):
            beat = bar * bpb + step / 4.0
            if step == 10 and bar % 2 == 1:
                notes.append(Note(pitch=46, velocity=85, start=beat, duration=0.5))
                continue
            vel = 75 if step % 4 == 0 else (55 if step % 2 == 0 else 40)
            if step % 4 != 0 and rng.random() > 0.7:
                continue
            notes.append(Note(pitch=42, velocity=vel, start=beat, duration=0.125))
    return notes


def _hihat_building(bars: int, bpb: int, seed: int = 42, **_: Any) -> list[Note]:
    """Hi-hats that get denser over time (8th -> 16th with ghosts)."""
    import numpy as _np
    rng = _np.random.RandomState(seed)
    notes = []
    for bar in range(bars):
        progress = bar / max(bars - 1, 1)
        div = 2 if progress < 0.5 else 4
        for step in range(bpb * div):
            beat = bar * bpb + step / div
            if div == 4 and step % 2 == 1:
                vel = 40 + int(30 * progress)
                if rng.random() > 0.6:
                    continue
            else:
                vel = 60 + int(30 * progress)
            notes.append(Note(pitch=42, velocity=vel, start=beat, duration=0.125))
    return notes


def _sub_bass_sustained(bars: int, bpb: int, root: int = 29, **_: Any) -> list[Note]:
    """Sustained sub bass on root, one note per bar."""
    return [
        Note(pitch=root, velocity=120, start=bar * bpb, duration=float(bpb))
        for bar in range(bars)
    ]


def _sub_bass_progression(bars: int, bpb: int, root: int = 29,
                          intervals: str = "0,3,5,0", **_: Any) -> list[Note]:
    """Sub bass chord progression. intervals: comma-separated semitones from root."""
    pitches = [root + int(i) for i in intervals.split(",")]
    notes = []
    reps = max(1, bars // len(pitches))
    for rep in range(reps):
        for ci, pitch in enumerate(pitches):
            bar_idx = rep * len(pitches) + ci
            if bar_idx >= bars:
                break
            notes.append(Note(pitch=pitch, velocity=120,
                              start=bar_idx * bpb, duration=float(bpb)))
    return notes


def _sub_bass_drop(bars: int, bpb: int, root: int = 29, **_: Any) -> list[Note]:
    """Deep sub drop pattern with glides and 8th-note pickups (4-bar loop)."""
    # Derive pitches from root in minor scale context
    p1 = root       # i
    p2 = root - 2   # bVII
    p3 = root - 4   # bVI (or -3 for vi)
    p4 = root - 5   # V below

    notes = []
    reps = max(1, bars // 4)
    for rep in range(reps):
        b = rep * 4 * bpb
        # Bar 1: root sustained + 8th pickup
        notes.append(Note(pitch=p1, velocity=127, start=b, duration=3.5))
        notes.append(Note(pitch=p1, velocity=100, start=b + 3.5, duration=0.5))
        # Bar 2: step down
        notes.append(Note(pitch=p2, velocity=120, start=b + 4, duration=2.0))
        notes.append(Note(pitch=p3, velocity=115, start=b + 6, duration=2.0))
        # Bar 3: lowest — max sub weight
        notes.append(Note(pitch=p4, velocity=127, start=b + 8, duration=3.0))
        notes.append(Note(pitch=p4, velocity=100, start=b + 11, duration=0.5))
        notes.append(Note(pitch=p2, velocity=105, start=b + 11.5, duration=0.5))
        # Bar 4: walk back up
        notes.append(Note(pitch=p1, velocity=120, start=b + 12, duration=2.0))
        notes.append(Note(pitch=p2, velocity=110, start=b + 14, duration=1.0))
        notes.append(Note(pitch=p1, velocity=115, start=b + 15, duration=1.0))
    return notes


def _pad_progression(bars: int, bpb: int, root: int = 53, **_: Any) -> list[Note]:
    """Minor chord progression: i -> bVI -> bIII -> bVII (4-bar loop).

    root = lowest note of chord i (e.g. 53 = F3 for F minor).
    """
    # Build triads relative to root
    chords = [
        [root, root + 3, root + 7],          # i minor
        [root - 4, root, root + 3],           # bVI major
        [root + 3, root + 7, root + 10],      # bIII major
        [root - 2, root + 2, root + 5],       # bVII major
    ]
    notes = []
    reps = max(1, bars // 4)
    for rep in range(reps):
        for ci, chord in enumerate(chords):
            bar_idx = rep * 4 + ci
            if bar_idx >= bars:
                break
            beat = bar_idx * bpb
            for pitch in chord:
                notes.append(Note(pitch=pitch, velocity=80, start=beat, duration=float(bpb)))
    return notes


def _minimal_melody(bars: int, bpb: int, root: int = 65, seed: int = 42, **_: Any) -> list[Note]:
    """Minimal hypnotic melody — sparse descending motif (4-bar loop)."""
    # Descending minor: root, root-2, root-4, root-5
    motif = [
        (root, 0.0, 1.5),
        (root - 2, 4.0, 1.5),
        (root - 4, 10.0, 2.0),
        (root - 5, 14.0, 2.0),
    ]
    notes = []
    reps = max(1, bars // 4)
    for rep in range(reps):
        base = rep * 4 * bpb
        for pitch, start, dur in motif:
            notes.append(Note(pitch=pitch, velocity=70, start=base + start, duration=dur))
    return notes


GENERATORS: dict[str, Any] = {
    # Trap
    "trap_kick": trap_patterns.trap_kick,
    "trap_snare": trap_patterns.trap_snare,
    "trap_808_pattern": trap_patterns.trap_808_pattern,
    "trap_percs": trap_patterns.trap_percs,
    "hihat_trap": _hihat_trap,
    "hihat_dark_trap": _hihat_dark_trap,
    "dark_trap_melody": melody_gen.dark_trap_melody,
    "saint_jhn_melody": melody_gen.saint_jhn_melody,
    "dark_chords": melody_gen.dark_chords,
    "dark_arp": melody_gen.dark_arp,
    # Progressive / deep
    "four_on_floor": _four_on_floor,
    "hihat_8th": _hihat_8th,
    "hihat_16th": _hihat_16th,
    "hihat_building": _hihat_building,
    "sub_bass_sustained": _sub_bass_sustained,
    "sub_bass_progression": _sub_bass_progression,
    "sub_bass_drop": _sub_bass_drop,
    "pad_progression": _pad_progression,
    "minimal_melody": _minimal_melody,
    # Utility
    "silence": _silence,
}

# Generators that accept bpb (beats per bar)
_BPB_GENERATORS = {
    "trap_kick", "trap_snare", "trap_808_pattern", "trap_percs",
    "hihat_trap", "hihat_dark_trap",
    "four_on_floor", "hihat_8th", "hihat_16th", "hihat_building",
    "sub_bass_sustained", "sub_bass_progression", "sub_bass_drop",
    "pad_progression", "minimal_melody",
}
# Generators that accept bpm as a keyword argument
_BPM_GENERATORS = {"hihat_trap", "hihat_dark_trap", "dark_trap_melody", "saint_jhn_melody", "dark_chords", "dark_arp"}


def generate_pattern(
    algo: PatternAlgorithm,
    bars: int,
    bpm: float,
    bpb: int = 4,
) -> list[Note]:
    """Dispatch to the right generator, injecting bars/bpb/bpm from section context."""
    name = algo.generator
    if name not in GENERATORS:
        raise ValueError(f"Unknown generator: {name}")

    if name == "silence":
        return []

    fn = GENERATORS[name]
    params = dict(algo.params)
    params["bars"] = bars

    if name in _BPB_GENERATORS:
        params["bpb"] = bpb

    if name in _BPM_GENERATORS:
        params["bpm"] = bpm

    return fn(**params)
