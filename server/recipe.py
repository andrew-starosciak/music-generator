"""Pydantic recipe models and generator dispatch for arrangement recipes."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from engine.composition import trap_patterns, melody_gen
from engine.composition.hihat_engine import HiHatEngine
from engine.composition.theory import chord_progression as _theory_progression
from engine.core.types import Note


# --- Pydantic Models ---


class RecipeGlobal(BaseModel):
    bpm: float = 140.0
    sample_rate: int = 44100
    seed: int = 42
    root_note: int = 48
    scale_type: str = "natural_minor"
    drum_kit: str | None = None  # Optional path to sample kit directory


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


# --- Shared Chord Progression System ---

PROGRESSIONS: dict[str, list[str]] = {
    "i-bVI-bIII-bVII": ["i", "VI", "III", "VII"],       # Classic Deadmau5
    "i-bVII-bVI-bVII": ["i", "VII", "VI", "VII"],        # Moody
    "i-iv-bVI-bVII":   ["i", "iv", "VI", "VII"],         # Emotional
    "i-bIII-bVII-iv":  ["i", "III", "VII", "iv"],        # Strobe-ish
}


def _build_chords(root: int, progression: str = "i-bVI-bIII-bVII",
                  scale_type: str = "minor") -> list[list[int]]:
    """Build chords from a named progression using the theory system."""
    numerals = PROGRESSIONS.get(progression, PROGRESSIONS["i-bVI-bIII-bVII"])
    return _theory_progression(root, numerals, scale_type)


def _voice_lead(chords: list[list[int]]) -> list[list[int]]:
    """Apply close voicing: invert notes so successive chords stay near each other."""
    if not chords:
        return chords
    result = [list(chords[0])]
    for i in range(1, len(chords)):
        prev_center = sum(result[-1]) / len(result[-1])
        voiced = []
        for note in chords[i]:
            # Find the octave placement closest to the previous chord center
            best = note
            best_dist = abs(note - prev_center)
            for shift in (-12, 12):
                candidate = note + shift
                if 0 <= candidate <= 127 and abs(candidate - prev_center) < best_dist:
                    best = candidate
                    best_dist = abs(candidate - prev_center)
            voiced.append(best)
        result.append(sorted(voiced))
    return result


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


def _pad_progression(bars: int, bpb: int, root: int = 53,
                     progression: str = "i-bVI-bIII-bVII", **_: Any) -> list[Note]:
    """Chord progression pad (4-bar loop). Uses shared chord system.

    root = lowest note of chord i (e.g. 53 = F3 for F minor).
    """
    chords = _voice_lead(_build_chords(root, progression))
    n_chords = len(chords)
    notes = []
    reps = max(1, bars // n_chords)
    for rep in range(reps):
        for ci, chord in enumerate(chords):
            bar_idx = rep * n_chords + ci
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


def _clap_2_4(bars: int, bpb: int, **_: Any) -> list[Note]:
    """Hand clap on beats 2 and 4 — classic house/progressive."""
    return [
        Note(pitch=39, velocity=95 + (beat % 2) * 10,
             start=bar * bpb + beat, duration=0.25)
        for bar in range(bars) for beat in (1, 3)
    ]


def _ride_8th(bars: int, bpb: int, seed: int = 42, **_: Any) -> list[Note]:
    """Ride cymbal on 8th notes with velocity groove and occasional bells."""
    import numpy as _np
    rng = _np.random.RandomState(seed)
    notes = []
    for bar in range(bars):
        for step in range(bpb * 2):
            beat = bar * bpb + step * 0.5
            # Accent downbeats, ghost offbeats
            if step % 2 == 0:
                vel = 80 + rng.randint(0, 15)
            else:
                vel = 55 + rng.randint(0, 10)
            # Occasional ride bell for variation (pitch 53)
            if step == 0 and bar % 4 == 0:
                notes.append(Note(pitch=53, velocity=90, start=beat, duration=0.5))
            else:
                notes.append(Note(pitch=51, velocity=vel, start=beat, duration=0.25))
    return notes


def _pluck_arp(bars: int, bpb: int, root: int = 53, seed: int = 42,
               progression: str = "i-bVI-bIII-bVII", **_: Any) -> list[Note]:
    """16th-note pluck arpeggio cycling through chord tones of the progression.

    Uses shared chord system with octave doublings for 4-note arp cycling.
    """
    import numpy as _np
    rng = _np.random.RandomState(seed)
    base_chords = _voice_lead(_build_chords(root, progression))
    # Add octave doubling of root for 4-note arp voicing
    chords = []
    for ch in base_chords:
        voiced = list(ch)
        if len(voiced) < 4:
            voiced.append(voiced[0] + 12)
        chords.append(voiced)
    n_chords = len(chords)
    notes = []
    reps = max(1, bars // n_chords)
    for rep in range(reps):
        for ci, chord in enumerate(chords):
            bar_idx = rep * n_chords + ci
            if bar_idx >= bars:
                break
            for step in range(bpb * 4):  # 16th notes
                beat = bar_idx * bpb + step / 4.0
                pitch = chord[step % len(chord)]
                # Velocity groove: accent on beat, softer on offbeats
                if step % 4 == 0:
                    vel = 85 + rng.randint(0, 10)
                elif step % 2 == 0:
                    vel = 65 + rng.randint(0, 10)
                else:
                    vel = 45 + rng.randint(0, 15)
                    # Skip some ghost notes for breathing room
                    if rng.random() > 0.65:
                        continue
                notes.append(Note(pitch=pitch, velocity=vel, start=beat, duration=0.2))
    return notes


def _noise_riser(bars: int, bpb: int, **_: Any) -> list[Note]:
    """Single note spanning the section — renderer produces filtered noise sweep."""
    return [Note(pitch=0, velocity=100, start=0, duration=float(bars * bpb))]


def _chord_stab(bars: int, bpb: int, root: int = 53, seed: int = 42,
                style: str = "offbeat",
                progression: str = "i-bVI-bIII-bVII", **_: Any) -> list[Note]:
    """Rhythmic chord stab patterns — syncopated chord hits for supersaw stabs.

    Styles:
      - offbeat: hits on the 'and' of each beat (classic house)
      - syncopated: irregular rhythmic pattern with accents
      - pumping: every beat with alternating velocity (four-on-floor energy)
    """
    import numpy as _np
    rng = _np.random.RandomState(seed)

    chords = _voice_lead(_build_chords(root, progression))
    n_chords = len(chords)

    notes: list[Note] = []
    reps = max(1, bars // n_chords)

    for rep in range(reps):
        for ci, chord in enumerate(chords):
            bar_idx = rep * n_chords + ci
            if bar_idx >= bars:
                break
            base = bar_idx * bpb

            if style == "offbeat":
                hits = [(0.5, 90), (1.5, 75), (2.5, 90), (3.5, 75)]
            elif style == "syncopated":
                hits = [(0.0, 100), (1.5, 80), (2.0, 70), (3.0, 90), (3.5, 75)]
            else:  # pumping
                hits = [(0.0, 100), (1.0, 75), (2.0, 95), (3.0, 75)]

            for offset, vel in hits:
                vel += rng.randint(-5, 6)
                for pitch in chord:
                    notes.append(Note(
                        pitch=pitch, velocity=min(127, max(40, vel)),
                        start=base + offset, duration=0.3,
                    ))

    return notes


def _evolving_melody(bars: int, bpb: int, root: int = 65, seed: int = 42, **_: Any) -> list[Note]:
    """Melody that subtly evolves each 4-bar repeat — Deadmau5-style hypnotic variation."""
    import numpy as _np
    rng = _np.random.RandomState(seed)
    # Base descending minor motif (same as minimal_melody)
    base_motif = [
        (root, 0.0, 1.5),
        (root - 2, 4.0, 1.5),
        (root - 4, 10.0, 2.0),
        (root - 5, 14.0, 2.0),
    ]
    notes = []
    reps = max(1, bars // 4)
    for rep in range(reps):
        base = rep * 4 * bpb
        for pitch, start, dur in base_motif:
            # Subtle pitch variation: occasionally shift by -2, -1, 0, +1, +2
            p = pitch + rng.choice([-2, -1, 0, 0, 0, 0, 1, 2])
            # Slight timing humanization
            t = start + rng.uniform(-0.08, 0.08)
            d = dur + rng.uniform(-0.15, 0.15)
            vel = 70 + rng.randint(-5, 10)
            notes.append(Note(pitch=p, velocity=vel, start=base + max(0, t), duration=max(0.5, d)))
        # Add occasional passing tones in later reps
        if rep > 0 and rng.random() > 0.5:
            extra_beat = base + rng.choice([2.0, 6.0, 8.0, 12.0])
            extra_pitch = root + rng.choice([-7, -5, -3, 0, 2, 3])
            notes.append(Note(pitch=extra_pitch, velocity=55, start=extra_beat, duration=1.0))
    return notes


def _prog_lead(bars: int, bpb: int, root: int = 53, seed: int = 42,
               progression: str = "i-bVI-bIII-bVII", **_: Any) -> list[Note]:
    """Melody from chord tones — root on beat 1, passing tone beat 2, top on beat 3."""
    import numpy as _np
    rng = _np.random.RandomState(seed)
    chords = _build_chords(root + 12, progression)  # octave above pad root
    n_chords = len(chords)
    notes = []
    reps = max(1, bars // n_chords)
    for rep in range(reps):
        for ci, ch in enumerate(chords):
            bar_idx = rep * n_chords + ci
            if bar_idx >= bars:
                break
            beat = bar_idx * bpb
            # Beat 1: chord root
            notes.append(Note(pitch=ch[0], velocity=85, start=beat, duration=1.5))
            # Beat 2: passing tone snapped to minor scale
            mid = (ch[0] + ch[1]) // 2 if len(ch) > 1 else ch[0] + 2
            minor_iv = [0, 2, 3, 5, 7, 8, 10]
            passing = min(range(mid - 1, mid + 2),
                          key=lambda p: (0 if (p - root) % 12 in minor_iv else 1, abs(p - mid)))
            notes.append(Note(pitch=passing, velocity=65, start=beat + 2.0, duration=1.0))
            # Beat 3: top chord tone
            top = ch[-1]
            notes.append(Note(pitch=top, velocity=75, start=beat + 3.0, duration=1.0))
            # Subtle variation: occasional extra note
            if rng.random() > 0.5:
                extra = ch[rng.randint(0, len(ch))]
                notes.append(Note(pitch=extra, velocity=55, start=beat + 1.0, duration=0.5))
    return notes


def _octave_bass(bars: int, bpb: int, root: int = 29,
                 progression: str = "i-bVI-bIII-bVII", **_: Any) -> list[Note]:
    """Root + octave bass pattern following chord roots."""
    chords = _build_chords(root, progression)
    n_chords = len(chords)
    notes = []
    reps = max(1, bars // n_chords)
    for rep in range(reps):
        for ci, ch in enumerate(chords):
            bar_idx = rep * n_chords + ci
            if bar_idx >= bars:
                break
            beat = bar_idx * bpb
            bass_root = ch[0]
            # Beat 1: sustained root
            notes.append(Note(pitch=bass_root, velocity=120, start=beat, duration=2.5))
            # Beat 3: octave hit
            notes.append(Note(pitch=bass_root + 12, velocity=100, start=beat + 2.0, duration=1.0))
            # Beat 3.5: pickup note
            notes.append(Note(pitch=bass_root + 12, velocity=85, start=beat + 3.5, duration=0.5))
    return notes


def _sustained_lead(bars: int, bpb: int, root: int = 53,
                    progression: str = "i-bVI-bIII-bVII", **_: Any) -> list[Note]:
    """Holds the top note of each chord for the full bar — designed for filter sweeps."""
    chords = _voice_lead(_build_chords(root, progression))
    n_chords = len(chords)
    notes = []
    reps = max(1, bars // n_chords)
    for rep in range(reps):
        for ci, ch in enumerate(chords):
            bar_idx = rep * n_chords + ci
            if bar_idx >= bars:
                break
            beat = bar_idx * bpb
            notes.append(Note(pitch=ch[-1], velocity=80, start=beat, duration=float(bpb)))
    return notes


def _dnb_kick(bars: int, bpb: int, style: str = "two_step", **_: Any) -> list[Note]:
    """DnB kick patterns at 170+ BPM."""
    patterns: dict[str, list[tuple[float, int]]] = {
        "two_step": [(0.0, 120), (2.5, 105)],          # Classic Amen two-step
        "neurofunk": [(0.0, 120), (1.75, 105), (2.5, 105), (3.5, 85)],
        "minimal": [(0.0, 120)],                         # Breakdown
    }
    hits = patterns.get(style, patterns["two_step"])
    return [
        Note(pitch=36, velocity=vel, start=bar * bpb + beat, duration=0.25)
        for bar in range(bars) for beat, vel in hits
    ]


def _dnb_snare(bars: int, bpb: int, seed: int = 42, fill_bars: int = 4,
               **_: Any) -> list[Note]:
    """DnB snare: backbeat + ghost notes + fills."""
    import numpy as _np
    rng = _np.random.RandomState(seed)
    notes: list[Note] = []
    for bar in range(bars):
        # Main backbeat on 2 and 4
        for beat in (1, 3):
            notes.append(Note(pitch=38, velocity=120 + rng.randint(0, 8),
                              start=bar * bpb + beat, duration=0.25))
        # Ghost notes on 16th grid
        for step in range(bpb * 4):
            beat_pos = step / 4.0
            # Skip positions near main snare hits
            if abs(beat_pos - 1.0) < 0.125 or abs(beat_pos - 3.0) < 0.125:
                continue
            if rng.random() < 0.3:
                notes.append(Note(pitch=38, velocity=40 + rng.randint(0, 16),
                                  start=bar * bpb + beat_pos, duration=0.125))
        # Fill: 32nd-note roll into beat 4 every fill_bars
        if fill_bars > 0 and (bar + 1) % fill_bars == 0:
            for i in range(8):  # 8 x 32nd = 1 beat of roll
                t = bar * bpb + 3.0 + i / 8.0
                vel = 70 + int(50 * i / 7)  # crescendo 70→120
                notes.append(Note(pitch=38, velocity=min(127, vel),
                                  start=t, duration=0.0625))
    return notes


def _dnb_hihat(bars: int, bpb: int, bpm: float = 174, seed: int = 42,
               style: str = "straight", **_: Any) -> list[Note]:
    """Fast DnB hats using HiHatEngine with DnB settings."""
    if style == "broken":
        engine = HiHatEngine(bars=bars, bpm=bpm, swing=0.05)
        pattern = engine.generate_trap_pattern()
        # Thin out for a sparser jungle feel and add more open hats
        import numpy as _np
        rng = _np.random.RandomState(seed)
        notes: list[Note] = []
        for n in pattern.all_notes:
            if n.pitch == 42 and n.velocity < 60 and rng.random() > 0.5:
                continue  # Drop some quiet closed hats
            # Convert some closed hats to open on offbeats
            if n.pitch == 42 and rng.random() < 0.15:
                notes.append(Note(pitch=46, velocity=n.velocity,
                                  start=n.start, duration=0.5))
            else:
                notes.append(n)
        return notes
    # straight: 16th grid with open hats on "and" of 2 and 4
    import numpy as _np
    rng = _np.random.RandomState(seed)
    notes = []
    for bar in range(bars):
        for step in range(bpb * 4):
            beat_pos = step / 4.0
            t = bar * bpb + beat_pos
            # Open hat on "and" of 2 (beat 1.5) and "and" of 4 (beat 3.5)
            if step in (6, 14):  # 1.5*4=6, 3.5*4=14
                notes.append(Note(pitch=46, velocity=85, start=t, duration=0.5))
                continue
            # Velocity groove
            if step % 4 == 0:
                vel = 80 + rng.randint(0, 10)
            elif step % 2 == 0:
                vel = 60 + rng.randint(0, 10)
            else:
                vel = 45 + rng.randint(0, 10)
            notes.append(Note(pitch=42, velocity=vel, start=t, duration=0.125))
        # Roll at phrase ends (last bar of every 4)
        if (bar + 1) % 4 == 0:
            for i in range(4):
                t = bar * bpb + 3.75 + i / 16.0
                notes.append(Note(pitch=42, velocity=90 + i * 5,
                                  start=t, duration=0.0625))
    return notes


def _call_response(bars: int, bpb: int, root: int = 53, seed: int = 42,
                   progression: str = "i-bVI-bIII-bVII", **_: Any) -> list[Note]:
    """Question/answer melody: even bars ascend (call), odd bars descend (response)."""
    import numpy as _np
    rng = _np.random.RandomState(seed)
    chords = _build_chords(root + 12, progression)
    n_chords = len(chords)
    notes = []
    reps = max(1, bars // n_chords)
    for rep in range(reps):
        for ci, ch in enumerate(chords):
            bar_idx = rep * n_chords + ci
            if bar_idx >= bars:
                break
            beat = bar_idx * bpb
            tones = sorted(ch)
            if bar_idx % 2 == 0:
                # Call: ascending phrase
                for i, tone in enumerate(tones[:3]):
                    t = beat + i * 1.0 + rng.uniform(-0.05, 0.05)
                    notes.append(Note(pitch=tone, velocity=75 + rng.randint(0, 10),
                                      start=max(beat, t), duration=0.8))
            else:
                # Response: descending phrase resolving down
                for i, tone in enumerate(reversed(tones[:3])):
                    t = beat + i * 1.0 + rng.uniform(-0.05, 0.05)
                    notes.append(Note(pitch=tone, velocity=70 + rng.randint(0, 10),
                                      start=max(beat, t), duration=0.8))
                # Resolve to root
                notes.append(Note(pitch=tones[0], velocity=80, start=beat + 3.0, duration=1.0))
    return notes


# --- Ambient jungle / intelligent DnB generators ---


def _drum_glitch(bars: int, bpb: int, seed: int = 42,
                 count: int = 2, **_: Any) -> list[Note]:
    """128th-note snare drill bursts — a few short glitch rolls per section.

    Places *count* rapid-fire 128th-note rolls (6-10 hits each) at random
    points across the section.  Snare pitch 38.
    """
    import numpy as _np
    rng = _np.random.RandomState(seed)
    total_beats = bars * bpb
    notes: list[Note] = []
    step_dur = 1.0 / 8.0  # 128th note at 4/4 = 1/32 of a beat = 0.03125... use 1/8 beat
    # Actually 128th = 1/32 of a beat. At 178 BPM that's ~10.5ms per hit.
    step_dur = 1.0 / 32.0  # true 128th note

    for _ in range(count):
        # Pick a random bar and beat position for the glitch
        bar = rng.randint(0, bars)
        beat_offset = rng.choice([1.0, 2.0, 3.0, 3.5])  # avoid beat 0
        start = bar * bpb + beat_offset
        n_hits = 6 + rng.randint(0, 5)  # 6-10 hits
        for i in range(n_hits):
            t = start + i * step_dur
            if t >= total_beats:
                break
            # Crescendo into the roll
            vel = 70 + int(50 * i / max(n_hits - 1, 1))
            notes.append(Note(pitch=38, velocity=min(127, vel),
                              start=max(0.0, t), duration=step_dur))
    return notes


def _jungle_kick(bars: int, bpb: int, seed: int = 42,
                 density: str = "sparse", **_: Any) -> list[Note]:
    """Sparse offbeat kick — hits on the 'and' positions, not downbeats."""
    import numpy as _np
    rng = _np.random.RandomState(seed)
    notes: list[Note] = []
    total_beats = bars * bpb
    for bar in range(bars):
        base = bar * bpb
        if density == "sparse":
            # ~1 hit/bar: primary on beat 2.5, occasional 0.5
            jitter = rng.uniform(-0.03, 0.03)
            t = max(0.0, min(base + 2.5 + jitter, total_beats - 0.01))
            notes.append(Note(pitch=36, velocity=100 + rng.randint(0, 21),
                              start=t, duration=0.25))
            if rng.random() < 0.25:
                jitter2 = rng.uniform(-0.03, 0.03)
                t2 = max(0.0, min(base + 0.5 + jitter2, total_beats - 0.01))
                notes.append(Note(pitch=36, velocity=95 + rng.randint(0, 16),
                                  start=t2, duration=0.25))
        else:  # normal
            # ~2 hits/bar: beat 0.5 and 2.5
            for offset in (0.5, 2.5):
                jitter = rng.uniform(-0.03, 0.03)
                vel = 100 + rng.randint(0, 21)
                t = max(0.0, min(base + offset + jitter, total_beats - 0.01))
                notes.append(Note(pitch=36, velocity=vel,
                                  start=t, duration=0.25))
    return notes


def _jungle_snare(bars: int, bpb: int, seed: int = 42,
                  density: str = "rolling", **_: Any) -> list[Note]:
    """Rolling amen-style snare — main hits on beats 1 and 3 (not backbeat 2/4)."""
    import numpy as _np
    rng = _np.random.RandomState(seed)
    notes: list[Note] = []
    total_beats = bars * bpb
    ghost_prob = 0.40 if density == "rolling" else 0.15
    for bar in range(bars):
        base = bar * bpb
        # Main hits on beats 1 (0.0) and 3 (2.0)
        for main_beat in (0.0, 2.0):
            jitter = rng.uniform(-0.04, 0.04)
            t = max(0.0, min(base + main_beat + jitter, total_beats - 0.01))
            notes.append(Note(pitch=38, velocity=110 + rng.randint(0, 18),
                              start=t, duration=0.25))
        # Accent hits on offbeats 2.5 and 3.5 (rolling feel)
        if density == "rolling":
            for accent in (2.5, 3.5):
                jitter = rng.uniform(-0.04, 0.04)
                t = max(0.0, min(base + accent + jitter, total_beats - 0.01))
                notes.append(Note(pitch=38, velocity=85 + rng.randint(0, 20),
                                  start=t, duration=0.2))
        # Ghost notes on 16th grid
        for step in range(bpb * 4):
            beat_pos = step / 4.0
            # Skip positions near main hits
            if any(abs(beat_pos - m) < 0.2 for m in (0.0, 2.0)):
                continue
            if density == "rolling" and any(abs(beat_pos - a) < 0.2 for a in (2.5, 3.5)):
                continue
            if rng.random() < ghost_prob:
                jitter = rng.uniform(-0.04, 0.04)
                t = max(0.0, min(base + beat_pos + jitter, total_beats - 0.01))
                notes.append(Note(pitch=38, velocity=35 + rng.randint(0, 21),
                                  start=t, duration=0.125))
    return notes


def _jungle_hat(bars: int, bpb: int, seed: int = 42,
                style: str = "rolling", **_: Any) -> list[Note]:
    """Dense rolling hats — 16th grid with ghost hits and open hats on 2/4."""
    import numpy as _np
    rng = _np.random.RandomState(seed)
    notes: list[Note] = []
    total_beats = bars * bpb
    for bar in range(bars):
        base = bar * bpb
        if style == "rolling":
            # Dense 16th grid
            for step in range(bpb * 4):
                beat_pos = step / 4.0
                jitter = rng.uniform(-0.02, 0.02)
                t = max(0.0, min(base + beat_pos + jitter, total_beats - 0.01))
                # Open hat on beats 2 and 4
                if step in (4, 12):  # beat 1.0 and 3.0 -> actually 2 and 4 are steps 4,12 in 0-indexed
                    notes.append(Note(pitch=46, velocity=70 + rng.randint(0, 16),
                                      start=t, duration=0.5))
                    continue
                # Velocity groove: strong on offbeats for jungle feel
                if step % 4 == 2:  # offbeat 8th
                    vel = 70 + rng.randint(0, 21)
                elif step % 4 == 0:  # downbeat
                    vel = 60 + rng.randint(0, 16)
                else:  # ghost 16ths
                    vel = 30 + rng.randint(0, 21)
                notes.append(Note(pitch=42, velocity=vel,
                                  start=t, duration=0.125))
            # ~30% additional ghost hits between grid positions
            for step in range(bpb * 4):
                if rng.random() < 0.30:
                    beat_pos = step / 4.0 + 1.0 / 8.0  # halfway between 16ths
                    jitter = rng.uniform(-0.02, 0.02)
                    t = max(0.0, min(base + beat_pos + jitter, total_beats - 0.01))
                    notes.append(Note(pitch=42, velocity=30 + rng.randint(0, 16),
                                      start=t, duration=0.0625))
        else:  # sparse
            # 8th-note base with occasional 16th fills
            for step in range(bpb * 2):
                beat_pos = step * 0.5
                jitter = rng.uniform(-0.02, 0.02)
                t = max(0.0, min(base + beat_pos + jitter, total_beats - 0.01))
                # Open hat on beats 2 and 4
                if step in (2, 6):
                    notes.append(Note(pitch=46, velocity=65 + rng.randint(0, 16),
                                      start=t, duration=0.5))
                    continue
                vel = 55 + rng.randint(0, 21) if step % 2 == 0 else 40 + rng.randint(0, 16)
                notes.append(Note(pitch=42, velocity=vel,
                                  start=t, duration=0.25))
            # Occasional 16th fills (every 4th bar)
            if bar % 4 == 3:
                for i in range(4):
                    t_fill = base + 3.0 + i * 0.25
                    t_fill = max(0.0, min(t_fill + rng.uniform(-0.02, 0.02),
                                          total_beats - 0.01))
                    notes.append(Note(pitch=42, velocity=50 + i * 10,
                                      start=t_fill, duration=0.125))
    return notes


def _dubstep_chop(bars: int, bpb: int, root: int = 31, seed: int = 42,
                  progression: str = "i-bVI-bIII-bVII",
                  intensity: str = "hard", **_: Any) -> list[Note]:
    """Aggressive staccato dubstep bass — short choppy hits for wobble/screech.

    Rhythmic patterns designed for wobble and screech patches.
      - hard: dense 8th/16th syncopated chops, max aggression
      - half: halftime feel, heavy on the 3 with 16th stabs around it
    """
    import numpy as _np
    rng = _np.random.RandomState(seed)
    chords = _build_chords(root, progression)
    n_chords = len(chords)
    total_beats = bars * bpb
    notes: list[Note] = []

    # Hard: syncopated 16th chops — ||: x..x .x.x x.x. .xx. :||
    hard_pattern = [
        (0.0, 127, 0.25),    # beat 1 — hard hit
        (0.75, 110, 0.20),   # "e" of 1 — pickup
        (1.25, 115, 0.20),   # "a" of 1
        (1.75, 120, 0.25),   # "a" of 2
        (2.0, 127, 0.30),    # beat 3 — accent
        (2.5, 115, 0.20),    # "and" of 3
        (3.0, 110, 0.15),    # beat 4
        (3.25, 120, 0.25),   # "e" of 4
        (3.75, 105, 0.15),   # "a" of 4 — pickup into next bar
    ]
    # Half: halftime heavy — fewer hits, longer, meaner
    half_pattern = [
        (0.0, 127, 0.5),     # beat 1 — heavy
        (1.5, 110, 0.25),    # pickup
        (2.0, 127, 0.75),    # beat 3 — BIG accent, longer
        (3.0, 105, 0.20),    # beat 4 ghost
        (3.5, 115, 0.25),    # pickup
    ]
    pattern = hard_pattern if intensity == "hard" else half_pattern

    reps = max(1, bars // n_chords)
    for rep in range(reps):
        for ci, ch in enumerate(chords):
            bar_idx = rep * n_chords + ci
            if bar_idx >= bars:
                break
            base = bar_idx * bpb
            bass_root = ch[0]
            for offset, vel, dur in pattern:
                # Occasional octave jump for aggression
                pitch = bass_root
                if rng.random() < 0.2:
                    pitch += 12
                vel_jitter = vel + rng.randint(-5, 6)
                t = max(0.0, min(base + offset, total_beats - 0.01))
                notes.append(Note(pitch=pitch,
                                  velocity=min(127, max(80, vel_jitter)),
                                  start=t, duration=dur))
    return notes


def _jungle_bass(bars: int, bpb: int, root: int = 31, seed: int = 42,
                 progression: str = "i-bVI-bIII-bVII",
                 style: str = "driving", **_: Any) -> list[Note]:
    """Chord-following bass for jungle/DnB — syncopated offbeat hits.

    Follows chord roots with rhythmic movement that locks with the
    offbeat jungle kick.  Two styles:
      - driving: 2-3 hits/bar, syncopated with pickup notes
      - sustained: long notes per chord change, minimal movement
    """
    import numpy as _np
    rng = _np.random.RandomState(seed)
    chords = _build_chords(root, progression)
    n_chords = len(chords)
    total_beats = bars * bpb
    notes: list[Note] = []
    reps = max(1, bars // n_chords)
    for rep in range(reps):
        for ci, ch in enumerate(chords):
            bar_idx = rep * n_chords + ci
            if bar_idx >= bars:
                break
            base = bar_idx * bpb
            bass_root = ch[0]
            if style == "driving":
                # Beat 0: sustained root (anchors the chord change)
                notes.append(Note(pitch=bass_root, velocity=120,
                                  start=base, duration=2.0))
                # Beat 2.5: offbeat hit (locks with jungle kick)
                jitter = rng.uniform(-0.03, 0.03)
                t = max(0.0, min(base + 2.5 + jitter, total_beats - 0.01))
                notes.append(Note(pitch=bass_root, velocity=105 + rng.randint(0, 11),
                                  start=t, duration=1.0))
                # Occasional pickup note into next bar (~40% of bars)
                if rng.random() < 0.4:
                    # 5th above or octave for melodic interest
                    pickup_pitch = bass_root + rng.choice([0, 5, 7, 12])
                    jitter2 = rng.uniform(-0.03, 0.03)
                    t2 = max(0.0, min(base + 3.5 + jitter2, total_beats - 0.01))
                    notes.append(Note(pitch=pickup_pitch, velocity=85 + rng.randint(0, 16),
                                      start=t2, duration=0.5))
            else:  # sustained
                # One long note per chord, full bar
                notes.append(Note(pitch=bass_root, velocity=115,
                                  start=base, duration=float(bpb)))
    return notes


def _ambient_arp_riff(bars: int, bpb: int, root: int, seed: int,
                      progression: str) -> list[Note]:
    """Aphex Twin-style composed motif — hand-sequenced, classically voiced.

    Composes a short melodic cell from the first chord, then repeats it across
    the progression adapting pitches to each chord (preserving contour).
    Develops subtly per 4-bar cycle: passing tones, swing, octave lifts, rests.
    """
    import numpy as _np
    rng = _np.random.RandomState(seed)
    chords = _voice_lead(_build_chords(root, progression))
    n_chords = len(chords)
    total_beats = bars * bpb
    notes: list[Note] = []

    # --- Step 1: Build pitch pool from first chord (chord tones + octave) ---
    c0 = chords[0]
    pool = sorted(set(c0 + [p + 12 for p in c0 if p + 12 <= 108]))

    # --- Step 2: Compose a 1-bar motif (5-6 notes, 4 beats) ---
    n_notes = 5 + rng.randint(0, 2)

    # Rhythmic cell: hand-picked from 8th-note grid, syncopated feel
    all_8ths = [i * 0.5 for i in range(8)]  # 0.0 .. 3.5
    positions = sorted(rng.choice(all_8ths, size=n_notes, replace=False).tolist())
    # Always anchor beat 1 (classical phrasing)
    if 0.0 not in positions:
        positions[0] = 0.0
        positions.sort()

    # Pitches: classical contour — mostly stepwise, one deliberate leap
    # Start on root (or nearest pool note to root)
    root_candidates = [p for p in pool if p % 12 == root % 12]
    start_p = rng.choice(root_candidates) if root_candidates else pool[len(pool) // 2]
    motif_p = [start_p]
    leap_placed = False
    for i in range(1, n_notes):
        last = motif_p[-1]
        # Place one leap around the midpoint for phrase arc
        if not leap_placed and i == n_notes // 2:
            leaps = [p for p in pool if abs(p - last) >= 5]
            if leaps:
                # Prefer upward leap for phrase peak
                up = [p for p in leaps if p > last]
                motif_p.append(rng.choice(up) if up else rng.choice(leaps))
                leap_placed = True
                continue
        # Stepwise: nearest different pool note
        steps = sorted([p for p in pool if p != last], key=lambda p: abs(p - last))
        if len(steps) >= 2:
            # Slight preference for descending after peak
            if leap_placed and steps[0] < last:
                motif_p.append(steps[0])
            else:
                motif_p.append(steps[rng.randint(0, min(2, len(steps)))])
        elif steps:
            motif_p.append(steps[0])
        else:
            motif_p.append(last)

    # Durations: legato — each note rings until the next, with overlap for bell
    motif_d = []
    for i, pos in enumerate(positions):
        nxt = positions[i + 1] if i + 1 < n_notes else bpb
        gap = nxt - pos
        motif_d.append(gap + 0.4 + rng.random() * 0.4)  # slight ring-over

    # Velocities: accent on phrase start + peak, softer elsewhere
    motif_v = []
    peak_idx = motif_p.index(max(motif_p))
    for i in range(n_notes):
        if i == 0:
            motif_v.append(70 + rng.randint(0, 8))      # phrase start
        elif i == peak_idx:
            motif_v.append(68 + rng.randint(0, 10))     # melodic peak
        elif i == n_notes - 1:
            motif_v.append(52 + rng.randint(0, 8))      # phrase tail
        else:
            motif_v.append(56 + rng.randint(0, 12))     # interior

    # --- Step 3: Adapt motif to each chord, repeat with development ---
    def _nearest(pitch: int, chord_pool: list[int]) -> int:
        return min(chord_pool, key=lambda c: abs(c - pitch))

    cycles = max(1, bars // n_chords)
    for cyc in range(cycles):
        for ci, chord in enumerate(chords):
            bar_idx = cyc * n_chords + ci
            if bar_idx >= bars:
                break
            base = bar_idx * bpb
            cp = sorted(set(chord + [p + 12 for p in chord if p + 12 <= 108]
                            + [p - 12 for p in chord if p - 12 >= 0]))

            for i in range(n_notes):
                pitch = _nearest(motif_p[i], cp)
                t = base + positions[i]
                dur = motif_d[i]
                vel = motif_v[i]

                # Humanize
                jitter = rng.uniform(-0.012, 0.012)
                t = max(0.0, min(t + jitter, total_beats - 0.01))
                notes.append(Note(pitch=int(pitch), velocity=vel,
                                  start=t, duration=dur))
    return notes


def _ambient_arp(bars: int, bpb: int, root: int = 67, seed: int = 42,
                 progression: str = "i-bVI-bIII-bVII",
                 style: str = "riff", **_: Any) -> list[Note]:
    """Ethereal arpeggio over chord progression.

    Styles:
      - riff: composed motif with classical voice leading (clean, focused)
      - wide: dense (80%), long sustain (3-4 beats), higher velocity — full soundscape
      - flowing: dense (65%), long ringing notes (2-3 beats), wide intervals
      - sparse: thinner (40%), shorter notes (0.5-1.5 beats), more gaps
    """
    if style == "riff":
        return _ambient_arp_riff(bars, bpb, root, seed, progression)

    import numpy as _np
    rng = _np.random.RandomState(seed)
    chords = _voice_lead(_build_chords(root, progression))
    n_chords = len(chords)
    total_beats = bars * bpb
    notes: list[Note] = []

    _STYLE = {
        "wide":    (0.80, 3.0, 4.0, 65, 100),
        "flowing": (0.65, 2.0, 3.0, 50, 81),
        "sparse":  (0.40, 0.5, 1.5, 50, 81),
    }
    density, dur_lo, dur_hi, vel_lo, vel_hi = _STYLE.get(style, _STYLE["flowing"])

    reps = max(1, bars // n_chords)
    for rep in range(reps):
        for ci, chord in enumerate(chords):
            bar_idx = rep * n_chords + ci
            if bar_idx >= bars:
                break
            base = bar_idx * bpb
            pool = list(chord)
            for p in chord:
                if p + 12 <= 108:
                    pool.append(p + 12)
            pool = sorted(set(pool))
            prev_pitch = pool[0] if ci == 0 and rep == 0 else prev_pitch
            for step in range(bpb * 2):
                if rng.random() > density:
                    continue
                beat_pos = step * 0.5
                weights = [1.0 + abs(p - prev_pitch) / 12.0 for p in pool]
                total_w = sum(weights)
                probs = [w / total_w for w in weights]
                pitch = rng.choice(pool, p=probs)
                prev_pitch = pitch
                vel = vel_lo + rng.randint(0, vel_hi - vel_lo)
                dur = dur_lo + rng.random() * (dur_hi - dur_lo)
                jitter = rng.uniform(-0.03, 0.03)
                t = max(0.0, min(base + beat_pos + jitter, total_beats - 0.01))
                notes.append(Note(pitch=int(pitch), velocity=vel,
                                  start=t, duration=dur))
        if rep > 0:
            rng.seed(seed + rep * 7)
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
    # Deadmau5-style extended
    "clap_2_4": _clap_2_4,
    "ride_8th": _ride_8th,
    "pluck_arp": _pluck_arp,
    "chord_stab": _chord_stab,
    "noise_riser": _noise_riser,
    "evolving_melody": _evolving_melody,
    # Chord-aware generators
    "prog_lead": _prog_lead,
    "octave_bass": _octave_bass,
    "sustained_lead": _sustained_lead,
    "call_response": _call_response,
    # DnB
    "dnb_kick": _dnb_kick,
    "dnb_snare": _dnb_snare,
    "dnb_hihat": _dnb_hihat,
    # Ambient jungle
    "drum_glitch": _drum_glitch,
    "jungle_kick": _jungle_kick,
    "jungle_snare": _jungle_snare,
    "jungle_hat": _jungle_hat,
    "jungle_bass": _jungle_bass,
    "dubstep_chop": _dubstep_chop,
    "ambient_arp": _ambient_arp,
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
    "clap_2_4", "ride_8th", "pluck_arp", "chord_stab",
    "noise_riser", "evolving_melody",
    "prog_lead", "octave_bass", "sustained_lead", "call_response",
    "dnb_kick", "dnb_snare", "dnb_hihat",
    "drum_glitch", "jungle_kick", "jungle_snare", "jungle_hat", "jungle_bass",
    "dubstep_chop", "ambient_arp",
}
# Generators that accept bpm as a keyword argument
_BPM_GENERATORS = {"hihat_trap", "hihat_dark_trap", "dark_trap_melody", "saint_jhn_melody", "dark_chords", "dark_arp", "dnb_hihat"}
# Generators that accept seed as a keyword argument
_SEED_GENERATORS = {
    "hihat_16th", "hihat_building", "ride_8th",
    "pluck_arp", "chord_stab", "evolving_melody",
    "dark_trap_melody", "saint_jhn_melody", "dark_arp",
    "prog_lead", "call_response",
    "dnb_snare", "dnb_hihat",
    "drum_glitch", "jungle_kick", "jungle_snare", "jungle_hat", "jungle_bass",
    "dubstep_chop", "ambient_arp",
}


def generate_pattern(
    algo: PatternAlgorithm,
    bars: int,
    bpm: float,
    bpb: int = 4,
    global_seed: int | None = None,
) -> list[Note]:
    """Dispatch to the right generator, injecting bars/bpb/bpm from section context.

    If *global_seed* is provided, it is combined with any per-pattern seed so
    that changing the global seed produces different patterns while preserving
    per-pattern variation.
    """
    name = algo.generator
    if name not in GENERATORS:
        raise ValueError(f"Unknown generator: {name}")

    if name == "silence":
        return []

    fn = GENERATORS[name]
    # Strip renderer-only params that aren't generator kwargs
    params = {k: v for k, v in algo.params.items()
              if k not in ("sample_path", "sample_root_note", "patch_override", "cutoff")}
    params["bars"] = bars

    if name in _BPB_GENERATORS:
        params["bpb"] = bpb

    if name in _BPM_GENERATORS:
        params["bpm"] = bpm

    # Combine global seed with pattern seed (only for generators that accept it)
    if global_seed is not None and name in _SEED_GENERATORS:
        if "seed" in params:
            params["seed"] = (int(params["seed"]) + global_seed) % 10000
        else:
            params["seed"] = global_seed

    return fn(**params)
