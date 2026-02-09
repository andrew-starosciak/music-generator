"""Algorithmic dark melody generator for trap production.

Generates brooding, sparse melodies weighted toward tense intervals (minor 2nds,
tritones, minor 3rds) with syncopated rhythms that leave room for 808s and
vocals.  Includes counter-melody, chord progression, and arpeggio generators
for building full dark trap arrangements.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from engine.composition.theory import (
    CHORD_INTERVALS,
    SCALE_INTERVALS,
    chord,
    scale,
)
from engine.core.types import Note


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class MelodyConfig:
    """Configuration for dark melody generation.

    Parameters
    ----------
    root:
        MIDI root note.  48 (C3) is a good default for dark trap -- low
        enough to sit in the murky range without colliding with 808 sub-bass.
    scale_type:
        Scale name matching a key in :data:`theory.SCALE_INTERVALS`.
        ``"natural_minor"`` is a safe default; ``"harmonic_minor"`` and
        ``"phrygian"`` push further into dark territory.
    octave_range:
        ``(low, high)`` MIDI note bounds for generated pitches.
    bars:
        Number of bars per phrase.
    bpm:
        Tempo in beats per minute.
    note_density:
        Controls how many notes per bar.  0.0 = very sparse, 1.0 = very
        dense.  Dark trap typically lives around 0.3--0.5.
    velocity_base:
        Centre-point velocity for generated notes.
    velocity_humanize:
        Maximum random deviation applied to velocity (plus or minus).
    darkness:
        Interval weighting bias.  0.0 = neutral/consonant, 1.0 = maximum
        tension from minor 2nds, tritones, and minor 6ths.
    syncopation:
        Rhythmic off-beat bias.  0.0 = all notes land on beats/half-beats,
        1.0 = nearly every note is anticipated or displaced.
    seed:
        Random seed for reproducibility.  ``None`` for non-deterministic.
    """

    root: int = 60
    scale_type: str = "natural_minor"
    octave_range: tuple[int, int] = (48, 72)
    bars: int = 4
    bpm: float = 70.0
    note_density: float = 0.4
    velocity_base: int = 90
    velocity_humanize: int = 15
    darkness: float = 0.7
    syncopation: float = 0.5
    seed: int | None = None


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Beats per bar (4/4 time, standard for trap).
_BEATS_PER_BAR: int = 4

# 16th-note grid resolution in beats.
_SIXTEENTH: float = 0.25

# Scale-type alias -- theory module uses "minor" but we expose
# "natural_minor" as a friendlier name.
_SCALE_ALIAS: dict[str, str] = {
    "natural_minor": "minor",
}


# ---------------------------------------------------------------------------
# DarkMelodyGenerator
# ---------------------------------------------------------------------------


class DarkMelodyGenerator:
    """Algorithmic melody generator weighted toward dark, brooding intervals.

    Uses a weighted Markov chain for pitch selection that favours:

    - Minor 2nd (semitone) -- maximum tension
    - Minor 3rd -- dark but singable
    - Tritone (augmented 4th) -- the "devil's interval"
    - Perfect 5th -- for resolution moments

    Rhythm generation uses syncopation to create patterns that anticipate
    beats rather than landing squarely on them.

    Parameters
    ----------
    config:
        A :class:`MelodyConfig` controlling all generation parameters.
    """

    def __init__(self, config: MelodyConfig) -> None:
        self._config = config
        self._rng = np.random.RandomState(config.seed)
        self._scale_notes = self._build_scale()
        self._interval_weights = self._build_interval_weights()

    # -- scale setup --------------------------------------------------------

    def _build_scale(self) -> list[int]:
        """Generate all scale notes within the configured octave range.

        Returns
        -------
        list[int]
            Sorted MIDI note numbers that belong to the scale and fall
            within ``config.octave_range``.
        """
        scale_type = _SCALE_ALIAS.get(
            self._config.scale_type, self._config.scale_type
        )
        all_notes = scale(self._config.root, scale_type)
        lo, hi = self._config.octave_range
        return [n for n in all_notes if lo <= n <= hi]

    # -- interval weighting -------------------------------------------------

    def _build_interval_weights(self) -> dict[int, float]:
        """Build a mapping from interval size (semitones) to selection weight.

        The ``darkness`` parameter scales the weight given to dissonant
        intervals (minor 2nds, tritones, minor 6ths) relative to consonant
        ones (perfect 4ths, 5ths).

        Returns
        -------
        dict[int, float]
            Interval (0--11) -> normalised probability weight.
        """
        d = self._config.darkness

        raw: dict[int, float] = {
            0:  0.05,               # unison
            1:  0.20 * d,           # minor 2nd -- maximum tension
            2:  0.10,               # major 2nd
            3:  0.25,               # minor 3rd -- dark but singable
            4:  0.05,               # major 3rd -- too bright for dark trap
            5:  0.10,               # perfect 4th
            6:  0.15 * d,           # tritone -- the devil's interval
            7:  0.10,               # perfect 5th -- resolution
            8:  0.05,               # minor 6th
            9:  0.02,               # major 6th
            10: 0.02,              # minor 7th
            11: 0.02,              # major 7th
        }

        total = sum(raw.values())
        return {iv: w / total for iv, w in raw.items()}

    # -- pitch selection ----------------------------------------------------

    def _select_next_pitch(
        self,
        current_pitch: int,
        direction_streak: int = 0,
    ) -> int:
        """Probabilistically choose the next pitch via weighted intervals.

        Parameters
        ----------
        current_pitch:
            The MIDI note we are stepping from.
        direction_streak:
            Positive = number of consecutive upward steps, negative =
            consecutive downward steps.  Used to bias toward a reversal
            after 3+ consecutive steps in one direction.

        Returns
        -------
        int
            The selected MIDI pitch (guaranteed to be in-scale and within
            the configured octave range).
        """
        if not self._scale_notes:
            return current_pitch

        # Decide step vs. leap.  Stepwise motion (1--3 semitones) 70% of
        # the time keeps melodies singable; leaps (4+ semitones) add drama.
        use_step = self._rng.random() < 0.70

        # Build candidate list with weights.
        candidates: list[int] = []
        weights: list[float] = []

        for note in self._scale_notes:
            if note == current_pitch:
                continue
            interval = abs(note - current_pitch) % 12
            base_weight = self._interval_weights.get(interval, 0.02)

            abs_dist = abs(note - current_pitch)

            # Step / leap filtering.
            if use_step and abs_dist > 4:
                base_weight *= 0.15
            elif not use_step and abs_dist <= 3:
                base_weight *= 0.25

            # Anti-streak bias: if we have been moving up for 3+ notes,
            # strongly prefer moving downward (and vice versa).
            if direction_streak >= 3 and note > current_pitch:
                base_weight *= 0.10
            elif direction_streak <= -3 and note < current_pitch:
                base_weight *= 0.10

            # Slight proximity bonus -- pitches closer to the current note
            # feel more natural as melody steps.
            proximity = max(1, abs_dist)
            base_weight /= (proximity ** 0.3)

            candidates.append(note)
            weights.append(base_weight)

        if not candidates:
            return current_pitch

        # Normalise and select.
        w_arr = np.array(weights, dtype=np.float64)
        w_arr /= w_arr.sum()
        idx = self._rng.choice(len(candidates), p=w_arr)
        return candidates[idx]

    # -- rhythm generation --------------------------------------------------

    def _generate_rhythm(
        self, num_beats: int,
    ) -> list[tuple[float, float]]:
        """Generate a rhythmic skeleton of ``(start_beat, duration_beats)`` pairs.

        Parameters
        ----------
        num_beats:
            Total number of beats to fill.

        Returns
        -------
        list[tuple[float, float]]
            Each entry is ``(start_beat, duration_beats)``, quantised to a
            16th-note grid.
        """
        syncopation = self._config.syncopation
        density = self._config.note_density

        # Target number of notes per bar: density maps [0, 1] -> [2, 8].
        notes_per_bar = int(round(2 + density * 6))
        num_bars = num_beats // _BEATS_PER_BAR
        if num_bars == 0:
            num_bars = 1

        events: list[tuple[float, float]] = []

        for bar in range(num_bars):
            bar_start = bar * _BEATS_PER_BAR

            # How many notes in this bar (small random variation).
            count = max(
                1,
                notes_per_bar + int(self._rng.randint(-1, 2)),
            )

            # Build candidate positions on a 16th-note grid (0..15).
            all_slots = list(range(16))
            self._rng.shuffle(all_slots)
            chosen_slots = sorted(all_slots[:count])

            for slot in chosen_slots:
                beat_in_bar = slot * _SIXTEENTH

                # Apply syncopation: anticipate beats by shifting notes
                # 1 sixteenth early with probability proportional to the
                # syncopation parameter.
                if (
                    syncopation > 0
                    and beat_in_bar > 0
                    and self._rng.random() < syncopation
                ):
                    beat_in_bar -= _SIXTEENTH

                start = bar_start + beat_in_bar

                # Duration: mix of short and medium.
                dur_choices = [0.25, 0.25, 0.5, 0.5, 0.75, 1.0]
                dur = float(dur_choices[self._rng.randint(0, len(dur_choices))])

                # Clamp so note does not extend past the phrase.
                dur = min(dur, num_beats - start)
                if dur <= 0:
                    continue

                events.append((round(start / _SIXTEENTH) * _SIXTEENTH, dur))

        # Deduplicate positions (keep the first occurrence at each start).
        seen: set[float] = set()
        unique: list[tuple[float, float]] = []
        for start, dur in sorted(events):
            if start not in seen:
                seen.add(start)
                unique.append((start, dur))

        return unique

    # -- main generation entry point ----------------------------------------

    def generate(self, num_phrases: int = 1) -> list[Note]:
        """Generate one or more melodic phrases.

        The first phrase is generated from scratch using the Markov pitch
        selector and rhythm generator.  Subsequent phrases are subtle
        variations of the first (a few notes transposed, shifted, or
        re-velocitied) to create the sense of a repeating but evolving
        loop.

        Parameters
        ----------
        num_phrases:
            Number of phrases to generate.  Each phrase is
            ``config.bars`` bars long.

        Returns
        -------
        list[Note]
            Flat list of :class:`Note` objects with absolute start times,
            sorted by ``(start, pitch)``.
        """
        num_beats = self._config.bars * _BEATS_PER_BAR
        all_notes: list[Note] = []
        first_phrase: list[Note] = []

        for phrase_idx in range(num_phrases):
            if phrase_idx == 0:
                phrase = self._generate_phrase(num_beats)
                first_phrase = phrase
            else:
                phrase = self._variate_phrase(first_phrase)

            # Offset to absolute position in the timeline.
            offset = phrase_idx * num_beats
            for note in phrase:
                all_notes.append(
                    Note(
                        pitch=note.pitch,
                        velocity=note.velocity,
                        start=note.start + offset,
                        duration=note.duration,
                        channel=note.channel,
                    )
                )

        all_notes.sort(key=lambda n: (n.start, n.pitch))
        return all_notes

    # -- internal phrase generation -----------------------------------------

    def _generate_phrase(self, num_beats: int) -> list[Note]:
        """Generate a single melodic phrase.

        Parameters
        ----------
        num_beats:
            Duration of the phrase in beats.

        Returns
        -------
        list[Note]
            Notes for one phrase (start times are relative to phrase start).
        """
        rhythm = self._generate_rhythm(num_beats)

        # Starting pitch: root or perfect 5th above root, chosen randomly.
        root = self._config.root
        lo, hi = self._config.octave_range

        start_candidates = [
            n for n in self._scale_notes
            if n % 12 == root % 12 or n % 12 == (root + 7) % 12
        ]
        if start_candidates:
            current_pitch = int(
                start_candidates[self._rng.randint(0, len(start_candidates))]
            )
        elif self._scale_notes:
            current_pitch = self._scale_notes[len(self._scale_notes) // 2]
        else:
            current_pitch = root

        notes: list[Note] = []
        direction_streak = 0

        for start, dur in rhythm:
            # Occasionally rest instead of playing (breathing room).
            rest_chance = 0.10 + 0.10 * (1.0 - self._config.note_density)
            if self._rng.random() < rest_chance:
                continue

            # Humanised velocity.
            vel = self._config.velocity_base + int(
                self._rng.randint(
                    -self._config.velocity_humanize,
                    self._config.velocity_humanize + 1,
                )
            )
            vel = max(1, min(127, vel))

            notes.append(
                Note(
                    pitch=current_pitch,
                    velocity=vel,
                    start=start,
                    duration=dur,
                )
            )

            # Walk to next pitch.
            prev = current_pitch
            current_pitch = self._select_next_pitch(
                current_pitch, direction_streak
            )

            if current_pitch > prev:
                direction_streak = max(1, direction_streak + 1)
            elif current_pitch < prev:
                direction_streak = min(-1, direction_streak - 1)
            else:
                direction_streak = 0

        return notes

    # -- phrase variation ---------------------------------------------------

    def _variate_phrase(self, source: list[Note]) -> list[Note]:
        """Create a subtle variation of an existing phrase.

        Applies 1--3 of the following micro-edits:

        - Transpose 1--2 randomly chosen notes by an octave.
        - Shift 1--2 note timings by one 16th note.
        - Randomise 1--2 velocities within the humanise range.

        Parameters
        ----------
        source:
            The phrase to variate.

        Returns
        -------
        list[Note]
            A new phrase with small differences from *source*.
        """
        if not source:
            return []

        # Work on mutable copies (Note is frozen, so we rebuild).
        notes = list(source)
        n = len(notes)

        # 1. Octave transposition of 1-2 notes.
        num_transpose = min(n, self._rng.randint(1, 3))
        indices = self._rng.choice(n, size=num_transpose, replace=False)
        for idx in indices:
            note = notes[idx]
            direction = 12 if self._rng.random() < 0.5 else -12
            new_pitch = note.pitch + direction
            lo, hi = self._config.octave_range
            new_pitch = max(lo, min(hi, new_pitch))
            new_pitch = max(0, min(127, new_pitch))
            notes[idx] = Note(
                pitch=new_pitch,
                velocity=note.velocity,
                start=note.start,
                duration=note.duration,
                channel=note.channel,
            )

        # 2. Shift 1-2 timings by a 16th note.
        num_shift = min(n, self._rng.randint(1, 3))
        indices = self._rng.choice(n, size=num_shift, replace=False)
        for idx in indices:
            note = notes[idx]
            shift = _SIXTEENTH if self._rng.random() < 0.5 else -_SIXTEENTH
            new_start = max(0.0, note.start + shift)
            notes[idx] = Note(
                pitch=note.pitch,
                velocity=note.velocity,
                start=new_start,
                duration=note.duration,
                channel=note.channel,
            )

        # 3. Re-velocity 1-2 notes.
        num_revel = min(n, self._rng.randint(1, 3))
        indices = self._rng.choice(n, size=num_revel, replace=False)
        for idx in indices:
            note = notes[idx]
            vel = self._config.velocity_base + int(
                self._rng.randint(
                    -self._config.velocity_humanize,
                    self._config.velocity_humanize + 1,
                )
            )
            vel = max(1, min(127, vel))
            notes[idx] = Note(
                pitch=note.pitch,
                velocity=vel,
                start=note.start,
                duration=note.duration,
                channel=note.channel,
            )

        return notes

    # -- counter-melody -----------------------------------------------------

    def generate_counter_melody(
        self, main_melody: list[Note],
    ) -> list[Note]:
        """Generate a counter-melody that complements the main melody.

        The counter-melody uses the same scale but operates in a different
        register, with sparser rhythm and softer dynamics.  It fills the
        gaps left by the main melody -- when the main melody has a note
        the counter rests, and vice versa.

        Parameters
        ----------
        main_melody:
            The primary melody to build the counter around.

        Returns
        -------
        list[Note]
            Counter-melody notes, sorted by ``(start, pitch)``.
        """
        if not main_melody:
            return []

        # Determine the span of the main melody.
        total_beats = max(n.start + n.duration for n in main_melody)

        # Build a set of occupied 16th-note slots.
        occupied: set[int] = set()
        for note in main_melody:
            slot_start = int(round(note.start / _SIXTEENTH))
            slot_end = int(round((note.start + note.duration) / _SIXTEENTH))
            for s in range(slot_start, slot_end):
                occupied.add(s)

        total_slots = int(round(total_beats / _SIXTEENTH))

        # Find empty slots.
        free_slots = sorted(s for s in range(total_slots) if s not in occupied)
        if not free_slots:
            return []

        # Choose a sparser subset (50-70% density of the main melody).
        target_count = max(
            1,
            int(len(main_melody) * (0.5 + self._rng.random() * 0.2)),
        )
        target_count = min(target_count, len(free_slots))

        self._rng.shuffle(free_slots)
        chosen_slots = sorted(free_slots[:target_count])

        # Determine counter-melody register: shift opposite to the main.
        main_pitches = [n.pitch for n in main_melody]
        main_mid = (min(main_pitches) + max(main_pitches)) / 2.0
        lo, hi = self._config.octave_range
        range_mid = (lo + hi) / 2.0

        if main_mid <= range_mid:
            # Main is in the low half -> counter goes high.
            counter_lo = int(range_mid)
            counter_hi = hi
        else:
            counter_lo = lo
            counter_hi = int(range_mid)

        counter_scale = [
            n for n in self._scale_notes if counter_lo <= n <= counter_hi
        ]
        if not counter_scale:
            counter_scale = self._scale_notes

        # Walk through chosen slots, building notes.
        notes: list[Note] = []
        current_pitch = counter_scale[len(counter_scale) // 2]
        direction_streak = 0

        # Softer, more uniform velocity.
        counter_vel_base = max(1, self._config.velocity_base - 20)
        counter_vel_humanize = max(1, self._config.velocity_humanize // 2)

        for slot in chosen_slots:
            start = slot * _SIXTEENTH

            # Duration: mostly short for counter-melody texture.
            dur_choices = [0.25, 0.25, 0.5]
            dur = float(dur_choices[self._rng.randint(0, len(dur_choices))])
            dur = min(dur, total_beats - start)
            if dur <= 0:
                continue

            vel = counter_vel_base + int(
                self._rng.randint(-counter_vel_humanize, counter_vel_humanize + 1)
            )
            vel = max(1, min(127, vel))

            notes.append(
                Note(
                    pitch=current_pitch,
                    velocity=vel,
                    start=start,
                    duration=dur,
                )
            )

            # Advance pitch using weights but constrained to counter range.
            prev = current_pitch
            candidates = [n for n in counter_scale if n != current_pitch]
            if candidates:
                weights: list[float] = []
                for c in candidates:
                    iv = abs(c - current_pitch) % 12
                    w = self._interval_weights.get(iv, 0.02)
                    # Anti-streak.
                    if direction_streak >= 3 and c > current_pitch:
                        w *= 0.10
                    elif direction_streak <= -3 and c < current_pitch:
                        w *= 0.10
                    weights.append(w)
                w_arr = np.array(weights, dtype=np.float64)
                w_arr /= w_arr.sum()
                current_pitch = candidates[
                    self._rng.choice(len(candidates), p=w_arr)
                ]

            if current_pitch > prev:
                direction_streak = max(1, direction_streak + 1)
            elif current_pitch < prev:
                direction_streak = min(-1, direction_streak - 1)
            else:
                direction_streak = 0

        notes.sort(key=lambda n: (n.start, n.pitch))
        return notes

    # -- chord progression --------------------------------------------------

    def generate_chord_progression(
        self, num_bars: int = 4,
    ) -> list[list[Note]]:
        """Generate a dark chord progression.

        Dark trap favours simple, repeating two-chord loops:

        - i -> VI  (most iconic dark trap motion)
        - i -> iv  (deep, brooding)
        - i -> VII (yearning)
        - i -> v   (tense)

        Voicings are open and spread: root in the bass, 3rd and 5th
        placed higher.  Velocity is low (65--80) so chords sit behind the
        melody as atmosphere.

        Parameters
        ----------
        num_bars:
            Total number of bars to fill.

        Returns
        -------
        list[list[Note]]
            Each inner list is one chord (simultaneous notes).
        """
        root = self._config.root
        scale_type = _SCALE_ALIAS.get(
            self._config.scale_type, self._config.scale_type
        )

        # Diatonic scale degrees (semitones from root) for chord root lookup.
        intervals = SCALE_INTERVALS.get(scale_type, SCALE_INTERVALS["minor"])

        # Pick a dark progression.
        progressions = [
            [0, 5],   # i -> VI   (e.g. Cm -> Ab)
            [0, 3],   # i -> iv   (e.g. Cm -> Fm)
            [0, 6],   # i -> VII  (e.g. Cm -> Bb)
            [0, 4],   # i -> v    (e.g. Cm -> Gm)
        ]
        prog = progressions[self._rng.randint(0, len(progressions))]

        # Determine how many beats each chord lasts.
        total_beats = num_bars * _BEATS_PER_BAR
        num_chords = len(prog)
        # Each chord lasts an equal share, clamped to 2-4 beats minimum.
        beats_per_chord = max(2.0, total_beats / num_chords)

        # Build chords, cycling the progression to fill num_bars.
        result: list[list[Note]] = []
        beat = 0.0

        while beat < total_beats:
            degree_idx = prog[len(result) % num_chords]

            # Get chord root from scale degree.
            if degree_idx < len(intervals):
                chord_root_pc = (root % 12 + intervals[degree_idx]) % 12
            else:
                chord_root_pc = root % 12

            # Determine chord quality from the diatonic context.
            _minor_qualities = [
                "minor", "dim", "major", "minor", "minor", "major", "major",
            ]
            quality = _minor_qualities[degree_idx % len(_minor_qualities)]

            # Build an open voicing: root in bass octave, upper tones higher.
            lo, hi = self._config.octave_range
            bass_octave = max(0, (lo // 12)) * 12
            bass_root = bass_octave + chord_root_pc
            if bass_root < 0:
                bass_root += 12
            if bass_root > 127:
                bass_root -= 12

            chord_intervals = CHORD_INTERVALS.get(quality, [0, 3, 7])
            chord_tones: list[int] = [bass_root]
            for iv in chord_intervals[1:]:
                upper = bass_root + 12 + iv  # place 3rd/5th an octave up
                if upper <= 127:
                    chord_tones.append(upper)

            # Velocity: low and atmospheric.
            vel = 65 + self._rng.randint(0, 16)

            dur = min(beats_per_chord, total_beats - beat)
            if dur <= 0:
                break

            chord_notes: list[Note] = []
            for pitch in chord_tones:
                chord_notes.append(
                    Note(
                        pitch=max(0, min(127, pitch)),
                        velocity=int(vel),
                        start=beat,
                        duration=dur,
                    )
                )
            result.append(chord_notes)
            beat += beats_per_chord

        return result

    # -- arpeggiator --------------------------------------------------------

    def generate_arp(
        self,
        chord_notes: list[int],
        bars: int = 4,
        rate: str = "16th",
    ) -> list[Note]:
        """Generate an arpeggiated pattern from chord tones.

        Parameters
        ----------
        chord_notes:
            MIDI note numbers forming the chord to arpeggiate.
        bars:
            Number of bars to fill.
        rate:
            Step rate: ``"8th"`` (0.5 beats), ``"16th"`` (0.25 beats),
            or ``"triplet"`` (1/3 beat).

        Returns
        -------
        list[Note]
            Arpeggiated notes with gentle velocity and downbeat accents.

        Raises
        ------
        ValueError
            If *rate* is not one of the recognised values.
        """
        rate_map: dict[str, float] = {
            "8th":     0.5,
            "16th":    0.25,
            "triplet": 1.0 / 3.0,
        }
        step = rate_map.get(rate)
        if step is None:
            raise ValueError(
                f"Unknown rate {rate!r}. Choose from {sorted(rate_map)}"
            )

        if not chord_notes:
            return []

        total_beats = bars * _BEATS_PER_BAR

        # Build the arp pattern: up, down, up-down, or random.
        pattern_types = ["up", "down", "up_down", "random"]
        pat_type = pattern_types[self._rng.randint(0, len(pattern_types))]

        sorted_notes = sorted(chord_notes)

        if pat_type == "up":
            cycle = list(sorted_notes)
        elif pat_type == "down":
            cycle = list(reversed(sorted_notes))
        elif pat_type == "up_down":
            cycle = list(sorted_notes) + list(reversed(sorted_notes[1:-1]))
            if not cycle:
                cycle = list(sorted_notes)
        else:
            # "random" -- we will pick randomly each step.
            cycle = []

        notes: list[Note] = []
        beat = 0.0
        idx = 0

        while beat < total_beats:
            if cycle:
                pitch = cycle[idx % len(cycle)]
                idx += 1
            else:
                pitch = sorted_notes[
                    self._rng.randint(0, len(sorted_notes))
                ]

            # Velocity: gentle base with slight downbeat accents.
            is_downbeat = abs(beat % _BEATS_PER_BAR) < 0.01
            vel_base = 80 if is_downbeat else 70
            vel = vel_base + int(self._rng.randint(-5, 6))
            vel = max(1, min(127, vel))

            dur = min(step * 0.9, total_beats - beat)
            if dur <= 0:
                break

            notes.append(
                Note(
                    pitch=max(0, min(127, pitch)),
                    velocity=vel,
                    start=round(beat / _SIXTEENTH) * _SIXTEENTH,
                    duration=dur,
                )
            )
            beat += step

        return notes


# ---------------------------------------------------------------------------
# Factory functions
# ---------------------------------------------------------------------------


def dark_trap_melody(
    root: int = 48,
    bars: int = 4,
    bpm: float = 70.0,
    seed: int | None = None,
) -> list[Note]:
    """Generate a dark trap melody in natural minor.

    Quick one-shot convenience function that creates a
    :class:`DarkMelodyGenerator` with sensible defaults and returns a
    single phrase.

    Parameters
    ----------
    root:
        MIDI root note (default 48 = C3).
    bars:
        Number of bars.
    bpm:
        Tempo in beats per minute.
    seed:
        Random seed for reproducibility.

    Returns
    -------
    list[Note]
        A dark, sparse melody.
    """
    config = MelodyConfig(
        root=root,
        scale_type="natural_minor",
        octave_range=(root, root + 24),
        bars=bars,
        bpm=bpm,
        note_density=0.4,
        darkness=0.7,
        syncopation=0.5,
        seed=seed,
    )
    gen = DarkMelodyGenerator(config)
    return gen.generate(num_phrases=1)


def saint_jhn_melody(
    root: int = 48,
    bars: int = 8,
    bpm: float = 70.0,
    seed: int | None = None,
) -> list[Note]:
    """Generate a SAINt JHN-style melody: sparse, minor, brooding.

    Uses harmonic minor for that exotic raised 7th character.  Lower note
    density, more space, favouring minor 2nds and tritones.  The kind of
    melody that sits on top of a slow 808 pattern and drips with tension.

    Parameters
    ----------
    root:
        MIDI root note (default 48 = C3).
    bars:
        Number of bars (default 8 for a full phrase).
    bpm:
        Tempo in beats per minute.
    seed:
        Random seed for reproducibility.

    Returns
    -------
    list[Note]
        A sparse, brooding melody in harmonic minor.
    """
    config = MelodyConfig(
        root=root,
        scale_type="harmonic_minor",
        octave_range=(root, root + 24),
        bars=bars,
        bpm=bpm,
        note_density=0.25,
        velocity_base=85,
        velocity_humanize=20,
        darkness=0.9,
        syncopation=0.6,
        seed=seed,
    )
    gen = DarkMelodyGenerator(config)
    return gen.generate(num_phrases=1)


def dark_chords(
    root: int = 48,
    bars: int = 4,
    bpm: float = 70.0,
) -> list[Note]:
    """Generate a dark two-chord pad progression (i -> VI or i -> iv).

    Returns a flat list of :class:`Note` objects suitable for feeding into
    a pad synthesiser or sampler.

    Parameters
    ----------
    root:
        MIDI root note.
    bars:
        Number of bars.
    bpm:
        Tempo in beats per minute.

    Returns
    -------
    list[Note]
        Chord notes with low velocity for atmospheric background.
    """
    config = MelodyConfig(
        root=root,
        scale_type="natural_minor",
        octave_range=(root - 12, root + 12),
        bars=bars,
        bpm=bpm,
    )
    gen = DarkMelodyGenerator(config)
    chords = gen.generate_chord_progression(num_bars=bars)

    # Flatten to a single note list.
    flat: list[Note] = []
    for chord_group in chords:
        flat.extend(chord_group)
    flat.sort(key=lambda n: (n.start, n.pitch))
    return flat


def dark_arp(
    root: int = 60,
    bars: int = 4,
    bpm: float = 70.0,
    seed: int | None = None,
) -> list[Note]:
    """Generate a dark arpeggiated counter-melody.

    Builds a minor chord on *root* and arpeggiated it at 16th-note rate
    for atmospheric texture.

    Parameters
    ----------
    root:
        MIDI root note (default 60 = C4).
    bars:
        Number of bars.
    bpm:
        Tempo in beats per minute.
    seed:
        Random seed for reproducibility.

    Returns
    -------
    list[Note]
        Arpeggiated notes with gentle velocity.
    """
    config = MelodyConfig(
        root=root,
        scale_type="natural_minor",
        octave_range=(root - 12, root + 24),
        bars=bars,
        bpm=bpm,
        seed=seed,
    )
    gen = DarkMelodyGenerator(config)

    # Build a minor chord spread across two octaves.
    chord_tones = chord(root, "minor")
    # Add an octave-up doubling for width.
    chord_tones_extended = chord_tones + [n + 12 for n in chord_tones if n + 12 <= 127]

    return gen.generate_arp(chord_tones_extended, bars=bars, rate="16th")
