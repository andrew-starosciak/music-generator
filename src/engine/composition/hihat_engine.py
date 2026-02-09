"""Advanced trap hi-hat programmer with multi-resolution pattern generation.

The hi-hat is THE signature element of trap music.  This module provides
:class:`HiHatEngine`, a multi-resolution programmer that layers base grids,
triplet bursts, 32nd-note rolls, open hat accents, and humanisation to
produce the complex, musical hi-hat patterns that define the genre.

Patterns are returned as :class:`HiHatPattern` instances containing separate
lists for closed and open hits, making it easy to route them to different
synthesis voices or samples downstream.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from engine.core.types import Note


# ---------------------------------------------------------------------------
# HiHatPattern dataclass
# ---------------------------------------------------------------------------


@dataclass
class HiHatPattern:
    """A complete hi-hat pattern with multiple resolution layers.

    Stores closed and open hi-hat hits separately so they can be rendered
    with different synthesis voices while still being managed as a single
    musical unit.

    Parameters
    ----------
    closed_notes:
        Closed hi-hat hits.
    open_notes:
        Open hi-hat hits.
    """

    closed_notes: list[Note] = field(default_factory=list)
    open_notes: list[Note] = field(default_factory=list)

    @property
    def all_notes(self) -> list[Note]:
        """All notes merged and sorted by start time."""
        merged = list(self.closed_notes) + list(self.open_notes)
        merged.sort(key=lambda n: (n.start, n.pitch))
        return merged

    def __len__(self) -> int:
        """Total number of hi-hat hits across both layers."""
        return len(self.closed_notes) + len(self.open_notes)


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------


def apply_swing(
    notes: list[Note],
    swing: float,
    subdivision_beats: float,
) -> list[Note]:
    """Apply swing to a pattern by delaying even-numbered subdivisions.

    Swing works by pushing every *other* subdivision forward in time.  A
    swing value of 0.0 produces perfectly straight time; 0.5 pushes the
    offbeat all the way to the next downbeat (maximum shuffle).

    Parameters
    ----------
    notes:
        Input note list.
    swing:
        Swing amount, 0.0 (straight) to 0.5 (maximum shuffle).
    subdivision_beats:
        The subdivision grid size in beats (e.g. 0.25 for 16th notes at
        4/4 time).

    Returns
    -------
    list[Note]
        A new list with adjusted start times.
    """
    if swing <= 0.0 or subdivision_beats <= 0.0:
        return list(notes)

    swing = min(swing, 0.5)
    delay = swing * subdivision_beats
    result: list[Note] = []

    for note in notes:
        # Determine which subdivision index this note falls on.
        grid_index = round(note.start / subdivision_beats)
        # Even-numbered subdivisions are on-beat; odd ones get swung.
        if grid_index % 2 == 1:
            new_start = note.start + delay
        else:
            new_start = note.start
        result.append(
            Note(
                pitch=note.pitch,
                velocity=note.velocity,
                start=max(0.0, new_start),
                duration=note.duration,
                channel=note.channel,
            )
        )

    return result


def humanize(
    notes: list[Note],
    timing_ms: float,
    velocity_range: int,
    seed: int = 42,
) -> list[Note]:
    """Add human feel: random timing jitter and velocity variation.

    Applies small random offsets to both timing and velocity to break up
    the machine-gun regularity of quantised patterns.  The random number
    generator is seeded for reproducibility.

    Parameters
    ----------
    notes:
        Input note list.
    timing_ms:
        Maximum timing jitter in milliseconds (applied as +/- random
        offset, converted to beats at the caller's BPM).
    velocity_range:
        Maximum velocity deviation (integer, applied as +/- random).
    seed:
        Random seed for reproducibility.

    Returns
    -------
    list[Note]
        A new list with humanised timing and velocity values.
    """
    if not notes:
        return []

    rng = random.Random(seed)
    result: list[Note] = []

    for note in notes:
        # Timing jitter: convert ms to beats.  We don't know BPM here, so
        # we store the jitter as a small beat fraction (ms / 1000 is a
        # reasonable approximation at ~120 BPM -- 1 ms ~ 0.002 beats).
        timing_offset = rng.uniform(-timing_ms, timing_ms) / 1000.0
        new_start = max(0.0, note.start + timing_offset)

        # Velocity jitter
        vel_offset = rng.randint(-velocity_range, velocity_range)
        new_vel = max(1, min(127, note.velocity + vel_offset))

        result.append(
            Note(
                pitch=note.pitch,
                velocity=new_vel,
                start=new_start,
                duration=note.duration,
                channel=note.channel,
            )
        )

    return result


# ---------------------------------------------------------------------------
# HiHatEngine
# ---------------------------------------------------------------------------


class HiHatEngine:
    """Multi-resolution trap hi-hat programmer.

    Generates complex trap hi-hat patterns by layering:

    - Base grid (8th or 16th notes)
    - Triplet bursts at configurable positions
    - 32nd note rolls at phrase boundaries
    - Open hat accents
    - Velocity humanisation and swing

    The engine operates in beat-time (not seconds or samples), producing
    :class:`~engine.core.types.Note` events that downstream renderers
    convert to audio.  One beat equals one quarter note.

    Parameters
    ----------
    bars:
        Number of bars to generate.
    bpm:
        Beats per minute (used for timing humanisation calculations).
    base_division:
        Base grid resolution: ``"8th"`` or ``"16th"``.
    swing:
        Swing amount, 0.0 (straight) to 0.5 (maximum shuffle).
    humanize_timing_ms:
        Timing jitter in milliseconds.
    humanize_velocity:
        Maximum velocity randomisation (+/-).
    closed_pitch:
        MIDI note number for closed hi-hat (GM default 42).
    open_pitch:
        MIDI note number for open hi-hat (GM default 46).
    """

    def __init__(
        self,
        bars: int = 4,
        bpm: float = 70.0,
        base_division: str = "16th",
        swing: float = 0.15,
        humanize_timing_ms: float = 5.0,
        humanize_velocity: int = 10,
        closed_pitch: int = 42,
        open_pitch: int = 46,
    ) -> None:
        if base_division not in ("8th", "16th"):
            raise ValueError(
                f"base_division must be '8th' or '16th', got {base_division!r}"
            )
        self.bars = bars
        self.bpm = bpm
        self.base_division = base_division
        self.swing = swing
        self.humanize_timing_ms = humanize_timing_ms
        self.humanize_velocity = humanize_velocity
        self.closed_pitch = closed_pitch
        self.open_pitch = open_pitch

    # -- internal helpers ---------------------------------------------------

    @property
    def _total_beats(self) -> float:
        """Total pattern length in beats (assumes 4/4 time)."""
        return float(self.bars * 4)

    @property
    def _subdivision_beats(self) -> float:
        """Duration of one base subdivision in beats."""
        if self.base_division == "8th":
            return 0.5
        return 0.25  # 16th

    def _beats_per_minute_to_ms(self, beats: float) -> float:
        """Convert a beat duration to milliseconds at current BPM."""
        return beats * 60_000.0 / self.bpm

    # -- generate_base ------------------------------------------------------

    def generate_base(self, velocity_base: int = 90) -> HiHatPattern:
        """Generate the base grid pattern.

        Produces straight 8th or 16th notes for the full pattern length with:

        - Downbeat accents: beats 1, 2, 3, 4 are louder.
        - Offbeat softening: subdivisions between main beats are quieter.
        - Swing applied to even-numbered subdivisions.
        - Timing humanisation (random jitter).

        Parameters
        ----------
        velocity_base:
            Centre velocity for the grid hits.

        Returns
        -------
        HiHatPattern
            A pattern containing only closed hi-hat notes on the base grid.
        """
        subdivision = self._subdivision_beats
        total = self._total_beats
        notes: list[Note] = []

        step = 0
        position = 0.0
        while position < total - 1e-9:
            # Determine velocity: downbeats louder, offbeats softer.
            beat_in_bar = position % 4.0
            is_downbeat = abs(beat_in_bar - round(beat_in_bar)) < 1e-9 and (
                round(beat_in_bar) in (0, 1, 2, 3)
            )

            if is_downbeat:
                vel = min(127, velocity_base + 15)
            else:
                vel = max(1, velocity_base - 10)

            notes.append(
                Note(
                    pitch=self.closed_pitch,
                    velocity=vel,
                    start=position,
                    duration=subdivision * 0.8,
                )
            )

            position += subdivision
            step += 1

        # Apply swing.
        notes = apply_swing(notes, self.swing, subdivision)

        # Apply humanisation.
        notes = humanize(
            notes,
            timing_ms=self.humanize_timing_ms,
            velocity_range=self.humanize_velocity,
        )

        return HiHatPattern(closed_notes=notes, open_notes=[])

    # -- add_triplet_bursts -------------------------------------------------

    def add_triplet_bursts(
        self,
        pattern: HiHatPattern,
        positions: list[float],
        num_notes: int = 3,
        velocity: int = 100,
    ) -> HiHatPattern:
        """Insert 16th-note triplet bursts at specified beat positions.

        Triplet bursts are the rapid-fire fills that give trap hi-hats their
        characteristic rhythmic complexity.  Each burst replaces any existing
        closed-hat notes at those positions.

        Parameters
        ----------
        pattern:
            The pattern to augment.
        positions:
            Beat positions where triplet bursts start (e.g. ``[1.5, 3.5]``
            for the "and" of beats 2 and 4).
        num_notes:
            Number of triplet notes per burst (2--6).
        velocity:
            Velocity for the triplet notes (typically higher than the base
            grid for accent effect).

        Returns
        -------
        HiHatPattern
            A new pattern with triplet bursts inserted.
        """
        num_notes = max(2, min(6, num_notes))

        # 16th-note triplet: 3 notes in the space of 2 16th notes
        # = 3 notes in 0.5 beats, so each triplet note = 0.5 / 3 beats.
        triplet_spacing = 0.5 / 3.0

        # Collect time ranges that will be covered by triplet bursts.
        burst_ranges: list[tuple[float, float]] = []
        triplet_notes: list[Note] = []

        for pos in positions:
            burst_end = pos + triplet_spacing * num_notes
            burst_ranges.append((pos - 1e-9, burst_end + 1e-9))

            for i in range(num_notes):
                start = pos + i * triplet_spacing
                # Slight velocity ramp within the burst (accent the first).
                vel = max(1, min(127, velocity - i * 3))
                triplet_notes.append(
                    Note(
                        pitch=self.closed_pitch,
                        velocity=vel,
                        start=start,
                        duration=triplet_spacing * 0.8,
                    )
                )

        # Remove existing closed notes that overlap with burst ranges.
        def _in_burst(note_start: float) -> bool:
            for lo, hi in burst_ranges:
                if lo <= note_start <= hi:
                    return True
            return False

        filtered_closed = [n for n in pattern.closed_notes if not _in_burst(n.start)]

        # Merge.
        new_closed = filtered_closed + triplet_notes
        new_closed.sort(key=lambda n: n.start)

        return HiHatPattern(
            closed_notes=new_closed,
            open_notes=list(pattern.open_notes),
        )

    # -- add_rolls ----------------------------------------------------------

    def add_rolls(
        self,
        pattern: HiHatPattern,
        positions: list[float],
        subdivision: str = "32nd",
        length_beats: float = 0.5,
        velocity_curve: str = "crescendo",
    ) -> HiHatPattern:
        """Insert rapid rolls at specified positions.

        32nd-note (or 32nd-triplet) rolls at bar boundaries are the
        signature trap fill.  These build energy and lead into downbeats
        or snare hits.

        Parameters
        ----------
        pattern:
            The pattern to augment.
        positions:
            Beat positions where rolls start.
        subdivision:
            Roll note subdivision: ``"32nd"`` (0.125 beats) or
            ``"32nd_triplet"`` (0.125 * 2/3 beats).
        length_beats:
            Duration of each roll in beats.
        velocity_curve:
            Velocity shape across the roll:

            ``"crescendo"``
                Soft to loud (most common in trap).
            ``"decrescendo"``
                Loud to soft.
            ``"flat"``
                Constant velocity.
            ``"accent"``
                Alternating loud/soft for a flickering effect.

        Returns
        -------
        HiHatPattern
            A new pattern with rolls inserted.

        Raises
        ------
        ValueError
            If *subdivision* or *velocity_curve* is not recognised.
        """
        valid_subdivisions = {"32nd", "32nd_triplet"}
        if subdivision not in valid_subdivisions:
            raise ValueError(
                f"subdivision must be one of {sorted(valid_subdivisions)}, "
                f"got {subdivision!r}"
            )
        valid_curves = {"crescendo", "decrescendo", "flat", "accent"}
        if velocity_curve not in valid_curves:
            raise ValueError(
                f"velocity_curve must be one of {sorted(valid_curves)}, "
                f"got {velocity_curve!r}"
            )

        # Note spacing in beats.
        if subdivision == "32nd":
            note_spacing = 0.125
        else:  # 32nd_triplet
            note_spacing = 0.125 * 2.0 / 3.0

        # Build roll regions and notes.
        roll_ranges: list[tuple[float, float]] = []
        roll_notes: list[Note] = []

        for pos in positions:
            roll_end = pos + length_beats
            roll_ranges.append((pos - 1e-9, roll_end + 1e-9))

            # Calculate number of notes in this roll.
            n_notes = max(1, int(round(length_beats / note_spacing)))

            for i in range(n_notes):
                start = pos + i * note_spacing
                if start >= roll_end - 1e-9:
                    break

                # Velocity shaping.
                t = i / max(n_notes - 1, 1)  # normalised 0..1
                if velocity_curve == "crescendo":
                    vel = int(60 + t * 67)  # 60 -> 127
                elif velocity_curve == "decrescendo":
                    vel = int(127 - t * 67)  # 127 -> 60
                elif velocity_curve == "flat":
                    vel = 100
                else:  # accent
                    vel = 120 if (i % 2 == 0) else 75

                vel = max(1, min(127, vel))
                roll_notes.append(
                    Note(
                        pitch=self.closed_pitch,
                        velocity=vel,
                        start=start,
                        duration=note_spacing * 0.7,
                    )
                )

        # Remove existing closed notes in roll regions.
        def _in_roll(note_start: float) -> bool:
            for lo, hi in roll_ranges:
                if lo <= note_start <= hi:
                    return True
            return False

        filtered_closed = [n for n in pattern.closed_notes if not _in_roll(n.start)]

        new_closed = filtered_closed + roll_notes
        new_closed.sort(key=lambda n: n.start)

        return HiHatPattern(
            closed_notes=new_closed,
            open_notes=list(pattern.open_notes),
        )

    # -- add_open_hats ------------------------------------------------------

    def add_open_hats(
        self,
        pattern: HiHatPattern,
        positions: list[float],
        velocity: int = 95,
    ) -> HiHatPattern:
        """Place open hi-hat hits at specified beat positions.

        Open hats are typically placed just before the snare (anticipation)
        or on certain offbeats for atmosphere.  Any closed hat hits at the
        same position are removed, since a real hi-hat cannot be both open
        and closed simultaneously.

        Parameters
        ----------
        pattern:
            The pattern to augment.
        positions:
            Beat positions for open hat hits.
        velocity:
            Velocity for the open hat hits.

        Returns
        -------
        HiHatPattern
            A new pattern with open hats placed and conflicting closed hats
            removed.
        """
        open_notes: list[Note] = list(pattern.open_notes)
        tolerance = 0.02  # beats -- close enough to count as "same position"

        for pos in positions:
            open_notes.append(
                Note(
                    pitch=self.open_pitch,
                    velocity=min(127, max(1, velocity)),
                    start=pos,
                    duration=0.5,  # open hats ring longer
                )
            )

        # Remove closed hat hits that coincide with open hat positions.
        open_positions = {p for p in positions}
        filtered_closed: list[Note] = []
        for note in pattern.closed_notes:
            is_conflict = any(
                abs(note.start - op) < tolerance for op in open_positions
            )
            if not is_conflict:
                filtered_closed.append(note)

        open_notes.sort(key=lambda n: n.start)

        return HiHatPattern(
            closed_notes=filtered_closed,
            open_notes=open_notes,
        )

    # -- apply_pitch_automation ---------------------------------------------

    def apply_pitch_automation(
        self,
        pattern: HiHatPattern,
        roll_pitch_offset: int = 2,
    ) -> HiHatPattern:
        """Apply pitch variation and automation to hi-hat notes.

        During detected rolls (clusters of closely spaced notes), the pitch
        gradually shifts up by *roll_pitch_offset* semitones, accentuating
        the build.  Base hits receive subtle random pitch variation of +/-1
        semitone for organic movement.

        Parameters
        ----------
        pattern:
            The pattern to process.
        roll_pitch_offset:
            Maximum pitch shift in semitones applied during rolls.

        Returns
        -------
        HiHatPattern
            A new pattern with pitch-automated notes.
        """
        rng = random.Random(99)

        # Detect roll regions: clusters of 4+ closed notes within 0.5 beats.
        closed = sorted(pattern.closed_notes, key=lambda n: n.start)
        roll_regions: list[tuple[float, float]] = []

        if len(closed) >= 4:
            window_start = 0
            for i in range(1, len(closed)):
                window_span = closed[i].start - closed[window_start].start
                window_count = i - window_start + 1

                if window_span > 0.5 or i == len(closed) - 1:
                    if window_count >= 4 and window_span <= 0.6:
                        roll_regions.append(
                            (closed[window_start].start, closed[i - 1].start)
                        )
                    window_start = i

        def _in_roll_region(start: float) -> tuple[bool, float]:
            """Check if a note is in a roll region and return progress (0..1)."""
            for lo, hi in roll_regions:
                if lo - 1e-9 <= start <= hi + 1e-9:
                    span = hi - lo
                    if span > 0:
                        progress = (start - lo) / span
                    else:
                        progress = 1.0
                    return True, progress
            return False, 0.0

        # Apply to closed notes.
        new_closed: list[Note] = []
        for note in closed:
            in_roll, progress = _in_roll_region(note.start)
            if in_roll:
                # Gradual pitch rise during rolls.
                offset = int(round(progress * roll_pitch_offset))
                new_pitch = max(0, min(127, note.pitch + offset))
            else:
                # Subtle random pitch variation for base hits.
                offset = rng.choice([-1, 0, 0, 0, 1])
                new_pitch = max(0, min(127, note.pitch + offset))

            new_closed.append(
                Note(
                    pitch=new_pitch,
                    velocity=note.velocity,
                    start=note.start,
                    duration=note.duration,
                    channel=note.channel,
                )
            )

        # Open notes: subtle random variation only.
        new_open: list[Note] = []
        for note in pattern.open_notes:
            offset = rng.choice([-1, 0, 0, 1])
            new_pitch = max(0, min(127, note.pitch + offset))
            new_open.append(
                Note(
                    pitch=new_pitch,
                    velocity=note.velocity,
                    start=note.start,
                    duration=note.duration,
                    channel=note.channel,
                )
            )

        return HiHatPattern(closed_notes=new_closed, open_notes=new_open)

    # -- generate_trap_pattern (all-in-one) ---------------------------------

    def generate_trap_pattern(self) -> HiHatPattern:
        """Generate a complete trap hi-hat pattern with sensible defaults.

        This all-in-one method layers:

        1. Base 16th-note grid with velocity variation and swing.
        2. Triplet bursts on the "and" of beats 2 and 4 in each bar.
        3. A 32nd-note roll in the last half-beat of every 4th bar (phrase
           boundary fill).
        4. Open hats one 16th before each snare position (beat 3).
        5. Pitch automation on rolls.

        The result should sound like a real trap beat when triggered against
        kick and snare patterns.

        Returns
        -------
        HiHatPattern
            A fully realised trap hi-hat pattern.
        """
        # 1. Base grid.
        pattern = self.generate_base(velocity_base=90)

        # 2. Triplet bursts on "and" of 2 and "and" of 4 in every bar.
        triplet_positions: list[float] = []
        for bar in range(self.bars):
            bar_start = bar * 4.0
            triplet_positions.append(bar_start + 1.5)  # "and" of beat 2
            triplet_positions.append(bar_start + 3.5)  # "and" of beat 4

        pattern = self.add_triplet_bursts(
            pattern,
            positions=triplet_positions,
            num_notes=3,
            velocity=105,
        )

        # 3. 32nd roll at end of every 4th bar (phrase boundary).
        roll_positions: list[float] = []
        for bar in range(self.bars):
            if (bar + 1) % 4 == 0:
                # Last half-beat of the bar.
                roll_positions.append(bar * 4.0 + 3.5)

        if roll_positions:
            pattern = self.add_rolls(
                pattern,
                positions=roll_positions,
                subdivision="32nd",
                length_beats=0.5,
                velocity_curve="crescendo",
            )

        # 4. Open hats before the snare (beat 3 = trap snare position).
        open_positions: list[float] = []
        for bar in range(self.bars):
            bar_start = bar * 4.0
            # One 16th note before beat 3.
            open_positions.append(bar_start + 2.75)

        pattern = self.add_open_hats(
            pattern,
            positions=open_positions,
            velocity=95,
        )

        # 5. Pitch automation.
        pattern = self.apply_pitch_automation(pattern, roll_pitch_offset=2)

        return pattern

    # -- generate_dark_trap_pattern -----------------------------------------

    def generate_dark_trap_pattern(self) -> HiHatPattern:
        """Generate a sparser, darker trap hi-hat pattern.

        Fits the SAINt JHN / dark trap aesthetic: more space, fewer rolls,
        and heavier use of open hats for atmosphere.

        Layout:

        - Base 8th notes (half as dense as standard trap).
        - Selective 16th-note fills on the "and" of beat 4 only.
        - Triplet bursts less frequent (only in every other bar).
        - More open hat usage: before snare AND on beat 4.
        - No 32nd rolls (too busy for dark trap).
        - Wider swing for a drugged, leaning feel.

        Returns
        -------
        HiHatPattern
            A dark trap hi-hat pattern.
        """
        # Override base division to 8ths for this style.
        original_division = self.base_division
        original_swing = self.swing
        self.base_division = "8th"
        self.swing = min(0.25, self.swing + 0.1)  # more swing for the lean

        try:
            # 1. Sparse 8th-note base.
            pattern = self.generate_base(velocity_base=80)

            # 2. Add selective 16th-note fills: just a couple of 16ths
            #    around beat 4 for subtle movement.
            fill_notes: list[Note] = []
            for bar in range(self.bars):
                bar_start = bar * 4.0
                # Add a single extra 16th on the "e" of beat 4 (3.25).
                fill_notes.append(
                    Note(
                        pitch=self.closed_pitch,
                        velocity=70,
                        start=bar_start + 3.25,
                        duration=0.15,
                    )
                )

            merged_closed = list(pattern.closed_notes) + fill_notes
            merged_closed.sort(key=lambda n: n.start)
            pattern = HiHatPattern(
                closed_notes=merged_closed,
                open_notes=list(pattern.open_notes),
            )

            # 3. Triplet burst only on every other bar, on the "and" of 2.
            triplet_positions: list[float] = []
            for bar in range(self.bars):
                if bar % 2 == 1:
                    triplet_positions.append(bar * 4.0 + 1.5)

            if triplet_positions:
                pattern = self.add_triplet_bursts(
                    pattern,
                    positions=triplet_positions,
                    num_notes=3,
                    velocity=90,
                )

            # 4. Open hats: before snare (beat 2.75) AND on beat 4 for
            #    atmospheric sustain.
            open_positions: list[float] = []
            for bar in range(self.bars):
                bar_start = bar * 4.0
                open_positions.append(bar_start + 2.75)  # before snare
                open_positions.append(bar_start + 3.5)   # beat 4 offbeat

            pattern = self.add_open_hats(
                pattern,
                positions=open_positions,
                velocity=85,
            )

            # 5. Light pitch automation (smaller offset for subtlety).
            pattern = self.apply_pitch_automation(pattern, roll_pitch_offset=1)

        finally:
            # Restore original settings.
            self.base_division = original_division
            self.swing = original_swing

        return pattern
