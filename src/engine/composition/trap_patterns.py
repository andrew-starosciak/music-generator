"""Pre-built trap drum patterns and pattern generators.

Provides ready-to-use pattern generators for every element of a trap drum
arrangement: kicks, snares, 808 bass, hi-hats, and auxiliary percussion.
All functions return :class:`~engine.core.types.Note` lists in beat-time
that can be fed directly into :meth:`DrumKit.render_pattern
<engine.synthesis.drums.DrumKit.render_pattern>` or
:class:`~engine.composition.arrangement.Section` patterns.

Pattern generators support multiple style presets inspired by producers like
Metro Boomin, Southside, and SAINt JHN to cover the full spectrum from
bouncy Atlanta trap to dark, atmospheric trap.
"""

from __future__ import annotations

from engine.core.types import Note
from engine.composition.hihat_engine import HiHatEngine
from engine.composition.sequencer import repeat_pattern


# ---------------------------------------------------------------------------
# MIDI pitch constants (General MIDI percussion map)
# ---------------------------------------------------------------------------

_KICK_PITCH: int = 36
_SNARE_PITCH: int = 38
_RIMSHOT_PITCH: int = 37
_COWBELL_PITCH: int = 56
_CLOSED_HAT_PITCH: int = 42
_OPEN_HAT_PITCH: int = 46


# ---------------------------------------------------------------------------
# Kick patterns
# ---------------------------------------------------------------------------


def trap_kick(
    bars: int = 4,
    bpb: int = 4,
    style: str = "dark",
) -> list[Note]:
    """Generate a trap kick drum pattern.

    Trap kicks are typically syncopated and work in tandem with the 808
    bass.  The kick triggers simultaneously with or just before the 808 to
    provide the transient attack.

    Parameters
    ----------
    bars:
        Number of bars to generate.
    bpb:
        Beats per bar (default 4 for 4/4 time).
    style:
        Pattern style preset:

        ``"dark"``
            Beat 1, "and" of 2, "and" of 3.  Syncopated, SAINt JHN style.
        ``"bounce"``
            Beat 1, beat 2, "and" of 3.  More active, Metro Boomin style.
        ``"minimal"``
            Beat 1 and 3 only.  Sparse, half-time feel.

    Returns
    -------
    list[Note]
        Kick drum note events for the requested number of bars.

    Raises
    ------
    ValueError
        If *style* is not recognised.
    """
    valid_styles = {"dark", "bounce", "minimal"}
    if style not in valid_styles:
        raise ValueError(
            f"style must be one of {sorted(valid_styles)}, got {style!r}"
        )

    # Build one bar, then repeat.
    one_bar: list[Note] = []

    if style == "dark":
        # Beat 1, "and" of 2 (1.5), "and" of 3 (2.5)
        positions = [0.0, 1.5, 2.5]
    elif style == "bounce":
        # Beat 1, beat 2, "and" of 3 (2.5)
        positions = [0.0, 1.0, 2.5]
    else:  # minimal
        # Beat 1 and beat 3 (half-time)
        positions = [0.0, 2.0]

    for pos in positions:
        # Downbeat (position 0) gets extra velocity.
        vel = 120 if pos == 0.0 else 105
        one_bar.append(
            Note(
                pitch=_KICK_PITCH,
                velocity=vel,
                start=pos,
                duration=0.25,
            )
        )

    return repeat_pattern(one_bar, times=bars, offset_beats=float(bpb))


# ---------------------------------------------------------------------------
# Snare patterns
# ---------------------------------------------------------------------------


def trap_snare(
    bars: int = 4,
    bpb: int = 4,
    add_rolls: bool = True,
) -> list[Note]:
    """Generate a trap snare pattern.

    In trap, the snare hits on beat 3 ONLY, creating the characteristic
    half-time feel.  Optionally, snare rolls (16th/32nd note builds)
    precede beat 3 every 4 bars for energy.

    Parameters
    ----------
    bars:
        Number of bars to generate.
    bpb:
        Beats per bar.
    add_rolls:
        If ``True``, add 16th-to-32nd snare rolls building into beat 3
        every 4th bar.

    Returns
    -------
    list[Note]
        Snare drum note events.
    """
    notes: list[Note] = []

    for bar in range(bars):
        bar_start = float(bar * bpb)

        # Main snare: beat 3 (half-time backbeat).
        notes.append(
            Note(
                pitch=_SNARE_PITCH,
                velocity=120,
                start=bar_start + 2.0,
                duration=0.5,
            )
        )

        # Snare roll building into beat 3 every 4th bar.
        if add_rolls and (bar + 1) % 4 == 0:
            # 16th-note roll from beat 1.5 to beat 2.0 (building tension).
            roll_start = bar_start + 1.0
            roll_end = bar_start + 2.0
            # Start with 16th notes, transition to 32nds.
            # Phase 1: 16th notes from 1.0 to 1.5
            pos = roll_start
            step = 0.25  # 16th notes
            vel_base = 60
            while pos < roll_start + 0.5 - 1e-9:
                progress = (pos - roll_start) / (roll_end - roll_start)
                vel = int(vel_base + progress * 50)
                notes.append(
                    Note(
                        pitch=_SNARE_PITCH,
                        velocity=min(127, vel),
                        start=pos,
                        duration=step * 0.8,
                    )
                )
                pos += step

            # Phase 2: 32nd notes from 1.5 to 2.0 (accelerating)
            step = 0.125  # 32nd notes
            pos = roll_start + 0.5
            while pos < roll_end - 1e-9:
                progress = (pos - roll_start) / (roll_end - roll_start)
                vel = int(vel_base + progress * 60)
                notes.append(
                    Note(
                        pitch=_SNARE_PITCH,
                        velocity=min(127, vel),
                        start=pos,
                        duration=step * 0.8,
                    )
                )
                pos += step

    notes.sort(key=lambda n: n.start)
    return notes


# ---------------------------------------------------------------------------
# 808 bass patterns
# ---------------------------------------------------------------------------


def trap_808_pattern(
    bars: int = 4,
    bpb: int = 4,
    root: int = 36,
    style: str = "sustained",
) -> list[Note]:
    """Generate a trap 808 bass pattern.

    The 808 is the sub-bass backbone of trap.  Notes follow the kick
    rhythmically but sustain longer to fill out the low end.

    Parameters
    ----------
    bars:
        Number of bars to generate.
    bpb:
        Beats per bar.
    root:
        Root MIDI pitch for the 808 (default 36 = C2).
    style:
        Pattern style preset:

        ``"sustained"``
            Long held notes on root.  Whole notes or half notes that drone
            beneath the mix.
        ``"melodic"``
            Root with occasional 5th and octave jumps.  Glide-friendly
            intervals for pitched 808 lines.
        ``"staccato"``
            Short notes following the kick pattern for rhythmic, punchy
            bass.

    Returns
    -------
    list[Note]
        808 bass note events.

    Raises
    ------
    ValueError
        If *style* is not recognised.
    """
    valid_styles = {"sustained", "melodic", "staccato"}
    if style not in valid_styles:
        raise ValueError(
            f"style must be one of {sorted(valid_styles)}, got {style!r}"
        )

    notes: list[Note] = []

    if style == "sustained":
        # Long held notes: whole note per bar, following kick on beat 1.
        for bar in range(bars):
            bar_start = float(bar * bpb)
            notes.append(
                Note(
                    pitch=root,
                    velocity=110,
                    start=bar_start,
                    duration=float(bpb),  # entire bar
                )
            )

    elif style == "melodic":
        # Root with 5th and octave variation.  Pattern per 2 bars:
        #   Bar 1: root (whole note)
        #   Bar 2: root (half), 5th (quarter), octave (quarter)
        fifth = root + 7
        octave = root + 12
        for bar in range(bars):
            bar_start = float(bar * bpb)
            if bar % 2 == 0:
                # Root, whole note.
                notes.append(
                    Note(
                        pitch=root,
                        velocity=110,
                        start=bar_start,
                        duration=float(bpb),
                    )
                )
            else:
                # Root half, 5th quarter, octave quarter.
                notes.append(
                    Note(
                        pitch=root,
                        velocity=110,
                        start=bar_start,
                        duration=2.0,
                    )
                )
                notes.append(
                    Note(
                        pitch=min(127, fifth),
                        velocity=100,
                        start=bar_start + 2.0,
                        duration=1.0,
                    )
                )
                notes.append(
                    Note(
                        pitch=min(127, octave),
                        velocity=100,
                        start=bar_start + 3.0,
                        duration=1.0,
                    )
                )

    else:  # staccato
        # Short notes mirroring the dark kick pattern for rhythmic punch.
        kick_positions = [0.0, 1.5, 2.5]
        for bar in range(bars):
            bar_start = float(bar * bpb)
            for pos in kick_positions:
                notes.append(
                    Note(
                        pitch=root,
                        velocity=115,
                        start=bar_start + pos,
                        duration=0.5,
                    )
                )

    notes.sort(key=lambda n: n.start)
    return notes


# ---------------------------------------------------------------------------
# Auxiliary percussion
# ---------------------------------------------------------------------------


def trap_percs(
    bars: int = 4,
    bpb: int = 4,
) -> list[Note]:
    """Generate sparse trap auxiliary percussion.

    Very minimal: 2--4 hits per bar consisting of rimshot offbeat accents
    and an occasional cowbell.  Trap percussion is intentionally sparse to
    keep focus on the hi-hats, kick, and 808.

    Parameters
    ----------
    bars:
        Number of bars to generate.
    bpb:
        Beats per bar.

    Returns
    -------
    list[Note]
        Auxiliary percussion note events.
    """
    notes: list[Note] = []

    for bar in range(bars):
        bar_start = float(bar * bpb)

        # Rimshot on the "and" of beat 1 (0.5) -- subtle groove anchor.
        notes.append(
            Note(
                pitch=_RIMSHOT_PITCH,
                velocity=70,
                start=bar_start + 0.5,
                duration=0.15,
            )
        )

        # Rimshot on beat 3.5 (offbeat after snare) in every other bar.
        if bar % 2 == 0:
            notes.append(
                Note(
                    pitch=_RIMSHOT_PITCH,
                    velocity=65,
                    start=bar_start + 3.5,
                    duration=0.15,
                )
            )

        # Cowbell hit once every 4 bars on the "and" of beat 4 for flavour.
        if bar % 4 == 3:
            notes.append(
                Note(
                    pitch=_COWBELL_PITCH,
                    velocity=55,
                    start=bar_start + 3.5,
                    duration=0.2,
                )
            )

    notes.sort(key=lambda n: n.start)
    return notes


# ---------------------------------------------------------------------------
# Full beat assemblers
# ---------------------------------------------------------------------------


def full_trap_beat(
    bars: int = 4,
    bpb: int = 4,
    style: str = "dark",
) -> dict[str, list[Note]]:
    """Assemble a complete trap drum beat.

    Coordinates all drum elements into a single dict keyed by track name.
    The hi-hat pattern is generated by :class:`HiHatEngine` for full
    multi-resolution complexity.  The kick and 808 patterns are aligned
    so the 808 triggers with the kick.

    Parameters
    ----------
    bars:
        Number of bars.
    bpb:
        Beats per bar.
    style:
        Overall beat style passed to :func:`trap_kick` and
        :func:`trap_808_pattern`.  One of ``"dark"``, ``"bounce"``,
        ``"minimal"``.

    Returns
    -------
    dict[str, list[Note]]
        A dict with keys ``"kick"``, ``"snare"``, ``"808"``, ``"hihat"``,
        and ``"perc"``, each mapping to a list of :class:`Note` events.
        Ready to feed into ``DrumKit.render_pattern`` (kick/snare/hihat/perc)
        and ``Bass808.render_pattern`` (808).

    Raises
    ------
    ValueError
        If *style* is not recognised.
    """
    # Kick.
    kick = trap_kick(bars=bars, bpb=bpb, style=style)

    # Snare (half-time, with rolls every 4 bars).
    snare = trap_snare(bars=bars, bpb=bpb, add_rolls=True)

    # 808 bass: sustained style for dark, staccato for bounce, sustained
    # for minimal.
    if style == "bounce":
        bass_style = "staccato"
    elif style == "minimal":
        bass_style = "sustained"
    else:
        bass_style = "sustained"

    bass_808 = trap_808_pattern(bars=bars, bpb=bpb, style=bass_style)

    # Hi-hats via the engine.
    hihat_engine = HiHatEngine(
        bars=bars,
        bpm=70.0,
        base_division="16th",
        swing=0.15,
        humanize_timing_ms=5.0,
        humanize_velocity=10,
    )
    if style == "dark":
        hihat_pattern = hihat_engine.generate_dark_trap_pattern()
    else:
        hihat_pattern = hihat_engine.generate_trap_pattern()

    hihat_notes = hihat_pattern.all_notes

    # Auxiliary percussion.
    perc = trap_percs(bars=bars, bpb=bpb)

    return {
        "kick": kick,
        "snare": snare,
        "808": bass_808,
        "hihat": hihat_notes,
        "perc": perc,
    }


def half_time_beat(
    bars: int = 4,
    bpb: int = 4,
) -> dict[str, list[Note]]:
    """Assemble an extreme half-time trap beat for breakdowns and verses.

    Very stripped-back: kick on 1, snare on 3, minimal hats with wide open
    space.  No rolls, no triplets, no percussion.  Lets vocals and melody
    breathe.

    Parameters
    ----------
    bars:
        Number of bars.
    bpb:
        Beats per bar.

    Returns
    -------
    dict[str, list[Note]]
        A dict with keys ``"kick"``, ``"snare"``, ``"808"``, ``"hihat"``,
        and ``"perc"``, each mapping to a list of :class:`Note` events.
    """
    # Kick: beat 1 only.
    kick: list[Note] = []
    for bar in range(bars):
        bar_start = float(bar * bpb)
        kick.append(
            Note(
                pitch=_KICK_PITCH,
                velocity=115,
                start=bar_start,
                duration=0.25,
            )
        )

    # Snare: beat 3 only, no rolls.
    snare: list[Note] = []
    for bar in range(bars):
        bar_start = float(bar * bpb)
        snare.append(
            Note(
                pitch=_SNARE_PITCH,
                velocity=110,
                start=bar_start + 2.0,
                duration=0.5,
            )
        )

    # 808: sustained whole notes.
    bass_808 = trap_808_pattern(bars=bars, bpb=bpb, style="sustained")

    # Minimal hi-hats: 8th notes only, no swing, no embellishment.
    hihat_engine = HiHatEngine(
        bars=bars,
        bpm=70.0,
        base_division="8th",
        swing=0.0,
        humanize_timing_ms=3.0,
        humanize_velocity=5,
    )
    hihat_pattern = hihat_engine.generate_base(velocity_base=75)

    # Add a couple of open hats for atmosphere: on beat 4 every other bar.
    open_positions: list[float] = []
    for bar in range(bars):
        if bar % 2 == 1:
            open_positions.append(float(bar * bpb) + 3.0)

    if open_positions:
        hihat_pattern = hihat_engine.add_open_hats(
            hihat_pattern,
            positions=open_positions,
            velocity=80,
        )

    hihat_notes = hihat_pattern.all_notes

    # No percussion in half-time -- keep it clean.
    perc: list[Note] = []

    return {
        "kick": kick,
        "snare": snare,
        "808": bass_808,
        "hihat": hihat_notes,
        "perc": perc,
    }
