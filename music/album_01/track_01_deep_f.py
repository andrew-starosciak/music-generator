"""Track 01 — Deep F

Deadmau5-style progressive deep bass. F minor, 125 BPM.
Ultra sub bass at the core. Everything else serves the bass.

Structure (48 bars, ~92 seconds):
  Intro (8 bars)      — filtered pad slowly opening, sparse hats
  Bass Intro (8 bars) — ultra sub enters on F1, kick 4-on-floor
  Build (8 bars)      — filter sweep 300Hz->4kHz, hats intensify
  Drop (16 bars)      — full arrangement, bass dominant, deep glides
  Outro (8 bars)      — filter closes, bass sustains, fade
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from engine.core.config import EngineConfig
from engine.core.types import AudioBuffer, Note
from engine.composition.arrangement import (
    Arrangement, Section, SectionType, Transition,
    render_riser, render_impact, render_reverse_crash,
)
from engine.synthesis.drums import create_heavy_kit, create_sample_kit
from engine.synthesis.filters import MoogLadder
from engine.effects.chain import EffectsChain
from engine.effects.spatial import PlateReverb, Chorus, StereoDelay, StereoWidener
from engine.mixing.mixer import normalize

from music._defaults import ultra_sub, sidechain_pump, master_chain, MIX_LEVELS
from music._render import (
    render_melody, render_pad, render_for_sections,
    extract_kick, filter_sweep, write_track, write_stems,
)
from music.album_01 import BPM, SAMPLE_RATE


# ---------------------------------------------------------------------------
# F minor MIDI reference
# ---------------------------------------------------------------------------
F1, G1, Ab1, Bb1 = 29, 31, 32, 34
C2, Db2, Eb2, F2 = 36, 37, 39, 41
C1, Db1, Eb1 = 24, 25, 27


# ---------------------------------------------------------------------------
# Bass patterns
# ---------------------------------------------------------------------------

def _bass_intro(bars: int, bpb: int) -> list[Note]:
    """Sustained F1 notes — pure weight, no movement."""
    return [Note(pitch=F1, velocity=120, start=bar * bpb, duration=4.0)
            for bar in range(bars)]


def _bass_build(bars: int, bpb: int) -> list[Note]:
    """F1 -> Ab1 -> Bb1 -> F1, notes get shorter as tension builds."""
    notes = []
    pitches = [F1, Ab1, Bb1, F1]
    for rep in range(bars // 4):
        base = rep * 4 * bpb
        dur = 4.0 if rep == 0 else 3.0
        for i, pitch in enumerate(pitches):
            notes.append(Note(pitch=pitch, velocity=120,
                              start=base + i * 4.0, duration=dur))
    return notes


def _bass_drop(bars: int, bpb: int) -> list[Note]:
    """Deep sub glides — F1, Eb1, Db1, C1. Maximum physical impact."""
    notes = []
    for rep in range(bars // 4):
        b = rep * 4 * bpb
        notes.extend([
            Note(pitch=F1,  velocity=127, start=b + 0.0,  duration=3.5),
            Note(pitch=F1,  velocity=100, start=b + 3.5,  duration=0.5),
            Note(pitch=Eb1, velocity=120, start=b + 4.0,  duration=2.0),
            Note(pitch=Db1, velocity=115, start=b + 6.0,  duration=2.0),
            Note(pitch=C1,  velocity=127, start=b + 8.0,  duration=3.0),
            Note(pitch=C1,  velocity=100, start=b + 11.0, duration=0.5),
            Note(pitch=Eb1, velocity=105, start=b + 11.5, duration=0.5),
            Note(pitch=F1,  velocity=120, start=b + 12.0, duration=2.0),
            Note(pitch=Eb1, velocity=110, start=b + 14.0, duration=1.0),
            Note(pitch=F1,  velocity=115, start=b + 15.0, duration=1.0),
        ])
    return notes


def _bass_outro(bars: int, bpb: int) -> list[Note]:
    """Sustained F1 fading out."""
    notes = [Note(pitch=F1, velocity=110, start=bar * bpb, duration=4.0)
             for bar in range(min(4, bars))]
    if bars > 4:
        notes.append(Note(pitch=F1, velocity=100,
                          start=4 * bpb, duration=(bars - 4) * bpb))
    return notes


# ---------------------------------------------------------------------------
# Pad chords: Fm -> Db -> Ab -> Eb
# ---------------------------------------------------------------------------

def _pad_chords(bars: int, bpb: int) -> list[Note]:
    chords = [
        [53, 56, 60],  # Fm
        [49, 53, 56],  # Db
        [56, 60, 63],  # Ab
        [51, 55, 58],  # Eb
    ]
    notes = []
    for rep in range(max(1, bars // 4)):
        for ci, chord in enumerate(chords):
            bar_idx = rep * 4 + ci
            if bar_idx >= bars:
                break
            beat = bar_idx * bpb
            for pitch in chord:
                notes.append(Note(pitch=pitch, velocity=80,
                                  start=beat, duration=4.0))
    return notes


# ---------------------------------------------------------------------------
# Melody (drop only): F4 -> Eb4 -> Db4 -> C4
# ---------------------------------------------------------------------------

def _drop_melody(bars: int, bpb: int) -> list[Note]:
    motif = [(65, 0.0, 1.5), (63, 4.0, 1.5), (61, 10.0, 2.0), (60, 14.0, 2.0)]
    notes = []
    for rep in range(max(1, bars // 4)):
        base = rep * 4 * bpb
        for pitch, start, dur in motif:
            notes.append(Note(pitch=pitch, velocity=70,
                              start=base + start, duration=dur))
    return notes


# ---------------------------------------------------------------------------
# Drum patterns
# ---------------------------------------------------------------------------

def _four_on_floor(bars: int, bpb: int) -> list[Note]:
    return [Note(pitch=36, velocity=110, start=bar * bpb + beat, duration=0.5)
            for bar in range(bars) for beat in range(bpb)]


def _hihat_sparse(bars: int, bpb: int) -> list[Note]:
    notes = []
    for bar in range(bars):
        for eighth in range(bpb * 2):
            vel = 70 if eighth % 2 == 0 else 55
            notes.append(Note(pitch=42, velocity=vel,
                              start=bar * bpb + eighth * 0.5, duration=0.25))
    return notes


def _hihat_building(bars: int, bpb: int, seed: int = 42) -> list[Note]:
    rng = np.random.RandomState(seed)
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


def _hihat_drop(bars: int, bpb: int, seed: int = 42) -> list[Note]:
    rng = np.random.RandomState(seed)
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


# ---------------------------------------------------------------------------
# Render
# ---------------------------------------------------------------------------

def render(bpm: float = BPM, sample_rate: int = SAMPLE_RATE, seed: int = 42) -> AudioBuffer:
    """Render the full track. Returns AudioBuffer."""

    config = EngineConfig(sample_rate=sample_rate, bpm=bpm)
    bpb = config.time_signature[0]
    beats_to_sec = 60.0 / bpm

    # -- Arrangement --
    arr = Arrangement(config)
    arr.add_section(Section("intro", SectionType.INTRO, 8, {}, intensity=0.2))
    arr.add_section(Section("bass_intro", SectionType.VERSE, 8, {}, intensity=0.5),
                    Transition("crossfade", 4.0))
    arr.add_section(Section("build", SectionType.BUILD, 8, {}, intensity=0.7),
                    Transition("crossfade", 4.0))
    arr.add_section(Section("drop", SectionType.DROP, 16, {}, intensity=1.0),
                    Transition("riser", 8.0))
    arr.add_section(Section("outro", SectionType.OUTRO, 8, {}, intensity=0.3),
                    Transition("crossfade", 4.0))

    timeline = arr.get_timeline()
    total_samples = arr.total_samples
    section_map = {e["name"]: e for e in timeline}

    print(f"Track 01 — Deep F: {arr.total_bars} bars at {bpm} BPM ({total_samples / sample_rate:.1f}s)")
    for e in timeline:
        print(f"  {e['name']:15s} {e['section_type']:12s} bars={e['bars']:2d} intensity={e['intensity']:.1f}")

    # -- Patterns --
    bass_patterns = {
        "bass_intro": _bass_intro(8, bpb),
        "build": _bass_build(8, bpb),
        "drop": _bass_drop(16, bpb),
        "outro": _bass_outro(8, bpb),
    }

    drum_patterns = {
        "intro": _hihat_sparse(8, bpb),
        "bass_intro": _four_on_floor(8, bpb) + _hihat_sparse(8, bpb),
        "build": _four_on_floor(8, bpb) + _hihat_building(8, bpb, seed),
        "drop": _four_on_floor(16, bpb) + _hihat_drop(16, bpb, seed),
        "outro": _hihat_sparse(8, bpb),
    }

    pad_patterns = {name: _pad_chords(entry["bars"], bpb) for name, entry in section_map.items()}
    melody_patterns = {"drop": _drop_melody(16, bpb)}

    # -- Load drum kit --
    print("\n  [1/7] Loading drums...")
    samples_dir = Path("samples/808")
    if samples_dir.exists():
        kit = create_sample_kit(samples_dir, sample_rate)
        print("         (sample-based 808 kit)")
    else:
        kit = create_heavy_kit(sample_rate)
        print("         (synthesized kit)")

    # -- Render drums --
    print("  [2/7] Rendering drums...")
    drum_audio = render_for_sections(
        section_map, drum_patterns,
        lambda notes, n, bpm: kit.render_pattern(notes, n, bpm),
        total_samples, bpm,
    )
    kick_audio = extract_kick(section_map, drum_patterns, kit, total_samples, bpm)

    # -- Render bass --
    print("  [3/7] Rendering ultra sub bass...")
    bass808 = ultra_sub(sample_rate)
    bass_audio = render_for_sections(
        section_map, bass_patterns,
        lambda notes, n, bpm: bass808.render_pattern(notes, n, bpm),
        total_samples, bpm,
    )

    # -- Render pads with per-section filter --
    print("  [4/7] Rendering pads...")
    pad_audio = np.zeros(total_samples, dtype=np.float32)

    filter_config = {
        "intro":      (200.0, 800.0),
        "bass_intro": (800.0, 1500.0),
        "build":      (300.0, 4000.0),
        "drop":       (5000.0, 5000.0),
        "outro":      (3000.0, 300.0),
    }

    for name, entry in section_map.items():
        notes = pad_patterns.get(name, [])
        if not notes:
            continue
        sec_samples = entry["end_sample"] - entry["start_sample"]
        s = entry["start_sample"]

        rendered = render_pad(notes, sec_samples, sample_rate, bpm)

        start_hz, end_hz = filter_config.get(name, (5000.0, 5000.0))
        if start_hz != end_hz:
            rendered = filter_sweep(rendered, sample_rate, start_hz, end_hz, resonance=0.3)
        else:
            ladder = MoogLadder(sample_rate)
            rendered = ladder.process(rendered, cutoff_hz=start_hz, resonance=0.15)

        e = min(s + len(rendered), total_samples)
        pad_audio[s:e] += rendered[:e - s]

    # -- Render melody --
    print("  [5/7] Rendering melody...")
    melody_audio = np.zeros(total_samples, dtype=np.float32)
    for name, entry in section_map.items():
        notes = melody_patterns.get(name, [])
        if not notes:
            continue
        sec_samples = entry["end_sample"] - entry["start_sample"]
        s = entry["start_sample"]
        rendered = render_melody(notes, sec_samples, sample_rate, bpm, "pluck")
        mel_reverb = PlateReverb(sample_rate, decay=2.5, damping=0.4, mix=0.45, room_size=1.0)
        rendered = mel_reverb.process(rendered)
        e = min(s + len(rendered), total_samples)
        melody_audio[s:e] += rendered[:e - s]

    # -- Transitions --
    print("  [6/7] Rendering FX...")
    fx_audio = np.zeros(total_samples, dtype=np.float32)

    drop_s = section_map["drop"]["start_sample"]
    riser = render_riser(8.0, config, start_freq=100.0, end_freq=4000.0)
    rs = drop_s - len(riser)
    if rs >= 0:
        re = min(rs + len(riser), total_samples)
        fx_audio[rs:re] += riser[:re - rs] * 0.4

    impact = render_impact(config, freq=30.0, decay=2.5)
    de = min(drop_s + len(impact), total_samples)
    if de > drop_s:
        fx_audio[drop_s:de] += impact[:de - drop_s] * 0.5

    bass_intro_s = section_map["bass_intro"]["start_sample"]
    crash = render_reverse_crash(4.0, config)
    cs = bass_intro_s - len(crash)
    if cs >= 0:
        ce = min(cs + len(crash), total_samples)
        fx_audio[cs:ce] += crash[:ce - cs] * 0.25

    # -- Mix --
    print("  [7/7] Mixing and mastering...")

    # Sidechain pump
    pump_gain = np.ones(total_samples, dtype=np.float32)
    for name, depth in [("bass_intro", -6.0), ("build", -6.0), ("drop", -10.0)]:
        entry = section_map[name]
        s = entry["start_sample"]
        sec_samples = entry["end_sample"] - s
        sec_pump = sidechain_pump(bpm, sec_samples, sample_rate, depth_db=depth)
        e = min(s + sec_samples, total_samples)
        pump_gain[s:e] = sec_pump[:e - s]

    pad_pumped = pad_audio * pump_gain
    melody_pumped = melody_audio * pump_gain

    # Pad spatial
    pad_reverb = PlateReverb(sample_rate, decay=3.5, damping=0.3, mix=0.40, room_size=1.2)
    pad_processed = pad_reverb.process(pad_pumped)

    # Fades
    intro_entry = section_map["intro"]
    fade_in_len = (intro_entry["end_sample"] - intro_entry["start_sample"]) // 2
    if fade_in_len > 0:
        s = intro_entry["start_sample"]
        drum_audio[s:s + fade_in_len] *= np.linspace(0, 1, fade_in_len, dtype=np.float32)

    outro_entry = section_map["outro"]
    fade_len = outro_entry["end_sample"] - outro_entry["start_sample"]
    if fade_len > 0:
        s = outro_entry["start_sample"]
        e = min(s + fade_len, total_samples)
        n = e - s
        fade = np.linspace(1, 0, n, dtype=np.float32)
        drum_audio[s:e] *= fade
        pad_processed[s:e] *= fade
        melody_pumped[s:e] *= fade
        fx_audio[s:e] *= fade
        bass_audio[s:e] *= np.linspace(1, 0.3, n, dtype=np.float32)

    # Stereo mix
    lvl = MIX_LEVELS
    stereo = np.zeros((2, total_samples), dtype=np.float32)

    # Bass + kick: mono centre
    stereo[0] += bass_audio * lvl["bass"] + drum_audio * lvl["drums"]
    stereo[1] += bass_audio * lvl["bass"] + drum_audio * lvl["drums"]

    # Pad: chorus for width
    pad_chorus = Chorus(sample_rate, num_voices=3, rate_hz=0.3, depth_ms=3.0, mix=0.35)
    pad_stereo = pad_chorus.process(pad_processed)
    stereo[0] += pad_stereo[0] * lvl["pad"]
    stereo[1] += pad_stereo[1] * lvl["pad"]

    # Melody: stereo delay
    mel_delay = StereoDelay(sample_rate,
                            delay_l_ms=3 * beats_to_sec * 1000 / 4,
                            delay_r_ms=3 * beats_to_sec * 1000 / 2,
                            feedback=0.2, mix=0.3)
    mel_stereo = mel_delay.process(melody_pumped)
    stereo[0] += mel_stereo[0] * lvl["melody"]
    stereo[1] += mel_stereo[1] * lvl["melody"]

    # FX: centre
    stereo[0] += fx_audio * lvl["fx"]
    stereo[1] += fx_audio * lvl["fx"]

    # Widen
    widener = StereoWidener(sample_rate, width=1.2, haas_delay_ms=0.3)
    stereo = widener.process(stereo)

    stereo_buf = AudioBuffer(data=stereo, sample_rate=sample_rate)

    # Master
    mastered = master_chain(sample_rate).process(stereo_buf)
    mastered = normalize(mastered, target_db=-0.5)
    return mastered


def stems(bpm: float = BPM, sample_rate: int = SAMPLE_RATE, seed: int = 42) -> dict[str, np.ndarray]:
    """Return individual stems as a dict for export."""
    # For now, re-render and capture. Can be optimized later.
    # This is a placeholder — full implementation would cache during render.
    return {}


# ---------------------------------------------------------------------------
# Standalone entry
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Track 01 — Deep F")
    parser.add_argument("--bpm", type=float, default=BPM)
    parser.add_argument("--sr", type=int, default=SAMPLE_RATE)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("-o", "--output", default="output/album_01/track_01_deep_f/master.wav")
    args = parser.parse_args()

    result = render(bpm=args.bpm, sample_rate=args.sr, seed=args.seed)
    write_track(result, args.output)
