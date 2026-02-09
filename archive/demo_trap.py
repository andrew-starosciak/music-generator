"""SAINt JHN-style dark melodic trap beat.

70 BPM, C minor, half-time feel. Sparse but heavy.
808 does the work, melody sets the mood, percussion creates tension.

Structure:
  Intro (8 bars)   — filtered melody + atmospheric pad + sparse hats
  Verse (16 bars)  — full drums, 808 sustained, melody open
  Pre-Hook (4 bars) — hi-hat rolls build, riser, filter sweep
  Hook/Drop (16 bars) — everything: melodic 808 glides, complex hats, counter-melody
  Breakdown (8 bars) — strip to melody + 808 + pad
  Final Drop (16 bars) — full arrangement + extra intensity
  Outro (8 bars)   — fade out

Usage::

    python demo_trap.py              # writes output/demo_trap.wav
    python demo_trap.py --bpm 75
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import soundfile as sf

from engine.core.config import EngineConfig
from engine.core.types import AudioBuffer, Note
from engine.composition.arrangement import (
    Arrangement, Section, SectionType, Transition,
    render_riser, render_impact, render_reverse_crash,
)
from engine.composition.trap_patterns import (
    trap_kick, trap_snare, trap_808_pattern,
    trap_percs, full_trap_beat, half_time_beat,
)
from engine.composition.hihat_engine import HiHatEngine
from engine.composition.melody_gen import (
    saint_jhn_melody, dark_chords, dark_arp,
    DarkMelodyGenerator, MelodyConfig,
)
from engine.synthesis.trap808 import Bass808, preset_dark_trap
from engine.synthesis.drums import DrumKit, create_heavy_kit, create_sample_kit
from engine.synthesis.oscillators import midi_to_hz, render_sine, render_lfo
from engine.synthesis.envelope import (
    ADSREnvelope, render_adsr, apply_envelope,
)
from engine.synthesis.patches import render_dark_lead, render_dark_pad, render_pluck
from engine.synthesis.waveshaping import tube_saturation, soft_clip
from engine.synthesis.filters import MoogLadder, SVFilter
from engine.effects.chain import EffectsChain
from engine.effects.spatial import PlateReverb, Chorus, StereoDelay, StereoWidener
from engine.mixing.mixer import Mixer, Track, normalize


# ---------------------------------------------------------------------------
# Melody / pad rendering helpers
# ---------------------------------------------------------------------------

def _render_melody(
    notes: list[Note],
    total_samples: int,
    sample_rate: int,
    bpm: float,
    timbre: str = "bell",
) -> np.ndarray:
    """Render a melody line with rich synthesis patches."""
    out = np.zeros(total_samples, dtype=np.float64)
    beats_to_sec = 60.0 / bpm

    for note in notes:
        start = int(note.start * beats_to_sec * sample_rate)
        dur_sec = note.duration * beats_to_sec
        dur_samp = int(dur_sec * sample_rate)
        if start >= total_samples or dur_samp <= 0:
            continue

        freq = midi_to_hz(note.pitch)

        if timbre == "bell":
            # Dark lead: detuned saws + wavetable + FM bell transient + filter sweep
            tone = render_dark_lead(freq, dur_samp, sample_rate,
                                    brightness=0.7, decay_ms=350.0).astype(np.float64)
        elif timbre == "pluck":
            # Pluck: bright attack decaying to warmth via wavetable position envelope
            tone = render_pluck(freq, dur_samp, sample_rate,
                                brightness=0.8, decay_ms=400.0).astype(np.float64)
        else:
            # Simple sine fallback
            sine, _ = render_sine(freq, dur_samp, sample_rate)
            tone = sine.astype(np.float64)

        # Velocity
        tone = tone * (note.velocity / 127.0)

        end = min(start + dur_samp, total_samples)
        out[start:end] += tone[:end - start]

    return out.astype(np.float32)


def _render_pad(
    chord_notes: list[Note],
    total_samples: int,
    sample_rate: int,
    bpm: float,
) -> np.ndarray:
    """Render sustained pad chords — wavetable morphing + chorus + reverb."""
    out = np.zeros(total_samples, dtype=np.float64)
    beats_to_sec = 60.0 / bpm

    for note in chord_notes:
        start = int(note.start * beats_to_sec * sample_rate)
        dur_sec = note.duration * beats_to_sec
        dur_samp = int(dur_sec * sample_rate)
        if start >= total_samples or dur_samp <= 0:
            continue

        freq = midi_to_hz(note.pitch)

        # Rich dark pad: 4-layer wavetable with chorus + reverb baked in
        tone = render_dark_pad(freq, dur_samp, sample_rate,
                               morph_rate=0.12, reverb_decay=2.0).astype(np.float64)

        # Slow attack, long sustain envelope
        env = render_adsr(
            ADSREnvelope(attack=0.4, decay=0.5, sustain=0.7, release=1.5),
            dur_sec, sample_rate,
        )
        if len(env) < dur_samp:
            env = np.pad(env, (0, dur_samp - len(env)))
        tone = tone * env[:dur_samp] * (note.velocity / 127.0)

        end = min(start + dur_samp, total_samples)
        out[start:end] += tone[:end - start]

    return out.astype(np.float32)


# ---------------------------------------------------------------------------
# Sidechain
# ---------------------------------------------------------------------------

def _sidechain(target: np.ndarray, trigger: np.ndarray, sr: int,
               attack_ms: float = 2.0, release_ms: float = 150.0,
               duck_db: float = -4.0) -> np.ndarray:
    """Gentle sidechain ducking."""
    length = min(len(target), len(trigger))
    att = math.exp(-1.0 / (attack_ms * 0.001 * sr))
    rel = math.exp(-1.0 / (release_ms * 0.001 * sr))

    abs_t = np.abs(trigger[:length].astype(np.float64))
    env = np.zeros(length, dtype=np.float64)
    e = 0.0
    for i in range(length):
        s = abs_t[i]
        if s > e:
            e = att * e + (1 - att) * s
        else:
            e = rel * e + (1 - rel) * s
        env[i] = e

    thr_lin = 10 ** (-15.0 / 20.0)
    duck_lin = 10 ** (duck_db / 20.0)
    mask = env > thr_lin
    gain = np.ones(length, dtype=np.float64)
    gain[mask] = duck_lin + (1.0 - duck_lin) * (1.0 - np.minimum(env[mask] / np.max(env + 1e-10), 1.0))

    return (target[:length].astype(np.float64) * gain).astype(np.float32)


# ---------------------------------------------------------------------------
# Main render
# ---------------------------------------------------------------------------

def render_trap_beat(
    bpm: float = 70.0,
    sample_rate: int = 44100,
    seed: int = 42,
) -> AudioBuffer:
    """Render a complete SAINt JHN-style dark trap beat."""

    config = EngineConfig(sample_rate=sample_rate, bpm=bpm)
    bpb = config.time_signature[0]
    beats_to_sec = 60.0 / bpm

    # ---- Build arrangement ----
    arr = Arrangement(config)
    arr.add_section(Section("intro", SectionType.INTRO, 8, {}, intensity=0.3))
    arr.add_section(Section("verse", SectionType.VERSE, 16, {}, intensity=0.6),
                    Transition("crossfade", 4.0))
    arr.add_section(Section("pre_hook", SectionType.BUILD, 4, {}, intensity=0.8),
                    Transition("fill", 2.0))
    arr.add_section(Section("hook", SectionType.DROP, 16, {}, intensity=1.0),
                    Transition("riser", 8.0))
    arr.add_section(Section("breakdown", SectionType.BREAKDOWN, 8, {}, intensity=0.35),
                    Transition("cut"))
    arr.add_section(Section("final_drop", SectionType.DROP, 16, {}, intensity=1.0),
                    Transition("riser", 8.0))
    arr.add_section(Section("outro", SectionType.OUTRO, 8, {}, intensity=0.2),
                    Transition("crossfade", 4.0))

    timeline = arr.get_timeline()
    total_samples = arr.total_samples
    total_sec = total_samples / sample_rate

    print(f"SAINt JHN Dark Trap: {arr.total_bars} bars at {bpm} BPM ({total_sec:.1f}s)")
    for e in timeline:
        print(f"  {e['name']:15s} {e['section_type']:12s} bars={e['bars']:2d} intensity={e['intensity']:.1f}")

    section_map = {e["name"]: e for e in timeline}

    # ---- Generate melody (seed-based for consistency) ----
    print("\n  [1/8] Generating melodies...")
    root = 48  # C3
    melody_notes = saint_jhn_melody(root=root, bars=8, bpm=bpm, seed=seed)
    chords = dark_chords(root=root, bars=8, bpm=bpm)

    gen = DarkMelodyGenerator(MelodyConfig(
        root=root, scale_type="harmonic_minor", bars=8, bpm=bpm,
        note_density=0.3, darkness=0.8, seed=seed + 1,
    ))
    counter = gen.generate_counter_melody(melody_notes)
    arp_notes = dark_arp(root=root + 12, bars=8, bpm=bpm, seed=seed + 2)

    # ---- Generate drum patterns ----
    print("  [2/8] Generating drum patterns...")
    # Per-section drum + 808 patterns
    drum_patterns: dict[str, dict] = {}

    # Intro: just sparse hats
    intro_hh = HiHatEngine(bars=8, bpm=bpm, base_division="8th", swing=0.1)
    intro_pat = intro_hh.generate_base(velocity_base=70)
    drum_patterns["intro"] = {"hihat": intro_pat.all_notes}

    # Verse: full trap beat
    verse_beat = full_trap_beat(bars=16, bpb=bpb, style="dark")
    drum_patterns["verse"] = verse_beat

    # Pre-hook: building hats
    pre_hh = HiHatEngine(bars=4, bpm=bpm, base_division="16th", swing=0.15)
    pre_pat = pre_hh.generate_base()
    pre_pat = pre_hh.add_rolls(pre_pat, positions=[14.0, 15.0], subdivision="32nd",
                                length_beats=1.0, velocity_curve="crescendo")
    drum_patterns["pre_hook"] = {
        "kick": trap_kick(4, bpb, "dark"),
        "snare": trap_snare(4, bpb, add_rolls=True),
        "hihat": pre_pat.all_notes,
    }

    # Hook: full complex beat
    hook_beat = full_trap_beat(bars=16, bpb=bpb, style="dark")
    drum_patterns["hook"] = hook_beat

    # Breakdown: half-time
    drum_patterns["breakdown"] = half_time_beat(bars=8, bpb=bpb)

    # Final drop: full beat
    final_beat = full_trap_beat(bars=16, bpb=bpb, style="dark")
    drum_patterns["final_drop"] = final_beat

    # Outro: sparse
    outro_hh = HiHatEngine(bars=8, bpm=bpm, base_division="8th", swing=0.1)
    drum_patterns["outro"] = {"hihat": outro_hh.generate_base(velocity_base=60).all_notes}

    # ---- 808 patterns ----
    print("  [3/8] Generating 808 patterns...")
    bass808 = preset_dark_trap(sample_rate)

    e808_patterns: dict[str, list[Note]] = {}
    e808_patterns["intro"] = trap_808_pattern(8, bpb, root=36, style="sustained")
    e808_patterns["verse"] = trap_808_pattern(16, bpb, root=36, style="sustained")
    e808_patterns["pre_hook"] = trap_808_pattern(4, bpb, root=36, style="sustained")
    e808_patterns["hook"] = trap_808_pattern(16, bpb, root=36, style="melodic")
    e808_patterns["breakdown"] = trap_808_pattern(8, bpb, root=36, style="sustained")
    e808_patterns["final_drop"] = trap_808_pattern(16, bpb, root=36, style="melodic")
    e808_patterns["outro"] = trap_808_pattern(8, bpb, root=36, style="sustained")

    # ---- Render drums ----
    print("  [4/8] Rendering drums...")
    # Use sample-based drums for professional quality
    samples_dir = Path("samples/808")
    if samples_dir.exists():
        kit = create_sample_kit(samples_dir, sample_rate)
        print("         (using sample-based 808 kit)")
    else:
        kit = create_heavy_kit(sample_rate)
        print("         (using synthesized kit — run `python -m engine.synthesis.sample_gen` for better samples)")
    drum_audio = np.zeros(total_samples, dtype=np.float32)
    kick_audio = np.zeros(total_samples, dtype=np.float32)

    for name, entry in section_map.items():
        patterns = drum_patterns.get(name, {})
        if not patterns:
            continue
        sec_samples = entry["end_sample"] - entry["start_sample"]
        s = entry["start_sample"]

        # Merge all drum notes (except 808)
        all_drum_notes = []
        for track, notes in patterns.items():
            if track != "808":
                all_drum_notes.extend(notes)

        if all_drum_notes:
            rendered = kit.render_pattern(all_drum_notes, sec_samples, bpm)
            e = min(s + len(rendered), total_samples)
            drum_audio[s:e] += rendered[:e - s]

        # Extract kick for sidechain
        kick_notes = [n for n in all_drum_notes if n.pitch in (35, 36)]
        if kick_notes:
            kick_rendered = kit.render_pattern(kick_notes, sec_samples, bpm)
            e = min(s + len(kick_rendered), total_samples)
            kick_audio[s:e] += kick_rendered[:e - s]

    # ---- Render 808 ----
    print("  [5/8] Rendering 808 bass...")
    e808_audio = np.zeros(total_samples, dtype=np.float32)

    for name, entry in section_map.items():
        notes = e808_patterns.get(name, [])
        if not notes:
            continue
        sec_samples = entry["end_sample"] - entry["start_sample"]
        s = entry["start_sample"]

        # Get kick notes for this section for ducking
        sec_kicks = [n for n in drum_patterns.get(name, {}).get("kick", [])
                     if n.pitch in (35, 36)]
        if sec_kicks:
            rendered = bass808.render_with_kick(notes, sec_kicks, sec_samples, bpm, duck_db=-5.0)
        else:
            rendered = bass808.render_pattern(notes, sec_samples, bpm)

        e = min(s + len(rendered), total_samples)
        e808_audio[s:e] += rendered[:e - s]

    # ---- Render melody layers ----
    print("  [6/8] Rendering melodies and pads...")

    # Repeat melody/chords across sections (8-bar loops)
    def _tile_notes(notes: list[Note], section_bars: int, loop_bars: int = 8) -> list[Note]:
        """Tile a note pattern to fill a section."""
        from engine.composition.sequencer import repeat_pattern
        reps = max(1, section_bars // loop_bars)
        loop_beats = loop_bars * bpb
        return repeat_pattern(notes, reps, offset_beats=loop_beats)

    melody_audio = np.zeros(total_samples, dtype=np.float32)
    pad_audio = np.zeros(total_samples, dtype=np.float32)
    counter_audio = np.zeros(total_samples, dtype=np.float32)
    arp_audio = np.zeros(total_samples, dtype=np.float32)

    for name, entry in section_map.items():
        sec_samples = entry["end_sample"] - entry["start_sample"]
        sec_bars = entry["bars"]
        s = entry["start_sample"]
        intensity = entry["intensity"]

        # Melody — all sections except pre_hook
        if name != "pre_hook":
            mel = _tile_notes(melody_notes, sec_bars)
            rendered = _render_melody(mel, sec_samples, sample_rate, bpm, "bell")

            # Filter based on intensity
            if intensity < 0.5:
                ladder = MoogLadder(sample_rate)
                cutoff = 800.0 + intensity * 4000.0
                rendered = ladder.process(rendered, cutoff_hz=cutoff, resonance=0.2)

            e = min(s + len(rendered), total_samples)
            melody_audio[s:e] += rendered[:e - s]

        # Pad — verse, hook, breakdown, final drop
        if name in ("verse", "hook", "breakdown", "final_drop"):
            pad_notes = _tile_notes(chords, sec_bars)
            rendered = _render_pad(pad_notes, sec_samples, sample_rate, bpm)
            e = min(s + len(rendered), total_samples)
            pad_audio[s:e] += rendered[:e - s]

        # Counter-melody — hook and final drop only
        if name in ("hook", "final_drop"):
            cnt = _tile_notes(counter, sec_bars)
            rendered = _render_melody(cnt, sec_samples, sample_rate, bpm, "pluck")
            e = min(s + len(rendered), total_samples)
            counter_audio[s:e] += rendered[:e - s]

        # Arp — hook and final drop
        if name in ("hook", "final_drop"):
            arp = _tile_notes(arp_notes, sec_bars)
            rendered = _render_melody(arp, sec_samples, sample_rate, bpm, "bell")
            rendered = rendered * 0.3  # subtle
            e = min(s + len(rendered), total_samples)
            arp_audio[s:e] += rendered[:e - s]

    # ---- Transitions ----
    print("  [7/8] Rendering transitions...")
    fx_audio = np.zeros(total_samples, dtype=np.float32)

    for name, entry in section_map.items():
        s = entry["start_sample"]
        # Riser before drops
        if name in ("hook", "final_drop"):
            riser = render_riser(8.0, config, start_freq=150.0, end_freq=6000.0)
            rs = s - len(riser)
            if rs >= 0:
                e = min(rs + len(riser), total_samples)
                fx_audio[rs:e] += riser[:e - rs] * 0.5

            impact = render_impact(config, freq=35.0, decay=2.0)
            e = min(s + len(impact), total_samples)
            if e > s:
                fx_audio[s:e] += impact[:e - s] * 0.6

        # Reverse crash before verse
        if name == "verse":
            crash = render_reverse_crash(4.0, config)
            cs = s - len(crash)
            if cs >= 0:
                e = min(cs + len(crash), total_samples)
                fx_audio[cs:e] += crash[:e - cs] * 0.35

    # ---- Mix ----
    print("  [8/8] Mixing and mastering...")

    # Apply processing per channel using spatial effects
    # Melody: plate reverb for depth
    mel_reverb = PlateReverb(sample_rate, decay=1.8, damping=0.5, mix=0.30, room_size=0.8)
    melody_processed = mel_reverb.process(melody_audio)

    # Pad: heavy plate reverb for atmosphere
    pad_reverb = PlateReverb(sample_rate, decay=3.0, damping=0.3, mix=0.50, room_size=1.2)
    pad_processed = pad_reverb.process(pad_audio)

    # Counter-melody: stereo delay for rhythmic interest + reverb
    counter_delay = StereoDelay(sample_rate, delay_l_ms=3 * beats_to_sec * 1000 / 4,
                                delay_r_ms=3 * beats_to_sec * 1000 / 2,
                                feedback=0.25, mix=0.25)
    counter_stereo = counter_delay.process(counter_audio)  # -> (2, N)
    counter_processed = (counter_stereo[0] + counter_stereo[1]) * 0.5  # mix to mono for now

    # Arp: chorus for width and shimmer
    arp_chorus = Chorus(sample_rate, num_voices=3, rate_hz=1.2, depth_ms=2.5, mix=0.4)
    arp_stereo = arp_chorus.process(arp_audio)  # -> (2, N)
    arp_processed_l = arp_stereo[0]
    arp_processed_r = arp_stereo[1]

    # Sidechain melodics to kick+808
    trigger = kick_audio * 0.7 + e808_audio * 0.3
    melody_processed = _sidechain(melody_processed, trigger, sample_rate,
                                   attack_ms=3.0, release_ms=200.0, duck_db=-3.0)
    pad_processed = _sidechain(pad_processed, trigger, sample_rate,
                                attack_ms=5.0, release_ms=250.0, duck_db=-2.5)

    # Final mix levels
    mix_mono = (
        drum_audio * 0.80
        + e808_audio * 0.90
        + melody_processed * 0.45
        + pad_processed * 0.25
        + counter_processed * 0.20
        + fx_audio * 0.30
    )

    # Stereo: main mono mix + stereo elements
    stereo = np.zeros((2, total_samples), dtype=np.float32)
    stereo[0] = mix_mono
    stereo[1] = mix_mono
    # Add stereo arp (panned)
    stereo[0] += arp_processed_l * 0.15
    stereo[1] += arp_processed_r * 0.15
    # Stereo widen the full mix
    widener = StereoWidener(sample_rate, width=1.3, haas_delay_ms=0.4)
    stereo = widener.process(stereo)

    stereo_buf = AudioBuffer(data=stereo, sample_rate=sample_rate)

    # Master chain: gentle for dark trap (not over-compressed)
    master = (
        EffectsChain(sample_rate)
        .add_highpass(cutoff_hz=25.0)
        .add_compressor(threshold_db=-10.0, ratio=3.0, attack_ms=5.0, release_ms=100.0)
        .add_gain(gain_db=1.5)
        .add_limiter(threshold_db=-1.0, release_ms=100.0)
    )

    mastered = master.process(stereo_buf)
    mastered = normalize(mastered, target_db=-1.0)

    return mastered


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="SAINt JHN-style dark trap beat")
    parser.add_argument("--bpm", type=float, default=70.0)
    parser.add_argument("--sr", type=int, default=44100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("-o", "--output", default="output/demo_trap.wav")
    args = parser.parse_args()

    result = render_trap_beat(bpm=args.bpm, sample_rate=args.sr, seed=args.seed)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    data = result.data
    if data.ndim == 2:
        data = data.T
    sf.write(str(out_path), data, result.sample_rate, subtype="PCM_24")

    peak = np.max(np.abs(data))
    rms = np.sqrt(np.mean(data**2))
    print(f"\nDone! {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")
    print(f"  Peak: {20 * np.log10(peak + 1e-10):.1f} dBFS")
    print(f"  RMS:  {20 * np.log10(rms + 1e-10):.1f} dBFS")
    print(f"  Duration: {len(data) / result.sample_rate:.1f}s")


if __name__ == "__main__":
    main()
