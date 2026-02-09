"""Ultra sub — final preset combining user picks: 6s decay, 150ms glide, subtle thump."""
from pathlib import Path
import numpy as np
import soundfile as sf
from engine.core.types import Note
from engine.synthesis.trap808 import Bass808
from engine.synthesis.drums import create_sample_kit, create_heavy_kit

SR = 44100
OUT = Path("output/preview_bass")
OUT.mkdir(parents=True, exist_ok=True)


def make_ultra_sub(sr: int = 44100) -> Bass808:
    """Ultra sub preset — pure sine, 6s decay, smooth glide, subtle thump."""
    b = Bass808(sr)
    b.amp_decay_ms = 6000.0         # infinite feel
    b.osc2_mix = 0.0                # pure sine
    b.saturation_drive = 0.0        # no saturation
    b.pitch_env_semitones = 1.0     # subtle thump
    b.pitch_env_decay_ms = 15.0     # fast pitch settle
    b.glide_time_ms = 150.0         # smooth glide
    b.sub_mono_freq = 120.0
    return b


bass = make_ultra_sub()

# 1. Melodic pattern — deep register
print("=== Ultra Sub Final Preset ===\n")

print("[1] Melodic pattern (C1-E1-G1 range):")
melodic = [
    Note(pitch=24, start=0.0, duration=3.5, velocity=127),   # C1
    Note(pitch=28, start=4.0, duration=3.5, velocity=120),   # E1
    Note(pitch=31, start=8.0, duration=3.5, velocity=127),   # G1
    Note(pitch=24, start=12.0, duration=5.0, velocity=115),  # C1 long
]
total = int(18.0 * SR)
audio = bass.render_pattern(melodic, total, 70.0)
peak = np.max(np.abs(audio))
if peak > 0:
    audio *= 0.9 / peak
sf.write(str(OUT / "final_melodic.wav"), audio, SR, subtype="FLOAT")
print(f"  -> final_melodic.wav")

# 2. With glides — sliding between notes
print("[2] Glide melody:")
glide_mel = [
    Note(pitch=24, start=0.0, duration=3.0, velocity=127),   # C1
    Note(pitch=28, start=3.5, duration=3.0, velocity=120),   # E1 (glide up)
    Note(pitch=19, start=7.0, duration=3.0, velocity=127),   # G0 (glide down deep)
    Note(pitch=24, start=10.5, duration=4.0, velocity=125),  # C1 (glide back)
]
total = int(16.0 * SR)
audio = bass.render_pattern(glide_mel, total, 70.0)
peak = np.max(np.abs(audio))
if peak > 0:
    audio *= 0.9 / peak
sf.write(str(OUT / "final_glide.wav"), audio, SR, subtype="FLOAT")
print(f"  -> final_glide.wav")

# 3. In context — bass + drums, 8 bars at 70 BPM
print("[3] In context — 8 bars with drums at 70 BPM:")
bpm = 70.0
bars = 8
total = int(bars * 4 * 60.0 / bpm * SR)

# Bass pattern — 2-bar loop
bass_notes = []
for pair in range(bars // 2):
    off = pair * 8
    bass_notes.extend([
        Note(pitch=24, start=off + 0.0, duration=3.5, velocity=127),  # C1
        Note(pitch=24, start=off + 4.0, duration=1.5, velocity=110),  # C1 short
        Note(pitch=28, start=off + 6.0, duration=1.5, velocity=120),  # E1
    ])

bass_audio = bass.render_pattern(bass_notes, total, bpm)

# Simple drums
kit_dir = Path("samples/808")
if kit_dir.exists():
    kit = create_sample_kit(kit_dir, SR)
else:
    kit = create_heavy_kit(SR)

drum_notes = []
for bar in range(bars):
    off = bar * 4
    # Kick on 1, snare on 3 (half-time)
    drum_notes.append(Note(pitch=36, start=off + 0.0, duration=0.25, velocity=120))
    drum_notes.append(Note(pitch=38, start=off + 2.0, duration=0.25, velocity=110))
    # Hi-hats 8ths
    for step in range(8):
        vel = 90 if step % 2 == 0 else 60
        drum_notes.append(Note(pitch=42, start=off + step * 0.5, duration=0.125, velocity=vel))

drum_audio = kit.render_pattern(drum_notes, total, bpm)

# Mix — bass dominant
mix = drum_audio * 0.6 + bass_audio * 0.95
peak = np.max(np.abs(mix))
if peak > 0:
    mix *= 0.9 / peak
sf.write(str(OUT / "final_in_context.wav"), mix, SR, subtype="FLOAT")
print(f"  -> final_in_context.wav")

# 4. Solo sustained — feel the weight
print("[4] Solo sustained C1 (8 seconds):")
solo = [Note(pitch=24, start=0.0, duration=7.0, velocity=127)]
total = int(8.0 * SR)
audio = bass.render_pattern(solo, total, 70.0)
peak = np.max(np.abs(audio))
if peak > 0:
    audio *= 0.9 / peak
sf.write(str(OUT / "final_sustained_C1.wav"), audio, SR, subtype="FLOAT")
print(f"  -> final_sustained_C1.wav")

print(f"\n=== All in {OUT}/ ===")
