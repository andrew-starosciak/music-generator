"""Preview renderer - bridges parameter tree to engine synthesis."""

from __future__ import annotations

import asyncio
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from engine.synthesis.oscillators import (
    midi_to_hz,
    render_fm,
    render_saw,
    render_sine,
    render_square,
    render_supersaw,
    render_triangle,
)
from engine.synthesis.envelope import ADSREnvelope, apply_envelope, render_adsr
from engine.synthesis.filters import MoogLadder, SVFilter
from engine.synthesis.patches import (
    render_dark_lead,
    render_dark_pad,
    render_growl,
    render_pluck,
    render_reese,
    render_wobble,
)
from engine.synthesis.trap808 import preset_dark_trap

from server.state import ParameterStateManager

OUTPUT_DIR = Path("output/dashboard_preview")

OSC_FUNCS = {
    "sine": render_sine,
    "saw": render_saw,
    "square": render_square,
    "triangle": render_triangle,
}

PATCH_FUNCS = {
    "dark_lead": render_dark_lead,
    "dark_pad": render_dark_pad,
    "pluck": render_pluck,
    "reese": render_reese,
    "growl": render_growl,
    "wobble": render_wobble,
}


class RenderResult:
    def __init__(self, render_id: str, file_path: Path, duration_sec: float, peak_db: float):
        self.render_id = render_id
        self.file_path = file_path
        self.duration_sec = duration_sec
        self.peak_db = peak_db


class PreviewRenderer:
    def __init__(self, state: ParameterStateManager) -> None:
        self._state = state
        self._pool = ThreadPoolExecutor(max_workers=2)
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    async def render_preview(self, scope: str = "synth", duration_override: float | None = None) -> RenderResult:
        snap = self._state.snapshot()
        render_id = uuid.uuid4().hex[:12]
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            self._pool, self._render_synth, snap, render_id, duration_override
        )

    def _render_synth(self, params: dict[str, Any], render_id: str, duration_override: float | None) -> RenderResult:
        sr = 44100
        midi_note = int(params["preview.note_midi"])
        freq = midi_to_hz(midi_note)
        dur = duration_override if duration_override is not None else float(params["preview.duration_sec"])
        velocity = float(params["preview.velocity"])
        num_samples = int(dur * sr)

        patch_type = params["synth.patch.type"]

        if patch_type == "808":
            bass = preset_dark_trap(sr)
            audio = bass.render_note(freq, dur)
        elif patch_type in PATCH_FUNCS:
            audio = PATCH_FUNCS[patch_type](freq, num_samples, sr)
        else:
            audio = self._render_manual(params, freq, num_samples, sr)

        # Apply velocity
        audio = audio * velocity

        # Normalize to 0.9 peak
        peak = np.max(np.abs(audio))
        if peak > 0:
            audio = audio * (0.9 / peak)

        # Write WAV
        file_name = f"preview_{render_id}.wav"
        file_path = OUTPUT_DIR / file_name
        sf.write(str(file_path), audio.astype(np.float32), sr)

        peak_db = 20 * np.log10(np.max(np.abs(audio)) + 1e-10)
        return RenderResult(render_id, file_path, dur, float(peak_db))

    def _render_manual(self, params: dict[str, Any], freq: float, num_samples: int, sr: int) -> np.ndarray:
        waveform = params["synth.osc1.waveform"]
        detune_cents = float(params["synth.osc1.detune"])
        detuned_freq = freq * (2 ** (detune_cents / 1200))

        # Osc1
        if waveform == "supersaw":
            voices = int(params["synth.osc1.voices"])
            ss_detune = float(params["synth.osc1.supersaw_detune"])
            audio, _ = render_supersaw(detuned_freq, num_samples, sr, num_voices=voices, detune_amount=ss_detune)
        elif waveform == "fm":
            audio, _ = render_fm(detuned_freq, detuned_freq * 2, 3.0, num_samples, sr)
        else:
            osc_fn = OSC_FUNCS.get(waveform, render_saw)
            audio, _ = osc_fn(detuned_freq, num_samples, sr)

        # Osc2
        if params["synth.osc2.enabled"]:
            osc2_waveform = params["synth.osc2.waveform"]
            osc2_ratio = float(params["synth.osc2.freq_ratio"])
            osc2_detune = float(params["synth.osc2.detune"])
            osc2_mix = float(params["synth.osc2.mix"])
            osc2_freq = freq * osc2_ratio * (2 ** (osc2_detune / 1200))
            osc2_fn = OSC_FUNCS.get(osc2_waveform, render_sine)
            osc2_audio, _ = osc2_fn(osc2_freq, num_samples, sr)
            audio = audio * (1 - osc2_mix) + osc2_audio * osc2_mix

        # Envelope
        env = ADSREnvelope(
            attack=float(params["synth.envelope.attack"]),
            decay=float(params["synth.envelope.decay"]),
            sustain=float(params["synth.envelope.sustain"]),
            release=float(params["synth.envelope.release"]),
        )
        note_dur = num_samples / sr
        env_data = render_adsr(env, note_dur, sr)
        audio = apply_envelope(audio, env_data)

        # Filter
        if params["synth.filter.enabled"]:
            cutoff = float(params["synth.filter.cutoff"])
            reso = float(params["synth.filter.resonance"])
            ftype = params["synth.filter.type"]
            if ftype == "moog":
                filt = MoogLadder(sr)
                audio = filt.process(audio, cutoff, reso)
            else:
                filt = SVFilter(sr)
                mode_map = {"lp": "lowpass", "hp": "highpass", "bp": "bandpass", "notch": "notch"}
                audio = filt.process(audio, cutoff, reso, mode=mode_map.get(ftype, "lowpass"))

        return audio

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False)
