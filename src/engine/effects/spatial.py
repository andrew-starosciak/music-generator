"""Spatial effects for depth, width, and immersive stereo imaging.

Provides chorus, stereo delay, plate reverb (Schroeder/Moorer topology),
and stereo widening -- the essential toolkit for transforming thin mono
sources into rich, full, three-dimensional mixes.

All processors accept mono or stereo float32 numpy arrays and return
stereo (2, num_samples) float32 arrays unless noted otherwise.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import signal as scipy_signal

try:
    import numba as nb
    _HAS_NUMBA = True
except ImportError:
    _HAS_NUMBA = False

from engine.core.types import AudioArray


# ---------------------------------------------------------------------------
# Numba-accelerated inner loops for spatial effects
# ---------------------------------------------------------------------------

def _chorus_loop_py(signal, buf, buf_size, wp, num_voices, rate_hz,
                    voice_rate_offsets, voice_phases, base_delay_samp,
                    depth_samp, sample_rate, n):
    out_l = np.zeros(n, dtype=np.float64)
    out_r = np.zeros(n, dtype=np.float64)
    for i in range(n):
        buf[wp] = signal[i]
        for v in range(num_voices):
            rate = rate_hz + voice_rate_offsets[v]
            lfo_phase = 2.0 * math.pi * rate * (i / sample_rate) + voice_phases[v]
            lfo_val = math.sin(lfo_phase)
            delay_samp = base_delay_samp + depth_samp * lfo_val
            if delay_samp < 1.0:
                delay_samp = 1.0
            if delay_samp > buf_size - 2:
                delay_samp = buf_size - 2.0
            read_pos = wp - delay_samp
            idx0 = int(math.floor(read_pos)) % buf_size
            idx1 = (idx0 + 1) % buf_size
            frac = read_pos - math.floor(read_pos)
            delayed = buf[idx0] * (1.0 - frac) + buf[idx1] * frac
            if v % 2 == 0:
                out_l[i] += delayed
            else:
                out_r[i] += delayed
        wp = (wp + 1) % buf_size
    return out_l, out_r, wp


def _stereo_delay_loop_py(signal, bl, br, dl, dr, wpl, wpr, fb, alpha,
                          lp_state_l, lp_state_r, ping_pong, n):
    out_l = np.zeros(n, dtype=np.float64)
    out_r = np.zeros(n, dtype=np.float64)
    len_bl = len(bl)
    len_br = len(br)
    for i in range(n):
        rpl = (wpl - dl) % len_bl
        rpr = (wpr - dr) % len_br
        tap_l = bl[rpl]
        tap_r = br[rpr]
        lp_state_l += alpha * (tap_l - lp_state_l)
        lp_state_r += alpha * (tap_r - lp_state_r)
        fb_l = lp_state_l
        fb_r = lp_state_r
        if ping_pong:
            bl[wpl] = signal[i] + fb_r * fb
            br[wpr] = signal[i] + fb_l * fb
        else:
            bl[wpl] = signal[i] + fb_l * fb
            br[wpr] = signal[i] + fb_r * fb
        out_l[i] = tap_l
        out_r[i] = tap_r
        wpl = (wpl + 1) % len_bl
        wpr = (wpr + 1) % len_br
    return out_l, out_r, wpl, wpr, lp_state_l, lp_state_r


def _plate_reverb_stereo_loop_py(
    mono, n, mix_amt,
    pd_buf, pd_size, pd_pos,
    er_buf, er_size, er_pos, er_taps, er_gains, n_er_taps,
    comb_buf0, comb_buf1, comb_buf2, comb_buf3,
    comb_size0, comb_size1, comb_size2, comb_size3,
    comb_delay0, comb_delay1, comb_delay2, comb_delay3,
    comb_pos0, comb_pos1, comb_pos2, comb_pos3,
    comb_fb0, comb_fb1, comb_fb2, comb_fb3,
    damping, damp_state0, damp_state1, damp_state2, damp_state3,
    ap_buf0, ap_buf1, ap_size0, ap_size1,
    ap_delay0, ap_delay1, ap_pos0, ap_pos1, ap_gain,
):
    out_l = np.empty(n, dtype=np.float64)
    out_r = np.empty(n, dtype=np.float64)
    one_minus_damp = 1.0 - damping

    for i in range(n):
        # Pre-delay
        x = pd_buf[pd_pos]
        pd_buf[pd_pos] = mono[i]
        pd_pos = (pd_pos + 1) % pd_size

        # Early reflections
        er_buf[er_pos] = x
        er_out = 0.0
        for t in range(n_er_taps):
            rp = (er_pos - er_taps[t]) % er_size
            er_out += er_buf[rp] * er_gains[t]
        er_pos = (er_pos + 1) % er_size

        # Comb 0
        rp0 = (comb_pos0 - comb_delay0) % comb_size0
        d0 = comb_buf0[rp0]
        damp_state0 = d0 * one_minus_damp + damp_state0 * damping
        comb_buf0[comb_pos0] = er_out + damp_state0 * comb_fb0
        comb_pos0 = (comb_pos0 + 1) % comb_size0
        # Comb 1
        rp1 = (comb_pos1 - comb_delay1) % comb_size1
        d1 = comb_buf1[rp1]
        damp_state1 = d1 * one_minus_damp + damp_state1 * damping
        comb_buf1[comb_pos1] = er_out + damp_state1 * comb_fb1
        comb_pos1 = (comb_pos1 + 1) % comb_size1
        # Comb 2
        rp2 = (comb_pos2 - comb_delay2) % comb_size2
        d2 = comb_buf2[rp2]
        damp_state2 = d2 * one_minus_damp + damp_state2 * damping
        comb_buf2[comb_pos2] = er_out + damp_state2 * comb_fb2
        comb_pos2 = (comb_pos2 + 1) % comb_size2
        # Comb 3
        rp3 = (comb_pos3 - comb_delay3) % comb_size3
        d3 = comb_buf3[rp3]
        damp_state3 = d3 * one_minus_damp + damp_state3 * damping
        comb_buf3[comb_pos3] = er_out + damp_state3 * comb_fb3
        comb_pos3 = (comb_pos3 + 1) % comb_size3

        late_l = (d0 + d1 + d2 + d3) * 0.25
        late_r = (d0 - d1 + d2 - d3) * 0.25

        # Allpass 0 on L
        arp0 = (ap_pos0 - ap_delay0) % ap_size0
        ap_del0 = ap_buf0[arp0]
        ap_out_l = -ap_gain * late_l + ap_del0
        ap_buf0[ap_pos0] = late_l + ap_gain * ap_del0
        # Allpass 1 on L
        arp1 = (ap_pos1 - ap_delay1) % ap_size1
        ap_del1 = ap_buf1[arp1]
        ap_out_l2 = -ap_gain * ap_out_l + ap_del1
        ap_buf1[ap_pos1] = ap_out_l + ap_gain * ap_del1
        ap_pos0 = (ap_pos0 + 1) % ap_size0
        ap_pos1 = (ap_pos1 + 1) % ap_size1

        late_r = late_r * 0.95 + ap_out_l2 * 0.05

        out_l[i] = mono[i] * (1.0 - mix_amt) + ap_out_l2 * mix_amt
        out_r[i] = mono[i] * (1.0 - mix_amt) + late_r * mix_amt

    return (out_l, out_r,
            pd_pos, er_pos,
            comb_pos0, comb_pos1, comb_pos2, comb_pos3,
            damp_state0, damp_state1, damp_state2, damp_state3,
            ap_pos0, ap_pos1)


if _HAS_NUMBA:
    _chorus_loop = nb.njit(cache=True)(_chorus_loop_py)
    _stereo_delay_loop = nb.njit(cache=True)(_stereo_delay_loop_py)
    _plate_reverb_stereo_loop = nb.njit(cache=True)(_plate_reverb_stereo_loop_py)
else:
    _chorus_loop = _chorus_loop_py
    _stereo_delay_loop = _stereo_delay_loop_py
    _plate_reverb_stereo_loop = _plate_reverb_stereo_loop_py


# ---------------------------------------------------------------------------
# 1. Chorus -- multi-voice chorus for width and richness
# ---------------------------------------------------------------------------


class Chorus:
    """Multi-voice chorus effect with slightly different LFO rates per voice.

    Creates width and richness by summing the dry signal with several
    delayed copies whose delay times are modulated by independent LFOs.
    The result is a stereo signal with the characteristic shimmering
    motion of an analogue chorus.

    Parameters
    ----------
    sample_rate:
        Sample rate in Hz.
    num_voices:
        Number of chorus voices (3--4 recommended).
    rate_hz:
        Base LFO rate in Hz.  Each voice gets a slightly different rate
        for decorrelation.
    depth_ms:
        LFO depth (peak delay modulation) in milliseconds.
    delay_ms:
        Base (centre) delay time in milliseconds.
    mix:
        Wet/dry mix (0.0 = fully dry, 1.0 = fully wet).
    """

    def __init__(
        self,
        sample_rate: int,
        num_voices: int = 4,
        rate_hz: float = 0.8,
        depth_ms: float = 3.0,
        delay_ms: float = 7.0,
        mix: float = 0.5,
    ) -> None:
        self.sample_rate = sample_rate
        self.num_voices = max(1, num_voices)
        self.rate_hz = rate_hz
        self.depth_ms = depth_ms
        self.delay_ms = delay_ms
        self.mix = float(np.clip(mix, 0.0, 1.0))

        # Buffer large enough for max delay + depth.
        max_delay_samples = int((delay_ms + depth_ms + 2.0) * sample_rate / 1000.0) + 4
        self._buf_size = max_delay_samples
        self._buffer = np.zeros(self._buf_size, dtype=np.float64)
        self._write_pos = 0

        # Per-voice LFO phase offsets and rate multipliers for decorrelation.
        self._voice_phases = np.linspace(0.0, 2.0 * np.pi, num_voices, endpoint=False)
        self._voice_rate_offsets = np.linspace(-0.15, 0.15, num_voices)

    def process(self, audio: AudioArray) -> AudioArray:
        """Process mono audio into stereo chorus output.

        Parameters
        ----------
        audio:
            Mono float32 input signal.

        Returns
        -------
        AudioArray
            Stereo float32 output of shape ``(2, num_samples)``.
        """
        n = len(audio)
        if n == 0:
            return np.zeros((2, 0), dtype=np.float32)

        signal = audio.astype(np.float64)
        base_delay_samp = self.delay_ms * self.sample_rate / 1000.0
        depth_samp = self.depth_ms * self.sample_rate / 1000.0

        out_l, out_r, wp = _chorus_loop(
            signal, self._buffer, self._buf_size, self._write_pos,
            self.num_voices, self.rate_hz,
            self._voice_rate_offsets, self._voice_phases,
            base_delay_samp, depth_samp, float(self.sample_rate), n,
        )
        self._write_pos = wp

        # Normalise wet voices.
        n_left = max(1, (self.num_voices + 1) // 2)
        n_right = max(1, self.num_voices // 2)
        out_l /= n_left
        out_r /= n_right

        # If all voices ended up on one side, copy to the other.
        if n_right == 0:
            out_r = out_l.copy()

        # Mix dry + wet.  Dry is centred (equal L/R).
        dry = signal
        left = dry * (1.0 - self.mix) + out_l * self.mix
        right = dry * (1.0 - self.mix) + out_r * self.mix

        stereo = np.stack([left, right]).astype(np.float32)
        return stereo


# ---------------------------------------------------------------------------
# 2. StereoDelay -- ping-pong or dual delay
# ---------------------------------------------------------------------------


class StereoDelay:
    """Stereo delay with ping-pong mode and filtering in the feedback path.

    Parameters
    ----------
    sample_rate:
        Sample rate in Hz.
    delay_l_ms:
        Left channel delay time in milliseconds.
    delay_r_ms:
        Right channel delay time in milliseconds.
    feedback:
        Feedback amount (0.0 -- 0.95).
    filter_cutoff:
        One-pole lowpass cutoff in the feedback path (Hz).  Darkens
        the repeats over time for a more natural decay.
    mix:
        Wet/dry balance.
    ping_pong:
        If ``True``, delayed signal bounces between left and right channels.
    """

    def __init__(
        self,
        sample_rate: int,
        delay_l_ms: float = 375.0,
        delay_r_ms: float = 500.0,
        feedback: float = 0.4,
        filter_cutoff: float = 3000.0,
        mix: float = 0.3,
        ping_pong: bool = True,
    ) -> None:
        self.sample_rate = sample_rate
        self.feedback = float(np.clip(feedback, 0.0, 0.95))
        self.mix = float(np.clip(mix, 0.0, 1.0))
        self.ping_pong = ping_pong

        self._delay_l = int(delay_l_ms * sample_rate / 1000.0)
        self._delay_r = int(delay_r_ms * sample_rate / 1000.0)
        max_delay = max(self._delay_l, self._delay_r) + 1
        self._buf_l = np.zeros(max_delay, dtype=np.float64)
        self._buf_r = np.zeros(max_delay, dtype=np.float64)
        self._wp_l = 0
        self._wp_r = 0

        # One-pole lowpass coefficient for feedback filtering.
        self._lp_alpha = 1.0 - math.exp(-2.0 * math.pi * filter_cutoff / sample_rate)
        self._lp_state_l = 0.0
        self._lp_state_r = 0.0

    # Note-division fractions of a whole note for tempo-synced delay.
    _DELAY_DIVISIONS: dict[str, float] = {
        "1/1": 1.0,
        "1/2": 0.5,
        "3/8": 0.375,      # dotted quarter
        "1/3": 1.0 / 3,    # half-note triplet
        "1/4": 0.25,
        "3/16": 0.1875,    # dotted eighth
        "1/6": 1.0 / 6,    # quarter-note triplet
        "1/8": 0.125,
        "1/12": 1.0 / 12,  # eighth-note triplet
        "1/16": 0.0625,
    }

    @classmethod
    def from_bpm(
        cls,
        sample_rate: int,
        bpm: float,
        division_l: str = "1/4",
        division_r: str = "3/8",
        feedback: float = 0.4,
        filter_cutoff: float = 3000.0,
        mix: float = 0.3,
        ping_pong: bool = True,
    ) -> "StereoDelay":
        """Create a tempo-synced stereo delay.

        Parameters
        ----------
        sample_rate:
            Sample rate in Hz.
        bpm:
            Tempo in beats per minute.
        division_l:
            Note division for the left delay (e.g. ``"1/4"``, ``"3/8"``).
        division_r:
            Note division for the right delay.
        feedback, filter_cutoff, mix, ping_pong:
            Forwarded to :meth:`__init__`.

        Raises
        ------
        ValueError
            If a division string is not recognised.
        """
        for div_name, div_val in [(division_l, "division_l"), (division_r, "division_r")]:
            if div_name not in cls._DELAY_DIVISIONS:
                raise ValueError(
                    f"Unknown {div_val} {div_name!r}. "
                    f"Must be one of {sorted(cls._DELAY_DIVISIONS)}"
                )

        whole_note_sec = 4.0 * 60.0 / bpm
        delay_l_ms = whole_note_sec * cls._DELAY_DIVISIONS[division_l] * 1000.0
        delay_r_ms = whole_note_sec * cls._DELAY_DIVISIONS[division_r] * 1000.0

        return cls(
            sample_rate=sample_rate,
            delay_l_ms=delay_l_ms,
            delay_r_ms=delay_r_ms,
            feedback=feedback,
            filter_cutoff=filter_cutoff,
            mix=mix,
            ping_pong=ping_pong,
        )

    def process(self, audio: AudioArray) -> AudioArray:
        """Process mono input into stereo delayed output.

        Parameters
        ----------
        audio:
            Mono float32 input.

        Returns
        -------
        AudioArray
            Stereo float32 output ``(2, num_samples)``.
        """
        n = len(audio)
        if n == 0:
            return np.zeros((2, 0), dtype=np.float32)

        signal = audio.astype(np.float64)

        out_l, out_r, wpl, wpr, lp_l, lp_r = _stereo_delay_loop(
            signal, self._buf_l, self._buf_r,
            self._delay_l, self._delay_r,
            self._wp_l, self._wp_r,
            self.feedback, self._lp_alpha,
            self._lp_state_l, self._lp_state_r,
            self.ping_pong, n,
        )
        self._wp_l = wpl
        self._wp_r = wpr
        self._lp_state_l = lp_l
        self._lp_state_r = lp_r

        # Mix.
        left = signal * (1.0 - self.mix) + out_l * self.mix
        right = signal * (1.0 - self.mix) + out_r * self.mix

        return np.stack([left, right]).astype(np.float32)


# ---------------------------------------------------------------------------
# 3. PlateReverb -- Schroeder/Moorer reverb with stereo decorrelation
# ---------------------------------------------------------------------------


class PlateReverb:
    """Schroeder/Moorer plate reverb with early reflections and stereo output.

    Architecture:
    1. Pre-delay (fixed delay line)
    2. Early reflections (tapped delay line with amplitude/time pattern)
    3. Late reverb: 4 parallel feedback comb filters feeding into
       2 series allpass diffusers
    4. Damping via one-pole lowpass in each comb feedback path
    5. Stereo decorrelation via different tap points for L/R

    Parameters
    ----------
    sample_rate:
        Sample rate in Hz.
    decay:
        Reverb tail length in seconds (controls comb feedback).
    damping:
        High-frequency damping (0.0 = bright, 1.0 = very dark).
    pre_delay_ms:
        Pre-delay time in milliseconds.
    mix:
        Wet/dry balance (0.0 = fully dry, 1.0 = fully wet).
    room_size:
        Scales the delay times of comb filters (0.5 = small, 1.5 = large).
    """

    def __init__(
        self,
        sample_rate: int,
        decay: float = 1.5,
        damping: float = 0.5,
        pre_delay_ms: float = 20.0,
        mix: float = 0.35,
        room_size: float = 1.0,
    ) -> None:
        self.sample_rate = sample_rate
        self.decay = max(0.1, float(decay))
        self.damping = float(np.clip(damping, 0.0, 1.0))
        self.mix = float(np.clip(mix, 0.0, 1.0))

        # Pre-delay.
        self._pre_delay_samples = max(1, int(pre_delay_ms * sample_rate / 1000.0))
        self._pre_delay_buf = np.zeros(self._pre_delay_samples, dtype=np.float64)
        self._pre_delay_pos = 0

        # Early reflections -- tapped delay line.
        # Tap times (ms) and gains, inspired by a plate reverb impulse.
        er_taps_ms = [11.0, 17.3, 23.7, 31.2, 37.8, 43.5, 53.1, 61.7]
        er_gains = [0.85, 0.72, 0.6, 0.5, 0.42, 0.35, 0.28, 0.22]
        self._er_taps = [max(1, int(t * sample_rate / 1000.0 * room_size)) for t in er_taps_ms]
        self._er_gains = er_gains
        max_er = max(self._er_taps) + 1
        self._er_buf = np.zeros(max_er, dtype=np.float64)
        self._er_pos = 0

        # Late reverb -- 4 parallel comb filters.
        # Prime-number delay lengths (in samples) scaled by room_size
        # to avoid metallic resonances.
        comb_delays_ms = [29.7, 37.1, 41.1, 43.7]
        self._comb_delays = [
            max(1, int(d * sample_rate / 1000.0 * room_size)) for d in comb_delays_ms
        ]
        self._comb_bufs = [
            np.zeros(d + 1, dtype=np.float64) for d in self._comb_delays
        ]
        self._comb_pos = [0] * 4

        # Compute feedback gains from decay time.
        # feedback = 10^(-3 * delay / (decay * sample_rate))
        # This gives -60 dB after 'decay' seconds.
        self._comb_fb = []
        for d in self._comb_delays:
            fb = 10.0 ** (-3.0 * d / (self.decay * sample_rate))
            self._comb_fb.append(fb)

        # Damping states (one-pole LP in each comb feedback).
        self._damp_states = [0.0] * 4

        # Late reverb -- 2 series allpass diffusers.
        ap_delays_ms = [5.0, 1.7]
        self._ap_delays = [
            max(1, int(d * sample_rate / 1000.0 * room_size)) for d in ap_delays_ms
        ]
        self._ap_bufs = [
            np.zeros(d + 1, dtype=np.float64) for d in self._ap_delays
        ]
        self._ap_pos = [0] * 2
        self._ap_gain = 0.5  # allpass coefficient

        # Stereo decorrelation offsets for L/R (different taps from combs).
        # We'll read the comb outputs with slight offsets for each channel.
        self._stereo_offsets = [
            [0, 0, 0, 0],  # Left: standard taps
            [
                max(1, int(1.3 * sample_rate / 1000.0)),
                max(1, int(2.1 * sample_rate / 1000.0)),
                max(1, int(0.7 * sample_rate / 1000.0)),
                max(1, int(1.7 * sample_rate / 1000.0)),
            ],  # Right: offset taps
        ]

    def _process_predelay(self, x: float) -> float:
        """Push sample through the pre-delay line."""
        buf = self._pre_delay_buf
        pos = self._pre_delay_pos
        out = buf[pos]
        buf[pos] = x
        self._pre_delay_pos = (pos + 1) % len(buf)
        return out

    def _process_early_reflections(self, x: float) -> float:
        """Push sample through the early reflections tapped delay."""
        buf = self._er_buf
        pos = self._er_pos
        buf[pos] = x

        er_out = 0.0
        for tap, gain in zip(self._er_taps, self._er_gains):
            rp = (pos - tap) % len(buf)
            er_out += buf[rp] * gain

        self._er_pos = (pos + 1) % len(buf)
        return er_out

    def _process_comb(self, comb_idx: int, x: float) -> float:
        """Process one sample through a comb filter with damped feedback."""
        buf = self._comb_bufs[comb_idx]
        pos = self._comb_pos[comb_idx]
        delay = self._comb_delays[comb_idx]

        rp = (pos - delay) % len(buf)
        delayed = buf[rp]

        # One-pole lowpass damping in the feedback path.
        self._damp_states[comb_idx] = (
            delayed * (1.0 - self.damping) + self._damp_states[comb_idx] * self.damping
        )

        buf[pos] = x + self._damp_states[comb_idx] * self._comb_fb[comb_idx]
        self._comb_pos[comb_idx] = (pos + 1) % len(buf)
        return delayed

    def _process_allpass(self, ap_idx: int, x: float) -> float:
        """Process one sample through an allpass diffuser."""
        buf = self._ap_bufs[ap_idx]
        pos = self._ap_pos[ap_idx]
        delay = self._ap_delays[ap_idx]

        rp = (pos - delay) % len(buf)
        delayed = buf[rp]

        out = -self._ap_gain * x + delayed
        buf[pos] = x + self._ap_gain * delayed
        self._ap_pos[ap_idx] = (pos + 1) % len(buf)
        return out

    def process(self, audio: AudioArray) -> AudioArray:
        """Process mono audio through the reverb and return mono wet signal.

        Parameters
        ----------
        audio:
            Mono float32 input.

        Returns
        -------
        AudioArray
            Mono float32 wet+dry mixed output.
        """
        n = len(audio)
        if n == 0:
            return audio.copy()

        signal = audio.astype(np.float64)
        out = np.empty(n, dtype=np.float64)

        for i in range(n):
            x = signal[i]

            # Pre-delay.
            x = self._process_predelay(x)

            # Early reflections.
            er = self._process_early_reflections(x)

            # Parallel comb filters.
            late = 0.0
            for c in range(4):
                late += self._process_comb(c, er)
            late *= 0.25  # average

            # Series allpass diffusers.
            for a in range(2):
                late = self._process_allpass(a, late)

            out[i] = signal[i] * (1.0 - self.mix) + late * self.mix

        return out.astype(np.float32)

    def process_stereo(self, audio: AudioArray) -> AudioArray:
        """Process stereo (or mono) audio and return stereo reverb output.

        Parameters
        ----------
        audio:
            Input signal.  If 1-D, treated as mono.  If 2-D with shape
            ``(2, num_samples)``, treated as stereo.

        Returns
        -------
        AudioArray
            Stereo output ``(2, num_samples)`` float32.
        """
        if audio.ndim == 1:
            mono = audio.astype(np.float64)
        elif audio.ndim == 2:
            # Mix down to mono for reverb processing.
            mono = audio.astype(np.float64).mean(axis=0)
        else:
            raise ValueError(f"Expected 1-D or 2-D audio, got shape {audio.shape}")

        n = len(mono)
        if n == 0:
            return np.zeros((2, 0), dtype=np.float32)

        er_taps = np.array(self._er_taps, dtype=np.int64)
        er_gains = np.array(self._er_gains, dtype=np.float64)

        (out_l, out_r,
         pd_pos, er_pos,
         cp0, cp1, cp2, cp3,
         ds0, ds1, ds2, ds3,
         ap0, ap1) = _plate_reverb_stereo_loop(
            mono, n, self.mix,
            self._pre_delay_buf, self._pre_delay_samples, self._pre_delay_pos,
            self._er_buf, len(self._er_buf), self._er_pos, er_taps, er_gains, len(er_taps),
            self._comb_bufs[0], self._comb_bufs[1], self._comb_bufs[2], self._comb_bufs[3],
            len(self._comb_bufs[0]), len(self._comb_bufs[1]),
            len(self._comb_bufs[2]), len(self._comb_bufs[3]),
            self._comb_delays[0], self._comb_delays[1],
            self._comb_delays[2], self._comb_delays[3],
            self._comb_pos[0], self._comb_pos[1],
            self._comb_pos[2], self._comb_pos[3],
            self._comb_fb[0], self._comb_fb[1],
            self._comb_fb[2], self._comb_fb[3],
            self.damping,
            self._damp_states[0], self._damp_states[1],
            self._damp_states[2], self._damp_states[3],
            self._ap_bufs[0], self._ap_bufs[1],
            len(self._ap_bufs[0]), len(self._ap_bufs[1]),
            self._ap_delays[0], self._ap_delays[1],
            self._ap_pos[0], self._ap_pos[1],
            self._ap_gain,
        )
        self._pre_delay_pos = pd_pos
        self._er_pos = er_pos
        self._comb_pos = [cp0, cp1, cp2, cp3]
        self._damp_states = [ds0, ds1, ds2, ds3]
        self._ap_pos = [ap0, ap1]

        return np.stack([out_l, out_r]).astype(np.float32)


# ---------------------------------------------------------------------------
# 4. StereoWidener -- mid-side processing for stereo width control
# ---------------------------------------------------------------------------


class StereoWidener:
    """Stereo widener using mid-side processing and the Haas effect.

    Combines two techniques:

    1. **Mid-side processing**: decomposes stereo into mid (mono sum)
       and side (difference), then adjusts their relative levels.
       Boosting side relative to mid widens the image.

    2. **Haas effect** (optional): a very short delay (< 30 ms) is
       applied to one channel, which the brain interprets as spatial
       width rather than a distinct echo.

    Parameters
    ----------
    sample_rate:
        Sample rate in Hz.
    width:
        Width amount (0.0 = mono, 1.0 = normal stereo, 2.0 = extra wide).
    haas_delay_ms:
        Haas delay applied to the right channel.  0.0 disables.
    """

    def __init__(
        self,
        sample_rate: int,
        width: float = 1.5,
        haas_delay_ms: float = 0.0,
    ) -> None:
        self.sample_rate = sample_rate
        self.width = float(np.clip(width, 0.0, 3.0))
        self.haas_delay_ms = max(0.0, float(haas_delay_ms))

    def process(self, audio: AudioArray) -> AudioArray:
        """Process stereo audio and return widened stereo output.

        Parameters
        ----------
        audio:
            Stereo input of shape ``(2, num_samples)``.

        Returns
        -------
        AudioArray
            Widened stereo output ``(2, num_samples)`` float32.
        """
        if audio.ndim == 1:
            # Mono input: just duplicate to stereo.
            left = audio.astype(np.float64)
            right = left.copy()
        elif audio.ndim == 2 and audio.shape[0] == 2:
            left = audio[0].astype(np.float64)
            right = audio[1].astype(np.float64)
        else:
            raise ValueError(f"Expected (2, N) stereo or (N,) mono, got shape {audio.shape}")

        n = len(left)

        # Mid-side encoding.
        mid = (left + right) * 0.5
        side = (left - right) * 0.5

        # Scale side by width factor.
        side *= self.width

        # Mid-side decoding.
        left_out = mid + side
        right_out = mid - side

        # Optional Haas delay on right channel.
        if self.haas_delay_ms > 0.0:
            delay_samp = int(self.haas_delay_ms * self.sample_rate / 1000.0)
            if delay_samp > 0 and delay_samp < n:
                delayed = np.zeros(n, dtype=np.float64)
                delayed[delay_samp:] = right_out[: n - delay_samp]
                right_out = delayed

        return np.stack([left_out, right_out]).astype(np.float32)
