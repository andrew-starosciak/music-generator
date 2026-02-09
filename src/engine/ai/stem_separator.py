"""Separate audio into individual stems (drums, bass, vocals, other).

Supports two backends:

- **demucs** (best quality): Meta's deep-learning source separator, invoked
  via subprocess.  Requires ``demucs`` and ``torch`` to be installed.
- **hpss** (fallback): Librosa's Harmonic-Percussive Source Separation.
  Lighter-weight, no GPU/torch dependency, but yields only percussive and
  harmonic stems (with an optional bass extraction via low-pass filtering).

Usage::

    sep = StemSeparator(output_dir="output/stems")
    stems = sep.separate("song.wav")            # auto-detect backend
    stems = sep.separate("song.wav", method="hpss")  # force fallback
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from scipy import signal as scipy_signal


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_DEFAULT_SR = 44100
_DEFAULT_OUTPUT_DIR = "output/stems"


# ---------------------------------------------------------------------------
# StemSeparator
# ---------------------------------------------------------------------------


class StemSeparator:
    """Separate audio into stems using demucs (if available) or librosa HPSS
    fallback.

    Parameters
    ----------
    output_dir:
        Root directory where separated stems are written.  A subdirectory
        named after the input file is created inside it.
    """

    def __init__(self, output_dir: str = _DEFAULT_OUTPUT_DIR) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    # -- public API --------------------------------------------------------

    def separate(
        self,
        audio_path: str,
        method: str = "auto",
    ) -> dict[str, Path]:
        """Separate *audio_path* into stems.

        Parameters
        ----------
        audio_path:
            Path to a WAV (or any soundfile-readable) audio file.
        method:
            ``"demucs"`` -- use demucs (requires torch).
            ``"hpss"``   -- use librosa HPSS (no extra deps).
            ``"auto"``   -- try demucs first, fall back to HPSS.

        Returns
        -------
        dict[str, Path]
            Mapping from stem name to its output WAV file path.

            *demucs* returns: ``drums``, ``bass``, ``vocals``, ``other``.
            *hpss* returns: ``percussive``, ``harmonic``, and optionally
            ``bass`` (low-pass-filtered harmonic stem).
        """
        method = method.lower()
        if method not in ("demucs", "hpss", "auto"):
            raise ValueError(
                f"Unknown method {method!r}; choose 'demucs', 'hpss', or 'auto'."
            )

        if method == "demucs":
            return self._separate_demucs(audio_path)
        elif method == "hpss":
            return self._separate_hpss(audio_path)
        else:
            # auto: try demucs, fall back to hpss
            if self._demucs_available():
                try:
                    return self._separate_demucs(audio_path)
                except (subprocess.CalledProcessError, RuntimeError):
                    pass
            return self._separate_hpss(audio_path)

    def available_methods(self) -> list[str]:
        """Return list of available separation methods on this system."""
        methods: list[str] = ["hpss"]  # always available (uses librosa)
        if self._demucs_available():
            methods.insert(0, "demucs")
        return methods

    # -- demucs backend ----------------------------------------------------

    def _demucs_available(self) -> bool:
        """Check whether demucs can be imported (without importing torch
        into the current process)."""
        try:
            result = subprocess.run(
                [sys.executable, "-c", "import demucs"],
                capture_output=True,
                timeout=15,
            )
            return result.returncode == 0
        except Exception:
            return False

    def _separate_demucs(self, audio_path: str) -> dict[str, Path]:
        """Use demucs for high-quality 4-stem separation.

        Calls demucs via subprocess::

            python -m demucs audio_path -o output_dir

        Demucs writes stems into a subdirectory structure::

            output_dir/htdemucs/<track_name>/drums.wav
            output_dir/htdemucs/<track_name>/bass.wav
            output_dir/htdemucs/<track_name>/vocals.wav
            output_dir/htdemucs/<track_name>/other.wav

        The method locates these files and returns a dict mapping stem name
        to their paths.
        """
        audio_path_obj = Path(audio_path).resolve()
        if not audio_path_obj.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        demucs_out = self.output_dir / "demucs_raw"
        demucs_out.mkdir(parents=True, exist_ok=True)

        cmd = [
            sys.executable,
            "-m",
            "demucs",
            str(audio_path_obj),
            "-o",
            str(demucs_out),
        ]

        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=600,  # 10 minutes max for long songs
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"demucs failed (exit {result.returncode}):\n{result.stderr}"
            )

        # Locate the output directory.  Demucs creates
        # <output_dir>/<model_name>/<track_stem>/
        # where model_name is typically "htdemucs" or "mdx_extra".
        track_stem = audio_path_obj.stem

        # Search for the stems directory under demucs_out.
        candidates = list(demucs_out.glob(f"*/{track_stem}"))
        if not candidates:
            raise RuntimeError(
                f"Could not locate demucs output for {track_stem} under {demucs_out}"
            )
        stems_dir = candidates[0]

        # Copy stems to a cleaner output location.
        final_dir = self.output_dir / track_stem
        final_dir.mkdir(parents=True, exist_ok=True)

        stem_names = ["drums", "bass", "vocals", "other"]
        stems: dict[str, Path] = {}
        for name in stem_names:
            src = stems_dir / f"{name}.wav"
            if src.exists():
                dst = final_dir / f"{name}.wav"
                shutil.copy2(str(src), str(dst))
                stems[name] = dst

        return stems

    # -- HPSS (librosa) backend --------------------------------------------

    def _separate_hpss(self, audio_path: str) -> dict[str, Path]:
        """Fallback: librosa's HPSS (Harmonic-Percussive Source Separation).

        Not as clean as demucs but works without torch.  Returns percussive
        and harmonic stems, plus a bass stem extracted from the harmonic
        component via low-pass filtering.

        Enhances basic HPSS with:

        - ``margin=3.0`` for sharper separation.
        - A second HPSS pass on the harmonic component to further refine.
        - A low-pass filter (250 Hz cutoff) on the harmonic stem to isolate
          a bass stem.

        All stems are saved as 44100 Hz mono WAV files.
        """
        audio_path_obj = Path(audio_path).resolve()
        if not audio_path_obj.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        # Load audio at target sample rate, mono.
        y, sr = librosa.load(str(audio_path_obj), sr=_DEFAULT_SR, mono=True)

        # -- First pass HPSS: wide margin for clean separation ---------------
        stft = librosa.stft(y, n_fft=2048, hop_length=512)
        harmonic_stft, percussive_stft = librosa.decompose.hpss(
            stft, margin=3.0
        )
        harmonic = librosa.istft(harmonic_stft, hop_length=512, length=len(y))
        percussive = librosa.istft(
            percussive_stft, hop_length=512, length=len(y)
        )

        # -- Second pass: refine the harmonic component ----------------------
        # Apply HPSS again to the harmonic stem to push any residual
        # percussive energy back to the percussive stem.
        stft_h2 = librosa.stft(harmonic, n_fft=2048, hop_length=512)
        harmonic_stft2, residual_perc_stft = librosa.decompose.hpss(
            stft_h2, margin=2.0
        )
        harmonic = librosa.istft(
            harmonic_stft2, hop_length=512, length=len(y)
        )
        residual_perc = librosa.istft(
            residual_perc_stft, hop_length=512, length=len(y)
        )
        # Add residual percussive energy back to the percussive stem.
        percussive = percussive + residual_perc

        # -- Bass extraction via low-pass filter -----------------------------
        bass = self._lowpass_filter(harmonic, cutoff_hz=250.0, sr=sr)

        # -- Save stems ------------------------------------------------------
        track_stem = audio_path_obj.stem
        final_dir = self.output_dir / track_stem
        final_dir.mkdir(parents=True, exist_ok=True)

        stems: dict[str, Path] = {}

        for name, audio in [
            ("percussive", percussive),
            ("harmonic", harmonic),
            ("bass", bass),
        ]:
            out_path = final_dir / f"{name}.wav"
            # Ensure float32 for soundfile.
            audio_f32 = np.asarray(audio, dtype=np.float32)
            sf.write(str(out_path), audio_f32, sr)
            stems[name] = out_path

        return stems

    # -- helpers -----------------------------------------------------------

    @staticmethod
    def _lowpass_filter(
        audio: np.ndarray,
        cutoff_hz: float,
        sr: int,
        order: int = 4,
    ) -> np.ndarray:
        """Apply a Butterworth low-pass filter.

        Parameters
        ----------
        audio:
            Input audio signal (mono).
        cutoff_hz:
            Cutoff frequency in Hz.
        sr:
            Sample rate in Hz.
        order:
            Filter order.
        """
        nyq = sr / 2.0
        norm_cutoff = min(max(cutoff_hz / nyq, 1e-6), 1.0 - 1e-6)
        sos = scipy_signal.butter(order, norm_cutoff, btype="low", output="sos")
        return scipy_signal.sosfilt(sos, audio).astype(np.float32)
