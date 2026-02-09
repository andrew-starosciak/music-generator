"""Download audio from URLs (YouTube, SoundCloud, direct links) to local WAV files."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import urllib.request
import urllib.error
from pathlib import Path
from typing import Final

import numpy as np
import soundfile as sf

_TARGET_SR: Final[int] = 44100
_SUPPORTED_EXTENSIONS: Final[set[str]] = {".mp3", ".wav", ".ogg", ".flac", ".m4a"}
_YTDLP_DOMAINS: Final[set[str]] = {"youtube.com", "youtu.be", "soundcloud.com"}


def _is_ytdlp_url(url: str) -> bool:
    """Return True if *url* should be handled by yt-dlp."""
    lower = url.lower()
    return any(domain in lower for domain in _YTDLP_DOMAINS)


def _is_direct_audio_url(url: str) -> bool:
    """Return True if *url* points to a direct audio file download."""
    path = url.split("?")[0].lower()
    return any(path.endswith(ext) for ext in _SUPPORTED_EXTENSIONS)


def _to_mono_44100(data: np.ndarray, sr: int) -> np.ndarray:
    """Convert audio array to mono float32 at 44100 Hz."""
    # Ensure float32
    data = data.astype(np.float32)

    # Mix to mono if needed
    if data.ndim == 2:
        data = data.mean(axis=1)

    # Resample if needed
    if sr != _TARGET_SR:
        from scipy.signal import resample

        num_samples = int(len(data) * _TARGET_SR / sr)
        data = resample(data, num_samples).astype(np.float32)

    return data


class AudioDownloader:
    """Download audio from URLs to local WAV files.

    Uses yt-dlp for YouTube/SoundCloud URLs.
    Uses urllib for direct audio file URLs.
    """

    def __init__(self, output_dir: str = "output/downloads") -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def download(self, url: str, filename: str | None = None) -> Path:
        """Download audio from URL, convert to WAV.

        Supports: YouTube, SoundCloud, direct .mp3/.wav/.ogg links.
        Returns path to downloaded WAV file.

        If yt-dlp is not installed, raises ImportError with install instructions.
        """
        if _is_ytdlp_url(url):
            return self._download_ytdlp(url, filename)
        elif _is_direct_audio_url(url):
            return self._download_direct(url, filename)
        else:
            # Fall back to yt-dlp for unknown URLs (it supports many sites)
            return self._download_ytdlp(url, filename)

    def download_from_file(self, file_path: str) -> Path:
        """Copy/convert a local audio file to WAV in the output dir.

        Handles: .mp3, .wav, .ogg, .flac, .m4a
        Uses soundfile for WAV/FLAC/OGG, subprocess ffmpeg for mp3/m4a.
        """
        src = Path(file_path)
        if not src.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        ext = src.suffix.lower()
        if ext not in _SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported format {ext!r}. Supported: {', '.join(sorted(_SUPPORTED_EXTENSIONS))}"
            )

        dest = self.output_dir / f"{src.stem}.wav"

        if ext in {".mp3", ".m4a"}:
            self._convert_with_ffmpeg(src, dest)
        else:
            self._convert_with_soundfile(src, dest)

        return dest

    # ------------------------------------------------------------------
    # Internal: yt-dlp
    # ------------------------------------------------------------------

    def _download_ytdlp(self, url: str, filename: str | None) -> Path:
        """Download via yt-dlp subprocess."""
        if shutil.which("yt-dlp") is None:
            raise ImportError(
                "yt-dlp is not installed. Install it with:\n"
                "  pip install yt-dlp"
            )

        if filename is None:
            filename = "download"
        dest = self.output_dir / f"{filename}.wav"

        # yt-dlp output template (without extension, yt-dlp adds it)
        output_template = str(dest.with_suffix("")) + ".%(ext)s"

        cmd = [
            "yt-dlp",
            "--js-runtimes", "node",
            "--remote-components", "ejs:github",
            "-f", "bestaudio",
            "-x",
            "--audio-format", "wav",
            "-o", output_template,
            url,
        ]

        try:
            subprocess.run(cmd, check=True, capture_output=True, text=True)
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(
                f"yt-dlp failed for URL {url!r}:\n{exc.stderr}"
            ) from exc

        # yt-dlp may name the file slightly differently; find it
        if dest.exists():
            wav_path = dest
        else:
            # Try to find any WAV file created by yt-dlp in the output dir
            candidates = list(self.output_dir.glob(f"{filename}*.wav"))
            if not candidates:
                raise RuntimeError(
                    f"yt-dlp did not produce a WAV file for URL {url!r}"
                )
            wav_path = candidates[0]

        # Ensure 44100 Hz mono float32
        self._normalise_wav(wav_path)
        return wav_path

    # ------------------------------------------------------------------
    # Internal: direct URL download
    # ------------------------------------------------------------------

    def _download_direct(self, url: str, filename: str | None) -> Path:
        """Download a direct audio URL and convert to WAV."""
        if filename is None:
            # Derive name from URL
            url_path = url.split("?")[0].split("/")[-1]
            filename = Path(url_path).stem or "download"

        dest = self.output_dir / f"{filename}.wav"

        # Download to temp file first
        with tempfile.NamedTemporaryFile(suffix=Path(url).suffix, delete=False) as tmp:
            tmp_path = Path(tmp.name)

        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as response:
                tmp_path.write_bytes(response.read())
        except (urllib.error.URLError, urllib.error.HTTPError, OSError) as exc:
            tmp_path.unlink(missing_ok=True)
            raise RuntimeError(f"Failed to download {url!r}: {exc}") from exc

        # Convert to WAV
        try:
            ext = Path(url.split("?")[0]).suffix.lower()
            if ext in {".mp3", ".m4a"}:
                self._convert_with_ffmpeg(tmp_path, dest)
            else:
                self._convert_with_soundfile(tmp_path, dest)
        finally:
            tmp_path.unlink(missing_ok=True)

        return dest

    # ------------------------------------------------------------------
    # Internal: conversion helpers
    # ------------------------------------------------------------------

    def _convert_with_soundfile(self, src: Path, dest: Path) -> None:
        """Read with soundfile and write as 44100 Hz mono float32 WAV."""
        try:
            data, sr = sf.read(str(src), dtype="float32")
        except Exception as exc:
            raise RuntimeError(f"Cannot read audio file {src}: {exc}") from exc

        data = _to_mono_44100(data, sr)
        sf.write(str(dest), data, _TARGET_SR, subtype="FLOAT")

    def _convert_with_ffmpeg(self, src: Path, dest: Path) -> None:
        """Convert mp3/m4a to WAV using ffmpeg subprocess."""
        if shutil.which("ffmpeg") is None:
            raise RuntimeError(
                "ffmpeg is required to convert mp3/m4a files but was not found on PATH."
            )
        cmd = [
            "ffmpeg", "-y",
            "-i", str(src),
            "-ar", str(_TARGET_SR),
            "-ac", "1",
            "-sample_fmt", "flt",
            str(dest),
        ]
        try:
            subprocess.run(cmd, check=True, capture_output=True, text=True)
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(
                f"ffmpeg conversion failed for {src}:\n{exc.stderr}"
            ) from exc

    def _normalise_wav(self, path: Path) -> None:
        """Re-read a WAV file and overwrite as 44100 Hz mono float32."""
        try:
            data, sr = sf.read(str(path), dtype="float32")
        except Exception:
            return  # If we can't read it, leave it as-is
        data = _to_mono_44100(data, sr)
        sf.write(str(path), data, _TARGET_SR, subtype="FLOAT")
