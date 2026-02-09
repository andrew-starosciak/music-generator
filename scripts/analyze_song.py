#!/usr/bin/env python
"""CLI for the full song analysis pipeline.

Accepts a local audio file or URL (YouTube, SoundCloud), then runs analysis,
stem separation, and drum extraction.  Results are written to an organised
output directory and a human-readable summary is printed.

Usage examples::

    # Analyze a local file
    python scripts/analyze_song.py /path/to/song.wav

    # Analyze from YouTube URL
    python scripts/analyze_song.py "https://youtube.com/watch?v=..."

    # Analyze from SoundCloud
    python scripts/analyze_song.py "https://soundcloud.com/artist/track"

    # Just analyze (no stem separation or sample extraction)
    python scripts/analyze_song.py song.wav --analyze-only

    # Separate stems only
    python scripts/analyze_song.py song.wav --stems-only

    # Extract drum samples
    python scripts/analyze_song.py song.wav --extract-drums --output samples/from_song

    # Full pipeline with custom output
    python scripts/analyze_song.py song.wav --output output/song_analysis/
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

# Allow running from the repo root without installing the package.
_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT / "src"))


# ---------------------------------------------------------------------------
# Conditional imports -- each module may be unavailable if it's still being
# built by another agent or if an external dependency is missing.
# ---------------------------------------------------------------------------

_HAVE_DOWNLOADER = False
_HAVE_ANALYZER = False
_HAVE_SEPARATOR = False
_HAVE_EXTRACTOR = False

try:
    from engine.ai.audio_downloader import AudioDownloader
    _HAVE_DOWNLOADER = True
except Exception as _exc:  # noqa: F841
    _DOWNLOADER_ERR = str(_exc)

try:
    from engine.ai.song_analyzer import SongAnalyzer, SongProfile
    _HAVE_ANALYZER = True
except Exception as _exc:
    _ANALYZER_ERR = str(_exc)

try:
    from engine.ai.stem_separator import StemSeparator
    _HAVE_SEPARATOR = True
except Exception as _exc:
    _SEPARATOR_ERR = str(_exc)

try:
    from engine.ai.drum_extractor import DrumExtractor
    _HAVE_EXTRACTOR = True
except Exception as _exc:
    _EXTRACTOR_ERR = str(_exc)


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------

_WIDTH = 54


def _header(title: str) -> str:
    """Return a double-line header."""
    return f"\n{title}\n{'=' * _WIDTH}"


def _section(title: str) -> str:
    """Return a single-line section header."""
    return f"\n{title}\n{'-' * _WIDTH}"


def _brightness_label(value: float) -> str:
    if value < 0.3:
        return "dark"
    if value < 0.6:
        return "moderate"
    return "bright"


def _energy_label(value: float) -> str:
    if value < 0.3:
        return "low"
    if value < 0.6:
        return "moderate"
    return "high"


def _midi_to_note_name(midi: int) -> str:
    """Convert a MIDI number to a note name like C2, F#3."""
    names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
    octave = (midi // 12) - 1
    note = names[midi % 12]
    return f"{note}{octave}"


# ---------------------------------------------------------------------------
# Input detection
# ---------------------------------------------------------------------------

def _is_url(input_str: str) -> bool:
    """Return True if *input_str* looks like a URL rather than a file path."""
    try:
        parsed = urlparse(input_str)
        return parsed.scheme in ("http", "https") and bool(parsed.netloc)
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Pipeline steps
# ---------------------------------------------------------------------------

def step_acquire(input_path: str, output_dir: Path) -> Path | None:
    """Download from URL or copy/convert a local file into *output_dir*.

    Returns the path to the local WAV file, or None on failure.
    """
    if _is_url(input_path):
        if not _HAVE_DOWNLOADER:
            print(f"  [skip] AudioDownloader unavailable: {_DOWNLOADER_ERR}")
            return None
        print(f"  Downloading from URL ...")
        try:
            dl = AudioDownloader(output_dir=str(output_dir))
            wav = dl.download(input_path, filename="original")
            print(f"  Downloaded: {wav}")
            return wav
        except ImportError as exc:
            print(f"  [error] Missing dependency for download: {exc}")
            return None
        except Exception as exc:
            print(f"  [error] Download failed: {exc}")
            return None
    else:
        src = Path(input_path)
        if not src.exists():
            print(f"  [error] File not found: {input_path}")
            return None
        dest = output_dir / f"original{src.suffix}"
        output_dir.mkdir(parents=True, exist_ok=True)
        if src.resolve() != dest.resolve():
            shutil.copy2(src, dest)
        print(f"  Source: {src}")
        return dest


def step_analyze(audio_path: Path) -> tuple[Any | None, dict | None]:
    """Run SongAnalyzer on *audio_path*.

    Returns (SongProfile, engine_params) or (None, None) on failure.
    """
    if not _HAVE_ANALYZER:
        print(f"  [skip] SongAnalyzer unavailable: {_ANALYZER_ERR}")
        return None, None
    try:
        analyzer = SongAnalyzer()
        profile = analyzer.analyze(str(audio_path))
        params = analyzer.suggest_engine_params(profile)
        return profile, params
    except Exception as exc:
        print(f"  [error] Analysis failed: {exc}")
        return None, None


def step_separate(audio_path: Path, stems_dir: Path) -> dict[str, Path] | None:
    """Separate *audio_path* into stems.

    Returns a dict mapping stem names to file paths, or None on failure.
    """
    if not _HAVE_SEPARATOR:
        print(f"  [skip] StemSeparator unavailable: {_SEPARATOR_ERR}")
        return None
    try:
        separator = StemSeparator(output_dir=str(stems_dir))
        methods = separator.available_methods()
        method = "auto"
        print(f"  Available methods: {', '.join(methods)}")
        stems = separator.separate(str(audio_path), method=method)
        return stems
    except ImportError as exc:
        print(f"  [error] Missing dependency for stem separation: {exc}")
        print(f"  Hint: try installing demucs (pip install demucs) "
              f"or ensure librosa is available.")
        return None
    except Exception as exc:
        print(f"  [error] Stem separation failed: {exc}")
        return None


def step_extract_drums(
    stems: dict[str, Path] | None,
    audio_path: Path,
    kit_dir: Path,
) -> tuple[list | None, Path | None]:
    """Extract drum hits from the percussive/drum stem.

    Falls back to the original audio if no percussive stem is available.
    Returns (hits_list, kit_json_path) or (None, None) on failure.
    """
    if not _HAVE_EXTRACTOR:
        print(f"  [skip] DrumExtractor unavailable: {_EXTRACTOR_ERR}")
        return None, None

    # Find the best source for drum extraction
    drum_source = audio_path  # fallback
    if stems:
        for key in ("drums", "percussive", "percussion"):
            if key in stems:
                drum_source = stems[key]
                break

    try:
        extractor = DrumExtractor()
        hits = extractor.extract_hits(str(drum_source))
        if hits:
            kit_dir.mkdir(parents=True, exist_ok=True)
            kit_path = extractor.save_kit(hits, str(kit_dir))
            return hits, kit_path
        else:
            print("  No drum hits detected.")
            return [], None
    except Exception as exc:
        print(f"  [error] Drum extraction failed: {exc}")
        return None, None


# ---------------------------------------------------------------------------
# Result saving
# ---------------------------------------------------------------------------

def _save_profile(profile: Any, output_dir: Path) -> Path:
    """Serialise a SongProfile to JSON."""
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "profile.json"

    # SongProfile may have a .to_dict() or be a dataclass; handle both.
    if hasattr(profile, "to_dict"):
        data = profile.to_dict()
    elif hasattr(profile, "__dataclass_fields__"):
        from dataclasses import asdict
        data = asdict(profile)
    elif hasattr(profile, "__dict__"):
        data = {
            k: v for k, v in profile.__dict__.items()
            if not k.startswith("_")
        }
    else:
        data = {"raw": str(profile)}

    # Make sure numpy arrays etc. are serialisable
    data = _json_safe(data)

    with open(path, "w") as f:
        json.dump(data, f, indent=2, default=str)
    return path


def _save_engine_params(params: dict, output_dir: Path) -> Path:
    """Write suggested engine parameters to JSON."""
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "engine_params.json"
    with open(path, "w") as f:
        json.dump(_json_safe(params), f, indent=2, default=str)
    return path


def _json_safe(obj: Any) -> Any:
    """Recursively convert numpy types and other non-JSON objects."""
    import numpy as np

    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    return obj


# ---------------------------------------------------------------------------
# Pretty-print summary
# ---------------------------------------------------------------------------

def print_summary(
    song_name: str,
    profile: Any | None,
    params: dict | None,
    stems: dict[str, Path] | None,
    hits: list | None,
    kit_path: Path | None,
    output_dir: Path,
) -> None:
    """Print a nicely formatted summary of the analysis results."""
    print(_header(f"Song Analysis: {song_name}"))

    # -- Analysis --
    if profile is not None:
        bpm = getattr(profile, "bpm", None)
        key = getattr(profile, "key", None)
        scale = getattr(profile, "scale", None)
        duration = getattr(profile, "duration_sec", None)
        brightness = getattr(profile, "brightness", None)
        energy = getattr(profile, "energy", None)
        dominant_notes = getattr(profile, "dominant_notes", None)
        suggested_root = getattr(profile, "suggested_root", None)
        suggested_scale = getattr(profile, "suggested_scale", None)

        if bpm is not None:
            print(f"  BPM:        {bpm:.1f}")
        if key is not None:
            # key may already include the scale (e.g. "C major"), so only
            # append scale if it is not already part of the key string.
            if scale and scale.lower() not in key.lower():
                print(f"  Key:        {key} {scale}")
            else:
                print(f"  Key:        {key}")
        if scale and key is None:
            print(f"  Scale:      {scale}")
        if duration is not None:
            print(f"  Duration:   {duration:.1f}s")
        if brightness is not None:
            print(f"  Brightness: {brightness:.2f} ({_brightness_label(brightness)})")
        if energy is not None:
            print(f"  Energy:     {energy:.2f} ({_energy_label(energy)})")

        if dominant_notes:
            if isinstance(dominant_notes, (list, tuple)):
                notes_str = ", ".join(str(n) for n in dominant_notes)
            else:
                notes_str = str(dominant_notes)
            print(f"\n  Dominant Notes: {notes_str}")

        if suggested_root is not None:
            if isinstance(suggested_root, (int, float)):
                root_name = _midi_to_note_name(int(suggested_root))
                print(f"  Suggested Root: {root_name} (MIDI {int(suggested_root)})")
            else:
                print(f"  Suggested Root: {suggested_root}")

        if suggested_scale is not None:
            print(f"  Suggested Scale: {suggested_scale}")

    # -- Stems --
    if stems:
        # Try to figure out which method was used
        print(_section("Stem Separation"))
        max_key_len = max(len(k) for k in stems)
        for name, path in sorted(stems.items()):
            print(f"  {name:<{max_key_len + 1}} {path}")

    # -- Drum extraction --
    if hits is not None and len(hits) > 0:
        print(_section(f"Drum Extraction ({len(hits)} hits found)"))

        # Group by category
        categories: dict[str, list] = {}
        for hit in hits:
            cat = getattr(hit, "category", "unknown")
            categories.setdefault(cat, []).append(hit)

        for cat in sorted(categories):
            cat_hits = categories[cat]
            confidences = [
                getattr(h, "confidence", 0.0) for h in cat_hits
            ]
            avg_conf = sum(confidences) / len(confidences) if confidences else 0.0
            print(f"  {cat:<8} {len(cat_hits):>3} hits (avg confidence: {avg_conf:.2f})")

        if kit_path is not None:
            print(f"\n  Kit saved to: {kit_path}")

    # -- Engine params --
    if params:
        print(_section("Engine Parameters"))
        print("  To generate a similar beat:\n")
        bpm_val = params.get("bpm") or (getattr(profile, "bpm", 120) if profile else 120)
        print(f"    from engine.core.config import EngineConfig")
        print(f"    config = EngineConfig(bpm={bpm_val})")

        root_val = params.get("root") or (
            getattr(profile, "suggested_root", None) if profile else None
        )
        scale_val = params.get("scale") or (
            getattr(profile, "suggested_scale", None) or
            getattr(profile, "scale", None)
            if profile else None
        )
        darkness = params.get("darkness")
        decay_808 = (
            params.get("808_decay_ms")
            or params.get("decay_808_ms")
            or params.get("suggested_808_decay")
        )

        hints = []
        if root_val is not None:
            if isinstance(root_val, (int, float)):
                hints.append(f"Root: {_midi_to_note_name(int(root_val))}")
            else:
                hints.append(f"Root: {root_val}")
        if scale_val is not None:
            hints.append(f"Scale: {scale_val}")
        if darkness is not None:
            hints.append(f"Darkness: {darkness:.2f}")
        if decay_808 is not None:
            hints.append(f"808 decay: {int(decay_808)}ms")
        if hints:
            print(f"    # {', '.join(hints)}")

        bpm_int = int(round(bpm_val)) if bpm_val else 120
        print(f"\n  Or use preview.py:")
        print(f"    python preview.py mix --bpm {bpm_int} --bars 8")

    # -- Output dir --
    print(f"\n  Output directory: {output_dir}/")
    print()


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run_pipeline(args: argparse.Namespace) -> None:
    """Execute the analysis pipeline according to *args*."""
    input_path: str = args.input
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    do_analyze = not args.stems_only
    do_stems = not args.analyze_only
    do_drums = not args.analyze_only and not args.stems_only or args.extract_drums

    song_name = Path(input_path).name if not _is_url(input_path) else input_path

    t0 = time.monotonic()

    # ---- Step 1: Acquire audio ----
    print(f"\n[1/4] Acquiring audio ...")
    wav_path = step_acquire(input_path, output_dir)
    if wav_path is None:
        print("\nFailed to acquire audio.  Aborting.")
        sys.exit(1)

    # ---- Step 2: Analyze ----
    profile = None
    params = None
    if do_analyze:
        print(f"\n[2/4] Analyzing audio ...")
        profile, params = step_analyze(wav_path)
        if profile is not None:
            _save_profile(profile, output_dir)
        if params is not None:
            _save_engine_params(params, output_dir)
    else:
        print(f"\n[2/4] Analysis ... skipped (--stems-only)")

    # ---- Step 3: Separate stems ----
    stems = None
    if do_stems:
        stems_dir = output_dir / "stems"
        print(f"\n[3/4] Separating stems ...")
        stems = step_separate(wav_path, stems_dir)
    else:
        print(f"\n[3/4] Stem separation ... skipped (--analyze-only)")

    # ---- Step 4: Extract drums ----
    hits = None
    kit_path = None
    if do_drums:
        kit_dir = output_dir / "extracted_kit"
        print(f"\n[4/4] Extracting drum hits ...")
        hits, kit_path = step_extract_drums(stems, wav_path, kit_dir)
    else:
        print(f"\n[4/4] Drum extraction ... skipped")

    elapsed = time.monotonic() - t0
    print(f"\nPipeline completed in {elapsed:.1f}s")

    # ---- Summary ----
    print_summary(
        song_name=song_name,
        profile=profile,
        params=params,
        stems=stems,
        hits=hits,
        kit_path=kit_path,
        output_dir=output_dir,
    )


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="analyze_song.py",
        description=(
            "Full song analysis pipeline: download, analyze, separate stems, "
            "and extract drum samples."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    parser.add_argument(
        "input",
        type=str,
        help=(
            "Audio file path or URL (YouTube, SoundCloud, direct link).  "
            "Local files: .wav, .mp3, .ogg, .flac, .m4a."
        ),
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default=None,
        help=(
            "Output directory for results "
            "(default: output/song_analysis/<filename>/)."
        ),
    )

    mode = parser.add_argument_group("pipeline mode")
    mode.add_argument(
        "--analyze-only",
        action="store_true",
        help="Only run analysis (skip stem separation and drum extraction).",
    )
    mode.add_argument(
        "--stems-only",
        action="store_true",
        help="Only run stem separation (skip analysis and drum extraction).",
    )
    mode.add_argument(
        "--extract-drums",
        action="store_true",
        help="Force drum extraction even with other mode flags.",
    )

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    # Default output directory based on input name
    if args.output is None:
        if _is_url(args.input):
            name = "url_download"
        else:
            name = Path(args.input).stem
        args.output = str(Path("output") / "song_analysis" / name)

    run_pipeline(args)


if __name__ == "__main__":
    main()
