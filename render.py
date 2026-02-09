#!/usr/bin/env python
"""Render tracks and albums.

Usage:
    python render.py album_01.track_01_deep_f           # render one track
    python render.py album_01.track_01_deep_f --stems   # with stems
    python render.py album_01.track_01_deep_f --bpm 128
    python render.py album_01 --all                      # render entire album
    python render.py --list                              # list available tracks
"""

from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

# Ensure music/ and src/ are importable
_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "src"))


def _find_tracks(album_path: Path) -> list[str]:
    """Find all track_*.py files in an album directory."""
    return sorted(
        p.stem for p in album_path.glob("track_*.py")
        if not p.name.startswith("_")
    )


def _list_all() -> None:
    """List all available albums and tracks."""
    music_dir = _ROOT / "music"
    for album_dir in sorted(music_dir.iterdir()):
        if not album_dir.is_dir() or album_dir.name.startswith("_"):
            continue
        # Try to import album metadata
        try:
            mod = importlib.import_module(f"music.{album_dir.name}")
            title = getattr(mod, "TITLE", album_dir.name)
            bpm = getattr(mod, "BPM", "?")
            key = getattr(mod, "KEY", "?")
            scale = getattr(mod, "SCALE", "?")
            print(f"\n  {album_dir.name}/  —  {title}  ({key} {scale}, {bpm} BPM)")
        except Exception:
            print(f"\n  {album_dir.name}/")

        tracks = _find_tracks(album_dir)
        for track in tracks:
            print(f"    {album_dir.name}.{track}")


def _render_track(module_path: str, args: argparse.Namespace) -> None:
    """Import and render a single track."""
    try:
        mod = importlib.import_module(f"music.{module_path}")
    except ModuleNotFoundError as e:
        print(f"Error: could not find track '{module_path}': {e}", file=sys.stderr)
        sys.exit(1)

    render_fn = getattr(mod, "render", None)
    if render_fn is None:
        print(f"Error: '{module_path}' has no render() function", file=sys.stderr)
        sys.exit(1)

    # Build kwargs
    kwargs = {}
    if args.bpm is not None:
        kwargs["bpm"] = args.bpm
    if args.sr is not None:
        kwargs["sample_rate"] = args.sr
    if args.seed is not None:
        kwargs["seed"] = args.seed

    result = render_fn(**kwargs)

    # Output path
    if args.output:
        out_path = Path(args.output)
    else:
        parts = module_path.split(".")
        out_path = _ROOT / "output" / "/".join(parts[:-1]) / parts[-1] / "master.wav"

    from music._render import write_track, write_stems
    write_track(result, out_path)

    if args.stems:
        stems_fn = getattr(mod, "stems", None)
        if stems_fn:
            stem_data = stems_fn(**kwargs)
            if stem_data:
                stems_dir = out_path.parent / "stems"
                write_stems(stem_data, stems_dir, result.sample_rate)
                print(f"  Stems written to {stems_dir}/")
        else:
            print("  (no stems() function in this track)")


def _render_album(album_name: str, args: argparse.Namespace) -> None:
    """Render all tracks in an album."""
    album_dir = _ROOT / "music" / album_name
    if not album_dir.is_dir():
        print(f"Error: album '{album_name}' not found", file=sys.stderr)
        sys.exit(1)

    tracks = _find_tracks(album_dir)
    if not tracks:
        print(f"No tracks found in {album_dir}")
        return

    print(f"Rendering album: {album_name} ({len(tracks)} tracks)\n")
    for track in tracks:
        print(f"{'=' * 60}")
        _render_track(f"{album_name}.{track}", args)
        print()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render tracks and albums",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("target", nargs="?",
                        help="Track (album.track_name) or album name")
    parser.add_argument("--list", action="store_true",
                        help="List available tracks and albums")
    parser.add_argument("--all", action="store_true",
                        help="Render all tracks in an album")
    parser.add_argument("--stems", action="store_true",
                        help="Export individual stems")
    parser.add_argument("--bpm", type=float, default=None,
                        help="Override BPM")
    parser.add_argument("--sr", type=int, default=None,
                        help="Override sample rate")
    parser.add_argument("--seed", type=int, default=None,
                        help="Random seed")
    parser.add_argument("-o", "--output", type=str, default=None,
                        help="Override output path")

    args = parser.parse_args()

    if args.list:
        print("Available tracks:")
        _list_all()
        return

    if not args.target:
        parser.error("Specify a track (e.g. album_01.track_01_deep_f) or use --list")

    if args.all:
        _render_album(args.target, args)
    else:
        _render_track(args.target, args)


if __name__ == "__main__":
    main()
