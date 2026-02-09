#!/usr/bin/env python
"""Organize manually-downloaded sample packs into the standard kit format.

Scans an input directory recursively for WAV files, auto-categorises them by
filename keywords, copies them into a clean directory structure, and writes a
``kit.json`` mapping that :class:`~engine.synthesis.sample_player.SampleDrumKit`
can load directly.

Usage examples::

    # Organize a downloaded sample pack
    python scripts/organize_samples.py /path/to/downloaded/pack --output samples/my_kit

    # Dry-run to preview categorisation without copying
    python scripts/organize_samples.py /path/to/pack --dry-run

Handles common naming patterns found in packs from Cymatics, WavGrind,
Splice, etc.:

    Kick_01.wav, 808-Zay.wav, HH_Closed_Bright.wav, SD_Trap_Hard.wav,
    CLAP_Vintage.wav, OpenHat_03.wav, Perc_Shaker.wav, Rim-Shot_02.wav
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

# Allow running from the repo root without installing the package.
_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT / "src"))


# ---------------------------------------------------------------------------
# Category detection
# ---------------------------------------------------------------------------

# Each category is a tuple of (canonical_name, [keyword_patterns]).
# Patterns are tested against the lowercased filename stem.  Order matters --
# more specific patterns should come first to avoid false positives (e.g.
# "hihat_open" before "hihat").
_CATEGORIES: list[tuple[str, list[str]]] = [
    ("hihat_open", [
        r"(hi[\-_\s]?hat|hh)[\-_\s]*(open|op)",
        r"open[\-_\s]*(hi[\-_\s]?hat|hh)",
        r"oh[\-_\s]*\d",
    ]),
    ("hihat_closed", [
        r"(hi[\-_\s]?hat|hh)[\-_\s]*(closed|cl)",
        r"closed[\-_\s]*(hi[\-_\s]?hat|hh)",
        r"ch[\-_\s]*\d",
        r"\bhh\b",
        r"hi[\-_\s]?hat",
    ]),
    ("kick_808", [
        r"808",
        r"kick[\-_\s]*808",
    ]),
    ("kick_punchy", [
        r"kick",
        r"\bkk\b",
        r"\bbd\b",
        r"bass[\-_\s]*drum",
    ]),
    ("snare", [
        r"snare",
        r"\bsnr\b",
        r"\bsd\b",
    ]),
    ("clap", [
        r"clap",
        r"\bclp\b",
        r"\bcl\b",
    ]),
    ("rimshot", [
        r"rim[\-_\s]?shot",
        r"\brim\b",
    ]),
    ("tom_low", [
        r"tom[\-_\s]*(low|lo|1)",
    ]),
    ("tom_mid", [
        r"tom[\-_\s]*(mid|2)",
    ]),
    ("tom_high", [
        r"tom[\-_\s]*(hi|high|3)",
    ]),
    ("cowbell", [
        r"cowbell",
        r"\bcow\b",
    ]),
    ("perc", [
        r"perc",
        r"shaker",
        r"tamb",
        r"conga",
        r"bongo",
        r"block",
        r"triangle",
        r"tom",  # unspecified toms go to perc
    ]),
]

# Note mapping matching SampleDrumKit expectations.
_NOTE_MAP: dict[str, list[int]] = {
    "kick_808": [35, 36],
    "kick_punchy": [36],
    "snare": [38, 40],
    "clap": [39],
    "hihat_closed": [42, 44, 51],
    "hihat_open": [46, 49],
    "rimshot": [37],
    "tom_low": [41, 43],
    "tom_mid": [45, 47],
    "tom_high": [48, 50],
    "cowbell": [56],
}


def categorize_file(filename: str) -> str | None:
    """Return the canonical category name for a sample filename, or None."""
    stem = Path(filename).stem.lower()
    for category, patterns in _CATEGORIES:
        for pat in patterns:
            if re.search(pat, stem):
                return category
    return None


def scan_and_categorize(input_dir: Path) -> dict[str, list[Path]]:
    """Recursively scan *input_dir* for WAV files and group by category.

    Returns a dict mapping category names to lists of file paths.
    Uncategorised files are collected under the key ``"unknown"``.
    """
    categorized: dict[str, list[Path]] = {}

    wav_files = sorted(input_dir.rglob("*.wav"))
    for wav in wav_files:
        cat = categorize_file(wav.name)
        key = cat or "unknown"
        categorized.setdefault(key, []).append(wav)

    return categorized


def organize(
    input_dir: Path,
    output_dir: Path,
    dry_run: bool = False,
) -> dict[str, list[Path]]:
    """Copy and organise samples from *input_dir* into *output_dir*.

    Returns the categorised mapping of what was copied.
    """
    categorized = scan_and_categorize(input_dir)

    if not dry_run:
        output_dir.mkdir(parents=True, exist_ok=True)

    copied: dict[str, list[Path]] = {}

    for category, files in sorted(categorized.items()):
        for i, src in enumerate(files):
            if category == "unknown":
                # Put uncategorised files in an 'other' subdirectory.
                dest_name = src.name
            elif len(files) == 1:
                dest_name = f"{category}.wav"
            else:
                dest_name = f"{category}_{i + 1}.wav"

            if category == "unknown":
                dest = output_dir / "other" / dest_name
            else:
                dest = output_dir / dest_name

            if not dry_run:
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dest)

            copied.setdefault(category, []).append(dest)

    # Write kit.json (pick the first file for each note mapping).
    if not dry_run:
        note_map: dict[str, str] = {}
        for category, files in copied.items():
            if category == "unknown":
                continue
            notes = _NOTE_MAP.get(category, [])
            if not notes or not files:
                continue
            # Use the first file's stem for the mapping.
            stem = files[0].stem
            for note in notes:
                note_map[str(note)] = stem

        if note_map:
            kit_json = output_dir / "kit.json"
            with open(kit_json, "w") as f:
                json.dump(note_map, f, indent=2)

    return copied


def print_summary(
    categorized: dict[str, list[Path]],
    output_dir: Path,
    dry_run: bool,
) -> None:
    """Print a human-readable summary of the categorisation."""
    action = "Would copy" if dry_run else "Copied"
    total = sum(len(v) for v in categorized.values())

    print(f"\n{'=' * 60}")
    print(f"  Sample Organization Summary")
    print(f"{'=' * 60}")

    for category in sorted(categorized.keys()):
        files = categorized[category]
        label = category.replace("_", " ").title()
        if category == "unknown":
            label = "Uncategorised"
        print(f"\n  {label} ({len(files)} files):")
        for f in files[:5]:
            print(f"    {f.name}")
        if len(files) > 5:
            print(f"    ... and {len(files) - 5} more")

    print(f"\n{'=' * 60}")
    print(f"  {action} {total} files to {output_dir}/")
    if not dry_run:
        kit_json = output_dir / "kit.json"
        if kit_json.exists():
            print(f"  Kit mapping: {kit_json}")
            print(f"  Load with:   SampleDrumKit.from_directory('{output_dir}')")
    print(f"{'=' * 60}\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Organize sample packs into the standard kit format.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "input_dir",
        type=str,
        help="Input directory to scan for WAV files (searched recursively).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="samples/organized",
        help="Output directory (default: samples/organized).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview categorisation without copying files.",
    )

    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output)

    if not input_dir.is_dir():
        print(f"Error: {input_dir} is not a directory.", file=sys.stderr)
        sys.exit(1)

    categorized = organize(input_dir, output_dir, dry_run=args.dry_run)

    if not categorized:
        print(f"No WAV files found in {input_dir}")
        sys.exit(0)

    print_summary(categorized, output_dir, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
