#!/usr/bin/env python
"""CLI script for discovering and downloading drum samples from Freesound.org.

Usage examples::

    # Download a full trap drum kit (searches for kick, snare, clap, etc.)
    python scripts/download_samples.py --style trap --output samples/freesound_trap

    # Search for specific sounds
    python scripts/download_samples.py --search "808 bass" --tags kick,bass --output samples/808_bass

    # Download more results
    python scripts/download_samples.py --search "trap hi-hat" --num 10 --output samples/hihats

Requires a free Freesound API key.  Get one at https://freesound.org/apiv2/apply/
Then set it:  export FREESOUND_API_KEY=your_key_here
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running from the repo root without installing the package.
_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT / "src"))

from engine.synthesis.sample_finder import FreesoundError, FreesoundFinder  # noqa: E402


_NO_KEY_MESSAGE = """\
==========================================================
  Freesound API key not found.
==========================================================

To use this script you need a free Freesound.org API key.
It takes about 30 seconds to get one:

  1. Go to https://freesound.org/apiv2/apply/
  2. Log in (or create a free account)
  3. Fill in a short form to get your API key
  4. Set the environment variable:

       export FREESOUND_API_KEY=your_key_here

  Or pass it directly:

       python scripts/download_samples.py --api-key YOUR_KEY ...

==========================================================
"""


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download drum samples from Freesound.org",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--style",
        choices=["trap", "boombap", "lofi"],
        help="Download a complete drum kit for the given style.",
    )
    parser.add_argument(
        "--search",
        type=str,
        default=None,
        help="Free-text search query (e.g. '808 bass').",
    )
    parser.add_argument(
        "--tags",
        type=str,
        default=None,
        help="Comma-separated tag filters (e.g. 'kick,bass').",
    )
    parser.add_argument(
        "--num",
        type=int,
        default=5,
        help="Number of results to download (default: 5).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="samples/downloaded",
        help="Output directory (default: samples/downloaded).",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="Freesound API key (overrides FREESOUND_API_KEY env var).",
    )
    parser.add_argument(
        "--max-duration",
        type=float,
        default=5.0,
        help="Maximum sample duration in seconds (default: 5.0).",
    )

    args = parser.parse_args()

    if not args.style and not args.search:
        parser.error("Specify either --style (for a full kit) or --search (for specific sounds).")

    # Create finder.
    finder = FreesoundFinder(api_key=args.api_key)

    if finder.api_key is None:
        print(_NO_KEY_MESSAGE, file=sys.stderr)
        sys.exit(1)

    tags = [t.strip() for t in args.tags.split(",")] if args.tags else None

    try:
        if args.style:
            # Download a full drum kit.
            print(f"Downloading {args.style} drum kit to {args.output}/\n")
            kit_files = finder.find_drum_kit(
                style=args.style,
                output_dir=args.output,
            )
            if kit_files:
                print(f"\nDrum kit complete! {len(kit_files)} samples downloaded.")
                print(f"Load with: SampleDrumKit.from_directory('{args.output}')")
            else:
                print("No samples were downloaded.")

        else:
            # Free-text search and download.
            print(f"Searching Freesound for: {args.search!r}")
            if tags:
                print(f"  Tags: {', '.join(tags)}")
            print(f"  Max duration: {args.max_duration}s")
            print(f"  Downloading up to {args.num} results to {args.output}/\n")

            downloaded = finder.search_and_download(
                query=args.search,
                output_dir=args.output,
                tags=tags,
                num_results=args.num,
            )
            if downloaded:
                print(f"\nDone! {len(downloaded)} samples saved to {args.output}/")
            else:
                print("No matching samples found.")

    except FreesoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
