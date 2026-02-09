"""Freesound.org API client for discovering and downloading drum samples.

Provides a :class:`FreesoundFinder` that searches Freesound's public API for
samples matching text queries and tags, downloads high-quality OGG previews
(no OAuth required), and optionally converts them to WAV using *soundfile*.

A convenience method :meth:`FreesoundFinder.find_drum_kit` automates building
a complete drum kit from Freesound search results, producing a directory that
:class:`~engine.synthesis.sample_player.SampleDrumKit` can load directly.

Requires a free API key from https://freesound.org/apiv2/apply/
Set via the ``FREESOUND_API_KEY`` environment variable or pass directly to the
constructor.

Only uses :mod:`urllib.request` from the standard library (no *requests*
dependency).
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any


_BASE_URL = "https://freesound.org/apiv2"

# Instrument search queries used by find_drum_kit, keyed by style.
_DRUM_KIT_QUERIES: dict[str, dict[str, dict[str, Any]]] = {
    "trap": {
        "kick_808": {"query": "808 kick", "tags": ["kick", "bass"]},
        "snare": {"query": "trap snare", "tags": ["snare"]},
        "clap": {"query": "trap clap", "tags": ["clap"]},
        "hihat_closed": {"query": "trap closed hi-hat", "tags": ["hihat"]},
        "hihat_open": {"query": "trap open hi-hat", "tags": ["hihat"]},
        "rimshot": {"query": "rimshot", "tags": ["rimshot"]},
    },
    "boombap": {
        "kick_808": {"query": "boom bap kick", "tags": ["kick"]},
        "snare": {"query": "boom bap snare", "tags": ["snare"]},
        "clap": {"query": "clap", "tags": ["clap"]},
        "hihat_closed": {"query": "closed hi-hat", "tags": ["hihat"]},
        "hihat_open": {"query": "open hi-hat", "tags": ["hihat"]},
        "rimshot": {"query": "rimshot", "tags": ["rimshot"]},
    },
    "lofi": {
        "kick_808": {"query": "lo-fi kick drum", "tags": ["kick"]},
        "snare": {"query": "lo-fi snare", "tags": ["snare"]},
        "clap": {"query": "clap", "tags": ["clap"]},
        "hihat_closed": {"query": "lo-fi closed hi-hat", "tags": ["hihat"]},
        "hihat_open": {"query": "lo-fi open hi-hat", "tags": ["hihat"]},
        "rimshot": {"query": "rimshot", "tags": ["rimshot"]},
    },
}

# Default note mapping matching the format used by SampleDrumKit / kit.json.
_DEFAULT_NOTE_MAP: dict[str, int] = {
    "kick_808": 36,
    "snare": 38,
    "clap": 39,
    "hihat_closed": 42,
    "hihat_open": 46,
    "rimshot": 37,
    "tom_low": 41,
    "tom_mid": 45,
    "tom_high": 48,
    "cowbell": 56,
}


class FreesoundError(Exception):
    """Raised on Freesound API errors."""


class FreesoundFinder:
    """Search and download samples from Freesound.org.

    Requires a free API key from https://freesound.org/apiv2/apply/
    Set via ``FREESOUND_API_KEY`` environment variable or pass to constructor.
    """

    def __init__(self, api_key: str | None = None) -> None:
        self.api_key: str | None = api_key or os.environ.get("FREESOUND_API_KEY")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _require_key(self) -> str:
        if not self.api_key:
            raise FreesoundError(
                "No Freesound API key configured.\n"
                "Get a free key at https://freesound.org/apiv2/apply/\n"
                "Then either:\n"
                "  export FREESOUND_API_KEY=your_key_here\n"
                "  or pass api_key='...' to FreesoundFinder()"
            )
        return self.api_key

    def _api_get(self, endpoint: str, params: dict[str, str] | None = None) -> dict:
        """Make an authenticated GET request to the Freesound API."""
        key = self._require_key()
        params = params or {}
        params["token"] = key
        url = f"{_BASE_URL}{endpoint}?{urllib.parse.urlencode(params)}"
        req = urllib.request.Request(url, headers={"Accept": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.loads(resp.read().decode())
        except urllib.error.HTTPError as exc:
            body = exc.read().decode(errors="replace")
            raise FreesoundError(
                f"Freesound API error {exc.code} on {endpoint}: {body}"
            ) from exc
        except urllib.error.URLError as exc:
            raise FreesoundError(f"Network error reaching Freesound: {exc}") from exc

    @staticmethod
    def _download_url(url: str, dest: Path) -> Path:
        """Download a URL to a local file path."""
        dest.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(url)
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                with open(dest, "wb") as f:
                    while True:
                        chunk = resp.read(8192)
                        if not chunk:
                            break
                        f.write(chunk)
        except urllib.error.URLError as exc:
            raise FreesoundError(f"Download failed for {url}: {exc}") from exc
        return dest

    @staticmethod
    def _ogg_to_wav(ogg_path: Path, wav_path: Path) -> Path:
        """Convert an OGG file to WAV using soundfile.

        Falls back to keeping the OGG if soundfile cannot read it.
        """
        try:
            import soundfile as sf
            import numpy as np

            data, sr = sf.read(str(ogg_path), dtype="float32")
            if data.ndim == 2:
                data = np.mean(data, axis=1).astype(np.float32)
            sf.write(str(wav_path), data, sr, subtype="PCM_16")
            ogg_path.unlink(missing_ok=True)
            return wav_path
        except Exception:
            # If conversion fails, keep the OGG and return its path.
            return ogg_path

    @staticmethod
    def _sanitize_filename(name: str) -> str:
        """Produce a filesystem-safe filename from a Freesound sound name."""
        name = re.sub(r"[^\w\s\-.]", "", name)
        name = re.sub(r"\s+", "_", name.strip())
        return name[:80] if name else "sound"

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def search(
        self,
        query: str,
        tags: list[str] | None = None,
        duration_max: float = 5.0,
        sort: str = "rating_desc",
        num_results: int = 10,
    ) -> list[dict]:
        """Search Freesound for samples matching *query* and optional *tags*.

        Parameters
        ----------
        query:
            Text search string (e.g. ``"trap snare"``).
        tags:
            Optional list of tags to filter by (combined with AND).
        duration_max:
            Maximum duration in seconds.
        sort:
            Sort order.  One of ``rating_desc``, ``downloads_desc``,
            ``created_desc``, ``duration_asc``, ``duration_desc``.
        num_results:
            Maximum number of results to return (1--150).

        Returns
        -------
        list[dict]
            Each dict contains: ``id``, ``name``, ``duration``, ``url``,
            ``tags``, ``avg_rating``, ``num_ratings``, ``preview_url``
            (direct-access HQ OGG preview link).
        """
        # Build the filter string.
        filters = [f"duration:[0 TO {duration_max}]"]
        if tags:
            tag_filter = " ".join(f'tag:"{t}"' for t in tags)
            filters.append(tag_filter)

        params = {
            "query": query,
            "filter": " ".join(filters),
            "sort": sort,
            "page_size": str(min(num_results, 150)),
            "fields": "id,name,duration,url,tags,avg_rating,num_ratings,previews",
        }

        data = self._api_get("/search/text/", params)
        results: list[dict] = []
        for item in data.get("results", [])[:num_results]:
            previews = item.get("previews", {})
            # Prefer HQ OGG, fall back to HQ MP3, then LQ OGG.
            preview_url = (
                previews.get("preview-hq-ogg")
                or previews.get("preview-hq-mp3")
                or previews.get("preview-lq-ogg")
                or ""
            )
            results.append(
                {
                    "id": item["id"],
                    "name": item.get("name", ""),
                    "duration": item.get("duration", 0.0),
                    "url": item.get("url", ""),
                    "tags": item.get("tags", []),
                    "avg_rating": item.get("avg_rating", 0.0),
                    "num_ratings": item.get("num_ratings", 0),
                    "preview_url": preview_url,
                }
            )
        return results

    def download(self, sound_id: int, output_path: str, as_wav: bool = True) -> Path:
        """Download a sound by its Freesound ID to *output_path*.

        Fetches the HQ OGG preview (no OAuth required) and optionally
        converts to WAV.

        Parameters
        ----------
        sound_id:
            Freesound sound ID.
        output_path:
            Destination file path.  Extension is adjusted automatically if
            conversion occurs.
        as_wav:
            If ``True`` (default), convert the OGG preview to WAV.

        Returns
        -------
        Path
            The path to the downloaded (and possibly converted) file.
        """
        # Get sound detail to find preview URL.
        detail = self._api_get(
            f"/sounds/{sound_id}/", {"fields": "id,name,previews"}
        )
        previews = detail.get("previews", {})
        preview_url = (
            previews.get("preview-hq-ogg")
            or previews.get("preview-hq-mp3")
            or ""
        )
        if not preview_url:
            raise FreesoundError(
                f"No preview URL available for sound {sound_id}"
            )

        out = Path(output_path)
        ogg_path = out.with_suffix(".ogg")
        self._download_url(preview_url, ogg_path)

        if as_wav:
            wav_path = out.with_suffix(".wav")
            return self._ogg_to_wav(ogg_path, wav_path)
        return ogg_path

    def search_and_download(
        self,
        query: str,
        output_dir: str,
        tags: list[str] | None = None,
        num_results: int = 5,
        as_wav: bool = True,
    ) -> list[Path]:
        """Search and download top results to *output_dir*.

        Parameters
        ----------
        query:
            Text search string.
        output_dir:
            Directory to save downloaded files into.
        tags:
            Optional tag filters.
        num_results:
            Number of results to download.
        as_wav:
            Convert OGG previews to WAV.

        Returns
        -------
        list[Path]
            Paths to downloaded files.
        """
        results = self.search(query, tags=tags, num_results=num_results)
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        downloaded: list[Path] = []
        for item in results:
            preview_url = item.get("preview_url", "")
            if not preview_url:
                continue

            safe_name = self._sanitize_filename(item["name"])
            ext = ".ogg" if preview_url.endswith(".ogg") else ".mp3"
            dest = out_dir / f"{safe_name}{ext}"

            self._download_url(preview_url, dest)

            if as_wav:
                wav_dest = dest.with_suffix(".wav")
                final = self._ogg_to_wav(dest, wav_dest)
            else:
                final = dest

            downloaded.append(final)
            print(
                f"  Downloaded: {item['name']} "
                f"({item['duration']:.1f}s, "
                f"rating {item['avg_rating']:.1f}/5, "
                f"{item['num_ratings']} ratings)"
            )

        return downloaded

    def find_drum_kit(
        self,
        style: str = "trap",
        output_dir: str = "samples/downloaded",
    ) -> dict[str, Path]:
        """Find and download a complete drum kit for a given *style*.

        Searches for kick, snare, clap, hi-hat (closed/open), and rimshot
        samples, downloads the top-rated result for each, and writes a
        ``kit.json`` mapping so the result can be loaded directly by
        :class:`~engine.synthesis.sample_player.SampleDrumKit`.

        Parameters
        ----------
        style:
            One of ``"trap"``, ``"boombap"``, ``"lofi"``.  Determines the
            search queries used for each instrument.
        output_dir:
            Directory to write the kit into.

        Returns
        -------
        dict[str, Path]
            Mapping from instrument name (e.g. ``"kick_808"``) to the
            downloaded file path.
        """
        queries = _DRUM_KIT_QUERIES.get(style)
        if queries is None:
            available = ", ".join(sorted(_DRUM_KIT_QUERIES.keys()))
            raise FreesoundError(
                f"Unknown style {style!r}. Available: {available}"
            )

        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        kit_files: dict[str, Path] = {}

        for instrument, search_cfg in queries.items():
            print(f"Searching for {instrument} ({style})...")
            results = self.search(
                query=search_cfg["query"],
                tags=search_cfg.get("tags"),
                num_results=1,
            )
            if not results:
                print(f"  No results found for {instrument}, skipping.")
                continue

            best = results[0]
            preview_url = best.get("preview_url", "")
            if not preview_url:
                print(f"  No preview available for {instrument}, skipping.")
                continue

            ext = ".ogg" if preview_url.endswith(".ogg") else ".mp3"
            ogg_dest = out_dir / f"{instrument}{ext}"
            self._download_url(preview_url, ogg_dest)

            wav_dest = out_dir / f"{instrument}.wav"
            final = self._ogg_to_wav(ogg_dest, wav_dest)
            kit_files[instrument] = final

            print(
                f"  Got: {best['name']} "
                f"({best['duration']:.1f}s, "
                f"rating {best['avg_rating']:.1f}/5)"
            )

        # Write kit.json so SampleDrumKit.from_directory can load it.
        if kit_files:
            note_map: dict[str, str] = {}
            for instrument in kit_files:
                if instrument in _DEFAULT_NOTE_MAP:
                    note_num = _DEFAULT_NOTE_MAP[instrument]
                    note_map[str(note_num)] = instrument
                    # Add common aliases (e.g. 35 and 36 for kick).
                    if instrument == "kick_808":
                        note_map["35"] = instrument
                    elif instrument == "snare":
                        note_map["40"] = instrument
                    elif instrument == "hihat_closed":
                        note_map["44"] = instrument
                        note_map["51"] = instrument
                    elif instrument == "hihat_open":
                        note_map["49"] = instrument

            kit_json_path = out_dir / "kit.json"
            with open(kit_json_path, "w") as f:
                json.dump(note_map, f, indent=2)
            print(f"\nKit mapping written to {kit_json_path}")

        return kit_files
