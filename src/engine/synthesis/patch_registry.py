"""Patch registry mapping patch names to render functions and metadata.

Centralises the patch dispatch logic so that the arrangement renderer,
preview tool, and any future UI can look up patches by name without
maintaining parallel if/elif chains.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass(frozen=True)
class PatchEntry:
    """Describes a named synthesis patch.

    Attributes
    ----------
    name:
        Canonical patch name (e.g. ``"reese"``, ``"supersaw"``).
    track_type:
        Track category this patch belongs to (``"bass"``, ``"melody"``,
        ``"pad"``, ``"fx"``).
    fast_fn:
        Fast render function with signature
        ``(notes, total_samples, sr, bpm) -> ndarray``.
        Used for dashboard previews.  May be *None* if only HQ is available.
    hq_fn:
        High-quality render function (same signature).
        Used for full renders.  Falls back to *fast_fn* when *None*.
    stereo:
        Whether the patch produces stereo (2, N) output.
    tags:
        Free-form tags for filtering (e.g. ``{"sub", "modulated"}``).
    """

    name: str
    track_type: str
    fast_fn: Callable | None = None
    hq_fn: Callable | None = None
    stereo: bool = False
    tags: frozenset[str] = field(default_factory=frozenset)

    def get_render_fn(self, fast: bool = True) -> Callable | None:
        """Return the appropriate render function for the quality mode."""
        if fast:
            return self.fast_fn or self.hq_fn
        return self.hq_fn or self.fast_fn


class PatchRegistry:
    """Registry of named synthesis patches.

    Usage::

        registry = PatchRegistry()
        registry.register(PatchEntry(name="reese", track_type="bass", ...))

        entry = registry.get("bass", "reese")
        fn = entry.get_render_fn(fast=False)
        audio = fn(notes, total_samples, sr, bpm)
    """

    def __init__(self) -> None:
        self._entries: dict[tuple[str, str], PatchEntry] = {}

    def register(self, entry: PatchEntry) -> None:
        """Register a patch entry, keyed by (track_type, name)."""
        self._entries[(entry.track_type, entry.name)] = entry

    def get(self, track_type: str, name: str) -> PatchEntry | None:
        """Look up a patch by track type and name."""
        return self._entries.get((track_type, name))

    def list_patches(self, track_type: str | None = None) -> list[PatchEntry]:
        """List all registered patches, optionally filtered by track type."""
        entries = self._entries.values()
        if track_type is not None:
            entries = [e for e in entries if e.track_type == track_type]
        return sorted(entries, key=lambda e: (e.track_type, e.name))

    def names(self, track_type: str | None = None) -> list[str]:
        """Return sorted list of patch names, optionally filtered by track type."""
        return [e.name for e in self.list_patches(track_type)]
