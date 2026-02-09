"""Audio file cleanup utilities."""

from __future__ import annotations

import time
from pathlib import Path

OUTPUT_DIR = Path("output/dashboard_preview")
MAX_AGE_SEC = 300  # 5 minutes


def cleanup_old_previews() -> int:
    """Delete preview WAVs older than MAX_AGE_SEC. Returns count deleted."""
    if not OUTPUT_DIR.exists():
        return 0
    now = time.time()
    deleted = 0
    for f in OUTPUT_DIR.glob("preview_*.wav"):
        if now - f.stat().st_mtime > MAX_AGE_SEC:
            f.unlink(missing_ok=True)
            deleted += 1
    return deleted
