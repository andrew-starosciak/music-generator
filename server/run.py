"""Entry point for the dashboard server."""

import os
import sys
from pathlib import Path

# Ensure project root is on sys.path for uvicorn reload subprocess
_root = str(Path(__file__).resolve().parent.parent)
if _root not in sys.path:
    sys.path.insert(0, _root)
os.environ.setdefault("PYTHONPATH", _root)

import uvicorn

if __name__ == "__main__":
    uvicorn.run("server.app:app", host="0.0.0.0", port=8420, reload=True)
