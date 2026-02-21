"""FastAPI application for the music engine dashboard."""

from __future__ import annotations

import asyncio
import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from server.arrangement_renderer import ArrangementRenderer
from server.audio import cleanup_old_previews
from server.param_registry import ParamRegistry
from server.renderer import PreviewRenderer
from server.session import SessionManager
from server.state import ParameterStateManager
from server.ws import DashboardWebSocket

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

AUDIO_DIR = Path("output/dashboard_preview")
PALETTE_FILE = Path("palettes/sounds.json")


@asynccontextmanager
async def lifespan(app: FastAPI):
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)

    registry = ParamRegistry()
    state = ParameterStateManager(registry)
    renderer = PreviewRenderer(state)
    sessions = SessionManager()
    arrangement_renderer = ArrangementRenderer()
    recipe_sessions = SessionManager("output/dashboard_recipes")

    app.state.registry = registry
    app.state.param_state = state
    app.state.renderer = renderer
    app.state.sessions = sessions
    app.state.arrangement_renderer = arrangement_renderer
    app.state.recipe_sessions = recipe_sessions

    # Periodic cleanup task
    async def cleanup_loop():
        while True:
            await asyncio.sleep(60)
            try:
                n = cleanup_old_previews()
                if n:
                    log.info(f"Cleaned up {n} old preview files")
            except Exception as e:
                log.error(f"Cleanup error: {e}")

    task = asyncio.create_task(cleanup_loop())
    log.info("Dashboard server started")
    yield
    task.cancel()
    renderer.shutdown()
    arrangement_renderer.shutdown()


app = FastAPI(title="Music Engine Dashboard", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/audio", StaticFiles(directory=str(AUDIO_DIR), check_dir=False), name="audio")


@app.get("/api/params")
async def get_params():
    return app.state.registry.all_defs()


@app.get("/api/state")
async def get_state():
    return app.state.param_state.snapshot()


@app.get("/api/palette")
async def get_palette():
    if not PALETTE_FILE.exists():
        return JSONResponse(status_code=404, content={"error": "palette not found"})
    data = json.loads(PALETTE_FILE.read_text())
    return data


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    handler = DashboardWebSocket(
        ws,
        app.state.param_state,
        app.state.renderer,
        app.state.sessions,
        arrangement_renderer=app.state.arrangement_renderer,
        recipe_sessions=app.state.recipe_sessions,
    )
    await handler.run()
