"""WebSocket handler for the dashboard."""

from __future__ import annotations

import json
import logging
import traceback
from typing import Any

from fastapi import WebSocket, WebSocketDisconnect

from server.arrangement_renderer import ArrangementRenderer
from server.recipe import Recipe
from server.renderer import PreviewRenderer
from server.schemas import (
    ErrorMsg,
    ParamChanged,
    ParamSnapshotMsg,
    RecipeListResult,
    RecipeLoaded,
    RecipeRenderComplete,
    RecipeRenderError,
    RecipeRenderStarted,
    RenderComplete,
    RenderError,
    RenderStarted,
    SessionListResult,
)
from server.session import SessionManager
from server.state import ParameterStateManager

log = logging.getLogger(__name__)


class DashboardWebSocket:
    def __init__(
        self,
        ws: WebSocket,
        state: ParameterStateManager,
        renderer: PreviewRenderer,
        sessions: SessionManager,
        arrangement_renderer: ArrangementRenderer | None = None,
        recipe_sessions: SessionManager | None = None,
    ) -> None:
        self.ws = ws
        self.state = state
        self.renderer = renderer
        self.sessions = sessions
        self.arrangement_renderer = arrangement_renderer
        self.recipe_sessions = recipe_sessions

    async def run(self) -> None:
        await self.ws.accept()
        # Send initial state
        await self._send(ParamSnapshotMsg(state=self.state.snapshot()))
        try:
            while True:
                raw = await self.ws.receive_text()
                msg = json.loads(raw)
                await self._dispatch(msg)
        except WebSocketDisconnect:
            log.info("WebSocket disconnected")
        except Exception as e:
            log.error(f"WebSocket error: {e}")

    async def _dispatch(self, msg: dict[str, Any]) -> None:
        msg_type = msg.get("type", "")
        try:
            if msg_type == "param.set":
                value = self.state.set(msg["path"], msg["value"])
                await self._send(ParamChanged(path=msg["path"], value=value))
            elif msg_type == "param.set_many":
                result = self.state.set_many(msg["changes"])
                for path, value in result.items():
                    await self._send(ParamChanged(path=path, value=value))
            elif msg_type == "render.preview":
                await self._handle_render(msg)
            elif msg_type == "state.snapshot":
                await self._send(ParamSnapshotMsg(state=self.state.snapshot()))
            elif msg_type == "session.save":
                self.sessions.save(msg["name"], self.state.snapshot())
                await self._send_json({"type": "session.saved", "name": msg["name"]})
            elif msg_type == "session.load":
                data = self.sessions.load(msg["name"])
                self.state.load_snapshot(data)
                await self._send(ParamSnapshotMsg(state=self.state.snapshot()))
            elif msg_type == "session.list":
                sessions = self.sessions.list_sessions()
                await self._send(SessionListResult(sessions=sessions))
            elif msg_type == "recipe.render_pattern":
                await self._handle_recipe_render(msg, scope="pattern")
            elif msg_type == "recipe.render_section":
                await self._handle_recipe_render(msg, scope="section")
            elif msg_type == "recipe.render_full":
                await self._handle_recipe_render(msg, scope="full")
            elif msg_type == "recipe.save":
                if self.recipe_sessions:
                    self.recipe_sessions.save(msg["name"], msg["recipe"])
                    await self._send_json({"type": "recipe.saved", "name": msg["name"]})
            elif msg_type == "recipe.load":
                if self.recipe_sessions:
                    data = self.recipe_sessions.load(msg["name"])
                    await self._send(RecipeLoaded(name=msg["name"], recipe=data))
            elif msg_type == "recipe.list":
                if self.recipe_sessions:
                    recipes = self.recipe_sessions.list_sessions()
                    await self._send(RecipeListResult(recipes=recipes))
            else:
                await self._send(ErrorMsg(error=f"Unknown message type: {msg_type}"))
        except Exception as e:
            log.error(f"Handler error: {traceback.format_exc()}")
            await self._send(ErrorMsg(error=str(e)))

    async def _handle_render(self, msg: dict[str, Any]) -> None:
        scope = msg.get("scope", "synth")
        duration = msg.get("duration_sec")
        render_id = "pending"
        try:
            await self._send(RenderStarted(render_id="pending"))
            result = await self.renderer.render_preview(scope, duration)
            render_id = result.render_id
            audio_url = f"/audio/{result.file_path.name}"
            await self._send(RenderComplete(
                render_id=result.render_id,
                audio_url=audio_url,
                duration_sec=result.duration_sec,
                peak_db=result.peak_db,
            ))
        except Exception as e:
            log.error(f"Render error: {traceback.format_exc()}")
            await self._send(RenderError(render_id=render_id, error=str(e)))

    async def _handle_recipe_render(self, msg: dict[str, Any], scope: str) -> None:
        if not self.arrangement_renderer:
            await self._send(ErrorMsg(error="Arrangement renderer not available"))
            return
        render_id = "pending"
        try:
            recipe = Recipe.model_validate(msg["recipe"])
            await self._send(RecipeRenderStarted(render_id="pending", scope=scope))
            if scope == "pattern":
                result = await self.arrangement_renderer.render_pattern_preview(
                    recipe, msg["section_id"], msg["track_id"])
            elif scope == "section":
                result = await self.arrangement_renderer.render_section(recipe, msg["section_id"])
            else:
                result = await self.arrangement_renderer.render_full(recipe)
            render_id = result.render_id
            audio_url = f"/audio/{result.file_path.name}"
            await self._send(RecipeRenderComplete(
                render_id=result.render_id,
                audio_url=audio_url,
                duration_sec=result.duration_sec,
                peak_db=result.peak_db,
                scope=scope,
            ))
        except Exception as e:
            log.error(f"Recipe render error: {traceback.format_exc()}")
            await self._send(RecipeRenderError(render_id=render_id, error=str(e)))

    async def _send(self, msg: Any) -> None:
        await self.ws.send_text(msg.model_dump_json())

    async def _send_json(self, data: dict) -> None:
        await self.ws.send_text(json.dumps(data))
