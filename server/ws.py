"""WebSocket handler for the dashboard."""

from __future__ import annotations

import json
import logging
import traceback
from typing import Any

from fastapi import WebSocket, WebSocketDisconnect

from server.renderer import PreviewRenderer
from server.schemas import (
    ErrorMsg,
    ParamChanged,
    ParamSnapshotMsg,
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
    ) -> None:
        self.ws = ws
        self.state = state
        self.renderer = renderer
        self.sessions = sessions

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

    async def _send(self, msg: Any) -> None:
        await self.ws.send_text(msg.model_dump_json())

    async def _send_json(self, data: dict) -> None:
        await self.ws.send_text(json.dumps(data))
