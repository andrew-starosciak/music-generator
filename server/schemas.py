"""Pydantic models for WebSocket message types."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel


# --- Client -> Server ---

class ParamSet(BaseModel):
    type: str = "param.set"
    path: str
    value: Any


class ParamSetMany(BaseModel):
    type: str = "param.set_many"
    changes: dict[str, Any]


class RenderPreview(BaseModel):
    type: str = "render.preview"
    scope: str = "synth"
    duration_sec: float | None = None


class RenderCancel(BaseModel):
    type: str = "render.cancel"


class StateSnapshot(BaseModel):
    type: str = "state.snapshot"


class SessionSave(BaseModel):
    type: str = "session.save"
    name: str


class SessionLoad(BaseModel):
    type: str = "session.load"
    name: str


class SessionList(BaseModel):
    type: str = "session.list"


# --- Server -> Client ---

class ParamChanged(BaseModel):
    type: str = "param.changed"
    path: str
    value: Any


class ParamSnapshotMsg(BaseModel):
    type: str = "param.snapshot"
    state: dict[str, Any]


class RenderStarted(BaseModel):
    type: str = "render.started"
    render_id: str


class RenderComplete(BaseModel):
    type: str = "render.complete"
    render_id: str
    audio_url: str
    duration_sec: float
    peak_db: float


class RenderError(BaseModel):
    type: str = "render.error"
    render_id: str
    error: str


class ErrorMsg(BaseModel):
    type: str = "error"
    error: str


class SessionListResult(BaseModel):
    type: str = "session.list"
    sessions: list[str]
