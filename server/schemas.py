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


# --- Recipe (Client -> Server) ---

class RecipeRenderSection(BaseModel):
    type: str = "recipe.render_section"
    recipe: dict[str, Any]
    section_id: str


class RecipeRenderFull(BaseModel):
    type: str = "recipe.render_full"
    recipe: dict[str, Any]


class RecipeSave(BaseModel):
    type: str = "recipe.save"
    name: str
    recipe: dict[str, Any]


class RecipeLoad(BaseModel):
    type: str = "recipe.load"
    name: str


class RecipeList(BaseModel):
    type: str = "recipe.list"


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


# --- Recipe (Server -> Client) ---

class RecipeRenderStarted(BaseModel):
    type: str = "recipe.render.started"
    render_id: str
    scope: str  # "section" or "full"


class RecipeRenderComplete(BaseModel):
    type: str = "recipe.render.complete"
    render_id: str
    audio_url: str
    duration_sec: float
    peak_db: float
    scope: str


class RecipeRenderError(BaseModel):
    type: str = "recipe.render.error"
    render_id: str
    error: str


class RecipeLoaded(BaseModel):
    type: str = "recipe.loaded"
    name: str = ""
    recipe: dict[str, Any]


class RecipeListResult(BaseModel):
    type: str = "recipe.list"
    recipes: list[str]
