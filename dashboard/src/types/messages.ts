// Client -> Server
export interface ParamSetMsg {
  type: "param.set";
  path: string;
  value: number | boolean | string;
}

export interface ParamSetManyMsg {
  type: "param.set_many";
  changes: Record<string, number | boolean | string>;
}

export interface RenderPreviewMsg {
  type: "render.preview";
  scope: string;
  duration_sec?: number;
}

export interface StateSnapshotMsg {
  type: "state.snapshot";
}

export interface SessionSaveMsg {
  type: "session.save";
  name: string;
}

export interface SessionLoadMsg {
  type: "session.load";
  name: string;
}

export interface SessionListMsg {
  type: "session.list";
}

// Recipe messages (Client -> Server)
export interface RecipeRenderPatternMsg {
  type: "recipe.render_pattern";
  recipe: Record<string, unknown>;
  section_id: string;
  track_id: string;
}

export interface RecipeRenderSectionMsg {
  type: "recipe.render_section";
  recipe: Record<string, unknown>;
  section_id: string;
}

export interface RecipeRenderFullMsg {
  type: "recipe.render_full";
  recipe: Record<string, unknown>;
}

export interface RecipeSaveMsg {
  type: "recipe.save";
  name: string;
  recipe: Record<string, unknown>;
}

export interface RecipeLoadMsg {
  type: "recipe.load";
  name: string;
}

export interface RecipeListMsg {
  type: "recipe.list";
}

export type ClientMessage =
  | ParamSetMsg
  | ParamSetManyMsg
  | RenderPreviewMsg
  | StateSnapshotMsg
  | SessionSaveMsg
  | SessionLoadMsg
  | SessionListMsg
  | RecipeRenderPatternMsg
  | RecipeRenderSectionMsg
  | RecipeRenderFullMsg
  | RecipeSaveMsg
  | RecipeLoadMsg
  | RecipeListMsg;

// Server -> Client
export interface ParamChangedMsg {
  type: "param.changed";
  path: string;
  value: number | boolean | string;
}

export interface ParamSnapshotResponseMsg {
  type: "param.snapshot";
  state: Record<string, number | boolean | string>;
}

export interface RenderStartedMsg {
  type: "render.started";
  render_id: string;
}

export interface RenderCompleteMsg {
  type: "render.complete";
  render_id: string;
  audio_url: string;
  duration_sec: number;
  peak_db: number;
}

export interface RenderErrorMsg {
  type: "render.error";
  render_id: string;
  error: string;
}

export interface ErrorResponseMsg {
  type: "error";
  error: string;
}

export interface SessionListResponseMsg {
  type: "session.list";
  sessions: string[];
}

// Recipe messages (Server -> Client)
export interface RecipeRenderStartedMsg {
  type: "recipe.render.started";
  render_id: string;
  scope: string;
}

export interface RecipeRenderCompleteMsg {
  type: "recipe.render.complete";
  render_id: string;
  audio_url: string;
  duration_sec: number;
  peak_db: number;
  scope: string;
}

export interface RecipeRenderErrorMsg {
  type: "recipe.render.error";
  render_id: string;
  error: string;
}

export interface RecipeLoadedMsg {
  type: "recipe.loaded";
  name: string;
  recipe: Record<string, unknown>;
}

export interface RecipeListResponseMsg {
  type: "recipe.list";
  recipes: string[];
}

export interface RecipeSavedMsg {
  type: "recipe.saved";
  name: string;
}

export type ServerMessage =
  | ParamChangedMsg
  | ParamSnapshotResponseMsg
  | RenderStartedMsg
  | RenderCompleteMsg
  | RenderErrorMsg
  | ErrorResponseMsg
  | SessionListResponseMsg
  | RecipeRenderStartedMsg
  | RecipeRenderCompleteMsg
  | RecipeRenderErrorMsg
  | RecipeLoadedMsg
  | RecipeListResponseMsg
  | RecipeSavedMsg;
