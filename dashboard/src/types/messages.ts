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

export type ClientMessage =
  | ParamSetMsg
  | ParamSetManyMsg
  | RenderPreviewMsg
  | StateSnapshotMsg
  | SessionSaveMsg
  | SessionLoadMsg
  | SessionListMsg;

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

export type ServerMessage =
  | ParamChangedMsg
  | ParamSnapshotResponseMsg
  | RenderStartedMsg
  | RenderCompleteMsg
  | RenderErrorMsg
  | ErrorResponseMsg
  | SessionListResponseMsg;
