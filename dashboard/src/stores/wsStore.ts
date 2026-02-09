import { create } from "zustand";
import type { ClientMessage, ServerMessage } from "../types/messages";

interface WsState {
  ws: WebSocket | null;
  connected: boolean;
  onMessage: ((msg: ServerMessage) => void) | null;
  setOnMessage: (cb: (msg: ServerMessage) => void) => void;
  connect: () => void;
  disconnect: () => void;
  send: (msg: ClientMessage) => void;
}

export const useWsStore = create<WsState>((set, get) => {
  let reconnectTimer: ReturnType<typeof setTimeout> | null = null;

  function doConnect() {
    const proto = window.location.protocol === "https:" ? "wss" : "ws";
    const wsUrl = `${proto}://${window.location.host}/ws`;
    const ws = new WebSocket(wsUrl);

    ws.onopen = () => {
      set({ ws, connected: true });
    };

    ws.onmessage = (ev) => {
      const { onMessage } = get();
      if (onMessage) {
        try {
          const msg = JSON.parse(ev.data) as ServerMessage;
          onMessage(msg);
        } catch {
          // ignore parse errors
        }
      }
    };

    ws.onclose = () => {
      set({ connected: false, ws: null });
      reconnectTimer = setTimeout(doConnect, 2000);
    };

    ws.onerror = () => {
      ws.close();
    };

    set({ ws });
  }

  return {
    ws: null,
    connected: false,
    onMessage: null,
    setOnMessage: (cb) => set({ onMessage: cb }),
    connect: () => {
      if (get().ws) return;
      doConnect();
    },
    disconnect: () => {
      if (reconnectTimer) clearTimeout(reconnectTimer);
      reconnectTimer = null;
      const { ws } = get();
      if (ws) ws.close();
      set({ ws: null, connected: false });
    },
    send: (msg) => {
      const { ws } = get();
      if (ws && ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify(msg));
      }
    },
  };
});
