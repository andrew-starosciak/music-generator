import { useWebSocket } from "./hooks/useWebSocket";
import { useAutoRender } from "./hooks/useAutoRender";
import AudioPlayer from "./components/audio/AudioPlayer";
import SynthPanel from "./components/synth/SynthPanel";
import type { CSSProperties } from "react";

const headerStyle: CSSProperties = {
  display: "flex",
  alignItems: "center",
  gap: 12,
  padding: "8px 16px",
  background: "var(--bg-secondary)",
  borderBottom: "1px solid var(--border)",
};

const dotStyle = (connected: boolean): CSSProperties => ({
  width: 8,
  height: 8,
  borderRadius: "50%",
  background: connected ? "var(--accent-teal)" : "var(--accent-red)",
});

export default function App() {
  const connected = useWebSocket();
  useAutoRender(500);

  return (
    <div>
      <div style={headerStyle}>
        <div style={dotStyle(connected)} />
        <span
          style={{
            fontSize: "0.85rem",
            fontWeight: 600,
            color: "var(--text-primary)",
          }}
        >
          Music Engine
        </span>
        <span
          style={{
            fontSize: "0.7rem",
            color: "var(--text-secondary)",
          }}
        >
          {connected ? "Connected" : "Disconnected"}
        </span>
      </div>
      <AudioPlayer />
      <SynthPanel />
    </div>
  );
}
