import { useState } from "react";
import { useWebSocket } from "./hooks/useWebSocket";
import { useAutoRender } from "./hooks/useAutoRender";
import AudioPlayer from "./components/audio/AudioPlayer";
import SynthPanel from "./components/synth/SynthPanel";
import ArrangementPanel from "./components/arrangement/ArrangementPanel";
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

const tabBarStyle: CSSProperties = {
  display: "flex",
  gap: 0,
  background: "var(--bg-secondary)",
  borderBottom: "1px solid var(--border)",
};

const tabStyle = (active: boolean): CSSProperties => ({
  padding: "6px 20px",
  fontSize: "0.75rem",
  fontWeight: active ? 600 : 400,
  color: active ? "var(--accent-purple)" : "var(--text-secondary)",
  background: "transparent",
  border: "none",
  borderBottom: active ? "2px solid var(--accent-purple)" : "2px solid transparent",
  cursor: "pointer",
});

type Tab = "arrangement" | "synth";

export default function App() {
  const connected = useWebSocket();
  useAutoRender(500);
  const [activeTab, setActiveTab] = useState<Tab>("arrangement");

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
      <div style={tabBarStyle}>
        <button style={tabStyle(activeTab === "arrangement")} onClick={() => setActiveTab("arrangement")}>
          Arrangement
        </button>
        <button style={tabStyle(activeTab === "synth")} onClick={() => setActiveTab("synth")}>
          Synth
        </button>
      </div>
      {activeTab === "arrangement" ? <ArrangementPanel /> : <SynthPanel />}
    </div>
  );
}
