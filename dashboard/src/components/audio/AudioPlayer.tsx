import { useAudioStore } from "../../stores/audioStore";
import Waveform from "./Waveform";
import type { CSSProperties } from "react";

const barStyle: CSSProperties = {
  display: "flex",
  alignItems: "center",
  gap: 12,
  padding: "8px 16px",
  background: "var(--bg-secondary)",
  borderBottom: "1px solid var(--border)",
};

const statStyle: CSSProperties = {
  fontSize: "0.7rem",
  color: "var(--text-secondary)",
  fontFamily: "monospace",
  whiteSpace: "nowrap",
};

export default function AudioPlayer() {
  const playing = useAudioStore((s) => s.playing);
  const rendering = useAudioStore((s) => s.rendering);
  const waveform = useAudioStore((s) => s.waveform);
  const duration = useAudioStore((s) => s.duration);
  const peakDb = useAudioStore((s) => s.peakDb);
  const error = useAudioStore((s) => s.error);
  const play = useAudioStore((s) => s.play);
  const stop = useAudioStore((s) => s.stop);
  const requestRender = useAudioStore((s) => s.requestRender);

  return (
    <div style={barStyle}>
      <button
        onClick={playing ? stop : play}
        disabled={!waveform}
        style={{
          width: 36,
          height: 36,
          padding: 0,
          borderRadius: "50%",
          display: "flex",
          alignItems: "center",
          justifyContent: "center",
          fontSize: "1rem",
        }}
      >
        {playing ? "\u25A0" : "\u25B6"}
      </button>

      <Waveform data={waveform} width={300} height={40} />

      <div style={{ display: "flex", flexDirection: "column", gap: 2 }}>
        <span style={statStyle}>{duration.toFixed(1)}s</span>
        <span style={statStyle}>{peakDb.toFixed(1)} dB</span>
      </div>

      <button
        onClick={() => requestRender("synth")}
        disabled={rendering}
        style={{ marginLeft: "auto" }}
      >
        {rendering ? "Rendering..." : "Render"}
      </button>

      {error && (
        <span style={{ fontSize: "0.7rem", color: "var(--accent-red)" }}>
          {error}
        </span>
      )}
    </div>
  );
}
