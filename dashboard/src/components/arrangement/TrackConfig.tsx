import { useRecipeStore } from "../../stores/recipeStore";
import Select from "../controls/Select";
import Slider from "../controls/Slider";
import Toggle from "../controls/Toggle";
import type { CSSProperties } from "react";

const containerStyle: CSSProperties = {
  padding: "12px",
  background: "var(--bg-secondary)",
  borderTop: "1px solid var(--border)",
};

const titleStyle: CSSProperties = {
  fontSize: "0.75rem",
  fontWeight: 600,
  color: "var(--text-primary)",
  marginBottom: 8,
};

const rowStyle: CSSProperties = {
  display: "flex",
  gap: 12,
  flexWrap: "wrap",
  alignItems: "flex-end",
};

const inputStyle: CSSProperties = {
  background: "var(--bg-primary)",
  border: "1px solid var(--border)",
  borderRadius: 4,
  color: "var(--text-primary)",
  padding: "4px 8px",
  fontSize: "0.7rem",
  width: 100,
};

const TRACK_TYPES = ["drums", "bass", "melody", "pad", "fx"];
const PATCHES: Record<string, string[]> = {
  drums: ["drums"],
  bass: ["808", "reese"],
  melody: ["pluck", "lead", "arp", "mau5_pluck", "stab", "sine"],
  pad: ["sine", "supersaw"],
  fx: ["noise"],
};

export default function TrackConfig() {
  const selectedTrackId = useRecipeStore((s) => s.selectedTrackId);
  const selectedSectionId = useRecipeStore((s) => s.selectedSectionId);
  const recipe = useRecipeStore((s) => s.recipe);
  const updateTrack = useRecipeStore((s) => s.updateTrack);
  const removeTrack = useRecipeStore((s) => s.removeTrack);

  // Only show when a track label is selected (no section selected)
  if (!selectedTrackId || selectedSectionId) return null;

  const track = recipe.tracks.find((t) => t.id === selectedTrackId);
  if (!track) return null;

  const patches = PATCHES[track.type] || ["drums"];

  return (
    <div style={containerStyle}>
      <div style={titleStyle}>Track: {track.name}</div>
      <div style={rowStyle}>
        <div style={{ display: "flex", flexDirection: "column", gap: 2 }}>
          <span style={{ fontSize: "0.65rem", color: "var(--text-secondary)" }}>Name</span>
          <input
            style={inputStyle}
            value={track.name}
            onChange={(e) => updateTrack(track.id, { name: e.target.value })}
          />
        </div>
        <Select
          label="Type"
          value={track.type}
          choices={TRACK_TYPES}
          onChange={(v) => updateTrack(track.id, { type: v, patch: (PATCHES[v] || ["drums"])[0] })}
        />
        <Select
          label="Patch"
          value={track.patch}
          choices={patches}
          onChange={(v) => updateTrack(track.id, { patch: v })}
        />
        <Slider
          label="Gain"
          value={track.gain_db}
          min={-24}
          max={6}
          step={0.5}
          unit="dB"
          onChange={(v) => updateTrack(track.id, { gain_db: v })}
        />
        <Slider
          label="Pan"
          value={track.pan}
          min={-1}
          max={1}
          step={0.05}
          onChange={(v) => updateTrack(track.id, { pan: v })}
        />
        <Toggle
          label="Mute"
          value={track.mute}
          onChange={(v) => updateTrack(track.id, { mute: v })}
        />
        <Toggle
          label="Solo"
          value={track.solo}
          onChange={(v) => updateTrack(track.id, { solo: v })}
        />
        <button
          style={{
            background: "var(--accent-red)",
            border: "none",
            borderRadius: 4,
            color: "#fff",
            padding: "4px 10px",
            fontSize: "0.65rem",
            cursor: "pointer",
          }}
          onClick={() => removeTrack(track.id)}
        >
          Remove
        </button>
      </div>
    </div>
  );
}
