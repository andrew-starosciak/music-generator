import { useRecipeStore } from "../../stores/recipeStore";
import TrackLane from "./TrackLane";
import type { CSSProperties } from "react";

const SECTION_COLORS: Record<string, string> = {
  intro: "#3b82f6",
  verse: "#22c55e",
  build: "#f59e0b",
  drop: "#ef4444",
  breakdown: "#8b5cf6",
  outro: "#6b7280",
  fill: "#06b6d4",
  transition: "#a855f7",
};

const containerStyle: CSSProperties = {
  overflowX: "auto",
  padding: "0 0 4px 0",
};

const headerRow: CSSProperties = {
  display: "flex",
  alignItems: "center",
  gap: 4,
  borderBottom: "1px solid var(--border)",
};

const addBtnStyle: CSSProperties = {
  background: "none",
  border: "1px dashed var(--border)",
  borderRadius: 4,
  color: "var(--text-secondary)",
  cursor: "pointer",
  fontSize: "0.65rem",
  padding: "4px 8px",
};

export default function Timeline() {
  const recipe = useRecipeStore((s) => s.recipe);
  const selectSection = useRecipeStore((s) => s.selectSection);
  const selectedSectionId = useRecipeStore((s) => s.selectedSectionId);
  const selectedTrackId = useRecipeStore((s) => s.selectedTrackId);
  const renderSection = useRecipeStore((s) => s.renderSection);
  const rendering = useRecipeStore((s) => s.rendering);
  const addSection = useRecipeStore((s) => s.addSection);
  const addTrack = useRecipeStore((s) => s.addTrack);

  const handleAddSection = () => {
    const id = `section_${Date.now()}`;
    addSection({
      id,
      name: "New",
      section_type: "verse",
      bars: 8,
      intensity: 0.5,
      tempo_mult: 1.0,
      transition: null,
      patterns: {},
    });
  };

  const handleAddTrack = () => {
    const id = `track_${Date.now()}`;
    addTrack({
      id,
      name: "New Track",
      type: "melody",
      patch: "pluck",
      gain_db: 0,
      pan: 0,
      mute: false,
      solo: false,
    });
  };

  return (
    <div style={containerStyle}>
      {/* Section header row */}
      <div style={headerRow}>
        <div style={{ width: 80, minWidth: 80, borderRight: "1px solid var(--border)", padding: "4px 8px" }}>
          <span style={{ fontSize: "0.65rem", color: "var(--text-secondary)" }}>Track</span>
        </div>
        <div style={{ display: "flex", gap: 4, padding: "4px 0" }}>
          {recipe.sections.map((sec) => {
            const color = SECTION_COLORS[sec.section_type] || "#6b7280";
            const isSelected = selectedSectionId === sec.id && !selectedTrackId;

            const blockStyle: CSSProperties = {
              minWidth: 90,
              display: "flex",
              flexDirection: "column",
              alignItems: "center",
              gap: 2,
              padding: "4px 6px",
              borderRadius: 4,
              cursor: "pointer",
              border: isSelected ? `2px solid ${color}` : "1px solid var(--border)",
              background: `${color}18`,
            };

            return (
              <div key={sec.id} style={blockStyle}>
                <div
                  style={{ display: "flex", alignItems: "center", gap: 4, width: "100%" }}
                  onClick={() => selectSection(sec.id)}
                >
                  <span
                    style={{
                      fontSize: "0.6rem",
                      fontWeight: 600,
                      color: "var(--text-primary)",
                      overflow: "hidden",
                      textOverflow: "ellipsis",
                      whiteSpace: "nowrap",
                    }}
                  >
                    {sec.name}
                  </span>
                  <span
                    style={{
                      fontSize: "0.5rem",
                      padding: "1px 4px",
                      borderRadius: 3,
                      background: color,
                      color: "#fff",
                      fontWeight: 600,
                    }}
                  >
                    {sec.section_type}
                  </span>
                </div>
                <div style={{ display: "flex", alignItems: "center", gap: 4, width: "100%" }}>
                  <span style={{ fontSize: "0.55rem", color: "var(--text-secondary)" }}>
                    {sec.bars}b
                  </span>
                  <button
                    style={{
                      background: "none",
                      border: "1px solid var(--border)",
                      borderRadius: 3,
                      color: "var(--text-primary)",
                      cursor: rendering ? "not-allowed" : "pointer",
                      fontSize: "0.55rem",
                      padding: "1px 5px",
                      marginLeft: "auto",
                      opacity: rendering ? 0.5 : 1,
                    }}
                    disabled={rendering}
                    onClick={(e) => {
                      e.stopPropagation();
                      renderSection(sec.id);
                    }}
                  >
                    Play
                  </button>
                </div>
              </div>
            );
          })}
          <button style={addBtnStyle} onClick={handleAddSection}>
            +
          </button>
        </div>
      </div>

      {/* Track lanes */}
      {recipe.tracks.map((track) => (
        <TrackLane key={track.id} track={track} />
      ))}

      {/* Add track button */}
      <div style={{ padding: "6px 8px" }}>
        <button style={addBtnStyle} onClick={handleAddTrack}>
          + Add Track
        </button>
      </div>
    </div>
  );
}
