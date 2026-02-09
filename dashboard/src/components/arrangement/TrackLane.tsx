import { useRecipeStore } from "../../stores/recipeStore";
import PatternCell from "./PatternCell";
import type { RecipeTrack } from "../../stores/recipeStore";
import type { CSSProperties } from "react";

interface TrackLaneProps {
  track: RecipeTrack;
}

const laneStyle: CSSProperties = {
  display: "flex",
  alignItems: "center",
  gap: 4,
  borderBottom: "1px solid var(--border)",
};

const muteIndicator: CSSProperties = {
  width: 6,
  height: 6,
  borderRadius: "50%",
  marginLeft: 4,
};

export default function TrackLane({ track }: TrackLaneProps) {
  const sections = useRecipeStore((s) => s.recipe.sections);
  const selectTrack = useRecipeStore((s) => s.selectTrack);
  const selectedTrackId = useRecipeStore((s) => s.selectedTrackId);
  const selectedSectionId = useRecipeStore((s) => s.selectedSectionId);
  const isTrackSelected = selectedTrackId === track.id && !selectedSectionId;

  const labelStyle: CSSProperties = {
    width: 80,
    minWidth: 80,
    padding: "4px 8px",
    cursor: "pointer",
    display: "flex",
    alignItems: "center",
    gap: 4,
    fontSize: "0.7rem",
    fontWeight: isTrackSelected ? 700 : 500,
    color: track.mute ? "var(--text-secondary)" : "var(--text-primary)",
    background: isTrackSelected ? "rgba(139, 92, 246, 0.1)" : "transparent",
    borderRight: "1px solid var(--border)",
    borderRadius: 0,
  };

  return (
    <div style={laneStyle}>
      <div style={labelStyle} onClick={() => selectTrack(track.id)}>
        <span>{track.name}</span>
        {track.mute && (
          <span style={{ ...muteIndicator, background: "var(--accent-red)" }} />
        )}
        {track.solo && (
          <span style={{ ...muteIndicator, background: "var(--accent-teal)" }} />
        )}
      </div>
      <div style={{ display: "flex", gap: 4, padding: "4px 0", overflowX: "auto" }}>
        {sections.map((sec) => (
          <PatternCell key={sec.id} sectionId={sec.id} trackId={track.id} />
        ))}
      </div>
    </div>
  );
}
