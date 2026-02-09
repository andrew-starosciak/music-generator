import { useRecipeStore } from "../../stores/recipeStore";
import Knob from "../controls/Knob";
import Select from "../controls/Select";
import Slider from "../controls/Slider";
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

const SECTION_TYPES = ["intro", "verse", "build", "drop", "breakdown", "outro", "fill", "transition"];
const TRANSITION_TYPES = ["cut", "riser", "impact"];

export default function SectionEditor() {
  const selectedSectionId = useRecipeStore((s) => s.selectedSectionId);
  const selectedTrackId = useRecipeStore((s) => s.selectedTrackId);
  const recipe = useRecipeStore((s) => s.recipe);
  const updateSection = useRecipeStore((s) => s.updateSection);
  const removeSection = useRecipeStore((s) => s.removeSection);

  // Only show when a section header is clicked (no track selected)
  if (!selectedSectionId || selectedTrackId) return null;

  const section = recipe.sections.find((s) => s.id === selectedSectionId);
  if (!section) return null;

  return (
    <div style={containerStyle}>
      <div style={titleStyle}>Section: {section.name}</div>
      <div style={rowStyle}>
        <div style={{ display: "flex", flexDirection: "column", gap: 2 }}>
          <span style={{ fontSize: "0.65rem", color: "var(--text-secondary)" }}>Name</span>
          <input
            style={inputStyle}
            value={section.name}
            onChange={(e) => updateSection(section.id, { name: e.target.value })}
          />
        </div>
        <Select
          label="Type"
          value={section.section_type}
          choices={SECTION_TYPES}
          onChange={(v) => updateSection(section.id, { section_type: v })}
        />
        <Knob
          label="Bars"
          value={section.bars}
          min={1}
          max={64}
          step={1}
          onChange={(v) => updateSection(section.id, { bars: Math.round(v) })}
        />
        <Slider
          label="Intensity"
          value={section.intensity}
          min={0}
          max={1}
          step={0.05}
          onChange={(v) => updateSection(section.id, { intensity: v })}
        />
        <Select
          label="Transition"
          value={section.transition?.type || "cut"}
          choices={TRANSITION_TYPES}
          onChange={(v) =>
            updateSection(section.id, {
              transition:
                v === "cut"
                  ? null
                  : { type: v, duration_beats: section.transition?.duration_beats || 4 },
            })
          }
        />
        {section.transition && (
          <Slider
            label="Trans. Dur."
            value={section.transition.duration_beats}
            min={1}
            max={16}
            step={1}
            unit="beats"
            onChange={(v) =>
              updateSection(section.id, {
                transition: { ...section.transition!, duration_beats: v },
              })
            }
          />
        )}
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
          onClick={() => removeSection(section.id)}
        >
          Remove
        </button>
      </div>
    </div>
  );
}
