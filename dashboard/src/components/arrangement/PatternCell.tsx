import { useRecipeStore } from "../../stores/recipeStore";
import { CHORD_GENERATORS } from "../../stores/recipeStore";
import type { CSSProperties } from "react";

interface PatternCellProps {
  sectionId: string;
  trackId: string;
}

export default function PatternCell({ sectionId, trackId }: PatternCellProps) {
  const pattern = useRecipeStore(
    (s) => s.recipe.sections.find((sec) => sec.id === sectionId)?.patterns[trackId]
  );
  const selectedSectionId = useRecipeStore((s) => s.selectedSectionId);
  const selectedTrackId = useRecipeStore((s) => s.selectedTrackId);
  const selectCell = useRecipeStore((s) => s.selectCell);

  const isSelected = selectedSectionId === sectionId && selectedTrackId === trackId;
  const hasPattern = !!pattern;
  const progression =
    hasPattern && CHORD_GENERATORS.has(pattern.generator) && typeof pattern.params.progression === "string"
      ? pattern.params.progression
      : null;
  const hasCutoff =
    hasPattern &&
    Array.isArray(pattern.params.cutoff) &&
    (pattern.params.cutoff[0] > 20 || pattern.params.cutoff[1] < 20000);
  const patchOverride =
    hasPattern && typeof pattern.params.patch_override === "string"
      ? pattern.params.patch_override
      : null;

  const style: CSSProperties = {
    minWidth: 90,
    height: progression || hasCutoff || patchOverride ? 44 : 32,
    display: "flex",
    flexDirection: "column",
    alignItems: "center",
    justifyContent: "center",
    border: isSelected
      ? "2px solid var(--accent-purple)"
      : hasPattern
        ? "1px solid var(--border)"
        : "1px dashed var(--border)",
    borderRadius: 4,
    cursor: "pointer",
    fontSize: "0.65rem",
    color: hasPattern ? "var(--text-primary)" : "var(--text-secondary)",
    background: hasPattern ? "rgba(139, 92, 246, 0.08)" : "transparent",
    padding: "0 6px",
    whiteSpace: "nowrap",
    overflow: "hidden",
    textOverflow: "ellipsis",
  };

  return (
    <div style={style} onClick={() => selectCell(sectionId, trackId)}>
      <span>{hasPattern ? pattern.generator : "---"}</span>
      {progression && (
        <span style={{ fontSize: "0.5rem", color: "var(--text-secondary)", marginTop: 1 }}>
          {progression}
        </span>
      )}
      {hasCutoff && (
        <span style={{ fontSize: "0.5rem", color: "var(--text-secondary)", marginTop: 1 }}>
          LP {(pattern.params.cutoff as number[])[0] < (pattern.params.cutoff as number[])[1] ? "↗" : "↘"}
        </span>
      )}
      {patchOverride && (
        <span style={{ fontSize: "0.5rem", color: "var(--accent-teal)", marginTop: 1 }}>
          {patchOverride}
        </span>
      )}
    </div>
  );
}
