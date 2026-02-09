import { useRecipeStore } from "../../stores/recipeStore";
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

  const style: CSSProperties = {
    minWidth: 90,
    height: 32,
    display: "flex",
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
      {hasPattern ? pattern.generator : "---"}
    </div>
  );
}
