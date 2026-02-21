import { useState } from "react";
import { useRecipeStore } from "../../stores/recipeStore";
import GlobalConfig from "./GlobalConfig";
import Timeline from "./Timeline";
import PatternInspector from "./PatternInspector";
import TrackConfig from "./TrackConfig";
import SectionEditor from "./SectionEditor";
import RecipeManager from "./RecipeManager";
import PaletteBrowser from "./PaletteBrowser";
import type { CSSProperties } from "react";

const panelStyle: CSSProperties = {
  display: "flex",
  flexDirection: "column",
  height: "100%",
};

const toolbarStyle: CSSProperties = {
  display: "flex",
  alignItems: "center",
  gap: 8,
  padding: "6px 12px",
  borderBottom: "1px solid var(--border)",
};

const renderBtnStyle = (rendering: boolean): CSSProperties => ({
  background: rendering ? "var(--knob-track)" : "var(--accent-purple)",
  border: "none",
  borderRadius: 4,
  color: "#fff",
  padding: "5px 14px",
  fontSize: "0.7rem",
  fontWeight: 600,
  cursor: rendering ? "not-allowed" : "pointer",
  opacity: rendering ? 0.6 : 1,
});

const paletteBtnStyle = (active: boolean): CSSProperties => ({
  background: active ? "var(--accent-teal)" : "transparent",
  border: "1px solid var(--accent-teal)",
  borderRadius: 4,
  color: active ? "#000" : "var(--accent-teal)",
  padding: "5px 14px",
  fontSize: "0.7rem",
  fontWeight: 600,
  cursor: "pointer",
});

export default function ArrangementPanel() {
  const renderFull = useRecipeStore((s) => s.renderFull);
  const rendering = useRecipeStore((s) => s.rendering);
  const renderScope = useRecipeStore((s) => s.renderScope);
  const [paletteOpen, setPaletteOpen] = useState(false);

  return (
    <div style={panelStyle}>
      <GlobalConfig />
      <div style={toolbarStyle}>
        <RecipeManager />
        <div style={{ width: 1, height: 20, background: "var(--border)" }} />
        <button
          style={renderBtnStyle(rendering)}
          disabled={rendering}
          onClick={renderFull}
        >
          {rendering && renderScope === "full" ? "Rendering..." : "Render All"}
        </button>
        <button
          style={paletteBtnStyle(paletteOpen)}
          onClick={() => setPaletteOpen(!paletteOpen)}
        >
          Palette
        </button>
        {rendering && (
          <span style={{ fontSize: "0.65rem", color: "var(--text-secondary)" }}>
            {renderScope === "section" ? "Rendering section..." : "Rendering full arrangement..."}
          </span>
        )}
      </div>
      {paletteOpen && <PaletteBrowser />}
      <div style={{ flex: 1, overflow: "auto" }}>
        <Timeline />
      </div>
      <PatternInspector />
      <TrackConfig />
      <SectionEditor />
    </div>
  );
}
