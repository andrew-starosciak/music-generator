import { useRecipeStore } from "../../stores/recipeStore";
import Knob from "../controls/Knob";
import Select from "../controls/Select";
import type { CSSProperties } from "react";

const containerStyle: CSSProperties = {
  display: "flex",
  alignItems: "flex-end",
  gap: 16,
  padding: "8px 12px",
  background: "var(--bg-secondary)",
  borderBottom: "1px solid var(--border)",
  flexWrap: "wrap",
};

const SCALE_TYPES = [
  "natural_minor",
  "harmonic_minor",
  "melodic_minor",
  "major",
  "dorian",
  "phrygian",
];

export default function GlobalConfig() {
  const globals = useRecipeStore((s) => s.recipe.globals);
  const setGlobal = useRecipeStore((s) => s.setGlobal);

  return (
    <div style={containerStyle}>
      <Knob
        label="BPM"
        value={globals.bpm}
        min={60}
        max={200}
        step={1}
        onChange={(v) => setGlobal("bpm", v)}
      />
      <Knob
        label="Root Note"
        value={globals.root_note}
        min={24}
        max={72}
        step={1}
        onChange={(v) => setGlobal("root_note", v)}
      />
      <Select
        label="Scale"
        value={globals.scale_type}
        choices={SCALE_TYPES}
        onChange={(v) => setGlobal("scale_type", v)}
      />
      <Knob
        label="Seed"
        value={globals.seed}
        min={0}
        max={9999}
        step={1}
        onChange={(v) => setGlobal("seed", v)}
      />
    </div>
  );
}
