import { useParam } from "../../hooks/useParam";
import Knob from "../controls/Knob";
import Select from "../controls/Select";
import Toggle from "../controls/Toggle";
import type { CSSProperties } from "react";

const sectionStyle: CSSProperties = {
  background: "var(--bg-panel)",
  borderRadius: 8,
  padding: 12,
  border: "1px solid var(--border)",
};

const headerStyle: CSSProperties = {
  fontSize: "0.75rem",
  color: "var(--accent-teal)",
  fontWeight: 600,
  marginBottom: 8,
  textTransform: "uppercase",
  letterSpacing: "0.05em",
};

export default function FilterSection() {
  const [enabled, setEnabled] = useParam<boolean>("synth.filter.enabled");
  const [filterType, setFilterType] = useParam<string>("synth.filter.type");
  const [cutoff, setCutoff] = useParam("synth.filter.cutoff");
  const [resonance, setResonance] = useParam("synth.filter.resonance");

  return (
    <div style={sectionStyle}>
      <div style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 8 }}>
        <span style={headerStyle}>Filter</span>
        <Toggle label="" value={enabled ?? false} onChange={setEnabled} />
      </div>
      {enabled && (
        <div style={{ display: "flex", gap: 12, alignItems: "flex-start", flexWrap: "wrap" }}>
          <Select
            label="Type"
            value={filterType ?? "moog"}
            choices={["moog", "lp", "hp", "bp", "notch"]}
            onChange={setFilterType}
          />
          <Knob label="Cutoff" value={cutoff ?? 4000} min={20} max={20000} step={1} unit="Hz" onChange={setCutoff} defaultValue={4000} />
          <Knob label="Resonance" value={resonance ?? 0.3} min={0} max={1} step={0.01} onChange={setResonance} defaultValue={0.3} />
        </div>
      )}
    </div>
  );
}
