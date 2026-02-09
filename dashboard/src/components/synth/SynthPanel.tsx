import { useParam } from "../../hooks/useParam";
import { useAudioStore } from "../../stores/audioStore";
import Select from "../controls/Select";
import Knob from "../controls/Knob";
import Slider from "../controls/Slider";
import OscillatorSection from "./OscillatorSection";
import ADSRDisplay from "./ADSRDisplay";
import FilterSection from "./FilterSection";
import type { CSSProperties } from "react";

const panelStyle: CSSProperties = {
  display: "flex",
  flexDirection: "column",
  gap: 12,
  padding: 16,
  maxWidth: 600,
};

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

export default function SynthPanel() {
  const [patchType, setPatchType] = useParam<string>("synth.patch.type");
  const [noteMidi, setNoteMidi] = useParam("preview.note_midi");
  const [duration, setDuration] = useParam("preview.duration_sec");
  const [velocity, setVelocity] = useParam("preview.velocity");
  const rendering = useAudioStore((s) => s.rendering);
  const requestRender = useAudioStore((s) => s.requestRender);

  const isManual = (patchType ?? "manual") === "manual";

  return (
    <div style={panelStyle}>
      {/* Patch selector */}
      <div style={sectionStyle}>
        <div style={headerStyle}>Patch</div>
        <Select
          label="Type"
          value={patchType ?? "manual"}
          choices={[
            "manual",
            "dark_lead",
            "dark_pad",
            "pluck",
            "reese",
            "growl",
            "wobble",
            "808",
          ]}
          onChange={setPatchType}
        />
      </div>

      {/* Manual synth controls */}
      {isManual && (
        <>
          <OscillatorSection />
          <div style={{ display: "flex", gap: 8 }}>
            <div style={{ flex: 1 }}>
              <ADSRDisplay />
            </div>
            <div style={{ flex: 1 }}>
              <FilterSection />
            </div>
          </div>
        </>
      )}

      {/* Preview controls */}
      <div style={sectionStyle}>
        <div style={headerStyle}>Preview</div>
        <div
          style={{
            display: "flex",
            gap: 12,
            alignItems: "flex-end",
            flexWrap: "wrap",
          }}
        >
          <Knob
            label="Note"
            value={noteMidi ?? 36}
            min={12}
            max={96}
            step={1}
            unit="midi"
            onChange={setNoteMidi}
            defaultValue={36}
          />
          <div style={{ flex: 1, minWidth: 120 }}>
            <Slider
              label="Duration"
              value={duration ?? 1}
              min={0.1}
              max={5}
              step={0.1}
              unit="s"
              onChange={setDuration}
            />
            <div style={{ height: 6 }} />
            <Slider
              label="Velocity"
              value={velocity ?? 0.8}
              min={0}
              max={1}
              step={0.01}
              onChange={setVelocity}
            />
          </div>
          <button
            onClick={() => requestRender("synth")}
            disabled={rendering}
            style={{ alignSelf: "center", minWidth: 80 }}
          >
            {rendering ? "..." : "Render"}
          </button>
        </div>
      </div>
    </div>
  );
}
