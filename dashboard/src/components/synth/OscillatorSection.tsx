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

const rowStyle: CSSProperties = {
  display: "flex",
  gap: 12,
  alignItems: "flex-start",
  flexWrap: "wrap",
};

const headerStyle: CSSProperties = {
  fontSize: "0.75rem",
  color: "var(--accent-teal)",
  fontWeight: 600,
  marginBottom: 8,
  textTransform: "uppercase",
  letterSpacing: "0.05em",
};

export default function OscillatorSection() {
  const [waveform, setWaveform] = useParam<string>("synth.osc1.waveform");
  const [freq, setFreq] = useParam("synth.osc1.freq");
  const [detune, setDetune] = useParam("synth.osc1.detune");
  const [voices, setVoices] = useParam("synth.osc1.voices");
  const [ssDetune, setSsDetune] = useParam("synth.osc1.supersaw_detune");

  const [osc2Enabled, setOsc2Enabled] = useParam<boolean>("synth.osc2.enabled");
  const [osc2Wave, setOsc2Wave] = useParam<string>("synth.osc2.waveform");
  const [osc2Ratio, setOsc2Ratio] = useParam("synth.osc2.freq_ratio");
  const [osc2Detune, setOsc2Detune] = useParam("synth.osc2.detune");
  const [osc2Mix, setOsc2Mix] = useParam("synth.osc2.mix");

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
      {/* Osc 1 */}
      <div style={sectionStyle}>
        <div style={headerStyle}>Oscillator 1</div>
        <div style={rowStyle}>
          <Select
            label="Waveform"
            value={waveform ?? "saw"}
            choices={["sine", "saw", "square", "triangle", "supersaw", "fm"]}
            onChange={setWaveform}
          />
          <Knob label="Note" value={freq ?? 60} min={20} max={127} step={1} unit="midi" onChange={setFreq} defaultValue={60} />
          <Knob label="Detune" value={detune ?? 0} min={-100} max={100} step={1} unit="ct" onChange={setDetune} defaultValue={0} />
          {waveform === "supersaw" && (
            <>
              <Knob label="Voices" value={voices ?? 7} min={1} max={16} step={1} onChange={setVoices} defaultValue={7} />
              <Knob label="SS Detune" value={ssDetune ?? 0.3} min={0.01} max={2} step={0.01} unit="st" onChange={setSsDetune} defaultValue={0.3} />
            </>
          )}
        </div>
      </div>

      {/* Osc 2 */}
      <div style={sectionStyle}>
        <div style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 8 }}>
          <span style={headerStyle}>Oscillator 2</span>
          <Toggle label="" value={osc2Enabled ?? false} onChange={setOsc2Enabled} />
        </div>
        {osc2Enabled && (
          <div style={rowStyle}>
            <Select
              label="Waveform"
              value={osc2Wave ?? "sine"}
              choices={["sine", "saw", "square", "triangle"]}
              onChange={setOsc2Wave}
            />
            <Knob label="Ratio" value={osc2Ratio ?? 1} min={0.25} max={8} step={0.01} onChange={setOsc2Ratio} defaultValue={1} />
            <Knob label="Detune" value={osc2Detune ?? 0} min={-100} max={100} step={1} unit="ct" onChange={setOsc2Detune} defaultValue={0} />
            <Knob label="Mix" value={osc2Mix ?? 0.5} min={0} max={1} step={0.01} onChange={setOsc2Mix} defaultValue={0.5} />
          </div>
        )}
      </div>
    </div>
  );
}
