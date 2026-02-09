import { useMemo, type CSSProperties } from "react";
import { useParam } from "../../hooks/useParam";
import Knob from "../controls/Knob";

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

export default function ADSRDisplay() {
  const [attack, setAttack] = useParam("synth.envelope.attack");
  const [decay, setDecay] = useParam("synth.envelope.decay");
  const [sustain, setSustain] = useParam("synth.envelope.sustain");
  const [release, setRelease] = useParam("synth.envelope.release");

  const a = attack ?? 0.01;
  const d = decay ?? 0.1;
  const s = sustain ?? 0.7;
  const r = release ?? 0.2;

  // SVG ADSR curve
  const svgPath = useMemo(() => {
    const w = 200;
    const h = 50;
    const total = a + d + 0.3 + r; // sustain hold = 0.3s visual
    const scale = w / total;

    const ax = a * scale;
    const dx = d * scale;
    const sx = 0.3 * scale;
    const rx = r * scale;

    const sustainY = h * (1 - s);

    return `M 0 ${h} L ${ax} 2 L ${ax + dx} ${sustainY} L ${ax + dx + sx} ${sustainY} L ${ax + dx + sx + rx} ${h}`;
  }, [a, d, s, r]);

  return (
    <div style={sectionStyle}>
      <div style={headerStyle}>Envelope</div>
      <svg
        viewBox="0 0 200 50"
        width={200}
        height={50}
        style={{ display: "block", marginBottom: 8 }}
      >
        <path
          d={svgPath}
          fill="none"
          stroke="var(--accent-purple)"
          strokeWidth={2}
          strokeLinejoin="round"
        />
        <path
          d={svgPath + " L 200 50 L 0 50 Z"}
          fill="var(--accent-purple)"
          opacity={0.1}
        />
      </svg>
      <div style={{ display: "flex", gap: 12, justifyContent: "center" }}>
        <Knob label="Attack" value={a} min={0.001} max={2} step={0.001} unit="s" onChange={setAttack} defaultValue={0.01} />
        <Knob label="Decay" value={d} min={0.001} max={2} step={0.001} unit="s" onChange={setDecay} defaultValue={0.1} />
        <Knob label="Sustain" value={s} min={0} max={1} step={0.01} onChange={setSustain} defaultValue={0.7} />
        <Knob label="Release" value={r} min={0.001} max={5} step={0.001} unit="s" onChange={setRelease} defaultValue={0.2} />
      </div>
    </div>
  );
}
