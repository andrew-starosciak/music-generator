import type { CSSProperties } from "react";

interface SliderProps {
  value: number;
  min: number;
  max: number;
  step?: number;
  onChange: (value: number) => void;
  label: string;
  unit?: string;
}

export default function Slider({
  value,
  min,
  max,
  step = 0.01,
  onChange,
  label,
  unit = "",
}: SliderProps) {
  const containerStyle: CSSProperties = {
    display: "flex",
    flexDirection: "column",
    gap: 2,
    width: "100%",
  };

  const rowStyle: CSSProperties = {
    display: "flex",
    alignItems: "center",
    justifyContent: "space-between",
    gap: 8,
  };

  let displayVal: string;
  if (step >= 1) displayVal = Math.round(value).toString();
  else if (step >= 0.1) displayVal = value.toFixed(1);
  else displayVal = value.toFixed(step >= 0.01 ? 2 : 3);

  return (
    <div style={containerStyle}>
      <div style={rowStyle}>
        <span style={{ fontSize: "0.7rem", color: "var(--text-secondary)" }}>
          {label}
        </span>
        <span
          style={{
            fontSize: "0.7rem",
            color: "var(--text-value)",
            fontFamily: "monospace",
          }}
        >
          {displayVal}
          {unit ? ` ${unit}` : ""}
        </span>
      </div>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(parseFloat(e.target.value))}
        style={{ width: "100%" }}
      />
    </div>
  );
}
