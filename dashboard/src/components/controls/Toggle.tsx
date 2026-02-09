import type { CSSProperties } from "react";

interface ToggleProps {
  value: boolean;
  onChange: (value: boolean) => void;
  label: string;
}

export default function Toggle({ value, onChange, label }: ToggleProps) {
  const trackStyle: CSSProperties = {
    width: 36,
    height: 18,
    borderRadius: 9,
    background: value ? "var(--accent-purple)" : "var(--knob-track)",
    position: "relative",
    cursor: "pointer",
    transition: "background 0.15s",
  };

  const thumbStyle: CSSProperties = {
    width: 14,
    height: 14,
    borderRadius: "50%",
    background: "var(--text-primary)",
    position: "absolute",
    top: 2,
    left: value ? 20 : 2,
    transition: "left 0.15s",
  };

  return (
    <div
      style={{
        display: "flex",
        alignItems: "center",
        gap: 6,
        cursor: "pointer",
      }}
      onClick={() => onChange(!value)}
    >
      <div style={trackStyle}>
        <div style={thumbStyle} />
      </div>
      <span style={{ fontSize: "0.7rem", color: "var(--text-secondary)" }}>
        {label}
      </span>
    </div>
  );
}
