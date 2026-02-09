import type { CSSProperties } from "react";

interface SelectProps {
  value: string;
  choices: string[];
  onChange: (value: string) => void;
  label: string;
}

export default function Select({ value, choices, onChange, label }: SelectProps) {
  const containerStyle: CSSProperties = {
    display: "flex",
    flexDirection: "column",
    gap: 2,
  };

  return (
    <div style={containerStyle}>
      <span style={{ fontSize: "0.65rem", color: "var(--text-secondary)" }}>
        {label}
      </span>
      <select value={value} onChange={(e) => onChange(e.target.value)}>
        {choices.map((c) => (
          <option key={c} value={c}>
            {c}
          </option>
        ))}
      </select>
    </div>
  );
}
