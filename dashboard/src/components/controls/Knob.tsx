import { useCallback, useRef, type CSSProperties } from "react";

interface KnobProps {
  value: number;
  min: number;
  max: number;
  step?: number;
  onChange: (value: number) => void;
  label: string;
  unit?: string;
  size?: number;
  defaultValue?: number;
}

const ARC_START = 0.75 * Math.PI;
const ARC_END = 2.25 * Math.PI;
const ARC_RANGE = ARC_END - ARC_START;

export default function Knob({
  value,
  min,
  max,
  step = 0.01,
  onChange,
  label,
  unit = "",
  size = 56,
  defaultValue,
}: KnobProps) {
  const dragRef = useRef<{ startY: number; startValue: number } | null>(null);

  const fraction = Math.max(0, Math.min(1, (value - min) / (max - min)));

  const clamp = useCallback(
    (v: number) => {
      v = Math.round(v / step) * step;
      return Math.max(min, Math.min(max, v));
    },
    [min, max, step]
  );

  const onPointerDown = useCallback(
    (e: React.PointerEvent) => {
      e.preventDefault();
      (e.target as HTMLElement).setPointerCapture(e.pointerId);
      dragRef.current = { startY: e.clientY, startValue: value };
    },
    [value]
  );

  const onPointerMove = useCallback(
    (e: React.PointerEvent) => {
      if (!dragRef.current) return;
      const dy = dragRef.current.startY - e.clientY;
      const sensitivity = (max - min) / 200;
      const newVal = clamp(dragRef.current.startValue + dy * sensitivity);
      onChange(newVal);
    },
    [max, min, clamp, onChange]
  );

  const onPointerUp = useCallback(() => {
    dragRef.current = null;
  }, []);

  const onDoubleClick = useCallback(() => {
    if (defaultValue !== undefined) onChange(defaultValue);
  }, [defaultValue, onChange]);

  // SVG arc
  const cx = size / 2;
  const cy = size / 2;
  const r = size / 2 - 6;

  const arcPath = (startAngle: number, endAngle: number) => {
    const x1 = cx + r * Math.cos(startAngle);
    const y1 = cy + r * Math.sin(startAngle);
    const x2 = cx + r * Math.cos(endAngle);
    const y2 = cy + r * Math.sin(endAngle);
    const largeArc = endAngle - startAngle > Math.PI ? 1 : 0;
    return `M ${x1} ${y1} A ${r} ${r} 0 ${largeArc} 1 ${x2} ${y2}`;
  };

  const valueAngle = ARC_START + fraction * ARC_RANGE;

  // Format display value
  let displayVal: string;
  if (step >= 1) {
    displayVal = Math.round(value).toString();
  } else if (step >= 0.1) {
    displayVal = value.toFixed(1);
  } else {
    displayVal = value.toFixed(step >= 0.01 ? 2 : 3);
  }

  const containerStyle: CSSProperties = {
    display: "flex",
    flexDirection: "column",
    alignItems: "center",
    gap: 2,
    userSelect: "none",
    touchAction: "none",
  };

  return (
    <div style={containerStyle}>
      <svg
        width={size}
        height={size}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={onPointerUp}
        onDoubleClick={onDoubleClick}
        style={{ cursor: "grab" }}
      >
        {/* Track */}
        <path
          d={arcPath(ARC_START, ARC_END)}
          fill="none"
          stroke="var(--knob-track)"
          strokeWidth={3}
          strokeLinecap="round"
        />
        {/* Filled arc */}
        {fraction > 0.001 && (
          <path
            d={arcPath(ARC_START, valueAngle)}
            fill="none"
            stroke="var(--knob-fill)"
            strokeWidth={3}
            strokeLinecap="round"
          />
        )}
        {/* Indicator dot */}
        <circle
          cx={cx + r * Math.cos(valueAngle)}
          cy={cy + r * Math.sin(valueAngle)}
          r={3}
          fill="var(--text-primary)"
        />
      </svg>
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
      <span style={{ fontSize: "0.65rem", color: "var(--text-secondary)" }}>
        {label}
      </span>
    </div>
  );
}
