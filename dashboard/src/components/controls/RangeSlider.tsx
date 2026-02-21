import { useCallback, useRef, type CSSProperties } from "react";

interface RangeSliderProps {
  value: [number, number];
  min: number;
  max: number;
  onChange: (value: [number, number]) => void;
  label: string;
}

/** Convert a linear 0-1 position to a log-scale frequency. */
function posToFreq(pos: number, min: number, max: number): number {
  const logMin = Math.log(min);
  const logMax = Math.log(max);
  return Math.exp(logMin + pos * (logMax - logMin));
}

/** Convert a frequency to a linear 0-1 position (log scale). */
function freqToPos(freq: number, min: number, max: number): number {
  const logMin = Math.log(min);
  const logMax = Math.log(max);
  return (Math.log(freq) - logMin) / (logMax - logMin);
}

/** Format Hz value for display: "200" or "2.0k" */
function fmtHz(hz: number): string {
  if (hz >= 1000) {
    const k = hz / 1000;
    return k >= 10 ? `${Math.round(k)}k` : `${k.toFixed(1)}k`;
  }
  return `${Math.round(hz)}`;
}

const TRACK_W = 120;
const TRACK_H = 6;
const HANDLE_R = 5;
const TOTAL_H = 40;

export default function RangeSlider({
  value,
  min,
  max,
  onChange,
  label,
}: RangeSliderProps) {
  const trackRef = useRef<HTMLDivElement>(null);
  const dragRef = useRef<{ handle: "lo" | "hi"; startX: number; startPos: number } | null>(null);

  const loPos = freqToPos(value[0], min, max);
  const hiPos = freqToPos(value[1], min, max);

  const posToX = (pos: number) => pos * TRACK_W;

  const clampFreq = useCallback(
    (freq: number) => Math.max(min, Math.min(max, freq)),
    [min, max],
  );

  const onPointerDown = useCallback(
    (handle: "lo" | "hi") => (e: React.PointerEvent) => {
      e.preventDefault();
      (e.target as HTMLElement).setPointerCapture(e.pointerId);
      const pos = handle === "lo" ? loPos : hiPos;
      dragRef.current = { handle, startX: e.clientX, startPos: pos };
    },
    [loPos, hiPos],
  );

  const onPointerMove = useCallback(
    (e: React.PointerEvent) => {
      if (!dragRef.current) return;
      const dx = e.clientX - dragRef.current.startX;
      const newPos = Math.max(0, Math.min(1, dragRef.current.startPos + dx / TRACK_W));
      const freq = clampFreq(posToFreq(newPos, min, max));
      if (dragRef.current.handle === "lo") {
        onChange([Math.min(freq, value[1]), value[1]]);
      } else {
        onChange([value[0], Math.max(freq, value[0])]);
      }
    },
    [min, max, value, clampFreq, onChange],
  );

  const onPointerUp = useCallback(() => {
    dragRef.current = null;
  }, []);

  const containerStyle: CSSProperties = {
    display: "flex",
    flexDirection: "column",
    alignItems: "center",
    gap: 2,
    userSelect: "none",
    touchAction: "none",
  };

  const trackStyle: CSSProperties = {
    position: "relative",
    width: TRACK_W,
    height: TOTAL_H,
    display: "flex",
    alignItems: "center",
  };

  const railStyle: CSSProperties = {
    position: "absolute",
    top: "50%",
    left: 0,
    width: TRACK_W,
    height: TRACK_H,
    transform: "translateY(-50%)",
    borderRadius: TRACK_H / 2,
    background: "var(--knob-track)",
  };

  const fillStyle: CSSProperties = {
    position: "absolute",
    top: "50%",
    left: posToX(loPos),
    width: posToX(hiPos) - posToX(loPos),
    height: TRACK_H,
    transform: "translateY(-50%)",
    borderRadius: TRACK_H / 2,
    background: "var(--knob-fill)",
  };

  const handleStyle = (pos: number): CSSProperties => ({
    position: "absolute",
    top: "50%",
    left: posToX(pos) - HANDLE_R,
    width: HANDLE_R * 2,
    height: HANDLE_R * 2,
    borderRadius: "50%",
    background: "var(--text-primary)",
    transform: "translateY(-50%)",
    cursor: "grab",
  });

  return (
    <div style={containerStyle}>
      <div
        ref={trackRef}
        style={trackStyle}
        onPointerMove={onPointerMove}
        onPointerUp={onPointerUp}
      >
        <div style={railStyle} />
        <div style={fillStyle} />
        <div style={handleStyle(loPos)} onPointerDown={onPointerDown("lo")} />
        <div style={handleStyle(hiPos)} onPointerDown={onPointerDown("hi")} />
      </div>
      <span
        style={{
          fontSize: "0.7rem",
          color: "var(--text-value)",
          fontFamily: "monospace",
        }}
      >
        {fmtHz(value[0])} – {fmtHz(value[1])}
      </span>
      <span style={{ fontSize: "0.65rem", color: "var(--text-secondary)" }}>
        {label}
      </span>
    </div>
  );
}
