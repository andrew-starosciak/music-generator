import { useEffect, useRef } from "react";
import { theme } from "../../styles/theme";

interface WaveformProps {
  data: Float32Array | null;
  width?: number;
  height?: number;
}

export default function Waveform({ data, width = 400, height = 60 }: WaveformProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const dpr = window.devicePixelRatio || 1;
    canvas.width = width * dpr;
    canvas.height = height * dpr;
    ctx.scale(dpr, dpr);

    // Clear
    ctx.fillStyle = theme.bg.secondary;
    ctx.fillRect(0, 0, width, height);

    if (!data || data.length === 0) {
      ctx.fillStyle = theme.text.secondary;
      ctx.font = "11px sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("No audio", width / 2, height / 2 + 4);
      return;
    }

    // Draw waveform bars
    const barWidth = width / data.length;
    ctx.fillStyle = theme.accent.teal;

    for (let i = 0; i < data.length; i++) {
      const amp = data[i];
      const barH = amp * height * 0.9;
      const x = i * barWidth;
      const y = (height - barH) / 2;
      ctx.fillRect(x, y, Math.max(barWidth - 0.5, 0.5), barH || 1);
    }
  }, [data, width, height]);

  return (
    <canvas
      ref={canvasRef}
      style={{
        width,
        height,
        borderRadius: 4,
        border: `1px solid ${theme.border}`,
      }}
    />
  );
}
