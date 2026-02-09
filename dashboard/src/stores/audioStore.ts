import { create } from "zustand";
import { useWsStore } from "./wsStore";

interface AudioState {
  audioCtx: AudioContext | null;
  buffer: AudioBuffer | null;
  source: AudioBufferSourceNode | null;
  waveform: Float32Array | null;
  playing: boolean;
  rendering: boolean;
  duration: number;
  peakDb: number;
  error: string | null;

  requestRender: (scope?: string, duration?: number) => void;
  onRenderComplete: (url: string, duration: number, peakDb: number) => void;
  onRenderError: (error: string) => void;
  onRenderStarted: () => void;
  play: () => void;
  stop: () => void;
}

function downsampleWaveform(data: Float32Array, points: number): Float32Array {
  const out = new Float32Array(points);
  const blockSize = Math.floor(data.length / points);
  for (let i = 0; i < points; i++) {
    let max = 0;
    const start = i * blockSize;
    for (let j = 0; j < blockSize; j++) {
      const v = Math.abs(data[start + j]);
      if (v > max) max = v;
    }
    out[i] = max;
  }
  return out;
}

function getAudioCtx(state: AudioState): AudioContext {
  if (state.audioCtx) return state.audioCtx;
  return new AudioContext();
}

export const useAudioStore = create<AudioState>((set, get) => ({
  audioCtx: null,
  buffer: null,
  source: null,
  waveform: null,
  playing: false,
  rendering: false,
  duration: 0,
  peakDb: -60,
  error: null,

  requestRender: (scope = "synth", duration?: number) => {
    useWsStore.getState().send({
      type: "render.preview",
      scope,
      ...(duration != null ? { duration_sec: duration } : {}),
    });
  },

  onRenderStarted: () => {
    set({ rendering: true, error: null });
  },

  onRenderComplete: async (url, duration, peakDb) => {
    try {
      const ctx = getAudioCtx(get());
      set({ audioCtx: ctx });

      const resp = await fetch(url);
      const arrayBuf = await resp.arrayBuffer();
      const buffer = await ctx.decodeAudioData(arrayBuf);

      const channelData = buffer.getChannelData(0);
      const waveform = downsampleWaveform(channelData, 800);

      // Stop current playback
      const { source: oldSource } = get();
      if (oldSource) {
        try { oldSource.stop(); } catch {}
      }

      // Auto-play
      const source = ctx.createBufferSource();
      source.buffer = buffer;
      source.connect(ctx.destination);
      source.onended = () => set({ playing: false, source: null });
      source.start();

      set({ buffer, source, waveform, playing: true, rendering: false, duration, peakDb, error: null });
    } catch (e) {
      set({ rendering: false, error: String(e) });
    }
  },

  onRenderError: (error) => {
    set({ rendering: false, error });
  },

  play: () => {
    const { buffer, audioCtx, source: oldSource } = get();
    if (!buffer || !audioCtx) return;
    if (oldSource) {
      try { oldSource.stop(); } catch {}
    }
    const source = audioCtx.createBufferSource();
    source.buffer = buffer;
    source.connect(audioCtx.destination);
    source.onended = () => set({ playing: false, source: null });
    source.start();
    set({ source, playing: true });
  },

  stop: () => {
    const { source } = get();
    if (source) {
      try { source.stop(); } catch {}
      set({ playing: false, source: null });
    }
  },
}));
