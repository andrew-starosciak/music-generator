import { useEffect, useRef } from "react";
import { useParamStore } from "../stores/paramStore";
import { useAudioStore } from "../stores/audioStore";

export function useAutoRender(debounceMs = 500) {
  const dirty = useParamStore((s) => s.dirty);
  const clearDirty = useParamStore((s) => s.clearDirty);
  const requestRender = useAudioStore((s) => s.requestRender);
  const timerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  useEffect(() => {
    if (!dirty) return;

    if (timerRef.current) clearTimeout(timerRef.current);

    timerRef.current = setTimeout(() => {
      clearDirty();
      requestRender("synth");
    }, debounceMs);

    return () => {
      if (timerRef.current) clearTimeout(timerRef.current);
    };
  }, [dirty, debounceMs, clearDirty, requestRender]);
}
