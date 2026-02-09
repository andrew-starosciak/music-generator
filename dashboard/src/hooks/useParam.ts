import { useCallback } from "react";
import { useParamStore } from "../stores/paramStore";

export function useParam<T extends number | boolean | string = number>(
  path: string
): [T, (v: T) => void] {
  const value = useParamStore((s) => s.params[path]) as T;
  const setParam = useParamStore((s) => s.setParam);
  const setValue = useCallback((v: T) => setParam(path, v), [path, setParam]);
  return [value, setValue];
}
