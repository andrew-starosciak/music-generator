import { create } from "zustand";
import type { ParamDef } from "../types/params";
import { useWsStore } from "./wsStore";

type ParamValue = number | boolean | string;

interface ParamState {
  params: Record<string, ParamValue>;
  defs: ParamDef[];
  dirty: boolean; // true when params changed since last render
  setParam: (path: string, value: ParamValue) => void;
  setParamLocal: (path: string, value: ParamValue) => void;
  loadSnapshot: (state: Record<string, ParamValue>) => void;
  setDefs: (defs: ParamDef[]) => void;
  clearDirty: () => void;
}

export const useParamStore = create<ParamState>((set) => ({
  params: {},
  defs: [],
  dirty: false,

  setParam: (path, value) => {
    set((s) => ({ params: { ...s.params, [path]: value }, dirty: true }));
    useWsStore.getState().send({ type: "param.set", path, value });
  },

  setParamLocal: (path, value) => {
    set((s) => ({ params: { ...s.params, [path]: value } }));
  },

  loadSnapshot: (state) => {
    set({ params: { ...state }, dirty: false });
  },

  setDefs: (defs) => set({ defs }),

  clearDirty: () => set({ dirty: false }),
}));
