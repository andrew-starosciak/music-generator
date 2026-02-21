import { create } from "zustand";
import { useWsStore } from "./wsStore";

export const CHORD_GENERATORS = new Set([
  "pad_progression", "pluck_arp", "chord_stab", "prog_lead",
  "octave_bass", "sustained_lead", "call_response",
]);

// --- Recipe Types ---

export interface PatternAlgorithm {
  generator: string;
  params: Record<string, unknown>;
}

export interface RecipeTransition {
  type: string;
  duration_beats: number;
}

export interface RecipeSection {
  id: string;
  name: string;
  section_type: string;
  bars: number;
  intensity: number;
  tempo_mult: number;
  transition: RecipeTransition | null;
  patterns: Record<string, PatternAlgorithm>;
}

export interface RecipeTrack {
  id: string;
  name: string;
  type: string;
  patch: string;
  gain_db: number;
  pan: number;
  mute: boolean;
  solo: boolean;
}

export interface RecipeGlobals {
  bpm: number;
  sample_rate: number;
  seed: number;
  root_note: number;
  scale_type: string;
  drum_kit?: string;
}

export interface Recipe {
  version: number;
  globals: RecipeGlobals;
  tracks: RecipeTrack[];
  sections: RecipeSection[];
}

// --- Store ---

interface RecipeState {
  recipe: Recipe;
  recipeName: string | null;
  savedRecipes: string[];
  selectedSectionId: string | null;
  selectedTrackId: string | null;
  rendering: boolean;
  renderScope: string | null;

  setGlobal: <K extends keyof RecipeGlobals>(key: K, value: RecipeGlobals[K]) => void;

  addSection: (section: RecipeSection) => void;
  updateSection: (id: string, updates: Partial<RecipeSection>) => void;
  removeSection: (id: string) => void;
  moveSection: (id: string, direction: "up" | "down") => void;

  addTrack: (track: RecipeTrack) => void;
  updateTrack: (id: string, updates: Partial<RecipeTrack>) => void;
  removeTrack: (id: string) => void;

  setPattern: (sectionId: string, trackId: string, algo: PatternAlgorithm) => void;
  clearPattern: (sectionId: string, trackId: string) => void;

  selectSection: (id: string | null) => void;
  selectTrack: (id: string | null) => void;
  selectCell: (sectionId: string, trackId: string) => void;

  renderPattern: (sectionId: string, trackId: string) => void;
  renderSection: (sectionId: string) => void;
  renderFull: () => void;
  onRenderStarted: (scope: string) => void;
  onRenderComplete: () => void;
  onRenderError: () => void;

  loadRecipe: (recipe: Recipe) => void;
  newRecipe: () => void;

  // Save/load/list via server
  saveRecipe: (name: string) => void;
  loadServerRecipe: (name: string) => void;
  listRecipes: () => void;
  onRecipeSaved: (name: string) => void;
  onRecipeList: (recipes: string[]) => void;

  applyProgressionToAll: (progression: string) => void;

  // Local import/export
  exportRecipe: () => void;
  importRecipe: (json: string) => boolean;
}

export function createDefaultRecipe(): Recipe {
  return {
    version: 1,
    globals: {
      bpm: 140,
      sample_rate: 44100,
      seed: 42,
      root_note: 48,
      scale_type: "natural_minor",
    },
    tracks: [
      { id: "kick", name: "Kick", type: "drums", patch: "drums", gain_db: 0, pan: 0, mute: false, solo: false },
      { id: "snare", name: "Snare", type: "drums", patch: "drums", gain_db: 0, pan: 0, mute: false, solo: false },
      { id: "hihat", name: "Hi-Hat", type: "drums", patch: "drums", gain_db: -3, pan: 0, mute: false, solo: false },
      { id: "bass", name: "808", type: "bass", patch: "808", gain_db: 0, pan: 0, mute: false, solo: false },
      { id: "melody", name: "Melody", type: "melody", patch: "pluck", gain_db: -3, pan: 0, mute: false, solo: false },
    ],
    sections: [
      {
        id: "intro", name: "Intro", section_type: "intro", bars: 8, intensity: 0.3, tempo_mult: 1.0,
        transition: null,
        patterns: {
          hihat: { generator: "hihat_dark_trap", params: { swing: 0.2 } },
          melody: { generator: "dark_trap_melody", params: { root: 48, seed: 1 } },
        },
      },
      {
        id: "build", name: "Build", section_type: "build", bars: 8, intensity: 0.6, tempo_mult: 1.0,
        transition: { type: "riser", duration_beats: 8 },
        patterns: {
          kick: { generator: "trap_kick", params: { style: "minimal" } },
          hihat: { generator: "hihat_trap", params: { swing: 0.15 } },
          bass: { generator: "trap_808_pattern", params: { root: 36, style: "sustained" } },
          melody: { generator: "dark_trap_melody", params: { root: 48, seed: 2 } },
        },
      },
      {
        id: "drop", name: "Drop", section_type: "drop", bars: 16, intensity: 1.0, tempo_mult: 1.0,
        transition: { type: "impact", duration_beats: 4 },
        patterns: {
          kick: { generator: "trap_kick", params: { style: "dark" } },
          snare: { generator: "trap_snare", params: { add_rolls: true } },
          hihat: { generator: "hihat_dark_trap", params: { swing: 0.15 } },
          bass: { generator: "trap_808_pattern", params: { root: 36, style: "sustained" } },
          melody: { generator: "saint_jhn_melody", params: { root: 48, seed: 42 } },
        },
      },
      {
        id: "outro", name: "Outro", section_type: "outro", bars: 8, intensity: 0.2, tempo_mult: 1.0,
        transition: null,
        patterns: {
          hihat: { generator: "hihat_dark_trap", params: { swing: 0.2 } },
          melody: { generator: "dark_arp", params: { root: 60, seed: 7 } },
        },
      },
    ],
  };
}

export const useRecipeStore = create<RecipeState>((set, get) => ({
  recipe: createDefaultRecipe(),
  recipeName: null,
  savedRecipes: [],
  selectedSectionId: null,
  selectedTrackId: null,
  rendering: false,
  renderScope: null,

  setGlobal: (key, value) =>
    set((s) => {
      const oldGlobals = s.recipe.globals;
      const newGlobals = { ...oldGlobals, [key]: value };

      // When root_note changes, transpose all pattern "root" params by the delta
      if (key === "root_note") {
        const delta = (value as number) - oldGlobals.root_note;
        if (delta !== 0) {
          return {
            recipe: {
              ...s.recipe,
              globals: newGlobals,
              sections: s.recipe.sections.map((sec) => ({
                ...sec,
                patterns: Object.fromEntries(
                  Object.entries(sec.patterns).map(([tid, pat]) => {
                    if (typeof pat.params.root === "number") {
                      return [tid, { ...pat, params: { ...pat.params, root: pat.params.root + delta } }];
                    }
                    return [tid, pat];
                  }),
                ),
              })),
            },
          };
        }
      }

      return { recipe: { ...s.recipe, globals: newGlobals } };
    }),

  addSection: (section) =>
    set((s) => ({
      recipe: { ...s.recipe, sections: [...s.recipe.sections, section] },
    })),

  updateSection: (id, updates) =>
    set((s) => ({
      recipe: {
        ...s.recipe,
        sections: s.recipe.sections.map((sec) =>
          sec.id === id ? { ...sec, ...updates } : sec
        ),
      },
    })),

  removeSection: (id) =>
    set((s) => ({
      recipe: {
        ...s.recipe,
        sections: s.recipe.sections.filter((sec) => sec.id !== id),
      },
      selectedSectionId: s.selectedSectionId === id ? null : s.selectedSectionId,
    })),

  moveSection: (id, direction) =>
    set((s) => {
      const sections = [...s.recipe.sections];
      const idx = sections.findIndex((sec) => sec.id === id);
      if (idx < 0) return s;
      const swap = direction === "up" ? idx - 1 : idx + 1;
      if (swap < 0 || swap >= sections.length) return s;
      [sections[idx], sections[swap]] = [sections[swap], sections[idx]];
      return { recipe: { ...s.recipe, sections } };
    }),

  addTrack: (track) =>
    set((s) => ({
      recipe: { ...s.recipe, tracks: [...s.recipe.tracks, track] },
    })),

  updateTrack: (id, updates) =>
    set((s) => ({
      recipe: {
        ...s.recipe,
        tracks: s.recipe.tracks.map((t) =>
          t.id === id ? { ...t, ...updates } : t
        ),
      },
    })),

  removeTrack: (id) =>
    set((s) => ({
      recipe: {
        ...s.recipe,
        tracks: s.recipe.tracks.filter((t) => t.id !== id),
        sections: s.recipe.sections.map((sec) => {
          const { [id]: _, ...rest } = sec.patterns;
          return { ...sec, patterns: rest };
        }),
      },
      selectedTrackId: s.selectedTrackId === id ? null : s.selectedTrackId,
    })),

  setPattern: (sectionId, trackId, algo) =>
    set((s) => ({
      recipe: {
        ...s.recipe,
        sections: s.recipe.sections.map((sec) =>
          sec.id === sectionId
            ? { ...sec, patterns: { ...sec.patterns, [trackId]: algo } }
            : sec
        ),
      },
    })),

  clearPattern: (sectionId, trackId) =>
    set((s) => ({
      recipe: {
        ...s.recipe,
        sections: s.recipe.sections.map((sec) => {
          if (sec.id !== sectionId) return sec;
          const { [trackId]: _, ...rest } = sec.patterns;
          return { ...sec, patterns: rest };
        }),
      },
    })),

  selectSection: (id) => set({ selectedSectionId: id, selectedTrackId: null }),
  selectTrack: (id) => set({ selectedTrackId: id, selectedSectionId: null }),
  selectCell: (sectionId, trackId) =>
    set({ selectedSectionId: sectionId, selectedTrackId: trackId }),

  renderPattern: (sectionId, trackId) => {
    const { recipe } = get();
    useWsStore.getState().send({
      type: "recipe.render_pattern",
      recipe: recipe as unknown as Record<string, unknown>,
      section_id: sectionId,
      track_id: trackId,
    });
  },

  renderSection: (sectionId) => {
    const { recipe } = get();
    useWsStore.getState().send({
      type: "recipe.render_section",
      recipe: recipe as unknown as Record<string, unknown>,
      section_id: sectionId,
    });
  },

  renderFull: () => {
    const { recipe } = get();
    useWsStore.getState().send({
      type: "recipe.render_full",
      recipe: recipe as unknown as Record<string, unknown>,
    });
  },

  onRenderStarted: (scope) => set({ rendering: true, renderScope: scope }),
  onRenderComplete: () => set({ rendering: false, renderScope: null }),
  onRenderError: () => set({ rendering: false, renderScope: null }),

  loadRecipe: (recipe) => set({ recipe, selectedSectionId: null, selectedTrackId: null }),
  newRecipe: () => set({ recipe: createDefaultRecipe(), recipeName: null, selectedSectionId: null, selectedTrackId: null }),

  // Save/load via server
  saveRecipe: (name) => {
    const { recipe } = get();
    useWsStore.getState().send({
      type: "recipe.save",
      name,
      recipe: recipe as unknown as Record<string, unknown>,
    });
  },

  loadServerRecipe: (name) => {
    useWsStore.getState().send({ type: "recipe.load", name });
  },

  listRecipes: () => {
    useWsStore.getState().send({ type: "recipe.list" });
  },

  onRecipeSaved: (name) => {
    set({ recipeName: name });
    // Refresh the list
    get().listRecipes();
  },

  onRecipeList: (recipes) => set({ savedRecipes: recipes }),

  applyProgressionToAll: (progression) =>
    set((s) => ({
      recipe: {
        ...s.recipe,
        sections: s.recipe.sections.map((sec) => ({
          ...sec,
          patterns: Object.fromEntries(
            Object.entries(sec.patterns).map(([tid, pat]) => {
              if (CHORD_GENERATORS.has(pat.generator)) {
                return [tid, { ...pat, params: { ...pat.params, progression } }];
              }
              return [tid, pat];
            }),
          ),
        })),
      },
    })),

  // Local file export
  exportRecipe: () => {
    const { recipe, recipeName } = get();
    const json = JSON.stringify(recipe, null, 2);
    const blob = new Blob([json], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = (recipeName || "recipe") + ".json";
    a.click();
    URL.revokeObjectURL(url);
  },

  // Local file import
  importRecipe: (json) => {
    try {
      const data = JSON.parse(json);
      if (!data.version || !data.globals || !data.tracks || !data.sections) return false;
      set({ recipe: data as Recipe, recipeName: null, selectedSectionId: null, selectedTrackId: null });
      return true;
    } catch {
      return false;
    }
  },
}));
