import { useEffect, useState } from "react";
import { useRecipeStore } from "../../stores/recipeStore";
import type { CSSProperties } from "react";

// --- Palette types (matching palettes/sounds.json) ---

interface PaletteSound {
  name: string;
  patch: string;
  note: string;
  midi: number;
  duration_bars: number;
  description: string;
}

interface PaletteCategory {
  description: string;
  sounds: PaletteSound[];
  arrangement_notes: string;
}

interface PaletteCombination {
  layers: string[];
  bpm: number;
  feel: string;
  mix_notes: string;
}

interface PaletteData {
  _doc?: string;
  combinations?: Record<string, PaletteCombination>;
  [category: string]: unknown;
}

// --- Category -> track type mapping ---

const CATEGORY_TRACK_TYPE: Record<string, string> = {
  bass: "bass",
  "spiritual-healing": "pad",
};

const CATEGORY_GENERATOR: Record<string, string> = {
  bass: "sub_bass_sustained",
  "spiritual-healing": "pad_progression",
};

// --- Styles ---

const panelStyle: CSSProperties = {
  background: "var(--bg-secondary)",
  borderBottom: "1px solid var(--border)",
  padding: "8px 12px",
  maxHeight: 280,
  overflowY: "auto",
};

const categoryHeader: CSSProperties = {
  fontSize: "0.7rem",
  fontWeight: 700,
  color: "var(--accent-teal)",
  marginTop: 8,
  marginBottom: 4,
};

const soundRow: CSSProperties = {
  display: "flex",
  alignItems: "center",
  gap: 8,
  padding: "3px 0",
  fontSize: "0.65rem",
};

const soundName: CSSProperties = {
  fontWeight: 600,
  color: "var(--text-primary)",
  minWidth: 70,
};

const soundDesc: CSSProperties = {
  color: "var(--text-secondary)",
  flex: 1,
};

const soundMeta: CSSProperties = {
  color: "var(--text-secondary)",
  fontSize: "0.6rem",
  opacity: 0.7,
};

const addBtn: CSSProperties = {
  background: "var(--accent-teal)",
  border: "none",
  borderRadius: 3,
  color: "#000",
  padding: "2px 8px",
  fontSize: "0.6rem",
  fontWeight: 600,
  cursor: "pointer",
  flexShrink: 0,
};

const comboRow: CSSProperties = {
  display: "flex",
  alignItems: "center",
  gap: 8,
  padding: "4px 0",
  fontSize: "0.65rem",
};

const comboName: CSSProperties = {
  fontWeight: 600,
  color: "var(--text-primary)",
  minWidth: 100,
};

const notesStyle: CSSProperties = {
  fontSize: "0.6rem",
  color: "var(--text-secondary)",
  fontStyle: "italic",
  marginBottom: 6,
};

function slugify(s: string): string {
  return s.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "");
}

export default function PaletteBrowser() {
  const [palette, setPalette] = useState<PaletteData | null>(null);
  const [error, setError] = useState<string | null>(null);
  const addTrack = useRecipeStore((s) => s.addTrack);
  const setPattern = useRecipeStore((s) => s.setPattern);
  const recipe = useRecipeStore((s) => s.recipe);
  const setGlobal = useRecipeStore((s) => s.setGlobal);

  useEffect(() => {
    fetch("http://localhost:8420/api/palette")
      .then((r) => {
        if (!r.ok) throw new Error(`${r.status}`);
        return r.json();
      })
      .then(setPalette)
      .catch((e) => setError(e.message));
  }, []);

  if (error) {
    return (
      <div style={{ ...panelStyle, fontSize: "0.65rem", color: "var(--text-secondary)" }}>
        Palette unavailable ({error})
      </div>
    );
  }
  if (!palette) {
    return (
      <div style={{ ...panelStyle, fontSize: "0.65rem", color: "var(--text-secondary)" }}>
        Loading palette...
      </div>
    );
  }

  // Parse categories and combinations
  const categories: [string, PaletteCategory][] = [];
  let combinations: Record<string, PaletteCombination> = {};

  for (const [key, val] of Object.entries(palette)) {
    if (key === "_doc") continue;
    if (key === "combinations") {
      combinations = val as Record<string, PaletteCombination>;
      continue;
    }
    const cat = val as PaletteCategory;
    if (cat.sounds && cat.description) {
      categories.push([key, cat]);
    }
  }

  // Resolve a layer ref like "bass/sub-C" to { category, sound }
  const resolveLayer = (
    ref: string,
  ): { category: string; sound: PaletteSound } | null => {
    const [catName, soundName] = ref.split("/");
    const cat = categories.find(([k]) => k === catName);
    if (!cat) return null;
    const s = cat[1].sounds.find((s) => s.name === soundName);
    if (!s) return null;
    return { category: catName, sound: s };
  };

  const addSound = (categoryKey: string, sound: PaletteSound, gainDb = 0) => {
    const trackId = slugify(sound.name);
    const trackType = CATEGORY_TRACK_TYPE[categoryKey] || "pad";
    const gen = CATEGORY_GENERATOR[categoryKey] || "pad_progression";

    // Only add track if it doesn't already exist
    if (!recipe.tracks.find((t) => t.id === trackId)) {
      addTrack({
        id: trackId,
        name: sound.name,
        type: trackType,
        patch: sound.patch,
        gain_db: gainDb,
        pan: 0,
        mute: false,
        solo: false,
      });
    }

    // Set pattern for each existing section
    for (const sec of recipe.sections) {
      setPattern(sec.id, trackId, {
        generator: gen,
        params: { root: sound.midi },
      });
    }
  };

  const loadCombo = (combo: PaletteCombination) => {
    for (const layerRef of combo.layers) {
      const resolved = resolveLayer(layerRef);
      if (!resolved) continue;
      // Parse gain hints from mix_notes (e.g. "Sub at -3dB, pad at -6dB")
      let gain = 0;
      const gainMatch = combo.mix_notes.match(
        new RegExp(resolved.category.split("-")[0] + ".*?(-?\\d+)\\s*dB", "i"),
      );
      if (gainMatch) gain = parseInt(gainMatch[1], 10);
      addSound(resolved.category, resolved.sound, gain);
    }
    // Optionally update BPM
    if (combo.bpm && combo.bpm !== recipe.globals.bpm) {
      setGlobal("bpm", combo.bpm);
    }
  };

  return (
    <div style={panelStyle}>
      {categories.map(([key, cat]) => (
        <div key={key}>
          <div style={categoryHeader}>
            {key} <span style={{ fontWeight: 400, opacity: 0.7 }}>{cat.description}</span>
          </div>
          {cat.arrangement_notes && <div style={notesStyle}>{cat.arrangement_notes}</div>}
          {cat.sounds.map((s) => (
            <div key={s.name} style={soundRow}>
              <span style={soundName}>{s.name}</span>
              <span style={soundMeta}>{s.patch} / {s.note}</span>
              <span style={soundDesc}>{s.description}</span>
              <button style={addBtn} onClick={() => addSound(key, s)}>
                Add
              </button>
            </div>
          ))}
        </div>
      ))}

      {Object.keys(combinations).length > 0 && (
        <>
          <div style={{ ...categoryHeader, marginTop: 12 }}>Combinations</div>
          {Object.entries(combinations).map(([name, combo]) => (
            <div key={name} style={comboRow}>
              <span style={comboName}>{name}</span>
              <span style={soundDesc}>{combo.feel}</span>
              <span style={soundMeta}>{combo.bpm} bpm</span>
              <button style={addBtn} onClick={() => loadCombo(combo)}>
                Load
              </button>
            </div>
          ))}
        </>
      )}
    </div>
  );
}
