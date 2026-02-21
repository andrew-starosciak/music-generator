import { useState } from "react";
import { useRecipeStore, CHORD_GENERATORS } from "../../stores/recipeStore";
import Select from "../controls/Select";
import Knob from "../controls/Knob";
import Slider from "../controls/Slider";
import Toggle from "../controls/Toggle";
import RangeSlider from "../controls/RangeSlider";
import type { CSSProperties } from "react";

const GENERATORS_BY_TYPE: Record<string, string[]> = {
  drums: [
    "trap_kick", "trap_snare", "trap_percs", "hihat_trap", "hihat_dark_trap",
    "four_on_floor", "hihat_8th", "hihat_16th", "hihat_building",
    "clap_2_4", "ride_8th",
    "dnb_kick", "dnb_snare", "dnb_hihat",
    "jungle_kick", "jungle_snare", "jungle_hat", "silence",
  ],
  bass: [
    "trap_808_pattern", "sub_bass_sustained", "sub_bass_progression", "sub_bass_drop",
    "octave_bass", "jungle_bass", "silence",
  ],
  melody: [
    "dark_trap_melody", "saint_jhn_melody", "dark_arp", "minimal_melody",
    "pluck_arp", "chord_stab", "evolving_melody",
    "prog_lead", "sustained_lead", "call_response", "strobe_lead",
    "ambient_arp", "silence",
  ],
  pad: ["dark_chords", "pad_progression", "silence"],
  fx: ["noise_riser", "silence"],
};

interface ParamDef {
  key: string;
  label: string;
  type: "choice" | "bool" | "int" | "float";
  choices?: string[];
  min?: number;
  max?: number;
  step?: number;
  default: unknown;
}

const GENERATOR_PARAMS: Record<string, ParamDef[]> = {
  trap_kick: [
    { key: "style", label: "Style", type: "choice", choices: ["dark", "bounce", "minimal"], default: "dark" },
  ],
  trap_snare: [
    { key: "add_rolls", label: "Rolls", type: "bool", default: true },
  ],
  trap_808_pattern: [
    { key: "root", label: "Root", type: "int", min: 24, max: 60, step: 1, default: 36 },
    { key: "style", label: "Style", type: "choice", choices: ["sustained", "melodic", "staccato"], default: "sustained" },
  ],
  hihat_trap: [
    { key: "swing", label: "Swing", type: "float", min: 0, max: 0.5, step: 0.01, default: 0.15 },
  ],
  hihat_dark_trap: [
    { key: "swing", label: "Swing", type: "float", min: 0, max: 0.5, step: 0.01, default: 0.15 },
  ],
  dark_trap_melody: [
    { key: "root", label: "Root", type: "int", min: 36, max: 72, step: 1, default: 48 },
    { key: "seed", label: "Seed", type: "int", min: 0, max: 9999, step: 1, default: 42 },
  ],
  saint_jhn_melody: [
    { key: "root", label: "Root", type: "int", min: 36, max: 72, step: 1, default: 48 },
    { key: "seed", label: "Seed", type: "int", min: 0, max: 9999, step: 1, default: 42 },
  ],
  dark_chords: [
    { key: "root", label: "Root", type: "int", min: 36, max: 72, step: 1, default: 48 },
  ],
  dark_arp: [
    { key: "root", label: "Root", type: "int", min: 48, max: 84, step: 1, default: 60 },
    { key: "seed", label: "Seed", type: "int", min: 0, max: 9999, step: 1, default: 42 },
  ],
  // Progressive / deep generators
  hihat_16th: [
    { key: "seed", label: "Seed", type: "int", min: 0, max: 9999, step: 1, default: 42 },
  ],
  hihat_building: [
    { key: "seed", label: "Seed", type: "int", min: 0, max: 9999, step: 1, default: 42 },
  ],
  sub_bass_sustained: [
    { key: "root", label: "Root", type: "int", min: 24, max: 48, step: 1, default: 29 },
  ],
  sub_bass_progression: [
    { key: "root", label: "Root", type: "int", min: 24, max: 48, step: 1, default: 29 },
    { key: "intervals", label: "Intervals", type: "choice", choices: ["0,3,5,0", "0,5,7,0", "0,-2,-4,-5", "0,3,5,7"], default: "0,3,5,0" },
  ],
  sub_bass_drop: [
    { key: "root", label: "Root", type: "int", min: 24, max: 48, step: 1, default: 29 },
  ],
  pad_progression: [
    { key: "root", label: "Root", type: "int", min: 36, max: 72, step: 1, default: 53 },
    { key: "progression", label: "Chords", type: "choice", choices: ["i-bVI-bIII-bVII", "i-bVII-bVI-bVII", "i-iv-bVI-bVII", "i-bIII-bVII-iv"], default: "i-bVI-bIII-bVII" },
  ],
  minimal_melody: [
    { key: "root", label: "Root", type: "int", min: 48, max: 84, step: 1, default: 65 },
    { key: "seed", label: "Seed", type: "int", min: 0, max: 9999, step: 1, default: 42 },
  ],
  // Deadmau5-style extended
  clap_2_4: [],
  ride_8th: [
    { key: "seed", label: "Seed", type: "int", min: 0, max: 9999, step: 1, default: 42 },
  ],
  pluck_arp: [
    { key: "root", label: "Root", type: "int", min: 36, max: 72, step: 1, default: 53 },
    { key: "seed", label: "Seed", type: "int", min: 0, max: 9999, step: 1, default: 42 },
    { key: "progression", label: "Chords", type: "choice", choices: ["i-bVI-bIII-bVII", "i-bVII-bVI-bVII", "i-iv-bVI-bVII", "i-bIII-bVII-iv"], default: "i-bVI-bIII-bVII" },
  ],
  chord_stab: [
    { key: "root", label: "Root", type: "int", min: 36, max: 72, step: 1, default: 53 },
    { key: "seed", label: "Seed", type: "int", min: 0, max: 9999, step: 1, default: 42 },
    { key: "style", label: "Style", type: "choice", choices: ["offbeat", "syncopated", "pumping"], default: "offbeat" },
    { key: "progression", label: "Chords", type: "choice", choices: ["i-bVI-bIII-bVII", "i-bVII-bVI-bVII", "i-iv-bVI-bVII", "i-bIII-bVII-iv"], default: "i-bVI-bIII-bVII" },
  ],
  noise_riser: [],
  evolving_melody: [
    { key: "root", label: "Root", type: "int", min: 48, max: 84, step: 1, default: 65 },
    { key: "seed", label: "Seed", type: "int", min: 0, max: 9999, step: 1, default: 42 },
  ],
  // DnB generators
  dnb_kick: [
    { key: "style", label: "Style", type: "choice", choices: ["two_step", "neurofunk", "minimal"], default: "two_step" },
  ],
  dnb_snare: [
    { key: "seed", label: "Seed", type: "int", min: 0, max: 9999, step: 1, default: 42 },
    { key: "fill_bars", label: "Fill every", type: "int", min: 2, max: 16, step: 1, default: 4 },
  ],
  dnb_hihat: [
    { key: "seed", label: "Seed", type: "int", min: 0, max: 9999, step: 1, default: 42 },
    { key: "style", label: "Style", type: "choice", choices: ["straight", "broken"], default: "straight" },
  ],
  // Ambient jungle generators
  jungle_kick: [
    { key: "seed", label: "Seed", type: "int", min: 0, max: 9999, step: 1, default: 42 },
    { key: "density", label: "Density", type: "choice", choices: ["sparse", "normal"], default: "sparse" },
  ],
  jungle_snare: [
    { key: "seed", label: "Seed", type: "int", min: 0, max: 9999, step: 1, default: 42 },
    { key: "density", label: "Density", type: "choice", choices: ["rolling", "sparse"], default: "rolling" },
  ],
  jungle_hat: [
    { key: "seed", label: "Seed", type: "int", min: 0, max: 9999, step: 1, default: 42 },
    { key: "style", label: "Style", type: "choice", choices: ["rolling", "sparse"], default: "rolling" },
  ],
  jungle_bass: [
    { key: "root", label: "Root", type: "int", min: 24, max: 48, step: 1, default: 31 },
    { key: "seed", label: "Seed", type: "int", min: 0, max: 9999, step: 1, default: 42 },
    { key: "style", label: "Style", type: "choice", choices: ["driving", "sustained"], default: "driving" },
    { key: "progression", label: "Chords", type: "choice", choices: ["i-bVI-bIII-bVII", "i-bVII-bVI-bVII", "i-iv-bVI-bVII", "i-bIII-bVII-iv"], default: "i-bVI-bIII-bVII" },
  ],
  ambient_arp: [
    { key: "root", label: "Root", type: "int", min: 48, max: 84, step: 1, default: 67 },
    { key: "seed", label: "Seed", type: "int", min: 0, max: 9999, step: 1, default: 42 },
    { key: "style", label: "Style", type: "choice", choices: ["riff", "wide", "flowing", "sparse"], default: "riff" },
    { key: "progression", label: "Chords", type: "choice", choices: ["i-bVI-bIII-bVII", "i-bVII-bVI-bVII", "i-iv-bVI-bVII", "i-bIII-bVII-iv"], default: "i-bVI-bIII-bVII" },
  ],
  // Chord-aware generators
  prog_lead: [
    { key: "root", label: "Root", type: "int", min: 36, max: 72, step: 1, default: 53 },
    { key: "seed", label: "Seed", type: "int", min: 0, max: 9999, step: 1, default: 42 },
    { key: "progression", label: "Chords", type: "choice", choices: ["i-bVI-bIII-bVII", "i-bVII-bVI-bVII", "i-iv-bVI-bVII", "i-bIII-bVII-iv"], default: "i-bVI-bIII-bVII" },
  ],
  octave_bass: [
    { key: "root", label: "Root", type: "int", min: 24, max: 48, step: 1, default: 29 },
    { key: "progression", label: "Chords", type: "choice", choices: ["i-bVI-bIII-bVII", "i-bVII-bVI-bVII", "i-iv-bVI-bVII", "i-bIII-bVII-iv"], default: "i-bVI-bIII-bVII" },
  ],
  sustained_lead: [
    { key: "root", label: "Root", type: "int", min: 36, max: 72, step: 1, default: 53 },
    { key: "progression", label: "Chords", type: "choice", choices: ["i-bVI-bIII-bVII", "i-bVII-bVI-bVII", "i-iv-bVI-bVII", "i-bIII-bVII-iv"], default: "i-bVI-bIII-bVII" },
  ],
  call_response: [
    { key: "root", label: "Root", type: "int", min: 36, max: 72, step: 1, default: 53 },
    { key: "seed", label: "Seed", type: "int", min: 0, max: 9999, step: 1, default: 42 },
    { key: "progression", label: "Chords", type: "choice", choices: ["i-bVI-bIII-bVII", "i-bVII-bVI-bVII", "i-iv-bVI-bVII", "i-bIII-bVII-iv"], default: "i-bVI-bIII-bVII" },
  ],
};

const containerStyle: CSSProperties = {
  padding: "12px",
  background: "var(--bg-secondary)",
  borderTop: "1px solid var(--border)",
};

const titleStyle: CSSProperties = {
  fontSize: "0.75rem",
  fontWeight: 600,
  color: "var(--text-primary)",
  marginBottom: 8,
};

const paramsRow: CSSProperties = {
  display: "flex",
  gap: 12,
  flexWrap: "wrap",
  alignItems: "flex-end",
};

const smallBtnStyle: CSSProperties = {
  background: "var(--accent-teal)",
  border: "none",
  borderRadius: 4,
  color: "#000",
  padding: "4px 10px",
  fontSize: "0.65rem",
  fontWeight: 600,
  cursor: "pointer",
  alignSelf: "flex-end",
  marginBottom: 2,
};

const dropdownStyle: CSSProperties = {
  position: "absolute",
  bottom: "100%",
  left: 0,
  background: "var(--bg-secondary)",
  border: "1px solid var(--border)",
  borderRadius: 4,
  padding: 8,
  zIndex: 10,
  minWidth: 160,
};

export default function PatternInspector() {
  const selectedSectionId = useRecipeStore((s) => s.selectedSectionId);
  const selectedTrackId = useRecipeStore((s) => s.selectedTrackId);
  const recipe = useRecipeStore((s) => s.recipe);
  const setPattern = useRecipeStore((s) => s.setPattern);
  const clearPattern = useRecipeStore((s) => s.clearPattern);
  const renderPattern = useRecipeStore((s) => s.renderPattern);
  const rendering = useRecipeStore((s) => s.rendering);
  const applyProgressionToAll = useRecipeStore((s) => s.applyProgressionToAll);

  const [copyOpen, setCopyOpen] = useState(false);
  const [copyTargets, setCopyTargets] = useState<Set<string>>(new Set());

  if (!selectedSectionId || !selectedTrackId) return null;

  const track = recipe.tracks.find((t) => t.id === selectedTrackId);
  const section = recipe.sections.find((s) => s.id === selectedSectionId);
  if (!track || !section) return null;

  const pattern = section.patterns[selectedTrackId];
  const generators = GENERATORS_BY_TYPE[track.type] || ["silence"];
  const currentGen = pattern?.generator || "";
  const paramDefs = currentGen ? (GENERATOR_PARAMS[currentGen] || []) : [];
  const otherSections = recipe.sections.filter((s) => s.id !== selectedSectionId);

  const handleGeneratorChange = (gen: string) => {
    if (gen === "silence" || gen === "") {
      clearPattern(selectedSectionId, selectedTrackId);
      return;
    }
    const defaults: Record<string, unknown> = {};
    for (const p of GENERATOR_PARAMS[gen] || []) {
      defaults[p.key] = p.default;
    }
    setPattern(selectedSectionId, selectedTrackId, {
      generator: gen,
      params: defaults,
    });
  };

  const handleParamChange = (key: string, value: unknown) => {
    if (!pattern) return;
    setPattern(selectedSectionId, selectedTrackId, {
      generator: pattern.generator,
      params: { ...pattern.params, [key]: value },
    });
  };

  const toggleCopyTarget = (id: string) => {
    setCopyTargets((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id); else next.add(id);
      return next;
    });
  };

  const applyCopy = () => {
    if (!pattern) return;
    for (const secId of copyTargets) {
      setPattern(secId, selectedTrackId, {
        generator: pattern.generator,
        params: { ...pattern.params },
      });
    }
    setCopyOpen(false);
    setCopyTargets(new Set());
  };

  return (
    <div style={containerStyle}>
      <div style={titleStyle}>
        {track.name} / {section.name}
      </div>
      <div style={paramsRow}>
        <Select
          label="Generator"
          value={currentGen || "silence"}
          choices={generators}
          onChange={handleGeneratorChange}
        />
        {pattern && currentGen !== "silence" && (
          <>
            <button
              style={{
                ...smallBtnStyle,
                background: rendering ? "var(--knob-track)" : "var(--accent-teal)",
                cursor: rendering ? "not-allowed" : "pointer",
              }}
              disabled={rendering}
              onClick={() => renderPattern(selectedSectionId, selectedTrackId)}
            >
              {rendering ? "..." : "Preview"}
            </button>
            {otherSections.length > 0 && (
              <div style={{ position: "relative", alignSelf: "flex-end", marginBottom: 2 }}>
                <button
                  style={smallBtnStyle}
                  onClick={() => { setCopyOpen(!copyOpen); setCopyTargets(new Set()); }}
                >
                  Copy to...
                </button>
                {copyOpen && (
                  <div style={dropdownStyle}>
                    {otherSections.map((s) => (
                      <label key={s.id} style={{ display: "flex", alignItems: "center", gap: 6, fontSize: "0.65rem", color: "var(--text-primary)", marginBottom: 4, cursor: "pointer" }}>
                        <input type="checkbox" checked={copyTargets.has(s.id)} onChange={() => toggleCopyTarget(s.id)} />
                        {s.name}
                      </label>
                    ))}
                    <button
                      style={{ ...smallBtnStyle, marginTop: 4, width: "100%" }}
                      disabled={copyTargets.size === 0}
                      onClick={applyCopy}
                    >
                      Apply
                    </button>
                  </div>
                )}
              </div>
            )}
          </>
        )}
        {pattern && track.type === "bass" && currentGen !== "silence" && (
          <Select
            label="Patch"
            value={String(pattern.params.patch_override ?? "(default)")}
            choices={["(default)", "reese", "sub_heavy", "808", "deep_sub"]}
            onChange={(v) => handleParamChange("patch_override", v === "(default)" ? undefined : v)}
          />
        )}
        {pattern && track.type === "pad" && currentGen !== "silence" && (
          <Select
            label="Patch"
            value={String(pattern.params.patch_override ?? "(default)")}
            choices={["(default)", "minimal_pad", "supersaw"]}
            onChange={(v) => handleParamChange("patch_override", v === "(default)" ? undefined : v)}
          />
        )}
        {pattern && currentGen !== "silence" && (
          <div style={{ display: "flex", gap: 8, alignItems: "flex-end", flexWrap: "wrap" }}>
            <label style={{ fontSize: "0.65rem", color: "var(--text-secondary)" }}>
              <span style={{ display: "block", marginBottom: 2 }}>Sample WAV</span>
              <input
                type="text"
                placeholder="Path to .wav"
                value={String(pattern.params.sample_path ?? "")}
                onChange={(e) => handleParamChange("sample_path", e.target.value || undefined)}
                style={{
                  background: "var(--bg-primary)",
                  border: "1px solid var(--border)",
                  borderRadius: 4,
                  color: "var(--text-primary)",
                  padding: "3px 6px",
                  fontSize: "0.65rem",
                  width: 180,
                }}
              />
            </label>
            <Knob
              label="Root Note"
              value={Number(pattern.params.sample_root_note ?? 60)}
              min={0}
              max={127}
              step={1}
              onChange={(v) => handleParamChange("sample_root_note", Math.round(v))}
            />
            {Boolean(pattern.params.sample_path) && (
              <span style={{ fontSize: "0.6rem", color: "var(--text-secondary)", alignSelf: "center", maxWidth: 180 }}>
                Plays sample instead of synthesis. Root = MIDI note of original pitch.
              </span>
            )}
          </div>
        )}
        {paramDefs.map((p) => {
          const val = pattern?.params[p.key] ?? p.default;
          if (p.type === "choice") {
            const isProgression = p.key === "progression" && CHORD_GENERATORS.has(currentGen);
            return (
              <div key={p.key} style={{ display: "flex", alignItems: "flex-end", gap: 4 }}>
                <Select
                  label={p.label}
                  value={String(val)}
                  choices={p.choices || []}
                  onChange={(v) => handleParamChange(p.key, v)}
                />
                {isProgression && (
                  <button
                    style={{ ...smallBtnStyle, padding: "4px 6px", background: "var(--accent-purple)", color: "#fff" }}
                    title="Apply this progression to all chord-aware patterns"
                    onClick={() => applyProgressionToAll(String(val))}
                  >
                    All
                  </button>
                )}
              </div>
            );
          }
          if (p.type === "bool") {
            return (
              <Toggle
                key={p.key}
                label={p.label}
                value={Boolean(val)}
                onChange={(v) => handleParamChange(p.key, v)}
              />
            );
          }
          if (p.type === "int" || p.type === "float") {
            return (
              <Knob
                key={p.key}
                label={p.label}
                value={Number(val)}
                min={p.min ?? 0}
                max={p.max ?? 100}
                step={p.step ?? 1}
                onChange={(v) => handleParamChange(p.key, p.type === "int" ? Math.round(v) : v)}
              />
            );
          }
          return null;
        })}
        {pattern && ["bass", "melody", "pad"].includes(track.type) && (
          <RangeSlider
            label="Filter"
            value={
              Array.isArray(pattern.params.cutoff)
                ? (pattern.params.cutoff as [number, number])
                : [20, 20000]
            }
            min={20}
            max={20000}
            onChange={(v) => handleParamChange("cutoff", v)}
          />
        )}
      </div>
    </div>
  );
}
