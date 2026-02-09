"""Parameter definitions for the dashboard."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ParamDef:
    path: str
    type: str  # "float", "int", "bool", "choice"
    default: Any
    label: str
    min: float | None = None
    max: float | None = None
    step: float | None = None
    choices: list[str] | None = None
    unit: str = ""

    def validate(self, value: Any) -> Any:
        if self.type == "bool":
            return bool(value)
        if self.type == "choice":
            if value not in self.choices:
                raise ValueError(f"{self.path}: {value!r} not in {self.choices}")
            return value
        if self.type == "int":
            value = int(value)
        else:
            value = float(value)
        if self.min is not None and value < self.min:
            value = self.min
        if self.max is not None and value > self.max:
            value = self.max
        return value

    def to_dict(self) -> dict:
        d: dict[str, Any] = {
            "path": self.path,
            "type": self.type,
            "default": self.default,
            "label": self.label,
        }
        if self.min is not None:
            d["min"] = self.min
        if self.max is not None:
            d["max"] = self.max
        if self.step is not None:
            d["step"] = self.step
        if self.choices is not None:
            d["choices"] = self.choices
        if self.unit:
            d["unit"] = self.unit
        return d


PARAMS: list[ParamDef] = [
    # Engine
    ParamDef("engine.bpm", "float", 140.0, "BPM", min=60, max=200, step=1, unit="bpm"),

    # Osc1
    ParamDef("synth.osc1.waveform", "choice", "saw", "Waveform",
             choices=["sine", "saw", "square", "triangle", "supersaw", "fm"]),
    ParamDef("synth.osc1.freq", "float", 60, "Frequency", min=20, max=127, step=1, unit="midi"),
    ParamDef("synth.osc1.detune", "float", 0.0, "Detune", min=-100, max=100, step=1, unit="cents"),
    ParamDef("synth.osc1.voices", "int", 7, "Voices", min=1, max=16, step=1),
    ParamDef("synth.osc1.supersaw_detune", "float", 0.3, "Supersaw Detune", min=0.01, max=2.0, step=0.01, unit="st"),

    # Osc2
    ParamDef("synth.osc2.enabled", "bool", False, "Osc 2 Enable"),
    ParamDef("synth.osc2.waveform", "choice", "sine", "Waveform",
             choices=["sine", "saw", "square", "triangle"]),
    ParamDef("synth.osc2.freq_ratio", "float", 1.0, "Freq Ratio", min=0.25, max=8.0, step=0.01),
    ParamDef("synth.osc2.detune", "float", 0.0, "Detune", min=-100, max=100, step=1, unit="cents"),
    ParamDef("synth.osc2.mix", "float", 0.5, "Mix", min=0.0, max=1.0, step=0.01),

    # Envelope
    ParamDef("synth.envelope.attack", "float", 0.01, "Attack", min=0.001, max=2.0, step=0.001, unit="s"),
    ParamDef("synth.envelope.decay", "float", 0.1, "Decay", min=0.001, max=2.0, step=0.001, unit="s"),
    ParamDef("synth.envelope.sustain", "float", 0.7, "Sustain", min=0.0, max=1.0, step=0.01),
    ParamDef("synth.envelope.release", "float", 0.2, "Release", min=0.001, max=5.0, step=0.001, unit="s"),

    # Filter
    ParamDef("synth.filter.enabled", "bool", False, "Filter Enable"),
    ParamDef("synth.filter.type", "choice", "moog", "Filter Type",
             choices=["moog", "lp", "hp", "bp", "notch"]),
    ParamDef("synth.filter.cutoff", "float", 4000.0, "Cutoff", min=20, max=20000, step=1, unit="Hz"),
    ParamDef("synth.filter.resonance", "float", 0.3, "Resonance", min=0.0, max=1.0, step=0.01),

    # Patch type
    ParamDef("synth.patch.type", "choice", "manual", "Patch",
             choices=["manual", "dark_lead", "dark_pad", "pluck", "reese", "growl", "wobble", "808"]),

    # Preview
    ParamDef("preview.note_midi", "int", 36, "Note", min=12, max=96, step=1, unit="midi"),
    ParamDef("preview.duration_sec", "float", 1.0, "Duration", min=0.1, max=5.0, step=0.1, unit="s"),
    ParamDef("preview.velocity", "float", 0.8, "Velocity", min=0.0, max=1.0, step=0.01),
]


class ParamRegistry:
    def __init__(self) -> None:
        self._defs: dict[str, ParamDef] = {p.path: p for p in PARAMS}

    def get_def(self, path: str) -> ParamDef | None:
        return self._defs.get(path)

    def validate(self, path: str, value: Any) -> Any:
        pdef = self._defs.get(path)
        if pdef is None:
            raise KeyError(f"Unknown param: {path}")
        return pdef.validate(value)

    def defaults(self) -> dict[str, Any]:
        return {p.path: p.default for p in PARAMS}

    def all_defs(self) -> list[dict]:
        return [p.to_dict() for p in PARAMS]
