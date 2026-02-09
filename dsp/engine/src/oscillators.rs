//! # Oscillators
//!
//! Anti-aliased oscillator generators for real-time audio synthesis.
//!
//! ## Planned oscillators
//!
//! - **Saw** -- Band-limited sawtooth using polyBLEP anti-aliasing.
//! - **Square** -- Band-limited square/pulse wave with variable pulse width.
//! - **Sine** -- Pure sine oscillator (lookup-table based for performance).
//! - **Triangle** -- Band-limited triangle wave derived from integrated square.
//! - **SuperSaw** -- Detuned unison sawtooth stack (Roland JP-8000 style).
//!
//! ## Wavetable oscillator
//!
//! Interpolating wavetable oscillator supporting arbitrary single-cycle waveforms
//! with mip-mapped tables for alias-free playback across the frequency range.
//!
//! ## LFO generator
//!
//! Low-frequency oscillator with tempo sync, free-running, and one-shot modes.
//! Supports smoothing and retriggering for modulation routing.

/// Supported basic waveform shapes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Waveform {
    Sine,
    Saw,
    Square,
    Triangle,
    SuperSaw,
}

/// A band-limited oscillator that produces audio-rate signals.
pub struct Oscillator {
    /// Current phase in the range [0.0, 1.0).
    phase: f64,
    /// Frequency in Hz.
    frequency: f64,
    /// Sample rate in Hz.
    sample_rate: f64,
    /// Active waveform shape.
    waveform: Waveform,
}

/// PolyBLEP anti-aliasing correction for discontinuities.
fn poly_blep(phase: f64, dt: f64) -> f64 {
    if phase < dt {
        let t = phase / dt;
        2.0 * t - t * t - 1.0
    } else if phase > 1.0 - dt {
        let t = (phase - 1.0) / dt;
        t * t + 2.0 * t + 1.0
    } else {
        0.0
    }
}

impl Oscillator {
    /// Create a new oscillator with the given waveform at the specified sample rate.
    pub fn new(waveform: Waveform, sample_rate: f64) -> Self {
        Self {
            phase: 0.0,
            frequency: 440.0,
            sample_rate,
            waveform,
        }
    }

    /// Set the oscillator frequency in Hz.
    pub fn set_frequency(&mut self, freq: f64) {
        self.frequency = freq;
    }

    /// Generate the next sample from this oscillator.
    pub fn next_sample(&mut self) -> f64 {
        let dt = self.frequency / self.sample_rate;
        let sample = match self.waveform {
            Waveform::Sine => {
                (self.phase * 2.0 * std::f64::consts::PI).sin()
            }
            Waveform::Saw => {
                // Naive saw: 2*phase - 1, with polyBLEP correction
                let naive = 2.0 * self.phase - 1.0;
                naive - poly_blep(self.phase, dt)
            }
            Waveform::Square => {
                // Naive square + polyBLEP at both transitions
                let naive = if self.phase < 0.5 { 1.0 } else { -1.0 };
                naive + poly_blep(self.phase, dt) - poly_blep((self.phase + 0.5) % 1.0, dt)
            }
            Waveform::Triangle => {
                let t = self.phase;
                if t < 0.25 {
                    4.0 * t
                } else if t < 0.75 {
                    2.0 - 4.0 * t
                } else {
                    4.0 * t - 4.0
                }
            }
            Waveform::SuperSaw => {
                // Single voice for now (full supersaw needs UnisonOscillator)
                let naive = 2.0 * self.phase - 1.0;
                naive - poly_blep(self.phase, dt)
            }
        };
        // Advance phase
        self.phase += dt;
        self.phase -= self.phase.floor(); // wrap to [0, 1)
        sample
    }

    /// Fill a buffer with generated samples.
    pub fn process_block(&mut self, buffer: &mut [f64]) {
        for sample in buffer.iter_mut() {
            *sample = self.next_sample();
        }
    }
}

/// A wavetable oscillator supporting arbitrary single-cycle waveforms.
pub struct WavetableOscillator {
    /// The wavetable data (mip-mapped for alias-free playback).
    _table: Vec<Vec<f32>>,
    /// Current phase in the range [0.0, 1.0).
    phase: f64,
    /// Frequency in Hz.
    frequency: f64,
    /// Sample rate in Hz.
    sample_rate: f64,
}

impl WavetableOscillator {
    /// Create a wavetable oscillator from a single-cycle waveform.
    pub fn from_waveform(table: &[f32], sample_rate: f64) -> Self {
        Self {
            _table: vec![table.to_vec()],
            phase: 0.0,
            frequency: 440.0,
            sample_rate,
        }
    }

    /// Generate the next sample with linear interpolation between table entries.
    pub fn next_sample(&mut self) -> f32 {
        if self._table.is_empty() || self._table[0].is_empty() {
            return 0.0;
        }
        let table = &self._table[0]; // Use first mip level
        let table_len = table.len() as f64;
        let index = self.phase * table_len;
        let i0 = index.floor() as usize % table.len();
        let i1 = (i0 + 1) % table.len();
        let frac = index - index.floor();
        // Linear interpolation
        let sample = table[i0] as f64 * (1.0 - frac) + table[i1] as f64 * frac;
        // Advance phase
        let dt = self.frequency / self.sample_rate;
        self.phase += dt;
        self.phase -= self.phase.floor();
        sample as f32
    }
}

/// Low-frequency oscillator for modulation.
pub struct Lfo {
    /// Underlying oscillator running at sub-audio rates.
    oscillator: Oscillator,
    /// Whether the LFO is synced to a tempo.
    _tempo_sync: bool,
}

impl Lfo {
    /// Create a free-running LFO at the given rate in Hz.
    pub fn new(rate_hz: f64, sample_rate: f64) -> Self {
        let mut oscillator = Oscillator::new(Waveform::Sine, sample_rate);
        oscillator.set_frequency(rate_hz);
        Self {
            oscillator,
            _tempo_sync: false,
        }
    }

    /// Get the next modulation value in the range [-1.0, 1.0].
    pub fn next_value(&mut self) -> f64 {
        self.oscillator.next_sample()
    }
}
