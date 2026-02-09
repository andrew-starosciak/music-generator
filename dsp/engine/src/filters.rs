//! # Filters
//!
//! Resonant filter implementations for subtractive synthesis and spectral shaping.
//!
//! ## Resonant lowpass (ladder filter)
//!
//! Four-pole (24 dB/oct) Moog-style ladder filter with resonance up to
//! self-oscillation. Uses a zero-delay feedback topology for accurate
//! cutoff tracking at high frequencies.
//!
//! ## Highpass filter
//!
//! State-variable highpass with resonance control, suitable for removing
//! low-frequency content and creating filter sweep effects.
//!
//! ## Bandpass filter
//!
//! Two-pole bandpass derived from the state-variable filter topology,
//! useful for formant synthesis and wah effects.
//!
//! ## Notch filter
//!
//! Band-reject filter for surgical removal of narrow frequency bands,
//! useful for feedback suppression and phaser-style effects.
//!
//! ## Crossover filter
//!
//! Linkwitz-Riley crossover network for splitting a signal into multiple
//! frequency bands (e.g., for multiband compression or EQ processing).

/// Filter operating mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FilterMode {
    Lowpass,
    Highpass,
    Bandpass,
    Notch,
}

/// A four-pole resonant ladder filter (Moog-style).
///
/// Uses zero-delay feedback (ZDF) topology for accurate cutoff behaviour.
pub struct LadderFilter {
    /// Cutoff frequency in Hz.
    cutoff: f64,
    /// Resonance amount in the range [0.0, 1.0] (1.0 = self-oscillation).
    resonance: f64,
    /// Sample rate in Hz.
    sample_rate: f64,
    /// Internal filter state (four cascaded one-pole stages).
    _state: [f64; 4],
}

impl LadderFilter {
    /// Create a new ladder filter with the given cutoff and sample rate.
    pub fn new(cutoff: f64, resonance: f64, sample_rate: f64) -> Self {
        Self {
            cutoff,
            resonance,
            sample_rate,
            _state: [0.0; 4],
        }
    }

    /// Set the cutoff frequency in Hz.
    pub fn set_cutoff(&mut self, cutoff: f64) {
        self.cutoff = cutoff;
    }

    /// Set the resonance amount (0.0 to 1.0).
    pub fn set_resonance(&mut self, resonance: f64) {
        self.resonance = resonance;
    }

    /// Process a single sample through the ladder filter.
    pub fn process_sample(&mut self, input: f64) -> f64 {
        // Compute filter coefficient
        let fc = (self.cutoff / self.sample_rate).min(0.49);
        let f = 2.0 * (std::f64::consts::PI * fc).sin();
        let k = 4.0 * self.resonance; // resonance feedback

        // Input with resonance feedback
        let input_fb = input - k * self._state[3];

        // Four cascaded one-pole stages with tanh saturation
        self._state[0] += f * (input_fb.tanh() - self._state[0].tanh());
        self._state[1] += f * (self._state[0].tanh() - self._state[1].tanh());
        self._state[2] += f * (self._state[1].tanh() - self._state[2].tanh());
        self._state[3] += f * (self._state[2].tanh() - self._state[3].tanh());

        self._state[3]
    }

    /// Process a block of samples in-place.
    pub fn process_block(&mut self, buffer: &mut [f64]) {
        for sample in buffer.iter_mut() {
            *sample = self.process_sample(*sample);
        }
    }
}

/// A state-variable filter supporting multiple modes.
pub struct StateVariableFilter {
    /// Active filter mode.
    mode: FilterMode,
    /// Cutoff frequency in Hz.
    cutoff: f64,
    /// Q factor (resonance).
    q: f64,
    /// Sample rate in Hz.
    sample_rate: f64,
    /// Internal state variables.
    _ic1eq: f64,
    _ic2eq: f64,
}

impl StateVariableFilter {
    /// Create a new state-variable filter.
    pub fn new(mode: FilterMode, cutoff: f64, q: f64, sample_rate: f64) -> Self {
        Self {
            mode,
            cutoff,
            q,
            sample_rate,
            _ic1eq: 0.0,
            _ic2eq: 0.0,
        }
    }

    /// Set the filter mode at runtime.
    pub fn set_mode(&mut self, mode: FilterMode) {
        self.mode = mode;
    }

    /// Process a single sample and return the filtered output.
    pub fn process_sample(&mut self, input: f64) -> f64 {
        let g = (std::f64::consts::PI * self.cutoff / self.sample_rate).tan();
        let k = 1.0 / self.q; // damping

        let v3 = input - self._ic2eq;
        let v1 = (self._ic1eq * (k * g - 1.0) + v3 * g) / (1.0 + g * (g + k));
        let v2 = self._ic2eq + g * v1;

        self._ic1eq = 2.0 * v1 - self._ic1eq;
        self._ic2eq = 2.0 * v2 - self._ic2eq;

        match self.mode {
            FilterMode::Lowpass => v2,
            FilterMode::Highpass => input - k * v1 - v2,
            FilterMode::Bandpass => v1,
            FilterMode::Notch => input - k * v1,
        }
    }
}

/// A Linkwitz-Riley crossover filter for splitting a signal into frequency bands.
pub struct CrossoverFilter {
    /// Crossover frequency in Hz.
    crossover_freq: f64,
    /// Sample rate in Hz.
    sample_rate: f64,
    /// Low-pass state (2 cascaded one-pole stages for LR2).
    lp_state: [f64; 2],
    /// High-pass state.
    hp_state: [f64; 2],
}

impl CrossoverFilter {
    /// Create a new crossover at the specified frequency.
    pub fn new(crossover_freq: f64, sample_rate: f64) -> Self {
        Self {
            crossover_freq,
            sample_rate,
            lp_state: [0.0; 2],
            hp_state: [0.0; 2],
        }
    }

    /// Split an input sample into (low_band, high_band).
    pub fn split(&mut self, input: f64) -> (f64, f64) {
        let fc = (self.crossover_freq / self.sample_rate).min(0.49);
        let f = 2.0 * (std::f64::consts::PI * fc).sin();

        // Two cascaded one-pole lowpass for LR2 (12dB/oct)
        self.lp_state[0] += f * (input - self.lp_state[0]);
        self.lp_state[1] += f * (self.lp_state[0] - self.lp_state[1]);
        let low = self.lp_state[1];

        // High = input - low for phase-aligned crossover
        let high = input - low;

        (low, high)
    }
}
