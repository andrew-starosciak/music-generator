//! # dsp-engine
//!
//! Core DSP processing library providing oscillators, filters, and audio effects
//! for real-time music synthesis and sound design.
//!
//! ## Modules
//!
//! - [`oscillators`] -- Anti-aliased oscillator generators and wavetable synthesis.
//! - [`filters`] -- Resonant filters, crossover networks, and frequency-domain processing.
//! - [`effects`] -- Time-based and dynamics effects (distortion, delay, reverb, compression).

pub mod oscillators;
pub mod filters;
pub mod effects;

// Re-export key types for convenient access from dependent crates.
pub use oscillators::{Oscillator, Waveform, Lfo};
pub use filters::{LadderFilter, FilterMode};
pub use effects::{Distortion, DelayLine, Reverb, Compressor};
