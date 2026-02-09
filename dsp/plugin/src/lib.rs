//! # dsp-plugin
//!
//! VST3/CLAP plugin scaffold built on [nih-plug](https://github.com/robbert-vdh/nih-plug).
//!
//! This crate wraps the [`dsp_engine`] library into a plugin that can be loaded
//! by any DAW supporting the VST3 or CLAP plugin formats.
//!
//! ## Architecture
//!
//! - **Parameters** -- Exposed via nih-plug's declarative parameter system.
//!   Each parameter maps to a control in the DSP engine (oscillator pitch,
//!   filter cutoff, effect mix, etc.).
//!
//! - **Audio processing** -- The `process()` callback delegates sample-by-sample
//!   or block-based processing to the engine's oscillator, filter, and effects
//!   chains.
//!
//! - **GUI** (future) -- An optional editor UI can be attached using nih-plug's
//!   GUI integration (e.g., via `nih_plug_vizia` or `nih_plug_egui`).
//!
//! ## Building
//!
//! ```sh
//! cargo xtask bundle dsp-plugin --release
//! ```
//!
//! This produces a `.vst3` and/or `.clap` bundle depending on the target platform.

use dsp_engine::{Oscillator, Waveform, LadderFilter};

/// The main plugin struct holding DSP state and parameters.
pub struct DspPlugin {
    /// Primary oscillator.
    _oscillator: Oscillator,
    /// Lowpass filter applied after the oscillator.
    _filter: LadderFilter,
    /// Sample rate provided by the host.
    _sample_rate: f64,
}

impl DspPlugin {
    /// Create a new plugin instance with default parameters.
    pub fn new(sample_rate: f64) -> Self {
        Self {
            _oscillator: Oscillator::new(Waveform::Saw, sample_rate),
            _filter: LadderFilter::new(1000.0, 0.5, sample_rate),
            _sample_rate: sample_rate,
        }
    }
}

// TODO: Implement nih_plug::Plugin trait for DspPlugin.
//
// impl Plugin for DspPlugin {
//     const NAME: &'static str = "DSP Plugin";
//     const VENDOR: &'static str = "...";
//     const URL: &'static str = "...";
//     const EMAIL: &'static str = "...";
//     const VERSION: &'static str = env!("CARGO_PKG_VERSION");
//
//     fn params(&self) -> Arc<dyn Params> { todo!() }
//     fn initialize(&mut self, ...) -> bool { todo!() }
//     fn process(&mut self, buffer: &mut Buffer, ...) -> ProcessStatus { todo!() }
// }
//
// nih_export_clap!(DspPlugin);
// nih_export_vst3!(DspPlugin);
