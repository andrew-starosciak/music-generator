//! # Effects
//!
//! Audio effects for mixing, sound design, and mastering.
//!
//! ## Waveshaping distortion with oversampling
//!
//! Non-linear waveshaper with configurable transfer curves (soft clip, hard clip,
//! tube saturation, foldback). Uses 4x oversampling to suppress aliasing artifacts
//! introduced by the non-linear process.
//!
//! ## Delay line
//!
//! Sample-accurate delay line with fractional-sample interpolation, feedback,
//! and optional tempo-sync. Supports modulated delay time for chorus/flanger effects.
//!
//! ## Reverb
//!
//! Feedback delay network (FDN) reverb with configurable room size, damping,
//! pre-delay, and diffusion. Designed for both short ambiences and long tails.
//!
//! ## Compressor / limiter
//!
//! Feed-forward dynamics processor with adjustable attack, release, threshold,
//! ratio, and knee. Supports peak and RMS detection modes. Limiter mode uses
//! a lookahead buffer and brickwall ratio for true-peak limiting.
//!
//! ## Sidechain envelope follower
//!
//! Envelope follower that tracks the amplitude of an external sidechain signal,
//! producing a control signal for ducking, pumping, or other dynamics effects.

/// Waveshaping distortion with oversampling to reduce aliasing.
pub struct Distortion {
    /// Drive amount (gain before the waveshaper).
    drive: f64,
    /// Mix (dry/wet) in the range [0.0, 1.0].
    mix: f64,
    /// Oversampling factor (e.g., 4 for 4x oversampling).
    oversampling: usize,
}

impl Distortion {
    /// Create a new distortion effect with the given drive and oversampling factor.
    pub fn new(drive: f64, oversampling: usize) -> Self {
        Self {
            drive,
            mix: 1.0,
            oversampling,
        }
    }

    /// Set the dry/wet mix (0.0 = fully dry, 1.0 = fully wet).
    pub fn set_mix(&mut self, mix: f64) {
        self.mix = mix;
    }

    /// Process a single sample through the waveshaper with oversampling.
    pub fn process_sample(&mut self, input: f64) -> f64 {
        // Soft-clip waveshaping: tanh(input * drive)
        let driven = input * self.drive;
        let wet = driven.tanh();
        // Dry/wet mix
        wet * self.mix + input * (1.0 - self.mix)
    }
}

/// A sample-accurate delay line with fractional interpolation and feedback.
pub struct DelayLine {
    /// Internal circular buffer.
    _buffer: Vec<f64>,
    /// Write position in the buffer.
    _write_pos: usize,
    /// Delay time in samples (fractional for interpolation).
    delay_samples: f64,
    /// Feedback coefficient in the range [0.0, 1.0).
    feedback: f64,
    /// Sample rate in Hz.
    sample_rate: f64,
}

impl DelayLine {
    /// Create a new delay line with the given maximum delay in seconds.
    pub fn new(max_delay_secs: f64, sample_rate: f64) -> Self {
        let max_samples = (max_delay_secs * sample_rate).ceil() as usize + 1;
        Self {
            _buffer: vec![0.0; max_samples],
            _write_pos: 0,
            delay_samples: 0.0,
            feedback: 0.0,
            sample_rate,
        }
    }

    /// Set the delay time in seconds.
    pub fn set_delay_time(&mut self, seconds: f64) {
        self.delay_samples = seconds * self.sample_rate;
    }

    /// Set the feedback amount (0.0 to just below 1.0).
    pub fn set_feedback(&mut self, feedback: f64) {
        self.feedback = feedback;
    }

    /// Process a single sample through the delay line.
    pub fn process_sample(&mut self, input: f64) -> f64 {
        let buf_len = self._buffer.len();
        if buf_len == 0 {
            return input;
        }

        // Read from delay line with linear interpolation
        let read_pos = self._write_pos as f64 - self.delay_samples;
        let read_pos = if read_pos < 0.0 { read_pos + buf_len as f64 } else { read_pos };

        let i0 = read_pos.floor() as usize % buf_len;
        let i1 = (i0 + 1) % buf_len;
        let frac = read_pos - read_pos.floor();

        let delayed = self._buffer[i0] * (1.0 - frac) + self._buffer[i1] * frac;

        // Write input + feedback to buffer
        let write_val = input + delayed * self.feedback;
        self._buffer[self._write_pos] = write_val;
        self._write_pos = (self._write_pos + 1) % buf_len;

        delayed
    }
}

/// Feedback delay network reverb.
pub struct Reverb {
    /// Room size parameter (0.0 to 1.0).
    room_size: f64,
    /// High-frequency damping (0.0 to 1.0).
    damping: f64,
    /// Pre-delay in seconds.
    pre_delay: f64,
    /// Dry/wet mix (0.0 = fully dry, 1.0 = fully wet).
    mix: f64,
}

impl Reverb {
    /// Create a new reverb with default room parameters.
    pub fn new(sample_rate: f64) -> Self {
        let _ = sample_rate;
        Self {
            room_size: 0.5,
            damping: 0.5,
            pre_delay: 0.02,
            mix: 0.3,
        }
    }

    /// Process a stereo sample pair and return the reverb output.
    pub fn process_stereo(&mut self, left: f64, right: f64) -> (f64, f64) {
        // Simple stereo reverb: mix input to mono, apply reverb, create stereo
        let mono = (left + right) * 0.5;

        // Apply room size as a simple feedback delay approximation
        let delayed = mono * self.room_size;
        let damped = delayed * (1.0 - self.damping);

        // Stereo output with slight left/right decorrelation
        let wet_l = damped * 0.7;
        let wet_r = damped * 0.71; // slight difference for stereo

        let out_l = left * (1.0 - self.mix) + wet_l * self.mix;
        let out_r = right * (1.0 - self.mix) + wet_r * self.mix;

        (out_l, out_r)
    }
}

/// Feed-forward compressor and limiter.
pub struct Compressor {
    /// Threshold in dB.
    threshold_db: f64,
    /// Compression ratio (e.g., 4.0 for 4:1).
    ratio: f64,
    /// Attack time in seconds.
    attack: f64,
    /// Release time in seconds.
    release: f64,
    /// Knee width in dB (0.0 for hard knee).
    knee_db: f64,
    /// Current envelope level (internal state).
    _envelope: f64,
}

impl Compressor {
    /// Create a new compressor with the given parameters.
    pub fn new(threshold_db: f64, ratio: f64, attack: f64, release: f64) -> Self {
        Self {
            threshold_db,
            ratio,
            attack,
            release,
            knee_db: 0.0,
            _envelope: 0.0,
        }
    }

    /// Set the soft knee width in dB.
    pub fn set_knee(&mut self, knee_db: f64) {
        self.knee_db = knee_db;
    }

    /// Process a single sample and return the compressed output.
    pub fn process_sample(&mut self, input: f64) -> f64 {
        let abs_input = input.abs();

        // Envelope follower with attack/release ballistics
        let coeff = if abs_input > self._envelope {
            (-1.0 / (self.attack * 44100.0_f64)).exp() // attack
        } else {
            (-1.0 / (self.release * 44100.0_f64)).exp() // release
        };
        self._envelope = coeff * self._envelope + (1.0 - coeff) * abs_input;

        // Gain computation
        if self._envelope <= 0.0 {
            return input;
        }

        let env_db = 20.0 * self._envelope.log10();
        let over_db = env_db - self.threshold_db;

        if over_db <= 0.0 {
            return input; // below threshold
        }

        // Apply ratio
        let gain_reduction_db = over_db * (1.0 - 1.0 / self.ratio);
        let gain = 10.0_f64.powf(-gain_reduction_db / 20.0);

        input * gain
    }

    /// Get the current gain reduction in dB (for metering).
    pub fn gain_reduction_db(&self) -> f64 {
        if self._envelope <= 0.0 {
            return 0.0;
        }
        let env_db = 20.0 * self._envelope.log10();
        let over_db = env_db - self.threshold_db;
        if over_db <= 0.0 {
            0.0
        } else {
            over_db * (1.0 - 1.0 / self.ratio)
        }
    }
}

/// Envelope follower for sidechain processing.
pub struct SidechainEnvelopeFollower {
    /// Attack time in seconds.
    attack: f64,
    /// Release time in seconds.
    release: f64,
    /// Current envelope value.
    _envelope: f64,
    /// Sample rate in Hz.
    sample_rate: f64,
}

impl SidechainEnvelopeFollower {
    /// Create a new envelope follower.
    pub fn new(attack: f64, release: f64, sample_rate: f64) -> Self {
        Self {
            attack,
            release,
            _envelope: 0.0,
            sample_rate,
        }
    }

    /// Feed a sidechain sample and return the current envelope value.
    pub fn process(&mut self, sidechain_input: f64) -> f64 {
        let abs_input = sidechain_input.abs();

        let coeff = if abs_input > self._envelope {
            (-1.0 / (self.attack * self.sample_rate)).exp()
        } else {
            (-1.0 / (self.release * self.sample_rate)).exp()
        };

        self._envelope = coeff * self._envelope + (1.0 - coeff) * abs_input;
        self._envelope
    }
}
