//! # Engine — LIF + Izhikevich `SpikingNetwork`
//!
//! Topology-neutral simulation core. One network owns:
//!
//! - a **LIF** bank (`neurons`) driven by multi-channel stimuli and STDP,
//! - an **Izhikevich** bank (`iz_neurons`) driven from mean LIF membrane potential
//!   + dopamine (not a second full STDP pipeline),
//! - a [`NeuroModulators`] snapshot updated each step.
//!
//! Construction is blank weights / no domain topology:
//! [`SpikingNetwork::new`] (16 / 5 / 16) or [`SpikingNetwork::with_dimensions`].
//!
//! For classical Hebbian STDP on a small Izhikevich network, see
//! [`crate::hebbian`] — that path is separate from this engine.
//!
//! Plasticity: live reward-modulated updates run inside `step` via `apply_stdp`.
//! Every step decays and accumulates one [`crate::EligibilityTrace`] per synapse;
//! dopamine gates only the trace → weight conversion, so a coincidence recorded
//! while reward was absent can still be paid out later (see [`crate::rm_stdp`]
//! and [`RmStdpConfig`]).
//!
//! The only live stochastic work in `step` is Bernoulli encoding of
//! `input_spike_times`. [`SpikingNetwork::step`] uses the thread-local RNG;
//! [`SpikingNetwork::step_with_rng`] takes a caller-owned `&mut impl rand::Rng`
//! so one stream can drive a multi-step run. The generator is not stored on
//! the network and is not serialized. Held-out evaluation uses
//! [`SpikingNetwork::step_frozen`] or [`SpikingNetwork::step_frozen_with_rng`]:
//! both execute this same runtime pipeline while preserving
//! plasticity-controlled state. This is not equivalent to zero dopamine, which
//! still lets eligibility traces and other adaptive state evolve.

use core::fmt;

use rand::{Rng, RngExt};
use serde::{Deserialize, Serialize};

use super::izhikevich::IzhikevichNeuron;
use super::lif::LifNeuron;
use super::modulators::NeuroModulators;
use super::rm_stdp::*;

/// L1 synaptic weight budget per neuron (total weight sum target).
const WEIGHT_BUDGET: f32 = 2.0;
const PRED_ALPHA: f32 = 0.1;
const PRED_ERR_WEIGHT: f32 = 0.5;
fn default_inhibition_strength() -> f32 {
    0.05
}

fn effective_inhibition_strength(strength: f32) -> f32 {
    if strength.is_finite() && strength >= 0.0 {
        strength
    } else {
        default_inhibition_strength()
    }
}

fn serialize_inhibition_strength<S: serde::Serializer>(
    strength: &f32,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    serializer.serialize_f32(effective_inhibition_strength(*strength))
}

/// Classification of a non-finite `f32` rejected by [`SpikingNetwork::step`].
///
/// The error reports the class, not the payload: every NaN (any sign / quiet
/// bit) is [`Self::Nan`], and the infinities are distinguished by sign. Finite
/// values, including signed zero and [`f32::MAX`] / [`f32::MIN`], are not
/// represented here.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NonFiniteClass {
    /// IEEE-754 NaN (any payload or sign).
    Nan,
    /// Positive infinity.
    PosInfinity,
    /// Negative infinity.
    NegInfinity,
}

impl NonFiniteClass {
    /// Classify `x` as NaN, `+∞`, or `−∞`.
    ///
    /// Returns `None` when `x` is finite.
    pub const fn classify(x: f32) -> Option<Self> {
        if x.is_nan() {
            Some(Self::Nan)
        } else if x.is_infinite() {
            if x.is_sign_positive() {
                Some(Self::PosInfinity)
            } else {
                Some(Self::NegInfinity)
            }
        } else {
            None
        }
    }
}

impl fmt::Display for NonFiniteClass {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Nan => f.write_str("NaN"),
            Self::PosInfinity => f.write_str("+inf"),
            Self::NegInfinity => f.write_str("-inf"),
        }
    }
}

/// Named neuromodulator field rejected by [`SpikingNetwork::step`].
///
/// Variant order matches [`NeuroModulators`] field order and the preflight
/// scan: dopamine, serotonin, acetylcholine, norepinephrine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModulatorField {
    /// [`NeuroModulators::dopamine`].
    Dopamine,
    /// [`NeuroModulators::serotonin`].
    Serotonin,
    /// [`NeuroModulators::acetylcholine`].
    Acetylcholine,
    /// [`NeuroModulators::norepinephrine`].
    Norepinephrine,
}

impl fmt::Display for ModulatorField {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Dopamine => f.write_str("dopamine"),
            Self::Serotonin => f.write_str("serotonin"),
            Self::Acetylcholine => f.write_str("acetylcholine"),
            Self::Norepinephrine => f.write_str("norepinephrine"),
        }
    }
}

/// Per-channel state vector whose length disagreed with
/// [`SpikingNetwork::num_channels`] in [`StepError::CheckpointShapeMismatch`].
///
/// These are the two serde-visible vectors the step pipeline indexes directly
/// by channel (`predictive_state` in `update_predictive_drive`,
/// `input_spike_times` in `encode_input_spikes`). The scan reports them in that
/// order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChannelVector {
    /// [`SpikingNetwork::predictive_state`].
    PredictiveState,
    /// [`SpikingNetwork::input_spike_times`].
    InputSpikeTimes,
}

impl fmt::Display for ChannelVector {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::PredictiveState => f.write_str("predictive_state"),
            Self::InputSpikeTimes => f.write_str("input_spike_times"),
        }
    }
}

/// Errors from [`SpikingNetwork::step`].
///
/// Every variant is returned **before** the network is mutated: a failed step
/// is atomic. Adding a variant is a source-level break for exhaustive `match`es:
/// handle [`Self::NonFiniteStimulus`], [`Self::NonFiniteModulator`],
/// [`Self::StepCounterExhausted`], [`Self::CheckpointShapeMismatch`], and
/// [`Self::NonFinitePredictiveState`], or use
/// a `_` wildcard.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StepError {
    /// Input length differed from the channel count (or LIF count for direct currents).
    ///
    /// This is specific to the caller-supplied input slice. A deserialized
    /// per-channel state vector whose length disagrees with `num_channels` is
    /// reported by [`Self::CheckpointShapeMismatch`] instead.
    InputLenMismatch { expected: usize, got: usize },
    /// A stimulus sample was NaN or infinite.
    NonFiniteStimulus { index: usize, class: NonFiniteClass },
    /// A neuromodulator field was NaN or infinite.
    NonFiniteModulator {
        field: ModulatorField,
        class: NonFiniteClass,
    },
    /// The first stored predictive value that is NaN or infinite.
    ///
    /// Checked on every step, including after public-field edits. This does not
    /// validate other stored neuron values or establish checkpoint integrity.
    NonFinitePredictiveState { index: usize, class: NonFiniteClass },
    /// `global_step` has reached `i64::MAX` or is negative.
    StepCounterExhausted { global_step: i64 },
    /// A stored per-channel state vector's length did not match
    /// [`SpikingNetwork::num_channels`].
    ///
    /// A malformed self-describing checkpoint (or a hand-edited public field)
    /// can leave [`SpikingNetwork::predictive_state`] or
    /// [`SpikingNetwork::input_spike_times`] shorter or longer than
    /// `num_channels`. Those vectors are indexed by channel during the step, so
    /// the mismatch is caught up front and returned before any mutation or RNG
    /// draw rather than panicking (short vector) or silently ignoring trailing
    /// entries (long vector) mid-step. `field` names the offending vector,
    /// `expected` is `num_channels`, and `got` is the vector's actual length.
    CheckpointShapeMismatch {
        field: ChannelVector,
        expected: usize,
        got: usize,
    },
}

impl fmt::Display for StepError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InputLenMismatch { expected, got } => {
                write!(f, "expected {expected} input values, got {got}")
            }
            Self::NonFiniteStimulus { index, class } => {
                write!(f, "non-finite stimulus at index {index}: {class}")
            }
            Self::NonFiniteModulator { field, class } => {
                write!(f, "non-finite modulator {field}: {class}")
            }
            Self::NonFinitePredictiveState { index, class } => {
                write!(f, "non-finite stored predictive_state[{index}]: {class}")
            }
            Self::StepCounterExhausted { global_step } => {
                write!(f, "step counter cannot advance from {global_step}")
            }
            Self::CheckpointShapeMismatch {
                field,
                expected,
                got,
            } => {
                write!(f, "{field} has {got} entries, expected {expected}")
            }
        }
    }
}

impl core::error::Error for StepError {}

/// Validate stored predictive values before mutation; return the first invalid
/// channel without allocating. Shape validation must run first.
fn validate_predictive_state(values: &[f32]) -> Result<(), StepError> {
    for (index, &value) in values.iter().enumerate() {
        if let Some(class) = NonFiniteClass::classify(value) {
            return Err(StepError::NonFinitePredictiveState { index, class });
        }
    }
    Ok(())
}

/// Length, then every stimulus, then each modulator field. Returns on the first
/// problem; never allocates. Callers must invoke this before any mutation or
/// RNG draw so a rejected step is a no-op.
fn validate_step_inputs(
    stimuli: &[f32],
    num_channels: usize,
    modulators: &NeuroModulators,
) -> Result<(), StepError> {
    if stimuli.len() != num_channels {
        return Err(StepError::InputLenMismatch {
            expected: num_channels,
            got: stimuli.len(),
        });
    }

    for (index, &value) in stimuli.iter().enumerate() {
        if let Some(class) = NonFiniteClass::classify(value) {
            return Err(StepError::NonFiniteStimulus { index, class });
        }
    }

    for (field, value) in [
        (ModulatorField::Dopamine, modulators.dopamine),
        (ModulatorField::Serotonin, modulators.serotonin),
        (ModulatorField::Acetylcholine, modulators.acetylcholine),
        (ModulatorField::Norepinephrine, modulators.norepinephrine),
    ] {
        if let Some(class) = NonFiniteClass::classify(value) {
            return Err(StepError::NonFiniteModulator { field, class });
        }
    }

    Ok(())
}

/// Confirm each per-channel state vector the step indexes by channel has exactly
/// `num_channels` entries. `predictive_state` is checked first, then
/// `input_spike_times`, matching the order they are touched in the pipeline.
///
/// A deserialized checkpoint or a hand-written public field can leave either
/// vector too short (a channel index would panic) or too long (trailing entries
/// would be silently ignored). Both are rejected. This runs after the stimulus
/// and modulator checks and before any mutation or RNG draw, so a shape
/// mismatch is a no-op. It is two `O(1)` length comparisons and allocates
/// nothing. It deliberately does not inspect neuron `weights` / `eligibility`
/// widths, which the runtime tolerates by design (see `apply_stdp`).
fn validate_step_shape(
    num_channels: usize,
    predictive_state: &[f32],
    input_spike_times: &[i64],
) -> Result<(), StepError> {
    if predictive_state.len() != num_channels {
        return Err(StepError::CheckpointShapeMismatch {
            field: ChannelVector::PredictiveState,
            expected: num_channels,
            got: predictive_state.len(),
        });
    }

    if input_spike_times.len() != num_channels {
        return Err(StepError::CheckpointShapeMismatch {
            field: ChannelVector::InputSpikeTimes,
            expected: num_channels,
            got: input_spike_times.len(),
        });
    }

    Ok(())
}

/// How signed channel values contribute to LIF membrane current.
///
/// Predictive state and Bernoulli input spikes use the clamped magnitude in
/// both modes. See [`SpikingNetwork::step`] for the drive and floor semantics.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum StimulusMode {
    /// Treat positive and negative channel values of the same magnitude alike.
    #[default]
    Magnitude,
    /// Use negative channel values for inhibitory LIF drive.
    Signed,
}

impl StimulusMode {
    fn effective_weight(self, weight: f32) -> f32 {
        match self {
            Self::Magnitude => weight,
            Self::Signed => weight.abs(),
        }
    }

    fn check_lif_fire(self, neuron: &mut LifNeuron) -> bool {
        let fired = neuron.check_fire().is_some();
        // Check the un-floored membrane: flooring an inhibitory tick must
        // not manufacture threshold equality for a pinned zero threshold.
        if self == Self::Signed && neuron.membrane_potential < 0.0 {
            neuron.membrane_potential = 0.0;
        }
        fired
    }
}

/// Topology-neutral network: LIF bank + Izhikevich bank + neuromodulators.
///
/// Only these two neuron types are wired here. Other models in the crate are
/// standalone (see crate root docs).
#[derive(Serialize, Deserialize)]
pub struct SpikingNetwork {
    /// Bank 1: LIF neurons.
    pub neurons: Vec<LifNeuron>,
    /// Bank 2: Izhikevich neurons.
    pub iz_neurons: Vec<IzhikevichNeuron>,
    /// Global neuromodulators.
    pub modulators: NeuroModulators,
    /// Discrete engine tick used for STDP timing, in **steps** (not wall-clock).
    ///
    /// Starts at `0` on construction. Each successful [`Self::step`] increments
    /// it by one **after** preflight checks, so a live network stores the index
    /// of the last completed tick (`1..=i64::MAX`). Spike timestamps
    /// ([`LifNeuron::last_spike_time`], [`Self::input_spike_times`]) use the
    /// same unit and range, with `-1` reserved for “never spiked.”
    ///
    /// A tick that would overflow [`i64::MAX`], or a negative counter that
    /// cannot advance without risking the `-1` no-spike sentinel, returns
    /// [`StepError::StepCounterExhausted`] without mutating the network. The
    /// counter is not reset automatically; call [`Self::reset`] to start a new
    /// epoch. Exhausted or negative checkpoints still deserialize so they can
    /// be inspected.
    pub global_step: i64,
    /// Number of input channels expected by `step`.
    pub num_channels: usize,
    /// Pre-synaptic spike times for each input channel, in engine steps.
    ///
    /// `-1` means the channel has never spiked; a non-negative value is the
    /// [`Self::global_step`] at which it last spiked (`1..=i64::MAX` on a live
    /// network).
    pub input_spike_times: Vec<i64>,
    /// Per-channel exponential moving average of input stimuli.
    pub predictive_state: Vec<f32>,
    /// R-STDP hyperparameters: eligibility-trace decay, the reward learning
    /// rate used to convert traces into weight changes, and the weight bounds
    /// enforced by `apply_stdp` and the L1 renormalization pass.
    ///
    /// Assigning this field directly leaves existing traces on their previous
    /// `tau`; use [`SpikingNetwork::set_rm_stdp_config`] to update both.
    #[serde(default)]
    pub stdp_config: RmStdpConfig,
    /// Membrane potential subtracted from each non-firing LIF cell when any
    /// LIF cell fires. Defaults to 0.05. Zero disables lateral inhibition.
    /// Negative or non-finite values fall back to 0.05. Checkpoint writes
    /// use the same finite fallback so JSON remains readable.
    #[serde(
        default = "default_inhibition_strength",
        alias = "lateral_inhibition_strength",
        serialize_with = "serialize_inhibition_strength"
    )]
    pub inhibition_strength: f32,
    /// Channel polarity for LIF drive. Prediction and encoding always use magnitude.
    #[serde(default)]
    pub stimulus_mode: StimulusMode,
}

#[derive(Clone, Copy)]
enum StepMode {
    Normal,
    Frozen,
}

struct FrozenSnapshot {
    modulators: NeuroModulators,
    stdp_config: RmStdpConfig,
    lif: Vec<FrozenLifSnapshot>,
}

struct FrozenLifSnapshot {
    decay_rate: f32,
    threshold: f32,
    base_threshold: f32,
    refractory_remaining: u32,
}

impl FrozenSnapshot {
    fn capture(network: &SpikingNetwork) -> Self {
        Self {
            modulators: network.modulators,
            stdp_config: network.stdp_config,
            lif: network
                .neurons
                .iter()
                .map(|neuron| FrozenLifSnapshot {
                    decay_rate: neuron.decay_rate,
                    threshold: neuron.threshold,
                    base_threshold: neuron.base_threshold,
                    refractory_remaining: neuron.refractory_remaining,
                })
                .collect(),
        }
    }

    fn restore(self, network: &mut SpikingNetwork) {
        network.modulators = self.modulators;
        network.stdp_config = self.stdp_config;
        debug_assert_eq!(network.neurons.len(), self.lif.len());
        for (neuron, frozen) in network.neurons.iter_mut().zip(self.lif) {
            neuron.decay_rate = frozen.decay_rate;
            neuron.threshold = frozen.threshold;
            neuron.base_threshold = frozen.base_threshold;
            neuron.refractory_remaining = frozen.refractory_remaining;
        }
    }
}

impl SpikingNetwork {
    /// Create the default network (16 LIF, 5 Izhikevich, 16 channels).
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a dynamically sized network.
    pub fn with_dimensions(num_lif: usize, num_izh: usize, num_channels: usize) -> Self {
        let stdp_config = RmStdpConfig::default();
        let neurons: Vec<LifNeuron> = (0..num_lif)
            .map(|_| {
                let mut n = LifNeuron::new();
                n.weights = vec![0.0; num_channels];
                n.eligibility = vec![
                    EligibilityTrace::new(stdp_config.effective_tau_eligibility());
                    num_channels
                ];
                n.last_spike_time = -1;
                n
            })
            .collect();

        Self {
            neurons,
            iz_neurons: vec![IzhikevichNeuron::new_regular_spiking(); num_izh],
            modulators: NeuroModulators::default(),
            global_step: 0,
            num_channels,
            input_spike_times: vec![-1; num_channels],
            predictive_state: vec![0.0; num_channels],
            stdp_config,
            inhibition_strength: default_inhibition_strength(),
            stimulus_mode: StimulusMode::default(),
        }
    }

    /// Replace the R-STDP hyperparameters, re-`tau`-ing every existing
    /// eligibility trace so traces and config stay consistent.
    ///
    /// The config is **normalized on the way in**: each field passes through its
    /// guard ([`RmStdpConfig::weight_bounds`],
    /// [`RmStdpConfig::effective_reward_lr`],
    /// [`RmStdpConfig::effective_tau_eligibility`]), so a reversed or non-finite
    /// value is replaced by the published default rather than stored and worked
    /// around later. Assigning [`Self::stdp_config`] directly bypasses this; the
    /// engine still reads through the same guards, so it stays safe either way.
    /// [`RmStdpConfig::renormalize_weights`] has no invalid values to guard, so
    /// it passes through unchanged.
    ///
    /// Accumulated trace *values* are preserved — only the decay time constant
    /// changes. Use [`Self::reset`] to clear them.
    ///
    /// # Examples
    ///
    /// ```
    /// use neuromod::{RmStdpConfig, SpikingNetwork};
    ///
    /// let mut net = SpikingNetwork::with_dimensions(4, 1, 4);
    /// net.set_rm_stdp_config(RmStdpConfig {
    ///     tau_eligibility: 100.0,
    ///     reward_lr: 0.02,
    ///     ..RmStdpConfig::default()
    /// });
    ///
    /// assert_eq!(net.neurons[0].eligibility[0].tau, 100.0);
    /// ```
    pub fn set_rm_stdp_config(&mut self, config: RmStdpConfig) {
        let (w_min, w_max) = config.weight_bounds();
        let tau = config.effective_tau_eligibility();
        self.stdp_config = RmStdpConfig {
            tau_eligibility: tau,
            reward_lr: config.effective_reward_lr(),
            w_min,
            w_max,
            renormalize_weights: config.renormalize_weights,
        };

        for neuron in &mut self.neurons {
            for trace in &mut neuron.eligibility {
                trace.tau = tau;
            }
        }
    }

    /// Advance the network by one discrete time step.
    ///
    /// # Contract
    ///
    /// - `stimuli.len()` must equal [`Self::num_channels`], else
    ///   [`StepError::InputLenMismatch`].
    /// - Every stimulus and every modulator field must be **finite**. `NaN`,
    ///   `+∞`, and `−∞` return [`StepError::NonFiniteStimulus`] (with the
    ///   offending index) or [`StepError::NonFiniteModulator`] (with the
    ///   field name) plus the [`NonFiniteClass`].
    /// - [`Self::stimulus_mode`] defaults to [`StimulusMode::Magnitude`]: both signs
    ///   go through `abs().clamp(0.0, 1.0)`. In [`StimulusMode::Signed`], strictly
    ///   negative values negate their channel's entire LIF drive (magnitude
    ///   plus surprise); `-0.0` behaves like `0.0`. LIF weights are treated as
    ///   connection magnitudes for integration, R-STDP updates, and weight
    ///   renormalization in this mode. After deciding whether the neuron
    ///   fires, its remaining membrane potential is floored at zero. The
    ///   floor itself cannot trigger a spike. Predictive state and input-spike
    ///   bookkeeping continue to use the same magnitude in both modes.
    /// - [`Self::predictive_state`] and [`Self::input_spike_times`] must each
    ///   have exactly [`Self::num_channels`] entries, else
    ///   [`StepError::CheckpointShapeMismatch`] (naming the offending
    ///   [`ChannelVector`]). These vectors are serde-visible, so a malformed
    ///   self-describing checkpoint or a hand-edited public field can leave
    ///   them the wrong length; the step indexes them by channel, so both a
    ///   short vector (would panic) and a long one (would silently drop
    ///   trailing entries) are rejected before any mutation. This does **not**
    ///   police each neuron's `weights` / `eligibility` width, which the
    ///   pipeline tolerates by design.
    /// - Stored [`Self::predictive_state`] values must be finite, else
    ///   [`StepError::NonFinitePredictiveState`] identifies the first invalid
    ///   channel and its [`NonFiniteClass`]. This also catches public-field edits
    ///   after deserialization. Other stored neuron floats are not validated
    ///   for finiteness; this is not comprehensive checkpoint validation.
    /// - Normal stepping resizes and sanitizes eligibility traces in STDP;
    ///   frozen stepping skips that repair and preserves learning state.
    ///   R-STDP accessors supply effective fallback bounds/rates/tau without
    ///   necessarily rewriting the stored configuration. Missing older fields
    ///   retain their existing serde defaults.
    /// - [`Self::global_step`] is a discrete tick counter in **steps**, range
    ///   `0..=i64::MAX`. A call that would increment past [`i64::MAX`], or a
    ///   negative counter, returns [`StepError::StepCounterExhausted`] and
    ///   leaves the network unchanged. Debug and release builds share this
    ///   behavior (`checked_add`, not wrapping or panicking arithmetic). The
    ///   counter is not reset automatically; call [`Self::reset`] to start a
    ///   new epoch.
    /// - **Failure-atomic:** any `Err` is returned before `global_step`
    ///   increments, before the modulator snapshot is stored, before
    ///   predictive state / membranes / traces / weights change, and before
    ///   any random-number generator (RNG) draw. A rejected step is a no-op.
    /// - Error precedence: stimulus length, stimulus finiteness, modulator
    ///   finiteness, predictive-state length, input-spike-time length,
    ///   predictive-state finiteness, then counter exhaustion.
    /// - Preflight has two allocation-free linear scans (stimuli and stored
    ///   predictive values), four modulator checks, and two `O(1)` length
    ///   checks. The additional scan is `O(num_channels)`; overall step cost
    ///   remains `O(num_channels)` plus neuron work.
    /// - Returns the indices of **LIF** neurons that fired this step (Izhikevich
    ///   spikes are not listed in the return value).
    ///
    /// # Order of work
    ///
    /// 1. Preflight: reject a stimulus length mismatch, non-finite input, a
    ///    per-channel state-vector shape mismatch, non-finite stored predictive
    ///    values, or an exhausted `global_step`.
    /// 2. Store `modulators` and derive stress / learning rates.
    /// 3. Recompute LIF targets from neuromodulators: assign `decay_rate`
    ///    directly; soft-update `threshold` toward its target (learning-rate
    ///    blend), then clamp it to `[0.05, 0.50]`. Runs even when dopamine is
    ///    `0`. Neurons with [`LifNeuron::pinned`] set are skipped and keep
    ///    their caller-set `decay_rate` and `threshold`.
    /// 4. Update per-channel predictive EMA and precompute stimuli + surprise drive.
    /// 5. For each channel with `|stimuli| > 0.01`, run a Bernoulli trial
    ///    with probability `clamp(|stimuli|, 0.0, 1.0)` and stamp
    ///    `input_spike_times` on success. This convenience wrapper draws from
    ///    the thread-local RNG ([`rand::rng`]). For a reproducible multi-step
    ///    run, use [`Self::step_with_rng`] with one caller-owned generator and
    ///    do not reseed it between steps.
    /// 6. Integrate each LIF neuron (weighted stimuli + surprise), then `check_fire`.
    ///    A refractory neuron holds at zero, consumes one countdown step, and
    ///    does not fire. A new spike starts [`LifNeuron::refractory_steps`]
    ///    blocked steps.
    /// 7. If any LIF neuron spiked, subtract [`Self::inhibition_strength`] once
    ///    from each non-firing LIF cell and floor its membrane at zero.
    ///    Zero skips this pass; negative or non-finite strengths use 0.05.
    /// 8. R-STDP on LIF weights (`apply_stdp`): decay and accumulate every
    ///    [`crate::EligibilityTrace`] regardless of dopamine, then convert traces
    ///    into weight changes only when the dopamine-derived learning rate is
    ///    above ≈ 0.
    /// 9. Renormalize LIF weights toward an L1 budget, then clamp to the
    ///    [`RmStdpConfig`] bounds, while [`RmStdpConfig::renormalize_weights`]
    ///    is `true` (the default). Applies only to a neuron whose weights
    ///    already sum above `1e-6`; a blank neuron stays blank rather than
    ///    being scaled up to the budget, and a synapse at exactly zero is left
    ///    alone so a positive `w_min` cannot conjure a connection on an
    ///    unrewarded step. **Bounds take precedence over the budget.** Under
    ///    the default bounds the clamp provably cannot bind — weights are
    ///    non-negative and `w_max` equals the budget — so the L1 sum lands on
    ///    budget exactly. A binding bound is still enforced, leaving the sum
    ///    off budget in whichever direction it binds. The default keeps the
    ///    pass on every Normal step, dopamine-silent ones included, because
    ///    `weights` is public and checkpoints deserialize straight into it, so
    ///    the engine cannot know the weights changed without scanning them;
    ///    setting the flag `false` opts out of this pass on every Normal step
    ///    (rewarded or not) in favor of the on-demand
    ///    [`Self::renormalize_weights`] ([ADR 003][renorm-adr]).
    /// 10. Drive each Izhikevich neuron from mean LIF membrane potential + dopamine.
    ///
    /// [renorm-adr]: https://github.com/Limen-Neural/neuromod/blob/main/docs/adr/003-renormalization-opt-out.md
    ///
    /// # Examples
    ///
    /// ```
    /// use neuromod::{NeuroModulators, NonFiniteClass, SpikingNetwork, StepError};
    ///
    /// let mut net = SpikingNetwork::with_dimensions(8, 2, 4);
    /// let modulators = NeuroModulators::default();
    ///
    /// // Wrong length → structured error, network untouched
    /// assert!(matches!(
    ///     net.step(&[0.1, 0.2], &modulators),
    ///     Err(StepError::InputLenMismatch { expected: 4, got: 2 })
    /// ));
    ///
    /// // Non-finite stimulus → indexed class, still a no-op
    /// assert!(matches!(
    ///     net.step(&[0.1, f32::NAN, 0.2, 0.3], &modulators),
    ///     Err(StepError::NonFiniteStimulus {
    ///         index: 1,
    ///         class: NonFiniteClass::Nan
    ///     })
    /// ));
    ///
    /// let spikes = net.step(&[0.5; 4], &modulators).expect("finite, length matches");
    /// assert!(spikes.iter().all(|&i| i < 8));
    ///
    /// // Exhausted counter → structured error, no wrap, no panic
    /// net.global_step = i64::MAX;
    /// assert_eq!(
    ///     net.step(&[0.5; 4], &modulators),
    ///     Err(StepError::StepCounterExhausted {
    ///         global_step: i64::MAX
    ///     })
    /// );
    /// assert_eq!(net.global_step, i64::MAX);
    /// ```
    pub fn step(
        &mut self,
        stimuli: &[f32],
        modulators: &NeuroModulators,
    ) -> Result<Vec<usize>, StepError> {
        self.step_with_rng(stimuli, modulators, &mut rand::rng())
    }

    /// Advance one held-out evaluation step without retaining plasticity changes.
    ///
    /// Uses the same preflight, error precedence, and atomic rejection contract
    /// as [`Self::step`], including stored predictive-value validation.
    ///
    /// This executes the same runtime pipeline as [`Self::step`], including
    /// modulator-driven effective dynamics, input-spike RNG decisions, membrane
    /// integration, inhibition, spike/timestamp updates, predictive state, and
    /// Izhikevich dynamics. It omits the post-runtime STDP/renormalization
    /// mutation phase and restores transiently retuned persistent state, keeping
    /// persistent modulators, R-STDP configuration, LIF thresholds and decay
    /// parameters, weights, and eligibility traces bit-for-bit identical.
    /// The LIF refractory countdown is also restored: a frozen call uses the
    /// current countdown but does not consume it or start a persistent period.
    /// Use normal steps for refractory timing across consecutive calls. Other
    /// runtime state remains advanced, and the returned LIF spikes remain
    /// observable.
    ///
    /// This is stronger than passing zero dopamine to [`Self::step`]. With zero
    /// dopamine, eligibility traces still decay and accumulate timing credit,
    /// and acetylcholine can still retune decay rates. Use frozen stepping for
    /// held-out evaluation that must not alter learning state.
    ///
    /// This convenience wrapper uses the thread-local RNG. For reproducible
    /// evaluation, use [`Self::step_frozen_with_rng`] with one caller-owned
    /// generator for the whole sequence.
    pub fn step_frozen(
        &mut self,
        stimuli: &[f32],
        modulators: &NeuroModulators,
    ) -> Result<Vec<usize>, StepError> {
        self.step_frozen_with_rng(stimuli, modulators, &mut rand::rng())
    }

    /// Advance one step using a caller-injected RNG for Bernoulli encoding.
    ///
    /// Same contract and order of work as [`Self::step`], except the stochastic
    /// channel encoding (item 4) draws from `rng` instead of the thread-local
    /// generator. Pass the same `&mut` generator on every step of a run so the
    /// stream is not recreated or reseeded inside the loop.
    ///
    /// `rng` is never stored on [`SpikingNetwork`] and is not part of the serde
    /// checkpoint.
    ///
    /// # Examples
    ///
    /// ```
    /// use neuromod::{NeuroModulators, SeedableRng, SpikingNetwork, StdRng};
    ///
    /// let mut net = SpikingNetwork::with_dimensions(4, 1, 4);
    /// let modulators = NeuroModulators::default();
    /// let mut rng = StdRng::seed_from_u64(0xC0FF_EE01);
    /// let spikes = net
    ///     .step_with_rng(&[0.5; 4], &modulators, &mut rng)
    ///     .expect("length matches");
    /// assert!(spikes.iter().all(|&i| i < 4));
    /// ```
    pub fn step_with_rng<R: Rng + ?Sized>(
        &mut self,
        stimuli: &[f32],
        modulators: &NeuroModulators,
        rng: &mut R,
    ) -> Result<Vec<usize>, StepError> {
        self.step_with_rng_mode(stimuli, modulators, rng, StepMode::Normal)
    }

    /// Advance one held-out evaluation step using a caller-owned RNG.
    ///
    /// This has the frozen-state contract of [`Self::step_frozen`] and the
    /// deterministic replay contract of [`Self::step_with_rng`]. For an
    /// identical starting network, input, modulators, and RNG state, it makes
    /// exactly the same Bernoulli decisions and advances the caller's stream by
    /// exactly the same amount as normal stepping. The preflight and error
    /// precedence of [`Self::step`] apply. Rejected input or stored state consumes no
    /// random values and leaves the network unchanged.
    ///
    /// Pass the same generator on every step of an evaluation sequence. The
    /// generator is neither stored nor reseeded by the network.
    pub fn step_frozen_with_rng<R: Rng + ?Sized>(
        &mut self,
        stimuli: &[f32],
        modulators: &NeuroModulators,
        rng: &mut R,
    ) -> Result<Vec<usize>, StepError> {
        self.step_with_rng_mode(stimuli, modulators, rng, StepMode::Frozen)
    }

    /// Drive each LIF neuron with its own finite signed current for one normal step.
    /// Supply exactly one value per LIF neuron in bank order. Current enters
    /// before leak, bypassing channel weights, surprise, the 0.45 input gain,
    /// and stress scaling. Firing is evaluated before the membrane is floored
    /// at zero. Refractory holds, lateral inhibition, and learning still apply.
    /// Set [`Self::inhibition_strength`] to zero for independent LIF neurons.
    ///
    /// Channel inputs are silent on this step: their predictions decay toward
    /// zero and their spike timestamps are preserved. Length and non-finite
    /// stimulus errors refer to the neuron current slice.
    pub fn step_with_neuron_currents(
        &mut self,
        currents: &[f32],
        modulators: &NeuroModulators,
    ) -> Result<Vec<usize>, StepError> {
        validate_step_inputs(currents, self.neurons.len(), modulators)?;
        self.step_with_lif_drive(modulators, StepMode::Normal, StimulusMode::Signed, |net| {
            for prediction in &mut net.predictive_state {
                *prediction *= 1.0 - PRED_ALPHA;
            }
            for (neuron, &current) in net.neurons.iter_mut().zip(currents) {
                neuron.integrate(current);
            }
        })
    }

    fn step_with_rng_mode<R: Rng + ?Sized>(
        &mut self,
        stimuli: &[f32],
        modulators: &NeuroModulators,
        rng: &mut R,
        mode: StepMode,
    ) -> Result<Vec<usize>, StepError> {
        validate_step_inputs(stimuli, self.num_channels, modulators)?;
        self.step_with_lif_drive(modulators, mode, self.stimulus_mode, |net| {
            let stress_multiplier = (1.0 - modulators.norepinephrine).max(0.1);
            let drive = net.update_predictive_drive(stimuli);
            net.encode_input_spikes(stimuli, rng);
            net.integrate_lif_bank(&drive, stress_multiplier);
        })
    }

    /// Check stored state before taking snapshots, advancing the counter, or driving neurons.
    fn checked_next_step(&self) -> Result<i64, StepError> {
        // A malformed self-describing checkpoint (or a hand-edited public field)
        // can leave `predictive_state` or `input_spike_times` a different length
        // than `num_channels`. Both are indexed by channel below
        // (`update_predictive_drive`, `encode_input_spikes`), so a short vector
        // would panic and a long one would silently drop trailing entries —
        // after `global_step` had already advanced. Reject the shape here, still
        // before any mutation or RNG draw, so the step stays atomic.
        validate_step_shape(
            self.num_channels,
            &self.predictive_state,
            &self.input_spike_times,
        )?;

        // Checking in update_predictive_drive would be too late: the counter
        // and neuron parameters would already have changed.
        validate_predictive_state(&self.predictive_state)?;

        // Checked before any state is touched or any random-number generator is
        // drawn. A restored checkpoint can carry a counter at i64::MAX
        // (increment would panic in debug or wrap to i64::MIN in release) or a
        // negative value (incrementing -2 stamps -1, the no-spike sentinel).
        // Failing here leaves the network untouched rather than half-stepped.
        if self.global_step < 0 {
            return Err(StepError::StepCounterExhausted {
                global_step: self.global_step,
            });
        }
        self.global_step
            .checked_add(1)
            .ok_or(StepError::StepCounterExhausted {
                global_step: self.global_step,
            })
    }

    fn step_with_lif_drive(
        &mut self,
        modulators: &NeuroModulators,
        mode: StepMode,
        firing_mode: StimulusMode,
        drive_lif: impl FnOnce(&mut Self),
    ) -> Result<Vec<usize>, StepError> {
        let next_step = self.checked_next_step()?;
        let frozen = match mode {
            StepMode::Normal => None,
            StepMode::Frozen => Some(FrozenSnapshot::capture(self)),
        };

        self.global_step = next_step;
        self.modulators = *modulators;

        let learning_rate = 0.5 * self.modulators.dopamine;
        self.retune_lif_from_modulators(learning_rate);
        drive_lif(self);
        let spike_ids = self.fire_lif_and_inhibit(firing_mode);
        if matches!(mode, StepMode::Normal) {
            self.apply_stdp(learning_rate);
            if self.stdp_config.renormalize_weights {
                self.renormalize_weights();
            }
        }
        self.drive_izhikevich_bank();

        if let Some(snapshot) = frozen {
            snapshot.restore(self);
        }

        Ok(spike_ids)
    }

    /// Recompute LIF `decay_rate` and `threshold` from the current modulators.
    ///
    /// Neurons with [`LifNeuron::pinned`] set keep their caller-chosen values.
    fn retune_lif_from_modulators(&mut self, learning_rate: f32) {
        for neuron in self.neurons.iter_mut().filter(|n| !n.pinned) {
            let target_decay = 0.15 - (0.05 * self.modulators.acetylcholine);
            neuron.decay_rate = target_decay;

            let global_target = 0.20 - (0.05 * self.modulators.dopamine)
                + (0.15 * self.modulators.norepinephrine)
                - (0.05 * self.modulators.serotonin);
            let target_threshold =
                (global_target + if neuron.last_spike { 0.005 } else { -0.001 }).clamp(0.05, 0.50);
            neuron.threshold += (target_threshold - neuron.threshold) * learning_rate;
            neuron.threshold = neuron.threshold.clamp(0.05, 0.50);
        }
    }

    /// Update the per-channel EMA and return stimuli + surprise drive for all LIF neurons.
    fn update_predictive_drive(&mut self, stimuli: &[f32]) -> Vec<f32> {
        let mut drive = vec![0.0_f32; self.num_channels];
        for ch in 0..self.num_channels {
            let s = stimuli[ch].abs().clamp(0.0, 1.0);
            let err = (s - self.predictive_state[ch]).abs();
            let magnitude = s + PRED_ERR_WEIGHT * err;
            drive[ch] = if self.stimulus_mode == StimulusMode::Signed && stimuli[ch] < 0.0 {
                -magnitude
            } else {
                magnitude
            };
            self.predictive_state[ch] =
                PRED_ALPHA * s + (1.0 - PRED_ALPHA) * self.predictive_state[ch];
        }
        drive
    }

    /// Bernoulli-encode `stimuli` into `input_spike_times` from `rng`.
    ///
    /// One draw per channel with `|stimuli| > 0.01`. The caller owns `rng`;
    /// this path does not construct or reseed a generator.
    fn encode_input_spikes<R: Rng + ?Sized>(&mut self, stimuli: &[f32], rng: &mut R) {
        for (ch, &s) in stimuli.iter().enumerate() {
            let abs_s = s.abs().clamp(0.0, 1.0);
            if abs_s > 0.01 && rng.random_range(0.0..1.0) < abs_s {
                self.input_spike_times[ch] = self.global_step;
            }
        }
    }

    /// Integrate each LIF neuron from weighted stimuli plus surprise.
    fn integrate_lif_bank(&mut self, drive: &[f32], stress_multiplier: f32) {
        let mode = self.stimulus_mode;
        for neuron in &mut self.neurons {
            if neuron.refractory_remaining > 0 {
                continue;
            }
            let total_current =
                neuron
                    .weights
                    .iter()
                    .zip(drive)
                    .fold(0.0, |total, (&weight, &channel_drive)| {
                        total + mode.effective_weight(weight) * channel_drive
                    });
            neuron.integrate(total_current * (0.45 * stress_multiplier));
        }
    }

    /// Fire LIF neurons, then laterally inhibit the ones that did not spike.
    ///
    /// The current step's `last_spike` flags provide O(1) membership without a
    /// duplicate mask. Reserving the bank size avoids output reallocations.
    fn fire_lif_and_inhibit(&mut self, firing_mode: StimulusMode) -> Vec<usize> {
        let mut spike_ids = Vec::with_capacity(self.neurons.len());
        for (i, neuron) in self.neurons.iter_mut().enumerate() {
            if firing_mode.check_lif_fire(neuron) {
                neuron.last_spike = true;
                neuron.last_spike_time = self.global_step;
                spike_ids.push(i);
            } else {
                neuron.last_spike = false;
            }
        }

        let strength = effective_inhibition_strength(self.inhibition_strength);
        if !spike_ids.is_empty() && strength > 0.0 {
            for neuron in &mut self.neurons {
                if !neuron.last_spike {
                    neuron.membrane_potential = (neuron.membrane_potential - strength).max(0.0);
                }
            }
        }
        spike_ids
    }

    #[inline]
    #[cfg(test)]
    fn fire_and_inhibit(&mut self) -> Vec<usize> {
        self.fire_lif_and_inhibit(self.stimulus_mode)
    }

    /// Scale every LIF neuron's weights toward the L1 budget, then enforce the
    /// configured bounds. The bounds win where the two disagree: under the
    /// defaults they cannot bind here, so the budget holds exactly; a narrowed
    /// range is honored and, where it binds, leaves the sum off budget. See
    /// the `step` contract, item 9.
    ///
    /// This is the pass [`Self::step`] runs after the private `apply_stdp`
    /// phase on every Normal step while [`RmStdpConfig::renormalize_weights`]
    /// is `true` (the default) — dopamine-silent steps included, where
    /// `apply_stdp` cannot have written a weight and only a caller
    /// edit or a restored checkpoint can have changed one, since
    /// `LifNeuron::weights` is public and checkpoints deserialize straight into
    /// it. With the flag `false`, no Normal step rescales weights, rewarded or
    /// not, and this method is the on-demand replacement: call it once after a
    /// `weights` hand edit or a checkpoint load — one
    /// `O(num_lif × num_channels)` pass — instead of paying it every step.
    /// The decision record, including the measured per-step cost, is
    /// [ADR 003][adr].
    ///
    /// A neuron whose effective weights sum to at most `1e-6` is skipped: a
    /// blank neuron stays blank, and a synapse at exactly zero stays zero.
    /// In [`StimulusMode::Signed`], this uses and stores connection magnitudes.
    ///
    /// # Examples
    ///
    /// ```
    /// use neuromod::{NeuroModulators, RmStdpConfig, SpikingNetwork};
    ///
    /// let mut net = SpikingNetwork::with_dimensions(1, 1, 2);
    /// net.set_rm_stdp_config(RmStdpConfig {
    ///     renormalize_weights: false,
    ///     ..RmStdpConfig::default()
    /// });
    /// // Caller-chosen weights, deliberately off the L1 budget.
    /// net.neurons[0].weights = vec![3.0, 1.0];
    ///
    /// // Opt-out steps never rescale them, rewarded or not.
    /// net.step(&[0.5, 0.5], &NeuroModulators::default())
    ///     .expect("length matches");
    /// assert_eq!(net.neurons[0].weights, vec![3.0, 1.0]);
    ///
    /// // Policing is by hand instead: one call restores the budget.
    /// net.renormalize_weights();
    /// let total: f32 = net.neurons[0].weights.iter().sum();
    /// assert!((total - 2.0).abs() < 1e-5);
    /// ```
    ///
    /// [adr]: https://github.com/Limen-Neural/neuromod/blob/main/docs/adr/003-renormalization-opt-out.md
    pub fn renormalize_weights(&mut self) {
        let (w_min, w_max) = self.stdp_config.weight_bounds();
        let mode = self.stimulus_mode;
        for neuron in &mut self.neurons {
            let total: f32 = neuron
                .weights
                .iter()
                .map(|&weight| mode.effective_weight(weight))
                .sum();
            if total > 1e-6 {
                let scale = WEIGHT_BUDGET / total;
                for w in &mut neuron.weights {
                    if *w == 0.0 {
                        continue;
                    }
                    *w = (mode.effective_weight(*w) * scale).clamp(w_min, w_max);
                }
            }
        }
    }

    /// Drive the Izhikevich bank from mean LIF membrane potential + dopamine.
    fn drive_izhikevich_bank(&mut self) {
        let lif_mean = if !self.neurons.is_empty() {
            let sum: f32 = self.neurons.iter().map(|n| n.membrane_potential).sum();
            sum / self.neurons.len() as f32
        } else {
            0.0
        };

        let iz_drive = (lif_mean * 20.0 + self.modulators.dopamine * 5.0).clamp(0.0, 15.0);
        for iz in &mut self.iz_neurons {
            iz.step(iz_drive);
        }
    }

    /// Reward-modulated STDP over the per-synapse eligibility traces.
    ///
    /// Runs on every step. Traces decay and accumulate independently of
    /// `dopamine_lr`; only the trace → weight conversion is gated on it, which is
    /// what lets reward arriving *after* a coincidence still pay for it.
    ///
    /// A coincidence is recorded once, on the step it happens — when the post
    /// neuron fired now (`Δt = t_post − t_pre ≥ 0`, potentiation) or when the pre
    /// channel fired now after an earlier post spike (`Δt < 0`, depression).
    /// Re-applying the kernel every step from stale `last_spike_time` values
    /// would inflate one spike pair into sustained learning.
    fn apply_stdp(&mut self, dopamine_lr: f32) {
        let now = self.global_step;
        let config = self.stdp_config;
        let mode = self.stimulus_mode;
        let (w_min, w_max) = config.weight_bounds();
        let reward_lr = config.effective_reward_lr();
        let decay_tau = config.effective_tau_eligibility();
        // Filled on the first nonzero trace that shares `decay_tau`. A blank
        // or quiet step used to skip `exp` entirely; computing it up front
        // would put that cost back on every step.
        let mut decay_factor = None;
        let rewarding = dopamine_lr >= 1e-6;
        let input_times = &self.input_spike_times;

        for neuron in &mut self.neurons {
            // Pre-0.6 deserialized state carries no traces, and a caller may have
            // resized `weights` by hand; keep the two vectors index-compatible.
            if neuron.eligibility.len() != neuron.weights.len() {
                neuron
                    .eligibility
                    .resize(neuron.weights.len(), EligibilityTrace::new(decay_tau));
            }

            let post_time = neuron.last_spike_time;

            for (ch, &pre_time) in input_times.iter().enumerate().take(neuron.weights.len()) {
                let trace = &mut neuron.eligibility[ch];

                // A non-finite trace carries no credit, and paying it out would
                // poison the weight — `clamp` preserves NaN, and the L1 pass then
                // skips this neuron forever because a NaN total is never
                // `> 1e-6`. Clear it so the synapse can learn again. `value` is
                // public and deserializable, so this is reachable without ever
                // going through `accumulate`.
                if !trace.value.is_finite() {
                    trace.reset();
                } else if trace.value != 0.0 {
                    // Uniform traces share one exp per step. Leave untouched
                    // traces alone and retain per-trace tau overrides.
                    trace.decay_with_cached_factor(decay_tau, &mut decay_factor);
                }

                if pre_time >= 0
                    && post_time >= 0
                    && (post_time == now || (pre_time == now && post_time < pre_time))
                {
                    // Engine-stamped times are `1..=i64::MAX` (or a planted
                    // non-negative value). Widen to `i128` so a deserialized
                    // pair at the i64 extremes cannot overflow independently
                    // of the counter increment.
                    trace.accumulate((i128::from(post_time) - i128::from(pre_time)) as f32);
                }

                if rewarding && trace.value != 0.0 {
                    let dw = reward_lr * dopamine_lr * trace.value;
                    let w = mode.effective_weight(neuron.weights[ch]);
                    // The bounds must never move a weight on their own. Writing
                    // unconditionally lets them do exactly that on a synapse
                    // left at exactly zero -- unconnected, the state the L1 pass
                    // below is careful to preserve -- in two ways:
                    //
                    // - `reward_lr = 0.0` disables conversion, yet a `dw` of
                    //   zero still clamps the synapse up to a positive `w_min`.
                    // - Depression (`dw < 0`) has nothing to take away, and its
                    //   negative result clamps up to `w_min` too, connecting a
                    //   synapse by weakening it.
                    //
                    // Potentiation is the one update that may bring a synapse
                    // online, and it still lands on the floor where `w_min`
                    // binds. Everywhere else the L1 pass re-clamps each step.
                    if dw > 0.0 || (dw < 0.0 && w != 0.0) {
                        neuron.weights[ch] = (w + dw).clamp(w_min, w_max);
                    }
                }
            }

            // A caller can hand a neuron more weights than the network has
            // channels. Those synapses have no input that could spike, so they
            // only ever decay — but the loop above stops at the last channel,
            // which would leave a planted or deserialized trace frozen there
            // forever. Empty in the usual case, where the two lengths agree.
            for trace in neuron.eligibility.iter_mut().skip(input_times.len()) {
                if !trace.value.is_finite() {
                    trace.reset();
                } else if trace.value != 0.0 {
                    trace.decay_with_cached_factor(decay_tau, &mut decay_factor);
                }
            }
        }
    }

    /// Get current membrane potentials for all neurons.
    pub fn get_membrane_potentials(&self) -> Vec<f32> {
        self.neurons.iter().map(|n| n.membrane_potential).collect()
    }

    /// Get current thresholds for all neurons.
    pub fn get_thresholds(&self) -> Vec<f32> {
        self.neurons.iter().map(|n| n.threshold).collect()
    }

    /// Start a new episode by clearing dynamic state and spike history.
    ///
    /// Resets the engine clock, input timestamps, predictive state, LIF membrane
    /// state, LIF spike history, LIF refractory countdowns, eligibility values,
    /// and the Izhikevich bank's voltage, recovery, and spike history. The neuromodulator snapshot returns
    /// to [`NeuroModulators::default`].
    ///
    /// Learned LIF weights and configured neuron parameters are preserved. In
    /// particular, a LIF neuron's current `threshold` and `decay_rate` survive
    /// reset, while an Izhikevich neuron returns to the resting equilibrium
    /// determined by its current `b` and `c` parameters.
    pub fn reset(&mut self) {
        self.global_step = 0;
        self.input_spike_times = vec![-1; self.num_channels];
        self.predictive_state = vec![0.0; self.num_channels];

        for neuron in &mut self.neurons {
            neuron.membrane_potential = 0.0;
            neuron.last_spike = false;
            neuron.last_spike_time = -1;
            neuron.refractory_remaining = 0;
            for trace in &mut neuron.eligibility {
                trace.reset();
            }
        }

        for neuron in &mut self.iz_neurons {
            neuron.reset();
            neuron.last_spike_time = -1;
        }

        self.modulators = NeuroModulators::default();
    }
}

impl Default for SpikingNetwork {
    fn default() -> Self {
        // Inlined: a call that returns `Self` here is RS-A1008, including
        // `with_dimensions`. Keep this matched to `with_dimensions(16, 5, NUM_INPUT_CHANNELS)`.
        let num_lif = 16;
        let num_izh = 5;
        let num_channels = crate::NUM_INPUT_CHANNELS;
        let stdp_config = RmStdpConfig::default();
        let neurons: Vec<LifNeuron> = (0..num_lif)
            .map(|_| {
                let mut n = LifNeuron::new();
                n.weights = vec![0.0; num_channels];
                n.eligibility = vec![
                    EligibilityTrace::new(stdp_config.effective_tau_eligibility());
                    num_channels
                ];
                n.last_spike_time = -1;
                n
            })
            .collect();

        Self {
            neurons,
            iz_neurons: vec![IzhikevichNeuron::new_regular_spiking(); num_izh],
            modulators: NeuroModulators::default(),
            global_step: 0,
            num_channels,
            input_spike_times: vec![-1; num_channels],
            predictive_state: vec![0.0; num_channels],
            stdp_config,
            inhibition_strength: default_inhibition_strength(),
            stimulus_mode: StimulusMode::default(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand::rngs::StdRng;
    use std::collections::BTreeSet;

    #[test]
    fn test_network_creation_defaults() {
        // This test locks the zero-arg constructor, not only `Default`.
        let network = SpikingNetwork::new(); // skipcq: RS-W1079
        assert_eq!(network.neurons.len(), 16);
        assert_eq!(network.iz_neurons.len(), 5);
        assert_eq!(network.num_channels, 16);
        assert_eq!(network.global_step, 0);
    }

    #[test]
    fn test_network_creation_dynamic() {
        let network = SpikingNetwork::with_dimensions(518, 5, 518);
        assert_eq!(network.neurons.len(), 518);
        assert_eq!(network.iz_neurons.len(), 5);
        assert_eq!(network.num_channels, 518);
        assert_eq!(network.input_spike_times.len(), 518);
        assert_eq!(network.predictive_state.len(), 518);
        assert_eq!(network.neurons[0].weights.len(), 518);
        assert_eq!(network.neurons[0].eligibility.len(), 518);
        assert_eq!(network.stdp_config, RmStdpConfig::default());
        assert_eq!(
            network.neurons[0].eligibility[0].tau,
            RmStdpConfig::default().tau_eligibility
        );
    }

    #[test]
    fn test_default_matches_new() {
        let via_new = SpikingNetwork::new(); // skipcq: RS-W1079
        let via_default = SpikingNetwork::default();
        let via_dimensions = SpikingNetwork::with_dimensions(16, 5, crate::NUM_INPUT_CHANNELS);
        assert_eq!(capture_network(&via_new), capture_network(&via_default));
        assert_eq!(capture_network(&via_new), capture_network(&via_dimensions));
    }

    #[test]
    fn test_network_step() {
        let mut network = SpikingNetwork::default();
        let stimuli = vec![0.5; network.num_channels];
        let modulators = NeuroModulators::default();

        let spikes = network
            .step(&stimuli, &modulators)
            .expect("valid input length should pass");
        assert_eq!(network.global_step, 1);
        assert!(spikes.len() <= network.neurons.len());
    }

    #[test]
    fn refractory_hold_survives_checkpoint_and_frozen_steps() {
        let mut net = SpikingNetwork::with_dimensions(1, 0, 1);
        let mods = NeuroModulators::default();
        net.neurons[0].weights[0] = 2.0;
        let mut legacy = serde_json::to_value(&net).unwrap();
        let cell = legacy["neurons"][0].as_object_mut().unwrap();
        cell.remove("refractory_steps");
        cell.remove("refractory_remaining");
        net = serde_json::from_value(legacy).unwrap();
        assert_eq!(net.neurons[0].refractory_steps, 0);
        assert_eq!(net.neurons[0].refractory_remaining, 0);
        net.neurons[0].refractory_steps = 2;
        assert_eq!(net.step_frozen(&[1.0], &mods).unwrap(), [0]);
        assert_eq!(net.neurons[0].refractory_remaining, 0);
        assert_eq!(net.step(&[1.0], &mods).unwrap(), [0]);
        net = serde_json::from_value(serde_json::to_value(&net).unwrap()).unwrap();
        assert_eq!(net.neurons[0].refractory_steps, 2);
        assert!(net.step_frozen(&[1.0], &mods).unwrap().is_empty());
        assert_eq!(net.neurons[0].refractory_remaining, 2);
        for remaining in [1, 0] {
            assert!(net.step(&[1.0], &mods).unwrap().is_empty());
            assert_eq!(net.neurons[0].membrane_potential, 0.0);
            assert_eq!(net.neurons[0].refractory_remaining, remaining);
            assert!(!net.neurons[0].last_spike);
            assert_eq!(net.neurons[0].last_spike_time, 2);
        }
        assert_eq!(net.step(&[1.0], &mods).unwrap(), [0]);
        net.reset();
        assert_eq!(net.neurons[0].refractory_remaining, 0);
        assert_eq!(net.neurons[0].refractory_steps, 2);
    }

    #[test]
    fn direct_currents_enter_before_leak_and_preserve_refractory_holds() {
        let mut net = SpikingNetwork::with_dimensions(1, 0, 1);
        let neuron = &mut net.neurons[0];
        neuron.pinned = true;
        neuron.threshold = 10.0;
        neuron.decay_rate = 0.25;
        neuron.membrane_potential = 0.5;
        neuron.refractory_steps = 2;
        let mods = NeuroModulators::default();
        let error = net.step_with_neuron_currents(&[], &mods).unwrap_err();
        assert_eq!(error.to_string(), "expected 1 input values, got 0");
        assert!(
            net.step_with_neuron_currents(&[0.5], &mods)
                .unwrap()
                .is_empty()
        );
        assert_eq!(net.neurons[0].membrane_potential, 0.75);
        net.neurons[0].threshold = 0.5;
        assert_eq!(net.step_with_neuron_currents(&[0.5], &mods).unwrap(), [0]);
        for remaining in [1, 0] {
            assert!(
                net.step_with_neuron_currents(&[10.0], &mods)
                    .unwrap()
                    .is_empty()
            );
            assert_eq!(net.neurons[0].refractory_remaining, remaining);
            assert_eq!(net.neurons[0].membrane_potential, 0.0);
        }
        assert_eq!(net.step_with_neuron_currents(&[1.0], &mods).unwrap(), [0]);
    }

    #[test]
    fn inhibitory_direct_current_cannot_trigger_a_zero_threshold_spike() {
        for mode in [StimulusMode::Magnitude, StimulusMode::Signed] {
            let mut net = SpikingNetwork::with_dimensions(1, 0, 1);
            net.stimulus_mode = mode;
            let neuron = &mut net.neurons[0];
            neuron.pinned = true;
            neuron.threshold = 0.0;
            neuron.decay_rate = 0.0;

            let spikes = net
                .step_with_neuron_currents(&[-0.5], &NeuroModulators::default())
                .unwrap();

            assert!(spikes.is_empty());
            assert_eq!(net.neurons[0].membrane_potential, 0.0);
            assert_eq!(net.neurons[0].last_spike_time, -1);
        }
    }

    #[test]
    fn direct_currents_bypass_channel_weights_and_gain() {
        let mut net = SpikingNetwork::with_dimensions(2, 0, 1);
        net.inhibition_strength = 0.0;
        net.predictive_state[0] = 1.0;
        for n in &mut net.neurons {
            n.weights[0] = 0.5;
            n.decay_rate = 0.0;
            n.threshold = 1.0;
            n.pinned = true;
        }
        let mods = NeuroModulators::default();
        let before = serde_json::to_value(&net).unwrap();
        for bad in [&[1.0][..], &[1.0, f32::INFINITY]] {
            assert!(net.step_with_neuron_currents(bad, &mods).is_err());
            assert_eq!(serde_json::to_value(&net).unwrap(), before);
        }
        assert_eq!(
            net.step_with_neuron_currents(&[1.0, 0.25], &mods).unwrap(),
            [0]
        );
        assert_eq!(net.neurons[1].membrane_potential, 0.25);
        assert_ne!(net.neurons[1].weights[0], 0.5);
        assert_eq!(net.predictive_state, [1.0 - PRED_ALPHA]);
        assert_eq!(net.input_spike_times, [-1]);
        net.step_with_neuron_currents(&[0.0, 0.25], &mods).unwrap();
        assert_eq!(net.neurons[1].membrane_potential, 0.5);
        net.step_with_neuron_currents(&[0.0, -1.0], &mods).unwrap();
        assert_eq!(net.neurons[1].membrane_potential, 0.0);
    }

    #[test]
    fn signed_drive_inhibits_while_encoding_magnitude() {
        let mut net = SpikingNetwork::with_dimensions(1, 0, 1);
        let n = &mut net.neurons[0];
        n.pinned = true;
        n.threshold = 10.0;
        n.decay_rate = 0.0;
        n.weights[0] = 2.0;
        n.membrane_potential = 2.0;
        net.stimulus_mode = StimulusMode::Signed;
        let mods = NeuroModulators::default();
        net.step(&[-1.0], &mods).unwrap();
        assert!((0.0..2.0).contains(&net.neurons[0].membrane_potential));
        assert_eq!(net.predictive_state, [PRED_ALPHA]);
        assert_eq!(net.input_spike_times, [1]);
        for _ in 0..3 {
            net.step(&[-1.0], &mods).unwrap();
        }
        assert_eq!(net.neurons[0].membrane_potential, 0.0);
        net.step(&[1.0], &mods).unwrap();
        assert!(net.neurons[0].membrane_potential > 0.0);
    }

    #[test]
    fn configured_inhibition_is_applied_once_and_checkpointed() {
        let net = SpikingNetwork::with_dimensions(2, 0, 0);
        let mut legacy = serde_json::to_value(&net).unwrap();
        legacy
            .as_object_mut()
            .unwrap()
            .remove("inhibition_strength");
        let mut net: SpikingNetwork = serde_json::from_value(legacy).unwrap();
        assert_eq!(net.inhibition_strength, 0.05);
        for strength in [0.0, 0.125] {
            net.inhibition_strength = strength;
            net = serde_json::from_value(serde_json::to_value(&net).unwrap()).unwrap();
            net.neurons[0].membrane_potential = 1.0;
            net.neurons[1].threshold = 1.0;
            net.neurons[1].membrane_potential = 0.5;
            assert_eq!(net.fire_and_inhibit(), [0]);
            assert_eq!(net.neurons[1].membrane_potential, 0.5 - strength);
        }
    }

    #[test]
    fn test_fire_and_inhibit_spares_firers_and_pulls_down_the_rest() {
        let mut network = SpikingNetwork::with_dimensions(4, 0, 1);
        network.global_step = 7;

        network.neurons[0].membrane_potential = 1.0;
        network.neurons[1].membrane_potential = 1.0;
        network.neurons[2].threshold = 0.5;
        network.neurons[3].threshold = 0.5;
        network.neurons[2].membrane_potential = 0.20;
        network.neurons[3].membrane_potential = 0.20;

        let spikes = network.fire_and_inhibit();

        assert_eq!(spikes, vec![0, 1]);
        assert!(network.neurons[0].last_spike && network.neurons[1].last_spike);
        assert!(!network.neurons[2].last_spike && !network.neurons[3].last_spike);
        assert_eq!(network.neurons[0].last_spike_time, 7);
        assert_eq!(network.neurons[0].membrane_potential, 0.0);
        assert!((network.neurons[2].membrane_potential - 0.15).abs() < 1e-6);
        assert!((network.neurons[3].membrane_potential - 0.15).abs() < 1e-6);
    }

    #[test]
    fn test_fire_and_inhibit_skips_when_nobody_spikes() {
        let mut network = SpikingNetwork::with_dimensions(3, 0, 1);
        for neuron in &mut network.neurons {
            neuron.threshold = 0.5;
            neuron.membrane_potential = 0.20;
        }

        let spikes = network.fire_and_inhibit();

        assert!(spikes.is_empty());
        for neuron in &network.neurons {
            assert!(!neuron.last_spike);
            assert!((neuron.membrane_potential - 0.20).abs() < 1e-6);
        }
    }

    #[test]
    fn test_step_input_mismatch_returns_error_and_preserves_state() {
        let mut network = SpikingNetwork::default();
        let modulators = NeuroModulators::default();
        let wrong = vec![0.5; network.num_channels - 1];
        let before = capture_network(&network);

        let result = network.step(&wrong, &modulators);

        assert_eq!(
            result,
            Err(StepError::InputLenMismatch {
                expected: network.num_channels,
                got: network.num_channels - 1
            })
        );
        assert_network_unchanged(&network, &before);
    }

    // --- global_step exhaustion (LIM-1227) ---

    /// Names every [`StepError`] variant in an exhaustive match so adding one
    /// breaks the build here and must be listed in [`all_step_error_variants`].
    #[expect(
        clippy::match_same_arms,
        reason = "one arm per variant is the point; collapsing them defeats the guard"
    )]
    fn assert_step_error_variants_exhaustive(e: &StepError) {
        match e {
            StepError::InputLenMismatch { .. } => {}
            StepError::NonFiniteStimulus { .. } => {}
            StepError::NonFiniteModulator { .. } => {}
            StepError::StepCounterExhausted { .. } => {}
            StepError::CheckpointShapeMismatch { .. } => {}
            StepError::NonFinitePredictiveState { .. } => {}
        }
    }

    fn all_step_error_variants() -> [StepError; 6] {
        [
            StepError::NonFinitePredictiveState {
                index: 1,
                class: NonFiniteClass::Nan,
            },
            StepError::InputLenMismatch {
                expected: 4,
                got: 2,
            },
            StepError::NonFiniteStimulus {
                index: 0,
                class: NonFiniteClass::Nan,
            },
            StepError::NonFiniteModulator {
                field: ModulatorField::Dopamine,
                class: NonFiniteClass::PosInfinity,
            },
            StepError::StepCounterExhausted {
                global_step: i64::MAX,
            },
            StepError::CheckpointShapeMismatch {
                field: ChannelVector::PredictiveState,
                expected: 4,
                got: 3,
            },
        ]
    }

    fn capture_engine(net: &SpikingNetwork) -> EngineSnapshot {
        EngineSnapshot {
            global_step: net.global_step,
            modulators: net.modulators,
            input_spike_times: net.input_spike_times.clone(),
            predictive_state: net.predictive_state.clone(),
            stdp_config: net.stdp_config,
            neurons: net.neurons.clone(),
            iz_neurons: net.iz_neurons.clone(),
        }
    }

    struct EngineSnapshot {
        global_step: i64,
        modulators: NeuroModulators,
        input_spike_times: Vec<i64>,
        predictive_state: Vec<f32>,
        stdp_config: RmStdpConfig,
        neurons: Vec<LifNeuron>,
        iz_neurons: Vec<IzhikevichNeuron>,
    }

    fn assert_engine_unchanged(before: &EngineSnapshot, net: &SpikingNetwork) {
        assert_eq!(before.global_step, net.global_step);
        assert_eq!(before.modulators, net.modulators);
        assert_eq!(before.input_spike_times, net.input_spike_times);
        assert_eq!(before.predictive_state, net.predictive_state);
        assert_eq!(before.stdp_config, net.stdp_config);
        assert_eq!(before.neurons.len(), net.neurons.len());
        for (a, b) in before.neurons.iter().zip(&net.neurons) {
            assert_eq!(a.membrane_potential, b.membrane_potential);
            assert_eq!(a.decay_rate, b.decay_rate);
            assert_eq!(a.threshold, b.threshold);
            assert_eq!(a.base_threshold, b.base_threshold);
            assert_eq!(a.last_spike, b.last_spike);
            assert_eq!(a.weights, b.weights);
            assert_eq!(a.last_spike_time, b.last_spike_time);
            assert_eq!(a.eligibility, b.eligibility);
            assert_eq!(a.refractory_steps, b.refractory_steps);
            assert_eq!(a.refractory_remaining, b.refractory_remaining);
        }
        assert_eq!(before.iz_neurons.len(), net.iz_neurons.len());
        for (a, b) in before.iz_neurons.iter().zip(&net.iz_neurons) {
            assert_eq!(a.v, b.v);
            assert_eq!(a.u, b.u);
            assert_eq!(a.last_spike_time, b.last_spike_time);
            assert_eq!(a.a, b.a);
            assert_eq!(a.b, b.b);
            assert_eq!(a.c, b.c);
            assert_eq!(a.d, b.d);
        }
    }

    #[test]
    fn step_counter_error_variants_render_distinct_messages() {
        let variants = all_step_error_variants();
        let messages: Vec<String> = variants.iter().map(ToString::to_string).collect();
        for (v, m) in variants.iter().zip(&messages) {
            assert_step_error_variants_exhaustive(v);
            assert!(!m.is_empty(), "{v:?} rendered an empty message");
        }
        let unique: BTreeSet<&str> = messages.iter().map(String::as_str).collect();
        assert_eq!(
            unique.len(),
            messages.len(),
            "each StepError variant must render a distinct message, got {messages:?}"
        );
    }

    #[test]
    fn step_counter_at_i64_max_minus_one_completes_and_stamps_max() {
        // The last legal tick: incrementing MAX-1 is defined in both debug
        // (no overflow panic) and release (no wrap). Spike times land on
        // i64::MAX, never on the -1 sentinel.
        let mut network = SpikingNetwork::with_dimensions(1, 1, 1);
        network.global_step = i64::MAX - 1;
        network.neurons[0].membrane_potential = 10.0;
        network.neurons[0].threshold = 0.05;
        let modulators = NeuroModulators::default();

        let spikes = network
            .step(&[0.0], &modulators)
            .expect("MAX-1 must still tick");

        assert_eq!(network.global_step, i64::MAX);
        assert_eq!(spikes, vec![0]);
        assert_eq!(network.neurons[0].last_spike_time, i64::MAX);
        assert_ne!(network.neurons[0].last_spike_time, -1);
        assert_eq!(
            network.input_spike_times[0], -1,
            "zero stimulus must leave the never-spiked sentinel in place"
        );
    }

    #[test]
    fn step_counter_exhausted_is_reported_without_mutating_state() {
        // Reachable from a restored checkpoint or a public-field write.
        // Incrementing past i64::MAX would panic in debug and wrap to i64::MIN
        // in release, which would make every later last_spike_time comparison
        // collide with the never-spiked class of timestamps.
        let mut network = SpikingNetwork::with_dimensions(2, 1, 2);
        network.global_step = i64::MAX;
        network.predictive_state = vec![0.25, 0.5];
        network.neurons[0].membrane_potential = 0.4;
        network.neurons[0].eligibility[0].value = 0.3;
        network.iz_neurons[0].v = -40.0;
        let modulators = NeuroModulators {
            dopamine: 0.9,
            ..Default::default()
        };
        let before = capture_engine(&network);

        let err = network.step(&[1.0, 1.0], &modulators).unwrap_err();

        assert_eq!(
            err,
            StepError::StepCounterExhausted {
                global_step: i64::MAX
            }
        );
        assert!(err.to_string().contains("cannot advance"));
        assert_engine_unchanged(&before, &network);
        assert_eq!(network.neurons[0].last_spike_time, -1);
        assert_eq!(network.input_spike_times, vec![-1, -1]);
    }

    #[test]
    fn step_counter_exhausted_checkpoint_still_deserializes() {
        // Exhaustion is recoverable at the checkpoint boundary: serde must
        // still load i64::MAX so the network can be inspected or reset.
        // Validation does *not* reject the state on the way in.
        let mut network = SpikingNetwork::with_dimensions(1, 1, 1);
        network.global_step = i64::MAX;
        let json = serde_json::to_value(&network).expect("network serializes");
        let mut restored: SpikingNetwork =
            serde_json::from_value(json).expect("exhausted checkpoint still deserializes");
        assert_eq!(restored.global_step, i64::MAX);

        let before = capture_engine(&restored);
        let err = restored
            .step(&[0.0], &NeuroModulators::default())
            .unwrap_err();
        assert_eq!(
            err,
            StepError::StepCounterExhausted {
                global_step: i64::MAX
            }
        );
        assert_engine_unchanged(&before, &restored);
    }

    #[test]
    fn step_counter_preserves_never_spiked_sentinel() {
        let mut network = SpikingNetwork::with_dimensions(1, 1, 1);
        network.global_step = i64::MAX - 1;
        assert_eq!(network.neurons[0].last_spike_time, -1);
        assert_eq!(network.input_spike_times[0], -1);

        network
            .step(&[0.0], &NeuroModulators::default())
            .expect("MAX-1 must still tick");

        assert_eq!(network.global_step, i64::MAX);
        assert_eq!(
            network.neurons[0].last_spike_time, -1,
            "a silent neuron must keep the never-spiked sentinel at the boundary"
        );
        assert_eq!(network.input_spike_times[0], -1);
    }

    #[test]
    fn step_counter_rstdp_delta_at_i64_max_does_not_overflow() {
        // The last legal tick stamps a pre spike at i64::MAX. A planted post
        // 20 steps earlier keeps Δt inside the kernel's numeric range so the
        // depression is observable. Δt is computed in i128 so a wrapping pair
        // cannot overflow independently of the counter increment.
        assert_eq!(0i64.checked_sub(i64::MAX), Some(-i64::MAX));

        let mut network = SpikingNetwork::with_dimensions(1, 1, 1);
        network.global_step = i64::MAX - 1;
        network.neurons[0].weights = vec![0.0];
        network.neurons[0].last_spike_time = i64::MAX - 20;
        let no_reward = NeuroModulators::default();

        network
            .step(&[1.0], &no_reward)
            .expect("MAX-1 must still tick");

        assert_eq!(network.global_step, i64::MAX);
        assert_eq!(network.input_spike_times[0], i64::MAX);
        assert_eq!(
            network.neurons[0].last_spike_time,
            i64::MAX - 20,
            "must not have fired"
        );
        assert!(
            network.neurons[0].eligibility[0].value < 0.0,
            "post-before-pre at the i64::MAX boundary is depression, got {}",
            network.neurons[0].eligibility[0].value
        );
        assert!(network.neurons[0].eligibility[0].value.is_finite());
    }

    #[test]
    fn step_counter_rstdp_same_step_coincidence_at_i64_max() {
        let mut network = SpikingNetwork::with_dimensions(1, 1, 1);
        network.global_step = i64::MAX - 1;
        network.neurons[0].weights = vec![0.0];
        network.neurons[0].membrane_potential = 10.0;
        network.neurons[0].threshold = 0.05;

        network
            .step(&[1.0], &NeuroModulators::default())
            .expect("MAX-1 must still tick");

        assert_eq!(network.global_step, i64::MAX);
        assert_eq!(network.input_spike_times[0], i64::MAX);
        assert_eq!(network.neurons[0].last_spike_time, i64::MAX);
        assert!(
            network.neurons[0].eligibility[0].value > 0.0,
            "pre and post both at i64::MAX is Δt = 0 potentiation, got {}",
            network.neurons[0].eligibility[0].value
        );
        assert!(network.neurons[0].eligibility[0].value.is_finite());
    }

    #[test]
    fn step_counter_rstdp_skips_sentinel_pairs() {
        // A -1 timestamp is "never spiked", not a legal Δt operand. Even at
        // i64::MAX the engine must not treat it as a coincidence.
        let mut network = SpikingNetwork::with_dimensions(1, 1, 1);
        network.global_step = i64::MAX - 1;
        network.neurons[0].weights = vec![0.0];
        network.neurons[0].last_spike_time = -1;
        network.neurons[0].eligibility[0].value = 0.0;

        network
            .step(&[1.0], &NeuroModulators::default())
            .expect("MAX-1 must still tick");

        assert_eq!(network.input_spike_times[0], i64::MAX);
        assert_eq!(network.neurons[0].last_spike_time, -1);
        assert_eq!(
            network.neurons[0].eligibility[0].value, 0.0,
            "a never-spiked post must not accumulate against a pre at i64::MAX"
        );
    }

    #[test]
    fn step_counter_rstdp_skips_wrapped_negative_timestamps() {
        // A deserialized wrap (`i64::MIN`) must not reach `post - pre`, which
        // would overflow independently of the counter increment.
        let mut network = SpikingNetwork::with_dimensions(1, 1, 1);
        network.global_step = i64::MAX - 1;
        network.neurons[0].weights = vec![0.0];
        network.neurons[0].last_spike_time = i64::MIN;
        network.neurons[0].eligibility[0].value = 0.0;

        network
            .step(&[1.0], &NeuroModulators::default())
            .expect("MAX-1 must still tick");

        assert_eq!(network.input_spike_times[0], i64::MAX);
        assert_eq!(network.neurons[0].last_spike_time, i64::MIN);
        assert_eq!(
            network.neurons[0].eligibility[0].value, 0.0,
            "a wrapped-negative post must not participate in Δt"
        );
    }

    #[test]
    fn step_counter_rejects_negative_global_step() {
        // A caller-written or deserialized negative counter must not tick:
        // incrementing -2 stamps the -1 no-spike sentinel, and incrementing
        // i64::MIN is still a negative timestamp. Rejected before mutation.
        for bad in [-1_i64, -2, i64::MIN] {
            let mut network = SpikingNetwork::with_dimensions(1, 1, 1);
            network.global_step = bad;
            network.neurons[0].membrane_potential = 0.4;
            let modulators = NeuroModulators {
                dopamine: 0.9,
                ..Default::default()
            };
            let before = capture_engine(&network);

            let err = network.step(&[1.0], &modulators).unwrap_err();

            assert_eq!(err, StepError::StepCounterExhausted { global_step: bad });
            assert_engine_unchanged(&before, &network);
            assert_eq!(network.neurons[0].last_spike_time, -1);
            assert_eq!(network.input_spike_times[0], -1);
        }
    }

    #[test]
    fn step_counter_checked_add_at_i64_max() {
        // The operation `step` uses. Identical with overflow checks on or off:
        // wrapping_add would yield i64::MIN, which is a negative timestamp.
        assert_eq!(i64::MAX.checked_add(1), None);
        assert_eq!((i64::MAX - 1).checked_add(1), Some(i64::MAX));
        assert_eq!(i64::MAX.wrapping_add(1), i64::MIN);
        assert_ne!(
            i64::MIN,
            -1,
            "wrap is not the never-spiked sentinel, but both are negative"
        );
    }

    #[test]
    fn test_membrane_potentials() {
        let network = SpikingNetwork::default();
        let potentials = network.get_membrane_potentials();
        assert_eq!(potentials.len(), 16);
        for &p in &potentials {
            assert_eq!(p, 0.0);
        }
    }

    // --- Reward-gated STDP over eligibility traces (GH#72 / GH#73 / GH#74) ---

    /// Four LIF neurons over four channels, weights seeded so the L1
    /// renormalization pass in `step` is an exact no-op (`sum == WEIGHT_BUDGET`).
    /// That isolates weight movement caused by learning from weight movement
    /// caused by rescaling.
    fn rstdp_test_network() -> SpikingNetwork {
        const CHANNELS: usize = 4;
        let mut network = SpikingNetwork::with_dimensions(4, 1, CHANNELS);
        let seed = WEIGHT_BUDGET / CHANNELS as f32;
        for neuron in &mut network.neurons {
            neuron.weights = vec![seed; CHANNELS];
        }
        network
    }

    /// Channels 0 and 1 spike on every step (`|s| = 1.0` always wins the
    /// Bernoulli trial); channels 2 and 3 never spike (`|s| <= 0.01` skips the
    /// trial entirely). No RNG outcome is left to chance.
    const DRIVEN_AND_SILENT: [f32; 4] = [1.0, 1.0, 0.0, 0.0];

    #[test]
    fn test_traces_accumulate_without_dopamine_but_weights_hold() {
        let mut network = rstdp_test_network();
        let before = network.neurons[0].weights.clone();
        let no_reward = NeuroModulators::default();
        assert_eq!(no_reward.dopamine, 0.0);

        for _ in 0..25 {
            network
                .step(&DRIVEN_AND_SILENT, &no_reward)
                .expect("length matches");
        }

        // Learning is gated off, so not one weight moved...
        assert_eq!(network.neurons[0].weights, before);
        // ...but the driven synapses still banked the coincidences.
        assert!(
            network.neurons[0].eligibility[0].value > 0.0,
            "driven channel should hold a positive trace, got {}",
            network.neurons[0].eligibility[0].value
        );
        assert_eq!(network.neurons[0].eligibility[2].value, 0.0);
    }

    #[test]
    fn test_dopamine_converts_traces_into_weight_change() {
        let mut network = rstdp_test_network();
        let seed = network.neurons[0].weights[0];
        let reward = NeuroModulators {
            dopamine: 0.8,
            ..Default::default()
        };

        for _ in 0..25 {
            network
                .step(&DRIVEN_AND_SILENT, &reward)
                .expect("length matches");
        }

        for neuron in &network.neurons {
            assert!(
                neuron.weights[0] > seed && neuron.weights[1] > seed,
                "driven synapses should potentiate: {:?}",
                neuron.weights
            );
            assert!(
                neuron.weights[2] < seed && neuron.weights[3] < seed,
                "silent synapses should lose share of the L1 budget: {:?}",
                neuron.weights
            );
            assert!(neuron.eligibility[0].value > 0.0);
        }
    }

    #[test]
    fn test_weight_change_scales_with_dopamine_level() {
        let run = |dopamine: f32| {
            let mut network = rstdp_test_network();
            let modulators = NeuroModulators {
                dopamine,
                ..Default::default()
            };
            for _ in 0..25 {
                network
                    .step(&DRIVEN_AND_SILENT, &modulators)
                    .expect("length matches");
            }
            network.neurons[0].weights[0]
        };

        let weak = run(0.2);
        let strong = run(0.9);
        assert!(
            strong > weak,
            "more dopamine must buy more learning: {strong} vs {weak}"
        );
    }

    #[test]
    fn test_reward_pays_out_the_banked_trace_not_just_the_latest_spike() {
        let reward = NeuroModulators {
            dopamine: 0.8,
            ..Default::default()
        };

        // Bank ten steps of coincidences with reward switched off, then reward once.
        let mut banked = rstdp_test_network();
        let no_reward = NeuroModulators::default();
        for _ in 0..10 {
            banked
                .step(&DRIVEN_AND_SILENT, &no_reward)
                .expect("length matches");
        }
        let before_reward = banked.neurons[0].weights[0];
        banked
            .step(&DRIVEN_AND_SILENT, &reward)
            .expect("length matches");
        let banked_gain = banked.neurons[0].weights[0] - before_reward;

        // Identical reward on an identical step, with nothing banked behind it.
        let mut fresh = rstdp_test_network();
        let fresh_seed = fresh.neurons[0].weights[0];
        fresh
            .step(&DRIVEN_AND_SILENT, &reward)
            .expect("length matches");
        let fresh_gain = fresh.neurons[0].weights[0] - fresh_seed;

        assert!(banked_gain > 0.0 && fresh_gain > 0.0);
        assert!(
            banked_gain > 5.0 * fresh_gain,
            "the accumulated trace, not the latest coincidence alone, must drive \
             the update: {banked_gain} vs {fresh_gain}"
        );
    }

    #[test]
    fn test_trace_converts_on_a_step_with_no_new_coincidence() {
        // Two channels, weights summing to the L1 budget so renormalization
        // cannot manufacture the difference this test looks for.
        let mut network = SpikingNetwork::with_dimensions(1, 1, 2);
        network.neurons[0].weights = vec![WEIGHT_BUDGET / 2.0; 2];
        let seed = network.neurons[0].weights[0];
        // Credit earned earlier, on steps this network has no memory of beyond
        // the trace itself.
        network.neurons[0].eligibility[0].value = 0.5;

        // Zero stimuli: no pre spike is stamped, and with no drive (and no
        // prediction error to be surprised by) the neuron cannot fire either.
        let reward = NeuroModulators {
            dopamine: 0.9,
            ..Default::default()
        };
        network.step(&[0.0, 0.0], &reward).expect("length matches");

        assert_eq!(network.input_spike_times[0], -1, "no pre spike");
        assert_eq!(network.neurons[0].last_spike_time, -1, "no post spike");
        assert!(
            network.neurons[0].eligibility[0].value < 0.5,
            "the trace should have decayed, not grown"
        );
        assert!(
            network.neurons[0].weights[0] > seed,
            "deferred credit: reward converts the banked trace with no new spikes"
        );
        assert!(network.neurons[0].weights[0] > network.neurons[0].weights[1]);
    }
    #[test]
    fn test_zero_reward_rate_leaves_an_unconnected_synapse_at_zero() {
        // `reward_lr = 0.0` turns trace conversion off. A positive `w_min` must
        // not then stand in for it: with no update applied there is nothing to
        // clamp, and raising an unconnected synapse to the floor would let a
        // disabled learning rate change connectivity. The renormalization pass
        // would then scale that fabricated weight toward the budget.
        let mut network = SpikingNetwork::with_dimensions(1, 1, 2);
        network.neurons[0].weights = vec![0.0, WEIGHT_BUDGET];
        network.set_rm_stdp_config(RmStdpConfig {
            reward_lr: 0.0,
            w_min: 0.1,
            ..RmStdpConfig::default()
        });
        // Credit is banked, so the conversion branch is entered every step.
        network.neurons[0].eligibility[0].value = 0.5;

        let reward = NeuroModulators {
            dopamine: 0.9,
            ..Default::default()
        };
        for _ in 0..5 {
            network.step(&[0.0, 0.0], &reward).expect("length matches");
        }

        assert!(
            network.neurons[0].eligibility[0].value > 0.0,
            "the trace should still be banked, so the branch really ran"
        );
        assert_eq!(
            network.neurons[0].weights[0], 0.0,
            "a zero learning rate applied no update, so the floor must not connect this synapse"
        );
    }

    #[test]
    fn test_post_before_pre_drives_depression_and_respects_w_min() {
        let mut network = SpikingNetwork::with_dimensions(1, 1, 2);
        // Zero weights mean zero drive, so the neuron cannot fire and
        // `last_spike_time` keeps the post spike we plant here — strictly before
        // the pre spike that channel 0 emits on the step below.
        network.neurons[0].weights = vec![0.0, 0.0];
        network.neurons[0].last_spike_time = 0;
        let reward = NeuroModulators {
            dopamine: 0.9,
            ..Default::default()
        };

        network.step(&[1.0, 0.0], &reward).expect("length matches");

        assert_eq!(network.neurons[0].last_spike_time, 0, "must not have fired");
        assert!(
            network.neurons[0].eligibility[0].value < 0.0,
            "post-before-pre is depression, got {}",
            network.neurons[0].eligibility[0].value
        );
        assert_eq!(
            network.neurons[0].weights[0],
            network.stdp_config.weight_bounds().0,
            "depression must clamp at w_min, not go negative"
        );
    }
    #[test]
    fn test_rewarded_depression_does_not_connect_a_zero_weight_synapse() {
        // Depression on an unconnected synapse: `(0.0 + dw).clamp(w_min, w_max)`
        // with a negative `dw` and a positive floor returns `w_min`, so paying
        // out a negative trace would *create* the connection depression is
        // supposed to weaken. Skipping a zero update is not enough here -- `dw`
        // is genuinely non-zero, it just points the wrong way.
        let mut network = SpikingNetwork::with_dimensions(1, 1, 2);
        network.neurons[0].weights = vec![0.0, WEIGHT_BUDGET];
        network.set_rm_stdp_config(RmStdpConfig {
            w_min: 0.1,
            ..RmStdpConfig::default()
        });
        // Zero weight on channel 0 means no drive from it, so the neuron cannot
        // fire and keeps the post spike planted here -- strictly before the pre
        // spike channel 0 emits on the step below.
        network.neurons[0].last_spike_time = 0;
        let reward = NeuroModulators {
            dopamine: 0.9,
            ..Default::default()
        };

        network.step(&[1.0, 0.0], &reward).expect("length matches");

        assert_eq!(network.neurons[0].last_spike_time, 0, "must not have fired");
        assert!(
            network.neurons[0].eligibility[0].value < 0.0,
            "expected a depressing trace, got {}",
            network.neurons[0].eligibility[0].value
        );
        assert_eq!(
            network.neurons[0].weights[0], 0.0,
            "depression must not lift an unconnected synapse to the floor"
        );
    }
    #[test]
    fn test_depression_clamps_a_connected_synapse_at_w_min() {
        // The floor still binds wherever an update actually applies: a
        // *connected* synapse depressed past `w_min` stops there instead of
        // going negative. This is the other half of the test above, which
        // covers the synapse that must not be connected in the first place.
        let mut network = SpikingNetwork::with_dimensions(1, 1, 2);
        network.neurons[0].weights = vec![0.001, WEIGHT_BUDGET];
        network.neurons[0].eligibility[0].value = -0.5;
        let reward = NeuroModulators {
            dopamine: 0.9,
            ..Default::default()
        };

        // Zero stimuli: nothing spikes, so the banked trace is the only input
        // to the update and its sign is not in doubt.
        network.step(&[0.0, 0.0], &reward).expect("length matches");

        assert_eq!(
            network.neurons[0].weights[0],
            network.stdp_config.weight_bounds().0,
            "depression must clamp at w_min, not go negative"
        );
    }
    #[test]
    fn test_traces_past_the_last_channel_still_decay() {
        // Two channels, but a caller widened this neuron to four synapses. The
        // extra two have no input that could ever spike, so decay is all they
        // can do — and the per-channel loop stops before reaching them, which
        // left a planted trace frozen there across every step.
        let mut network = SpikingNetwork::with_dimensions(1, 1, 2);
        network.neurons[0].weights = vec![WEIGHT_BUDGET / 4.0; 4];
        network.neurons[0].eligibility = vec![EligibilityTrace::new(50.0); 4];
        network.neurons[0].eligibility[3].value = 0.5;

        let no_reward = NeuroModulators::default();
        for _ in 0..5 {
            network
                .step(&[0.0, 0.0], &no_reward)
                .expect("length matches");
        }

        let orphan = network.neurons[0].eligibility[3].value;
        assert!(
            orphan > 0.0 && orphan < 0.5,
            "a trace past the last channel should decay toward zero, got {orphan}"
        );
    }

    #[test]
    fn test_trace_decay_preserves_individual_taus_across_config_changes() {
        let mut network = SpikingNetwork::with_dimensions(1, 0, 3);
        network.neurons[0].weights = vec![0.0; 6];
        network.set_rm_stdp_config(RmStdpConfig {
            tau_eligibility: 80.0,
            ..RmStdpConfig::default()
        });
        network.neurons[0].eligibility = vec![
            EligibilityTrace {
                value: 0.5,
                tau: 80.0,
            },
            EligibilityTrace {
                value: -0.25,
                tau: 20.0,
            },
            EligibilityTrace {
                value: 0.75,
                tau: f32::NAN,
            },
            EligibilityTrace {
                value: -0.5,
                tau: 80.0,
            },
            EligibilityTrace {
                value: 0.25,
                tau: 0.0,
            },
            EligibilityTrace {
                value: 1.0,
                tau: f32::MIN_POSITIVE,
            },
        ];
        // Direct config assignment must not retau existing traces. The last
        // three traces are beyond the channel bank and still need decay.
        network.stdp_config.tau_eligibility = 50.0;
        let no_reward = NeuroModulators::default();
        network.step(&[0.0; 3], &no_reward).unwrap();
        for (trace, expected) in network.neurons[0].eligibility.iter().zip([
            0.4937889,
            -0.23780736,
            0.735149,
            -0.4937889,
            0.24504967,
            0.0,
        ]) {
            assert!((trace.value - expected).abs() < 1e-7, "{trace:?}");
        }

        // A setter takes effect on the very next step, including the orphans.
        network.set_rm_stdp_config(RmStdpConfig {
            tau_eligibility: 10.0,
            ..RmStdpConfig::default()
        });
        network.step(&[0.0; 3], &no_reward).unwrap();
        for (trace, expected) in network.neurons[0].eligibility.iter().zip([
            0.44679868,
            -0.215177,
            0.66519034,
            -0.44679868,
            0.22173011,
            0.0,
        ]) {
            assert!((trace.value - expected).abs() < 1e-7, "{trace:?}");
            assert_eq!(trace.tau, 10.0);
        }
    }

    #[test]
    fn test_one_spike_pair_is_counted_once_not_re_accumulated() {
        let mut network = SpikingNetwork::with_dimensions(1, 1, 1);
        network.neurons[0].weights = vec![0.0];
        network.neurons[0].last_spike_time = 0;
        let no_reward = NeuroModulators::default();

        // Step 1 stamps a pre spike; the planted post spike at t=0 precedes it.
        network.step(&[1.0], &no_reward).expect("length matches");
        let after_event = network.neurons[0].eligibility[0].value;
        assert!(after_event < 0.0);

        // Step 2 has no stimulus, so neither side spikes: the stale pair must
        // not be re-counted, leaving pure decay toward zero.
        network.step(&[0.0], &no_reward).expect("length matches");
        let after_quiet = network.neurons[0].eligibility[0].value;

        assert!(
            after_quiet > after_event && after_quiet < 0.0,
            "expected decay toward zero, got {after_event} -> {after_quiet}"
        );
    }

    #[test]
    fn test_reset_clears_eligibility_traces() {
        let mut network = rstdp_test_network();
        let reward = NeuroModulators {
            dopamine: 0.8,
            ..Default::default()
        };
        for _ in 0..10 {
            network
                .step(&DRIVEN_AND_SILENT, &reward)
                .expect("length matches");
        }
        assert!(network.neurons[0].eligibility[0].value > 0.0);

        network.reset();

        for neuron in &network.neurons {
            assert!(neuron.eligibility.iter().all(|t| t.value == 0.0));
            // `tau` survives a reset; only the accumulated value is cleared.
            assert!(
                neuron
                    .eligibility
                    .iter()
                    .all(|t| t.tau == network.stdp_config.tau_eligibility)
            );
        }
    }

    #[test]
    fn signed_stimulus_separates_inhibitory_drive_from_input_bookkeeping() {
        fn network(mode: StimulusMode) -> SpikingNetwork {
            let mut net = SpikingNetwork::with_dimensions(3, 0, 1);
            net.stimulus_mode = mode;
            net.stdp_config.renormalize_weights = false;
            for (neuron, weight) in net.neurons.iter_mut().zip([1.0, 0.0, -1.0]) {
                neuron.pinned = true;
                neuron.threshold = 2.0;
                neuron.decay_rate = 0.0;
                neuron.membrane_potential = 0.75;
                neuron.weights[0] = weight;
            }
            net
        }

        let mut signed = network(StimulusMode::Signed);
        let mut magnitude = network(StimulusMode::Magnitude);
        let mut signed_rng = StdRng::seed_from_u64(1566);
        let mut magnitude_rng = StdRng::seed_from_u64(1566);
        let mods = NeuroModulators::default();
        for current in [-0.5, f32::MIN] {
            assert!(
                signed
                    .step_with_rng(&[current], &mods, &mut signed_rng)
                    .unwrap()
                    .is_empty()
            );
            assert!(
                magnitude
                    .step_with_rng(&[current], &mods, &mut magnitude_rng)
                    .unwrap()
                    .is_empty()
            );
            assert_eq!(signed.predictive_state, magnitude.predictive_state);
            assert_eq!(signed.input_spike_times, magnitude.input_spike_times);
            assert!(signed.neurons[0].membrane_potential < 0.75);
            assert_eq!(signed.neurons[1].membrane_potential, 0.75);
            assert_eq!(
                signed.neurons[2].membrane_potential,
                signed.neurons[0].membrane_potential
            );
            assert!(magnitude.neurons[0].membrane_potential > 0.75);
        }
        assert_eq!(
            signed.neurons[0].membrane_potential.to_bits(),
            0.0f32.to_bits()
        );
        assert_eq!(signed_rng.next_u64(), magnitude_rng.next_u64());
    }

    #[test]
    fn signed_weight_magnitudes_survive_normal_steps_and_reward_learning() {
        for (dopamine, renormalize_weights) in [(0.0, true), (1.0, false)] {
            let make_net = |weight| {
                let mut net = SpikingNetwork::with_dimensions(1, 0, 2);
                net.stimulus_mode = StimulusMode::Signed;
                net.stdp_config.renormalize_weights = renormalize_weights;
                let neuron = &mut net.neurons[0];
                neuron.pinned = true;
                neuron.threshold = 0.1;
                neuron.decay_rate = 0.0;
                neuron.weights = vec![weight, 1.5];
                net
            };
            let mods = NeuroModulators {
                dopamine,
                ..NeuroModulators::default()
            };
            let mut edited = make_net(-1.0);
            let mut control = make_net(1.0);
            let mut edited_rng = StdRng::seed_from_u64(1566);
            let mut control_rng = StdRng::seed_from_u64(1566);

            // The first frame would previously delete the negative connection
            // during normalization or an R-STDP update; the next uses it again.
            for frame in [[-1.0, 1.0], [-1.0, 0.5]] {
                let spikes = edited
                    .step_with_rng(&frame, &mods, &mut edited_rng)
                    .unwrap();
                assert_eq!(
                    spikes,
                    control
                        .step_with_rng(&frame, &mods, &mut control_rng)
                        .unwrap()
                );
                assert_eq!(edited.neurons[0].weights, control.neurons[0].weights);
                assert_eq!(
                    edited.neurons[0].membrane_potential.to_bits(),
                    control.neurons[0].membrane_potential.to_bits()
                );
            }
            assert!(edited.neurons[0].weights[0] > 0.0);
            if renormalize_weights {
                assert_eq!(edited.neurons[0].weights.iter().sum::<f32>(), WEIGHT_BUDGET);
            }
        }
    }

    #[test]
    fn signed_floor_cannot_trigger_a_pinned_zero_threshold_spike() {
        let mut net = SpikingNetwork::with_dimensions(1, 0, 1);
        net.stimulus_mode = StimulusMode::Signed;
        let neuron = &mut net.neurons[0];
        neuron.pinned = true;
        neuron.threshold = 0.0;
        neuron.weights[0] = 2.0;
        let mods = NeuroModulators::default();
        let mut rng = StdRng::seed_from_u64(1566);

        assert!(
            net.step_with_rng(&[-1.0], &mods, &mut rng)
                .unwrap()
                .is_empty()
        );
        assert_eq!(
            net.neurons[0].membrane_potential.to_bits(),
            0.0_f32.to_bits()
        );
        assert_eq!(net.neurons[0].last_spike_time, -1);
        assert_eq!(net.step_with_rng(&[1.0], &mods, &mut rng).unwrap(), [0]);
    }

    #[test]
    fn signed_mode_round_trips_defaults_legacy_and_preserves_input_rejection() {
        let mut network = SpikingNetwork::with_dimensions(1, 0, 1);
        assert_eq!(network.stimulus_mode, StimulusMode::Magnitude);
        assert_eq!(
            SpikingNetwork::default().stimulus_mode,
            StimulusMode::Magnitude
        );
        network.stimulus_mode = StimulusMode::Signed;
        let mut json = serde_json::to_value(&network).unwrap();
        let mut restored: SpikingNetwork = serde_json::from_value(json.clone()).unwrap();
        assert_eq!(restored.stimulus_mode, StimulusMode::Signed);
        assert_eq!(
            restored.step_frozen(&[f32::NEG_INFINITY], &NeuroModulators::default()),
            Err(StepError::NonFiniteStimulus {
                index: 0,
                class: NonFiniteClass::NegInfinity
            })
        );
        assert_eq!(serde_json::to_value(&restored).unwrap(), json);
        restored.reset();
        assert_eq!(restored.stimulus_mode, StimulusMode::Signed);

        json.as_object_mut().unwrap().remove("stimulus_mode");
        let legacy: SpikingNetwork = serde_json::from_value(json).unwrap();
        assert_eq!(legacy.stimulus_mode, StimulusMode::Magnitude);
    }

    fn refractory_test_network(refractory_steps: u32) -> SpikingNetwork {
        let mut network = SpikingNetwork::with_dimensions(1, 0, 1);
        let neuron = &mut network.neurons[0];
        neuron.pinned = true;
        // Zero threshold proves the final blocked step cannot fire at reset.
        neuron.threshold = 0.0;
        neuron.weights[0] = 2.0;
        neuron.refractory_steps = refractory_steps;
        network
    }

    #[test]
    fn lateral_inhibition_uses_the_configured_strength_and_zero_skips_the_pass() {
        let mods = NeuroModulators::default();
        for (strength, expected_strength) in [
            (0.125, 0.125),
            (0.0, 0.0),
            (-0.0, 0.0),
            (0.05, 0.05),
            (-0.125, 0.05),
            (f32::NAN, 0.05),
            (f32::INFINITY, 0.05),
            (f32::NEG_INFINITY, 0.05),
        ] {
            let mut net = SpikingNetwork::with_dimensions(3, 0, 1);
            net.inhibition_strength = strength;
            for (neuron, potential) in net.neurons.iter_mut().zip([0.75, 0.375, -0.125]) {
                neuron.pinned = true;
                neuron.threshold = 0.5;
                neuron.decay_rate = 0.0;
                neuron.membrane_potential = potential;
            }
            let mut rng = StdRng::seed_from_u64(1567);
            assert_eq!(net.step_with_rng(&[0.0], &mods, &mut rng).unwrap(), [0]);
            assert_eq!(net.neurons[0].membrane_potential, 0.0);
            assert_eq!(net.neurons[1].membrane_potential, 0.375 - expected_strength);
            // Negative membrane is allowed in magnitude mode. Zero must skip
            // even the pass's floor, rather than subtract zero then clamp.
            let expected = if expected_strength > 0.0 { 0.0 } else { -0.125 };
            assert_eq!(net.neurons[2].membrane_potential, expected);
        }
    }

    #[test]
    fn inhibition_strength_round_trips_and_legacy_defaults_match() {
        let mut net = SpikingNetwork::with_dimensions(2, 0, 1);
        assert_eq!(net.inhibition_strength, 0.05);
        assert_eq!(SpikingNetwork::default().inhibition_strength, 0.05);
        net.inhibition_strength = 0.125;
        let mut json = serde_json::to_value(&net).unwrap();
        let mut restored: SpikingNetwork = serde_json::from_value(json.clone()).unwrap();
        assert_eq!(restored.inhibition_strength, 0.125);
        restored.reset();
        assert_eq!(restored.inhibition_strength, 0.125);

        let strength = json
            .as_object_mut()
            .unwrap()
            .remove("inhibition_strength")
            .unwrap();
        let mut alternate = json.clone();
        alternate["lateral_inhibition_strength"] = strength;
        let restored: SpikingNetwork = serde_json::from_value(alternate).unwrap();
        assert_eq!(restored.inhibition_strength, 0.125);

        let legacy: SpikingNetwork = serde_json::from_value(json).unwrap();
        assert_eq!(legacy.inhibition_strength, 0.05);
    }

    #[test]
    fn invalid_inhibition_strength_saves_and_restores_its_effective_default() {
        let mods = NeuroModulators::default();
        for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.125] {
            let mut net = SpikingNetwork::with_dimensions(2, 0, 1);
            net.inhibition_strength = invalid;
            for (neuron, potential) in net.neurons.iter_mut().zip([0.75, 0.375]) {
                neuron.pinned = true;
                neuron.threshold = 0.5;
                neuron.decay_rate = 0.0;
                neuron.membrane_potential = potential;
            }

            let json = serde_json::to_string(&net).unwrap();
            let mut restored: SpikingNetwork = serde_json::from_str(&json).unwrap();
            assert_eq!(restored.inhibition_strength, 0.05);
            assert_eq!(
                net.inhibition_strength.to_bits(),
                invalid.to_bits(),
                "serialization must not mutate the live configuration"
            );
            let mut rng = StdRng::seed_from_u64(1567);
            assert_eq!(
                restored.step_with_rng(&[0.0], &mods, &mut rng).unwrap(),
                [0]
            );
            assert_eq!(restored.neurons[1].membrane_potential, 0.375 - 0.05);
        }
    }

    #[test]
    fn refractory_countdown_gates_exactly_the_configured_number_of_steps() {
        for period in [0, 1, 3] {
            let mut network = refractory_test_network(period);
            let mods = NeuroModulators::default();
            let mut rng = StdRng::seed_from_u64(1565);
            let mut last_spike_time = -1;

            for tick in 1..=10 {
                let fired = (tick - 1) % i64::from(period + 1) == 0;
                let spikes = network.step_with_rng(&[1.0], &mods, &mut rng).unwrap();
                assert_eq!(spikes.as_slice(), if fired { &[0][..] } else { &[] });
                if fired {
                    last_spike_time = tick;
                }
                let neuron = &network.neurons[0];
                assert_eq!(neuron.membrane_potential, 0.0);
                assert_eq!(neuron.last_spike, fired);
                assert_eq!(neuron.last_spike_time, last_spike_time);
            }
        }
    }

    #[test]
    fn refractory_step_resets_a_hand_edited_membrane_before_firing() {
        let mut network = refractory_test_network(2);
        let mods = NeuroModulators::default();
        assert_eq!(network.step(&[1.0], &mods).unwrap(), [0]);
        network.neurons[0].membrane_potential = 1.0;

        assert!(network.step(&[1.0], &mods).unwrap().is_empty());
        assert_eq!(
            network.neurons[0].membrane_potential.to_bits(),
            0.0_f32.to_bits()
        );
        assert_eq!(network.neurons[0].refractory_remaining, 1);
        assert_eq!(network.neurons[0].last_spike_time, 1);
    }

    #[test]
    fn frozen_entry_points_restore_the_refractory_countdown() {
        for seed in [None, Some(1565)] {
            let mut network = refractory_test_network(2);
            let mods = NeuroModulators::default();
            let mut rng = StdRng::seed_from_u64(seed.unwrap_or(0));
            let mut frozen_step = |network: &mut SpikingNetwork| {
                if seed.is_some() {
                    network.step_frozen_with_rng(&[1.0], &mods, &mut rng)
                } else {
                    network.step_frozen(&[1.0], &mods)
                }
                .unwrap()
            };

            assert_eq!(frozen_step(&mut network), [0]);
            assert_eq!(network.neurons[0].refractory_remaining, 0);
            assert_eq!(network.neurons[0].last_spike_time, 1);
            assert_eq!(network.step(&[1.0], &mods).unwrap(), [0]);
            assert!(frozen_step(&mut network).is_empty());
            assert_eq!(network.neurons[0].refractory_remaining, 2);
            assert_eq!(network.neurons[0].last_spike_time, 2);
        }
    }

    #[test]
    fn refractory_checkpoint_round_trips_and_reset_clears_only_the_countdown() {
        let mut network = refractory_test_network(3);
        let mods = NeuroModulators::default();
        network.step(&[1.0], &mods).unwrap();
        let mut json = serde_json::to_value(&network).unwrap();
        let mut restored: SpikingNetwork = serde_json::from_value(json.clone()).unwrap();

        assert_eq!(restored.neurons[0].refractory_steps, 3);
        assert_eq!(restored.neurons[0].refractory_remaining, 3);
        assert!(restored.step(&[1.0], &mods).unwrap().is_empty());
        assert_eq!(restored.neurons[0].refractory_remaining, 2);
        restored.reset();
        assert_eq!(restored.neurons[0].refractory_remaining, 0);
        assert_eq!(restored.neurons[0].refractory_steps, 3);
        assert_eq!(restored.step(&[1.0], &mods).unwrap(), [0]);

        let legacy_neuron = json["neurons"][0].as_object_mut().unwrap();
        legacy_neuron.remove("refractory_steps");
        legacy_neuron.remove("refractory_remaining");
        let mut old: SpikingNetwork = serde_json::from_value(json).unwrap();
        assert_eq!(old.neurons[0].refractory_steps, 0);
        assert_eq!(old.neurons[0].refractory_remaining, 0);
        assert_eq!(old.step(&[1.0], &mods).unwrap(), [0]);
    }

    // --- Pinned neurons opt out of the per-step retune (#207) ------------

    #[test]
    fn test_pinned_neurons_keep_user_set_decay_and_threshold_across_steps() {
        // Distinct per-neuron leak and thresholds, including values outside
        // the retune clamp range [0.05, 0.50], under strongly non-default
        // modulators that would otherwise overwrite all of them every step.
        let user_params = [(0.03_f32, 0.02_f32), (0.21, 0.75), (0.09, 0.33)];
        let mut network = SpikingNetwork::with_dimensions(4, 1, 2);
        for (neuron, &(decay, threshold)) in network.neurons.iter_mut().zip(&user_params) {
            neuron.decay_rate = decay;
            neuron.threshold = threshold;
            neuron.weights = vec![0.6, 0.6];
            neuron.pinned = true;
        }
        // Neuron 3 stays unpinned as an in-network control.
        network.neurons[3].weights = vec![0.6, 0.6];
        network.neurons[3].decay_rate = 0.03;
        network.neurons[3].threshold = 0.02;
        let modulators = NeuroModulators {
            dopamine: 1.0,
            serotonin: 0.4,
            acetylcholine: 1.0,
            norepinephrine: 0.6,
        };
        let mut rng = StdRng::seed_from_u64(207);
        let mut pinned_spikes = 0;

        for _ in 0..50 {
            let spikes = network
                .step_with_rng(&[0.9, 0.8], &modulators, &mut rng)
                .expect("finite, length matches");
            pinned_spikes += spikes.iter().filter(|&&i| i < 3).count();
            for (neuron, &(decay, threshold)) in network.neurons.iter().zip(&user_params) {
                assert_eq!(neuron.decay_rate.to_bits(), decay.to_bits());
                assert_eq!(neuron.threshold.to_bits(), threshold.to_bits());
            }
        }
        assert!(
            pinned_spikes > 0,
            "pinned neurons must still integrate and fire"
        );

        // The unpinned control is still retuned: acetylcholine target decay
        // and a threshold inside the clamp range.
        let control = &network.neurons[3];
        assert_eq!(control.decay_rate, 0.15 - 0.05 * modulators.acetylcholine);
        assert!((0.05..=0.50).contains(&control.threshold));
    }

    #[test]
    fn test_unpinned_retune_still_clamps_threshold_with_dopamine_silent() {
        // Default behavior is unchanged: with default modulators the soft
        // update is a no-op, yet decay is reassigned and the constructor
        // threshold (0.02) is clamped up to 0.05 on the first step.
        let mut network = SpikingNetwork::with_dimensions(1, 1, 1);
        assert!(!network.neurons[0].pinned);
        network.neurons[0].decay_rate = 0.03;
        assert_eq!(network.neurons[0].threshold, 0.02);

        network
            .step(&[0.0], &NeuroModulators::default())
            .expect("length matches");

        assert_eq!(network.neurons[0].decay_rate, 0.15);
        assert_eq!(network.neurons[0].threshold, 0.05);
    }

    #[test]
    fn test_pinned_neuron_matches_frozen_step_and_round_trips() {
        let mut network = SpikingNetwork::with_dimensions(1, 1, 1);
        network.neurons[0].decay_rate = 0.04;
        network.neurons[0].threshold = 0.8;
        network.neurons[0].pinned = true;
        let modulators = NeuroModulators {
            dopamine: 1.0,
            acetylcholine: 1.0,
            ..Default::default()
        };
        network
            .step_frozen(&[0.5], &modulators)
            .expect("length matches");
        assert_eq!(network.neurons[0].decay_rate, 0.04);
        assert_eq!(network.neurons[0].threshold, 0.8);

        let json = serde_json::to_string(&network).expect("serializes");
        let mut restored: SpikingNetwork = serde_json::from_str(&json).expect("deserializes");
        assert!(restored.neurons[0].pinned);
        assert_eq!(restored.neurons[0].decay_rate, 0.04);
        assert_eq!(restored.neurons[0].threshold, 0.8);
        restored.step(&[0.5], &modulators).expect("length matches");
        assert_eq!(restored.neurons[0].decay_rate, 0.04);
        assert_eq!(restored.neurons[0].threshold, 0.8);

        // A checkpoint written before the field existed loads unpinned.
        let mut state = serde_json::to_value(&network).expect("serializes");
        state["neurons"][0]
            .as_object_mut()
            .expect("neuron is a JSON object")
            .remove("pinned");
        let mut old: SpikingNetwork = serde_json::from_value(state).expect("older checkpoint");
        assert!(!old.neurons[0].pinned);
        old.step(&[0.0], &modulators).expect("length matches");
        assert_eq!(
            old.neurons[0].decay_rate,
            0.15 - 0.05 * modulators.acetylcholine
        );
        let retuned = old.neurons[0].threshold;
        assert!(retuned != 0.8 && (0.05..=0.50).contains(&retuned));
    }

    #[test]
    fn test_reset_starts_a_clean_episode_without_reconfiguring_neurons_or_weights() {
        // A reset discards only episode-scoped dynamics. It must not turn a
        // trained, retuned network back into its constructor configuration.
        let mut network = SpikingNetwork::with_dimensions(1, 1, 1);
        network.neurons[0].weights = vec![0.75];
        network.neurons[0].threshold = 0.31;
        network.neurons[0].decay_rate = 0.07;
        let modulators = NeuroModulators {
            dopamine: 1.0,
            ..Default::default()
        };

        network
            .step(&[1.0], &modulators)
            .expect("real activity advances both banks");
        assert_ne!(network.iz_neurons[0].v, network.iz_neurons[0].c);
        assert_ne!(
            network.iz_neurons[0].u,
            network.iz_neurons[0].b * network.iz_neurons[0].c
        );
        let learned_weights = network.neurons[0].weights.clone();
        let current_threshold = network.neurons[0].threshold;
        let current_decay = network.neurons[0].decay_rate;

        network.neurons[0].membrane_potential = 0.4;
        network.neurons[0].last_spike = true;
        network.neurons[0].last_spike_time = 1;
        network.iz_neurons[0].last_spike_time = 1;
        network.global_step = i64::MAX;

        network.reset();

        assert_eq!(network.global_step, 0);
        assert_eq!(network.input_spike_times, vec![-1]);
        assert_eq!(network.predictive_state, vec![0.0]);
        assert_eq!(network.modulators, NeuroModulators::default());

        let lif = &network.neurons[0];
        assert_eq!(lif.membrane_potential, 0.0);
        assert!(!lif.last_spike);
        assert_eq!(lif.last_spike_time, -1);
        assert_eq!(lif.threshold, current_threshold);
        assert_eq!(lif.decay_rate, current_decay);
        assert_eq!(lif.weights, learned_weights);

        let iz = &network.iz_neurons[0];
        assert_eq!(iz.v, iz.c);
        assert_eq!(iz.u, iz.b * iz.c);
        assert_eq!(iz.last_spike_time, -1);
    }

    #[test]
    fn test_set_rm_stdp_config_normalizes_what_it_stores() {
        let mut network = rstdp_test_network();

        network.set_rm_stdp_config(RmStdpConfig {
            tau_eligibility: f32::NAN,
            reward_lr: f32::INFINITY,
            w_min: 1.5,
            w_max: 0.2, // reversed
            renormalize_weights: true,
        });

        // The setter installs guarded values rather than storing nonsense and
        // working around it at every read.
        assert_eq!(network.stdp_config, RmStdpConfig::default());
        for neuron in &network.neurons {
            assert!(
                neuron
                    .eligibility
                    .iter()
                    .all(|t| t.tau == RmStdpConfig::default().tau_eligibility)
            );
        }

        // The switch has no invalid values to guard, so it passes through
        // untouched: opting out must not be silently flipped back on.
        network.set_rm_stdp_config(RmStdpConfig {
            tau_eligibility: f32::NAN,
            reward_lr: f32::INFINITY,
            w_min: 1.5,
            w_max: 0.2, // reversed
            renormalize_weights: false,
        });
        assert_eq!(
            network.stdp_config,
            RmStdpConfig {
                renormalize_weights: false,
                ..RmStdpConfig::default()
            }
        );
    }

    #[test]
    fn test_set_rm_stdp_config_retaus_existing_traces() {
        let mut network = rstdp_test_network();
        let config = RmStdpConfig {
            tau_eligibility: 100.0,
            reward_lr: 0.02,
            w_min: 0.1,
            w_max: 1.5,
            renormalize_weights: false,
        };

        network.set_rm_stdp_config(config);

        assert_eq!(network.stdp_config, config);
        for neuron in &network.neurons {
            assert!(neuron.eligibility.iter().all(|t| t.tau == 100.0));
        }
    }

    #[test]
    fn test_default_bounds_keep_the_l1_sum_on_budget() {
        let mut network = rstdp_test_network();
        let reward = NeuroModulators {
            dopamine: 0.9,
            ..Default::default()
        };

        for _ in 0..40 {
            network
                .step(&DRIVEN_AND_SILENT, &reward)
                .expect("length matches");
        }

        for neuron in &network.neurons {
            let total: f32 = neuron.weights.iter().sum();
            assert!(
                (total - WEIGHT_BUDGET).abs() < 1e-4,
                "the default clamp cannot bind, so the budget holds: got {total}"
            );
        }
    }

    #[test]
    fn test_configured_bounds_take_precedence_over_the_l1_budget() {
        // Four channels capped at 0.4 cannot reach the budget of 2.0 — the
        // documented precedence is that the bound wins and the sum sits under.
        let mut network = rstdp_test_network();
        network.set_rm_stdp_config(RmStdpConfig {
            w_max: 0.4,
            ..RmStdpConfig::default()
        });
        let reward = NeuroModulators {
            dopamine: 1.0,
            ..Default::default()
        };

        for _ in 0..40 {
            network
                .step(&DRIVEN_AND_SILENT, &reward)
                .expect("length matches");
        }

        for neuron in &network.neurons {
            assert!(
                neuron.weights.iter().all(|&w| w <= 0.4 + 1e-6),
                "weights must respect the configured w_max: {:?}",
                neuron.weights
            );
            let total: f32 = neuron.weights.iter().sum();
            assert!(
                total < WEIGHT_BUDGET,
                "a binding w_max holds the L1 sum under budget: got {total}"
            );
        }
    }

    #[test]
    fn test_non_finite_reward_lr_cannot_poison_weights() {
        // A NaN weight would survive forever: renormalization skips a neuron
        // whose total is not `> 1e-6`, and `NaN > 1e-6` is false.
        let mut network = rstdp_test_network();
        network.stdp_config.reward_lr = f32::NAN;
        let reward = NeuroModulators {
            dopamine: 0.9,
            ..Default::default()
        };

        for _ in 0..10 {
            network
                .step(&DRIVEN_AND_SILENT, &reward)
                .expect("length matches");
        }

        for neuron in &network.neurons {
            assert!(
                neuron.weights.iter().all(|w| w.is_finite()),
                "a non-finite reward_lr must not poison weights: {:?}",
                neuron.weights
            );
        }
    }

    #[test]
    fn test_positive_w_min_does_not_seed_a_blank_network() {
        // Blank weights are the documented neutral initialization. Bounds gate
        // weight *updates*; they do not fabricate synaptic weight where the
        // network deliberately has none.
        let mut network = SpikingNetwork::with_dimensions(2, 1, 4);
        network.set_rm_stdp_config(RmStdpConfig {
            w_min: 0.1,
            ..RmStdpConfig::default()
        });
        let reward = NeuroModulators {
            dopamine: 0.9,
            ..Default::default()
        };

        for _ in 0..5 {
            network.step(&[1.0; 4], &reward).expect("length matches");
        }

        for neuron in &network.neurons {
            assert!(
                neuron.weights.iter().all(|&w| w == 0.0),
                "a positive w_min must not seed blank weights: {:?}",
                neuron.weights
            );
        }
    }

    #[test]
    fn test_positive_w_min_does_not_seed_untouched_zero_weights() {
        // A partially connected neuron: channel 0 carries the whole budget,
        // channel 1 is unconnected. The nonzero total clears the `> 1e-6` guard,
        // so this reaches the clamp that a fully blank network never does.
        let mut network = SpikingNetwork::with_dimensions(1, 1, 2);
        network.neurons[0].weights = vec![WEIGHT_BUDGET, 0.0];
        network.set_rm_stdp_config(RmStdpConfig {
            w_min: 0.1,
            ..RmStdpConfig::default()
        });
        let no_reward = NeuroModulators::default();

        network
            .step(&[0.0, 0.0], &no_reward)
            .expect("length matches");

        assert_eq!(
            network.neurons[0].weights[1], 0.0,
            "an unrewarded step must not conjure a connection out of w_min"
        );
        assert_eq!(network.neurons[0].weights[0], WEIGHT_BUDGET);
    }

    #[test]
    fn test_dopamine_silent_step_renormalizes_caller_edited_weights() {
        // While the dopamine-derived learning rate is ~0, `apply_stdp` cannot
        // write a weight, so the renormalization pass is the only plasticity
        // work left on the step. It still runs: `weights` is a public field
        // that callers and checkpoints can edit unseen, and the pass is what
        // polices those edits back onto the L1 budget. Skipping it on
        // unrewarded steps was considered and rejected (ADR 003) — this test
        // locks that decision.
        let mut network = SpikingNetwork::with_dimensions(1, 1, 4);
        // Double the budget, with unconnected channels that must stay
        // unconnected: total 4.0 -> scale 0.5 -> [1.5, 0.5, 0.0, 0.0].
        network.neurons[0].weights = vec![3.0, 1.0, 0.0, 0.0];
        let no_reward = NeuroModulators::default();

        network.step(&[0.0; 4], &no_reward).expect("length matches");

        let total: f32 = network.neurons[0].weights.iter().sum();
        assert!(
            (total - WEIGHT_BUDGET).abs() < 1e-5,
            "an unrewarded step must still police the L1 budget: got {total}"
        );
        assert!((network.neurons[0].weights[0] - 1.5).abs() < 1e-5);
        assert!((network.neurons[0].weights[1] - 0.5).abs() < 1e-5);
        assert_eq!(
            network.neurons[0].weights[2], 0.0,
            "an unconnected synapse must stay unconnected"
        );
        assert_eq!(network.neurons[0].weights[3], 0.0);
    }

    #[test]
    fn test_renormalize_opt_out_leaves_caller_weights_untouched_on_unrewarded_steps() {
        // The opt-out must be total, not a dopamine-silent skip: with the
        // flag `false` no Normal step rescales weights, so caller-chosen
        // magnitudes survive even a spiking, trace-accumulating step.
        let mut network = SpikingNetwork::with_dimensions(1, 1, 4);
        network.set_rm_stdp_config(RmStdpConfig {
            renormalize_weights: false,
            ..RmStdpConfig::default()
        });
        network.neurons[0].weights = vec![3.0, 1.0, 0.0, 0.0];
        let before = network.neurons[0].weights.clone();

        network
            .step(&[0.5, 0.5, 0.5, 0.5], &NeuroModulators::default())
            .expect("length matches");

        assert_eq!(
            network.neurons[0].weights, before,
            "an opted-out step must leave caller weights bit-identical"
        );
    }

    #[test]
    fn test_renormalize_opt_out_leaves_caller_weights_unscaled_on_rewarded_steps() {
        let mut network = SpikingNetwork::with_dimensions(1, 1, 2);
        network.set_rm_stdp_config(RmStdpConfig {
            renormalize_weights: false,
            ..RmStdpConfig::default()
        });
        // In bounds but off budget: total 1.8, where renormalization would
        // scale up to exactly 2.0. Channel 1 carries no input on any step, so
        // only channel 0 can move.
        network.neurons[0].weights = vec![1.2, 0.6];
        let reward = NeuroModulators {
            dopamine: 0.9,
            ..Default::default()
        };

        network.step(&[1.0, 0.0], &reward).expect("length matches");

        let w0 = network.neurons[0].weights[0];
        let total: f32 = network.neurons[0].weights.iter().sum();
        assert!(
            w0 > 1.2,
            "a rewarded step must still convert traces into weight: {w0}"
        );
        assert_eq!(
            network.neurons[0].weights[1], 0.6,
            "a silent channel's weight must not move"
        );
        assert!(
            (total - 1.8).abs() < 0.01,
            "a rewarded opted-out step must add the STDP delta, not rescale: {total}"
        );
        assert!(
            (total - WEIGHT_BUDGET).abs() > 1e-3,
            "no rewarded step may pull opted-out weights back onto the budget: {total}"
        );
    }

    #[test]
    fn test_explicit_renormalize_weights_restores_budget_zeroes_and_blank_neurons() {
        let mut network = SpikingNetwork::with_dimensions(2, 1, 4);
        network.set_rm_stdp_config(RmStdpConfig {
            renormalize_weights: false,
            ..RmStdpConfig::default()
        });
        // Neuron 0: double the budget with unconnected channels. Neuron 1:
        // deliberately blank — a blank neuron must not be scaled up.
        network.neurons[0].weights = vec![3.0, 1.0, 0.0, 0.0];
        let no_reward = NeuroModulators::default();

        network
            .step(&[0.5, 0.5, 0.5, 0.5], &no_reward)
            .expect("length matches");
        assert_eq!(
            network.neurons[0].weights,
            vec![3.0, 1.0, 0.0, 0.0],
            "opt-out steps must keep caller weights un-rescaled before the explicit pass"
        );

        // On-demand policing after the hand edit: one explicit pass restores
        // the budget, keeps unconnected synapses zero, leaves blanks blank.
        network.renormalize_weights();

        let total: f32 = network.neurons[0].weights.iter().sum();
        assert!(
            (total - WEIGHT_BUDGET).abs() < 1e-5,
            "the explicit pass must police the L1 budget: got {total}"
        );
        assert!((network.neurons[0].weights[0] - 1.5).abs() < 1e-5);
        assert!((network.neurons[0].weights[1] - 0.5).abs() < 1e-5);
        assert_eq!(network.neurons[0].weights[2], 0.0);
        assert_eq!(network.neurons[0].weights[3], 0.0);
        assert!(
            network.neurons[1].weights.iter().all(|&w| w == 0.0),
            "a blank neuron must stay blank under the explicit pass"
        );
    }

    #[test]
    fn test_explicit_renormalize_weights_honors_narrowed_bounds() {
        let mut network = SpikingNetwork::with_dimensions(1, 1, 2);
        network.set_rm_stdp_config(RmStdpConfig {
            renormalize_weights: false,
            w_max: 1.5,
            ..RmStdpConfig::default()
        });
        // Total 1.8 -> scale 1.111... -> channel 0 would land at 1.556, past
        // the narrowed w_max: the bound must win and leave the sum short.
        network.neurons[0].weights = vec![1.4, 0.4];

        network.renormalize_weights();

        assert_eq!(network.neurons[0].weights[0], 1.5);
        assert!(network.neurons[0].weights[1] > 0.4 && network.neurons[0].weights[1] < 0.45);
        let total: f32 = network.neurons[0].weights.iter().sum();
        assert!(
            (total - WEIGHT_BUDGET).abs() > 1e-3,
            "a binding bound must leave the sum off budget: {total}"
        );
    }

    #[test]
    fn test_pre_opt_out_checkpoint_loads_with_renormalization_enabled() {
        // Serialize a network that opted out, then strip the flag to mimic a
        // checkpoint written before the field existed.
        let mut network = SpikingNetwork::with_dimensions(1, 1, 2);
        network.stdp_config.renormalize_weights = false;
        let mut state = serde_json::to_value(&network).expect("network serializes");
        state["stdp_config"]
            .as_object_mut()
            .expect("stdp_config is a JSON object")
            .remove("renormalize_weights");

        let mut restored: SpikingNetwork =
            serde_json::from_value(state).expect("older checkpoint deserializes");
        assert!(
            restored.stdp_config.renormalize_weights,
            "a pre-opt-out checkpoint must keep renormalizing every step"
        );

        // And it behaves like the default: an off-budget edit is policed on
        // the very next step.
        restored.neurons[0].weights = vec![3.0, 1.0];
        restored
            .step(&[0.0, 0.0], &NeuroModulators::default())
            .expect("length matches");
        let total: f32 = restored.neurons[0].weights.iter().sum();
        assert!(
            (total - WEIGHT_BUDGET).abs() < 1e-5,
            "a restored pre-opt-out checkpoint must police the L1 budget: got {total}"
        );

        // An explicit opt-out survives the round trip.
        let round: SpikingNetwork =
            serde_json::from_str(&serde_json::to_string(&network).expect("serializes"))
                .expect("opted-out network round-trips");
        assert!(!round.stdp_config.renormalize_weights);
    }

    #[test]
    fn test_non_finite_tau_eligibility_neither_erases_nor_freezes_traces() {
        for bad_tau in [f32::NAN, f32::INFINITY, 0.0, -5.0] {
            let mut network = rstdp_test_network();
            network.set_rm_stdp_config(RmStdpConfig {
                tau_eligibility: bad_tau,
                ..RmStdpConfig::default()
            });
            let no_reward = NeuroModulators::default();

            for _ in 0..10 {
                network
                    .step(&DRIVEN_AND_SILENT, &no_reward)
                    .expect("length matches");
            }

            // The default tau is installed instead, so credit is neither wiped
            // (NaN) nor held forever (+inf): it banks like any other run.
            let trace = network.neurons[0].eligibility[0].value;
            assert!(
                trace > 0.0 && trace.is_finite(),
                "tau {bad_tau} should fall back to the default, got trace {trace}"
            );
            assert_eq!(
                network.neurons[0].eligibility[0].tau,
                RmStdpConfig::default().tau_eligibility
            );
        }
    }

    #[test]
    fn test_non_finite_trace_value_cannot_poison_weights() {
        // `EligibilityTrace::value` is public and deserializable, so a NaN can
        // arrive without ever passing through `accumulate`.
        let mut network = SpikingNetwork::with_dimensions(1, 1, 2);
        network.neurons[0].weights = vec![1.0, 1.0];
        network.neurons[0].eligibility[0].value = f32::NAN;
        network.neurons[0].eligibility[1].value = f32::INFINITY;
        let reward = NeuroModulators {
            dopamine: 0.9,
            ..Default::default()
        };

        for _ in 0..5 {
            network.step(&[1.0, 1.0], &reward).expect("length matches");
        }

        assert!(
            network.neurons[0].weights.iter().all(|w| w.is_finite()),
            "a non-finite trace must not poison weights: {:?}",
            network.neurons[0].weights
        );
        assert!(
            network.neurons[0]
                .eligibility
                .iter()
                .all(|t| t.value.is_finite()),
            "the trace itself should be cleared, not left non-finite"
        );
    }

    #[test]
    fn test_negative_w_min_cannot_make_weights_inhibitory() {
        // Ordered and finite, but inhibitory — unsupported by this crate. Left
        // unguarded, a rewarded depression drives weights negative and the L1
        // pass then skips the neuron forever, since a negative total never
        // satisfies its `> 1e-6` guard.
        let mut network = SpikingNetwork::with_dimensions(1, 1, 2);
        network.neurons[0].weights = vec![0.5, 0.5];
        network.set_rm_stdp_config(RmStdpConfig {
            w_min: -2.0,
            w_max: -1.0,
            ..RmStdpConfig::default()
        });
        let reward = NeuroModulators {
            dopamine: 0.9,
            ..Default::default()
        };

        for _ in 0..5 {
            network.step(&[1.0, 1.0], &reward).expect("length matches");
        }

        for neuron in &network.neurons {
            assert!(
                neuron.weights.iter().all(|&w| w >= 0.0),
                "weights must stay excitatory: {:?}",
                neuron.weights
            );
        }
        assert_eq!(network.stdp_config.weight_bounds(), (0.0, 2.0));
    }

    #[test]
    fn test_pre_0_6_state_without_new_fields_loads_and_steps() {
        let mut network = SpikingNetwork::with_dimensions(2, 1, 3);
        for neuron in &mut network.neurons {
            neuron.weights = vec![0.4; 3];
        }

        // Strip the fields added in 0.6 to mimic a checkpoint written before
        // eligibility traces were wired in.
        let mut state = serde_json::to_value(&network).expect("network serializes");
        let object = state.as_object_mut().expect("network is a JSON object");
        object.remove("stdp_config");
        for neuron in object["neurons"].as_array_mut().expect("neurons array") {
            neuron
                .as_object_mut()
                .expect("neuron is a JSON object")
                .remove("eligibility");
        }

        let mut restored: SpikingNetwork =
            serde_json::from_value(state).expect("pre-0.6 state still deserializes");
        assert!(restored.neurons[0].eligibility.is_empty());
        assert_eq!(restored.stdp_config, RmStdpConfig::default());

        let reward = NeuroModulators {
            dopamine: 0.7,
            ..Default::default()
        };
        for _ in 0..5 {
            restored
                .step(&[0.9, 0.9, 0.9], &reward)
                .expect("length matches");
        }

        assert_eq!(restored.neurons[0].eligibility.len(), 3);
        assert!(
            restored.neurons[0]
                .eligibility
                .iter()
                .all(|t| t.tau == RmStdpConfig::default().tau_eligibility)
        );
    }

    #[test]
    fn missing_lif_spike_time_does_not_create_first_pre_spike_depression() {
        let network = SpikingNetwork::with_dimensions(1, 0, 1);
        let mut state = serde_json::to_value(network).expect("network serializes");
        let neuron = state["neurons"][0]
            .as_object_mut()
            .expect("LIF neuron is a JSON object");
        neuron.remove("last_spike_time");
        neuron.remove("base_threshold");

        let mut restored: SpikingNetwork =
            serde_json::from_value(state).expect("older checkpoint deserializes");
        assert_eq!(restored.neurons[0].last_spike_time, -1);
        assert_eq!(restored.neurons[0].base_threshold, 0.02);

        restored
            .step(&[1.0], &NeuroModulators::default())
            .expect("length matches");

        assert_eq!(restored.input_spike_times[0], 1);
        assert_eq!(restored.neurons[0].eligibility[0].value, 0.0);
    }
    // --- Non-finite step ingress (LIM-1226) ---

    /// Full serialized snapshot so a rejected step cannot hide a mutation in
    /// any serde-visible field (`global_step`, membranes, traces, weights,
    /// predictive state, Izhikevich bank, …).
    fn capture_network(network: &SpikingNetwork) -> serde_json::Value {
        serde_json::to_value(network).expect("network serializes")
    }

    fn assert_network_unchanged(network: &SpikingNetwork, before: &serde_json::Value) {
        assert_eq!(
            &capture_network(network),
            before,
            "rejected step must be a no-op on every serialized field"
        );
    }

    fn restored_blank_network(channels: usize) -> SpikingNetwork {
        serde_json::from_value(
            serde_json::to_value(SpikingNetwork::with_dimensions(2, 1, channels))
                .expect("blank network serializes"),
        )
        .expect("round-trip restores a network")
    }

    /// Four LIF / four channels with L1-neutral weights, driven once at `|s| =
    /// 1.0` so Bernoulli outcomes are deterministic while still leaving
    /// non-trivial spike, trace, and predictive state to protect.
    fn ingress_test_network() -> SpikingNetwork {
        let mut network = rstdp_test_network();
        let mods = NeuroModulators {
            dopamine: 0.4,
            serotonin: 0.1,
            acetylcholine: 0.2,
            norepinephrine: 0.3,
        };
        network
            .step(&[1.0; 4], &mods)
            .expect("finite warm-up must succeed");
        network
    }

    const NON_FINITE_CASES: [(f32, NonFiniteClass); 3] = [
        (f32::NAN, NonFiniteClass::Nan),
        (f32::INFINITY, NonFiniteClass::PosInfinity),
        (f32::NEG_INFINITY, NonFiniteClass::NegInfinity),
    ];

    #[test]
    fn test_non_finite_class_distinguishes_nan_and_signed_infinities() {
        assert_eq!(NonFiniteClass::classify(0.0), None);
        assert_eq!(NonFiniteClass::classify(-0.0), None);
        assert_eq!(NonFiniteClass::classify(f32::MAX), None);
        assert_eq!(NonFiniteClass::classify(f32::MIN), None);
        assert_eq!(
            NonFiniteClass::classify(f32::NAN),
            Some(NonFiniteClass::Nan)
        );
        assert_eq!(
            NonFiniteClass::classify(-f32::NAN),
            Some(NonFiniteClass::Nan)
        );
        assert_eq!(
            NonFiniteClass::classify(f32::INFINITY),
            Some(NonFiniteClass::PosInfinity)
        );
        assert_eq!(
            NonFiniteClass::classify(f32::NEG_INFINITY),
            Some(NonFiniteClass::NegInfinity)
        );
    }

    #[test]
    fn test_non_finite_stimulus_rejected_atomically_for_each_class() {
        let mods = NeuroModulators::default();
        for (bad, class) in NON_FINITE_CASES {
            let mut network = ingress_test_network();
            let before = capture_network(&network);
            let mut stimuli = [0.5_f32; 4];
            stimuli[2] = bad;

            assert_eq!(
                network.step(&stimuli, &mods),
                Err(StepError::NonFiniteStimulus { index: 2, class })
            );
            assert_network_unchanged(&network, &before);
        }
    }

    #[test]
    fn test_non_finite_modulator_rejected_atomically_for_each_field() {
        let fields = [
            ModulatorField::Dopamine,
            ModulatorField::Serotonin,
            ModulatorField::Acetylcholine,
            ModulatorField::Norepinephrine,
        ];
        for field in fields {
            for (bad, class) in NON_FINITE_CASES {
                let mut network = ingress_test_network();
                let before = capture_network(&network);
                let mut mods = NeuroModulators {
                    dopamine: 0.4,
                    serotonin: 0.1,
                    acetylcholine: 0.2,
                    norepinephrine: 0.3,
                };
                match field {
                    ModulatorField::Dopamine => mods.dopamine = bad,
                    ModulatorField::Serotonin => mods.serotonin = bad,
                    ModulatorField::Acetylcholine => mods.acetylcholine = bad,
                    ModulatorField::Norepinephrine => mods.norepinephrine = bad,
                }

                assert_eq!(
                    network.step(&[0.5; 4], &mods),
                    Err(StepError::NonFiniteModulator { field, class })
                );
                assert_network_unchanged(&network, &before);
            }
        }
    }

    #[test]
    fn test_non_finite_late_in_a_long_stimulus_slice_is_a_complete_preflight() {
        const CHANNELS: usize = 518;
        let mut network = SpikingNetwork::with_dimensions(4, 1, CHANNELS);
        for neuron in &mut network.neurons {
            neuron.weights = vec![WEIGHT_BUDGET / CHANNELS as f32; CHANNELS];
        }
        let mods = NeuroModulators::default();
        let before = capture_network(&network);

        let mut stimuli = vec![0.25_f32; CHANNELS];
        stimuli[CHANNELS - 1] = f32::NAN;

        assert_eq!(
            network.step(&stimuli, &mods),
            Err(StepError::NonFiniteStimulus {
                index: CHANNELS - 1,
                class: NonFiniteClass::Nan
            })
        );
        assert_network_unchanged(&network, &before);
    }

    #[test]
    fn test_rejected_step_then_valid_step_matches_control_network() {
        // Control never sees the invalid call. Treatment rejects it, then both
        // take the same finite step. `|s| = 1.0` makes the Bernoulli outcome
        // deterministic so the serialized states can match without a
        // caller-owned RNG (LIM-1221). Because `rand::rng()` is reached only
        // after preflight, the rejected call also cannot consume a draw.
        let mut treatment = ingress_test_network();
        let mut control = ingress_test_network();
        assert_eq!(capture_network(&treatment), capture_network(&control));

        let mods = NeuroModulators {
            dopamine: 0.4,
            serotonin: 0.1,
            acetylcholine: 0.2,
            norepinephrine: 0.3,
        };
        let mut bad = [1.0_f32; 4];
        bad[3] = f32::INFINITY;
        assert_eq!(
            treatment.step(&bad, &mods),
            Err(StepError::NonFiniteStimulus {
                index: 3,
                class: NonFiniteClass::PosInfinity
            })
        );
        assert_eq!(capture_network(&treatment), capture_network(&control));

        let spikes_t = treatment
            .step(&[1.0; 4], &mods)
            .expect("finite retry must succeed");
        let spikes_c = control
            .step(&[1.0; 4], &mods)
            .expect("control step must succeed");
        assert_eq!(spikes_t, spikes_c);
        assert_eq!(capture_network(&treatment), capture_network(&control));
    }

    #[test]
    fn test_length_mismatch_wins_over_non_finite_samples() {
        let mut network = SpikingNetwork::with_dimensions(2, 1, 4);
        let before = capture_network(&network);
        let mods = NeuroModulators {
            dopamine: f32::NAN,
            ..Default::default()
        };

        assert_eq!(
            network.step(&[f32::NAN, 0.1], &mods),
            Err(StepError::InputLenMismatch {
                expected: 4,
                got: 2
            })
        );
        assert_network_unchanged(&network, &before);
    }

    #[test]
    fn test_stimulus_error_wins_over_modulator_error() {
        let mut network = SpikingNetwork::with_dimensions(2, 1, 4);
        let before = capture_network(&network);
        let mods = NeuroModulators {
            dopamine: f32::NAN,
            ..Default::default()
        };
        let stimuli = [0.1, f32::NEG_INFINITY, 0.2, 0.3];

        assert_eq!(
            network.step(&stimuli, &mods),
            Err(StepError::NonFiniteStimulus {
                index: 1,
                class: NonFiniteClass::NegInfinity
            })
        );
        assert_network_unchanged(&network, &before);
    }

    #[test]
    fn test_finite_signed_and_extreme_stimuli_still_step() {
        let mods = NeuroModulators::default();
        for value in [
            0.0,
            -0.0,
            1.0,
            -1.0,
            -0.5,
            f32::MAX,
            f32::MIN,
            f32::MIN_POSITIVE,
        ] {
            let mut network = SpikingNetwork::with_dimensions(2, 1, 4);
            network
                .step(&[value; 4], &mods)
                .unwrap_or_else(|_| panic!("{value} is finite and must be accepted"));
            assert_eq!(network.global_step, 1);
            assert!(
                network.predictive_state.iter().all(|s| s.is_finite()),
                "finite input must not poison predictive state: {:?}",
                network.predictive_state
            );
        }
    }

    #[test]
    fn test_serde_json_overflow_stimuli_are_rejected() {
        // JSON has no Inf token. A magnitude past `f32::MAX` (~3.4e38) is still
        // a finite JSON/`f64` number and deserializes to `+inf` as `f32`.
        let pos_inf: f32 = serde_json::from_str("1e39").expect("f32 overflow is +inf");
        assert_eq!(
            NonFiniteClass::classify(pos_inf),
            Some(NonFiniteClass::PosInfinity)
        );

        let mut restored = restored_blank_network(3);
        let before = capture_network(&restored);
        let inf_stimuli: Vec<f32> =
            serde_json::from_str("[0.1, 1e39, 0.2]").expect("stimulus frame deserializes");
        assert_eq!(
            restored.step(&inf_stimuli, &NeuroModulators::default()),
            Err(StepError::NonFiniteStimulus {
                index: 1,
                class: NonFiniteClass::PosInfinity
            })
        );
        assert_network_unchanged(&restored, &before);
    }

    #[test]
    fn test_serde_json_overflow_modulators_are_rejected() {
        let neg_inf: f32 = serde_json::from_str("-1e39").expect("f32 overflow is -inf");
        assert_eq!(
            NonFiniteClass::classify(neg_inf),
            Some(NonFiniteClass::NegInfinity)
        );

        let mut restored = restored_blank_network(3);
        let before = capture_network(&restored);
        let inf_mods: NeuroModulators = serde_json::from_str(
            r#"{"dopamine":0.0,"serotonin":-1e39,"acetylcholine":0.0,"norepinephrine":0.0}"#,
        )
        .expect("modulator snapshot deserializes");
        assert_eq!(
            restored.step(&[0.1, 0.2, 0.3], &inf_mods),
            Err(StepError::NonFiniteModulator {
                field: ModulatorField::Serotonin,
                class: NonFiniteClass::NegInfinity
            })
        );
        assert_network_unchanged(&restored, &before);
    }

    #[test]
    fn test_serde_bit_pattern_nan_modulator_is_rejected() {
        // JSON has no NaN token; reconstitute it from a serde-decoded IEEE-754
        // bit pattern so the invalid payload still arrived through Deserialize.
        let nan_bits: u32 =
            serde_json::from_str("2143289344").expect("canonical quiet NaN payload");
        let nan = f32::from_bits(nan_bits);
        assert!(
            nan.is_nan(),
            "serde-decoded bits must be NaN, got {nan} from {nan_bits}"
        );

        let mut restored = restored_blank_network(3);
        let before = capture_network(&restored);
        let nan_mods: NeuroModulators = serde_json::from_value(serde_json::json!({
            "dopamine": 0.0,
            "serotonin": 0.0,
            "acetylcholine": 0.0,
            "norepinephrine": 0.0
        }))
        .expect("finite modulator object deserializes");
        let nan_mods = NeuroModulators {
            acetylcholine: nan,
            ..nan_mods
        };
        assert_eq!(
            restored.step(&[0.1, 0.2, 0.3], &nan_mods),
            Err(StepError::NonFiniteModulator {
                field: ModulatorField::Acetylcholine,
                class: NonFiniteClass::Nan
            })
        );
        assert_network_unchanged(&restored, &before);
    }

    #[test]
    fn test_step_error_display_names_index_field_and_class() {
        assert_eq!(
            StepError::InputLenMismatch {
                expected: 16,
                got: 2
            }
            .to_string(),
            "expected 16 input values, got 2"
        );
        assert_eq!(
            StepError::NonFiniteStimulus {
                index: 7,
                class: NonFiniteClass::Nan
            }
            .to_string(),
            "non-finite stimulus at index 7: NaN"
        );
        assert_eq!(
            StepError::NonFiniteModulator {
                field: ModulatorField::Norepinephrine,
                class: NonFiniteClass::PosInfinity
            }
            .to_string(),
            "non-finite modulator norepinephrine: +inf"
        );
        assert_eq!(NonFiniteClass::NegInfinity.to_string(), "-inf");
    }

    // --- Caller-injected RNG (LIM-1221) ---------------------------------

    fn rng_test_network() -> SpikingNetwork {
        const CHANNELS: usize = 8;
        let mut network = SpikingNetwork::with_dimensions(8, 2, CHANNELS);
        let seed = WEIGHT_BUDGET / CHANNELS as f32;
        for neuron in &mut network.neurons {
            neuron.weights = vec![seed; CHANNELS];
        }
        network
    }

    fn mix_u64(h: u64, x: u64) -> u64 {
        h.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(x)
    }

    fn mix_f32(h: u64, x: f32) -> u64 {
        mix_u64(h, u64::from(x.to_bits()))
    }

    /// Hash LIF spike ids plus the RNG-visible / learned state after a run.
    fn network_trace_hash(network: &SpikingNetwork, spikes: &[Vec<usize>]) -> u64 {
        let mut h = 0xC0FF_EE01_u64;
        h = mix_u64(h, network.global_step as u64);
        for ids in spikes {
            h = mix_u64(h, ids.len() as u64);
            for &i in ids {
                h = mix_u64(h, i as u64);
            }
            h = mix_u64(h, 0xFF);
        }
        for &t in &network.input_spike_times {
            h = mix_u64(h, t as u64);
        }
        for neuron in &network.neurons {
            h = mix_f32(h, neuron.membrane_potential);
            h = mix_f32(h, neuron.threshold);
            for &w in &neuron.weights {
                h = mix_f32(h, w);
            }
            for trace in &neuron.eligibility {
                h = mix_f32(h, trace.value);
            }
        }
        for iz in &network.iz_neurons {
            h = mix_f32(h, iz.v);
            h = mix_f32(h, iz.u);
        }
        h
    }

    fn run_seeded_trace(seed: u64, steps: usize) -> (u64, Vec<Vec<usize>>, SpikingNetwork) {
        let mut network = rng_test_network();
        let mut rng = StdRng::seed_from_u64(seed);
        let modulators = NeuroModulators {
            dopamine: 0.6,
            ..Default::default()
        };
        let stimuli = [0.5_f32; 8];
        let mut spikes = Vec::with_capacity(steps);
        for _ in 0..steps {
            spikes.push(
                network
                    .step_with_rng(&stimuli, &modulators, &mut rng)
                    .expect("length matches"),
            );
        }
        let hash = network_trace_hash(&network, &spikes);
        (hash, spikes, network)
    }

    #[test]
    fn seeded_step_with_rng_is_reproducible() {
        const SEED: u64 = 0xC0FF_EE01;
        const STEPS: usize = 64;

        let (hash_a, spikes_a, net_a) = run_seeded_trace(SEED, STEPS);
        let (hash_b, spikes_b, net_b) = run_seeded_trace(SEED, STEPS);

        println!("seeded engine trace hash run A: {hash_a:#018x}");
        println!("seeded engine trace hash run B: {hash_b:#018x}");

        assert_eq!(hash_a, hash_b, "same seed must replay the same trace hash");
        assert_eq!(spikes_a, spikes_b);
        assert_eq!(net_a.input_spike_times, net_b.input_spike_times);
        assert_eq!(
            net_a.get_membrane_potentials(),
            net_b.get_membrane_potentials()
        );
        for (left, right) in net_a.neurons.iter().zip(net_b.neurons.iter()) {
            assert_eq!(left.weights, right.weights);
        }
    }

    #[test]
    fn different_rng_seeds_diverge_statistically() {
        const STEPS: usize = 128;
        let (_, spikes_a, net_a) = run_seeded_trace(1, STEPS);
        let (_, spikes_b, net_b) = run_seeded_trace(2, STEPS);

        let input_mismatches = net_a
            .input_spike_times
            .iter()
            .zip(net_b.input_spike_times.iter())
            .filter(|(a, b)| a != b)
            .count();
        let spike_mismatches = spikes_a
            .iter()
            .zip(spikes_b.iter())
            .filter(|(a, b)| a != b)
            .count();
        let weight_mismatch = net_a
            .neurons
            .iter()
            .zip(net_b.neurons.iter())
            .any(|(a, b)| a.weights != b.weights);

        assert!(
            input_mismatches + spike_mismatches > 0 || weight_mismatch,
            "independent seeds must diverge in spike times, LIF spikes, or weights"
        );
        assert_ne!(
            network_trace_hash(&net_a, &spikes_a),
            network_trace_hash(&net_b, &spikes_b)
        );
    }

    #[test]
    fn injected_rng_stream_spans_multiple_steps_without_reseed() {
        let modulators = NeuroModulators {
            dopamine: 0.6,
            ..Default::default()
        };
        let stimuli = [0.5_f32; 8];

        let mut continuing = rng_test_network();
        let mut rng = StdRng::seed_from_u64(99);
        continuing
            .step_with_rng(&stimuli, &modulators, &mut rng)
            .expect("length matches");
        continuing
            .step_with_rng(&stimuli, &modulators, &mut rng)
            .expect("length matches");

        let mut reseeded = rng_test_network();
        reseeded
            .step_with_rng(&stimuli, &modulators, &mut StdRng::seed_from_u64(99))
            .expect("length matches");
        reseeded
            .step_with_rng(&stimuli, &modulators, &mut StdRng::seed_from_u64(99))
            .expect("length matches");

        assert_ne!(
            continuing.input_spike_times, reseeded.input_spike_times,
            "one caller stream must keep advancing instead of reseeding per step"
        );
    }

    #[test]
    fn step_with_rng_accepts_dyn_rng() {
        let mut network = rng_test_network();
        let modulators = NeuroModulators::default();
        let mut rng = StdRng::seed_from_u64(3);
        let rng: &mut dyn Rng = &mut rng;
        network
            .step_with_rng(&[0.5; 8], &modulators, rng)
            .expect("length matches");
    }

    #[test]
    fn step_with_rng_mismatch_does_not_consume_rng() {
        let mut network = rng_test_network();
        let modulators = NeuroModulators::default();
        let mut rng = StdRng::seed_from_u64(7);
        let mut fresh = StdRng::seed_from_u64(7);

        let err = network
            .step_with_rng(&[0.5], &modulators, &mut rng)
            .expect_err("length mismatch");
        assert_eq!(
            err,
            StepError::InputLenMismatch {
                expected: 8,
                got: 1
            }
        );
        assert_eq!(
            rng.next_u64(),
            fresh.next_u64(),
            "a rejected step must not draw from the caller stream"
        );
    }

    #[test]
    fn rng_is_not_serialized_on_the_checkpoint() {
        let network = rng_test_network();
        let json = serde_json::to_string(&network).expect("network serializes");
        let lower = json.to_ascii_lowercase();
        assert!(
            !lower.contains("rng") && !lower.contains("rand"),
            "checkpoint must not grow an implicit RNG field: {json}"
        );
    }

    // --- Frozen held-out evaluation (LIM-1423) --------------------------

    #[derive(Clone, Debug, PartialEq, Eq)]
    struct FrozenStateBits {
        modulators: [u32; 4],
        stdp_config: [u32; 4],
        renormalize: bool,
        lif: Vec<FrozenLifBits>,
        iz_parameters: Vec<[u32; 4]>,
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    struct FrozenLifBits {
        decay_rate: u32,
        threshold: u32,
        base_threshold: u32,
        weights: Vec<u32>,
        eligibility: Vec<[u32; 2]>,
    }

    impl FrozenStateBits {
        fn capture(network: &SpikingNetwork) -> Self {
            Self {
                modulators: [
                    network.modulators.dopamine.to_bits(),
                    network.modulators.serotonin.to_bits(),
                    network.modulators.acetylcholine.to_bits(),
                    network.modulators.norepinephrine.to_bits(),
                ],
                stdp_config: [
                    network.stdp_config.tau_eligibility.to_bits(),
                    network.stdp_config.reward_lr.to_bits(),
                    network.stdp_config.w_min.to_bits(),
                    network.stdp_config.w_max.to_bits(),
                ],
                renormalize: network.stdp_config.renormalize_weights,
                lif: network
                    .neurons
                    .iter()
                    .map(|neuron| FrozenLifBits {
                        decay_rate: neuron.decay_rate.to_bits(),
                        threshold: neuron.threshold.to_bits(),
                        base_threshold: neuron.base_threshold.to_bits(),
                        weights: neuron.weights.iter().map(|value| value.to_bits()).collect(),
                        eligibility: neuron
                            .eligibility
                            .iter()
                            .map(|trace| [trace.value.to_bits(), trace.tau.to_bits()])
                            .collect(),
                    })
                    .collect(),
                iz_parameters: network
                    .iz_neurons
                    .iter()
                    .map(|neuron| {
                        [
                            neuron.a.to_bits(),
                            neuron.b.to_bits(),
                            neuron.c.to_bits(),
                            neuron.d.to_bits(),
                        ]
                    })
                    .collect(),
            }
        }

        fn restore(&self, network: &mut SpikingNetwork) {
            network.modulators = NeuroModulators {
                dopamine: f32::from_bits(self.modulators[0]),
                serotonin: f32::from_bits(self.modulators[1]),
                acetylcholine: f32::from_bits(self.modulators[2]),
                norepinephrine: f32::from_bits(self.modulators[3]),
            };
            network.stdp_config = RmStdpConfig {
                tau_eligibility: f32::from_bits(self.stdp_config[0]),
                reward_lr: f32::from_bits(self.stdp_config[1]),
                w_min: f32::from_bits(self.stdp_config[2]),
                w_max: f32::from_bits(self.stdp_config[3]),
                renormalize_weights: self.renormalize,
            };
            for (neuron, frozen) in network.neurons.iter_mut().zip(&self.lif) {
                neuron.decay_rate = f32::from_bits(frozen.decay_rate);
                neuron.threshold = f32::from_bits(frozen.threshold);
                neuron.base_threshold = f32::from_bits(frozen.base_threshold);
                neuron.weights = frozen.weights.iter().copied().map(f32::from_bits).collect();
                neuron.eligibility = frozen
                    .eligibility
                    .iter()
                    .map(|bits| EligibilityTrace {
                        value: f32::from_bits(bits[0]),
                        tau: f32::from_bits(bits[1]),
                    })
                    .collect();
            }
            for (neuron, parameters) in network.iz_neurons.iter_mut().zip(&self.iz_parameters) {
                neuron.a = f32::from_bits(parameters[0]);
                neuron.b = f32::from_bits(parameters[1]);
                neuron.c = f32::from_bits(parameters[2]);
                neuron.d = f32::from_bits(parameters[3]);
            }
        }
    }

    #[derive(Debug, PartialEq, Eq)]
    struct RuntimeStateBits {
        global_step: i64,
        input_spike_times: Vec<i64>,
        predictive_state: Vec<u32>,
        lif: Vec<(u32, bool, i64)>,
        iz: Vec<(u32, u32, i64)>,
    }

    impl RuntimeStateBits {
        fn capture(network: &SpikingNetwork) -> Self {
            Self {
                global_step: network.global_step,
                input_spike_times: network.input_spike_times.clone(),
                predictive_state: network
                    .predictive_state
                    .iter()
                    .map(|value| value.to_bits())
                    .collect(),
                lif: network
                    .neurons
                    .iter()
                    .map(|neuron| {
                        (
                            neuron.membrane_potential.to_bits(),
                            neuron.last_spike,
                            neuron.last_spike_time,
                        )
                    })
                    .collect(),
                iz: network
                    .iz_neurons
                    .iter()
                    .map(|neuron| {
                        (
                            neuron.v.to_bits(),
                            neuron.u.to_bits(),
                            neuron.last_spike_time,
                        )
                    })
                    .collect(),
            }
        }
    }

    fn frozen_test_network() -> SpikingNetwork {
        let mut network = SpikingNetwork::with_dimensions(4, 2, 3);
        network.global_step = 4;
        network.modulators = NeuroModulators {
            dopamine: 0.125,
            serotonin: 0.25,
            acetylcholine: 0.375,
            norepinephrine: 0.5,
        };
        network.stdp_config = RmStdpConfig {
            tau_eligibility: 73.0,
            reward_lr: 0.09,
            w_min: 0.02,
            w_max: 1.75,
            // Off the default so the bit-identity checks prove the switch
            // itself is captured and restored, not just the float fields.
            renormalize_weights: false,
        };
        network.predictive_state = vec![0.1, 0.2, 0.3];
        network.input_spike_times = vec![1, 2, 3];

        for (index, neuron) in network.neurons.iter_mut().enumerate() {
            neuron.decay_rate = 0.11 + index as f32 * 0.01;
            neuron.threshold = 0.05 + index as f32 * 0.01;
            neuron.base_threshold = 0.03 + index as f32 * 0.001;
            neuron.membrane_potential = index as f32 * 0.01;
            neuron.weights = vec![0.6, 0.7, 0.7];
            neuron.eligibility = vec![
                EligibilityTrace {
                    value: 0.25 + index as f32 * 0.01,
                    tau: 73.0,
                },
                EligibilityTrace {
                    value: -0.125 - index as f32 * 0.01,
                    tau: 74.0,
                },
                EligibilityTrace {
                    value: 0.0625,
                    tau: 75.0,
                },
            ];
        }
        network
    }

    fn high_reward_modulators() -> NeuroModulators {
        NeuroModulators {
            dopamine: 1.0,
            serotonin: 0.2,
            acetylcholine: 0.8,
            norepinephrine: 0.1,
        }
    }

    #[test]
    fn frozen_step_preserves_every_plasticity_field_bitwise_while_runtime_advances() {
        let mut network = frozen_test_network();
        let before_frozen = FrozenStateBits::capture(&network);
        let before_runtime = RuntimeStateBits::capture(&network);
        let spikes = network
            .step_frozen(&[1.0, 1.0, 1.0], &high_reward_modulators())
            .expect("finite, length matches");

        assert_eq!(FrozenStateBits::capture(&network), before_frozen);
        assert_eq!(network.global_step, before_runtime.global_step + 1);
        assert_ne!(network.input_spike_times, before_runtime.input_spike_times);
        assert_ne!(
            RuntimeStateBits::capture(&network).predictive_state,
            before_runtime.predictive_state
        );
        assert!(
            !spikes.is_empty(),
            "frozen evaluation must still expose spikes"
        );
        assert!(spikes.iter().all(|&id| network.neurons[id].last_spike));
        assert_ne!(RuntimeStateBits::capture(&network).iz, before_runtime.iz);
    }

    #[test]
    fn frozen_steps_preserve_active_learning_state_across_a_sequence() {
        let mut network = frozen_test_network();
        let before = FrozenStateBits::capture(&network);
        let mut rng = StdRng::seed_from_u64(0xF0_1423);
        let stimuli = [[0.9, 0.7, 0.5], [0.4, 1.0, 0.8], [1.0, 0.2, 0.6]];
        let mut observed_spikes = 0;

        for frame in stimuli {
            observed_spikes += network
                .step_frozen_with_rng(&frame, &high_reward_modulators(), &mut rng)
                .expect("finite, length matches")
                .len();
        }

        assert_eq!(FrozenStateBits::capture(&network), before);
        assert_eq!(network.global_step, 7);
        assert!(
            observed_spikes > 0,
            "spikes must remain observable across frozen steps"
        );
    }

    #[test]
    fn frozen_step_reuses_synapse_allocations() {
        let mut network = frozen_test_network();
        let weight_buffers: Vec<*const f32> = network
            .neurons
            .iter()
            .map(|neuron| neuron.weights.as_ptr())
            .collect();
        let trace_buffers: Vec<*const EligibilityTrace> = network
            .neurons
            .iter()
            .map(|neuron| neuron.eligibility.as_ptr())
            .collect();

        network
            .step_frozen(&[1.0, 1.0, 1.0], &high_reward_modulators())
            .expect("finite, length matches");

        assert_eq!(
            network
                .neurons
                .iter()
                .map(|neuron| neuron.weights.as_ptr())
                .collect::<Vec<_>>(),
            weight_buffers,
            "frozen stepping must not clone or replace weight buffers"
        );
        assert_eq!(
            network
                .neurons
                .iter()
                .map(|neuron| neuron.eligibility.as_ptr())
                .collect::<Vec<_>>(),
            trace_buffers,
            "frozen stepping must not clone or replace eligibility buffers"
        );
    }

    #[test]
    fn frozen_and_normal_steps_share_runtime_and_rng_behavior() {
        let mut normal = frozen_test_network();
        let mut frozen = frozen_test_network();
        let frozen_fields = FrozenStateBits::capture(&frozen);
        let mut normal_rng = StdRng::seed_from_u64(1423);
        let mut frozen_rng = StdRng::seed_from_u64(1423);

        for stimuli in [[0.9, 0.7, 0.5], [0.4, 1.0, 0.8], [1.0, 0.2, 0.6]] {
            let normal_spikes = normal
                .step_with_rng(&stimuli, &high_reward_modulators(), &mut normal_rng)
                .expect("finite, length matches");
            let frozen_spikes = frozen
                .step_frozen_with_rng(&stimuli, &high_reward_modulators(), &mut frozen_rng)
                .expect("finite, length matches");

            assert_eq!(frozen_spikes, normal_spikes);
            assert_eq!(
                RuntimeStateBits::capture(&frozen),
                RuntimeStateBits::capture(&normal)
            );

            // Give the normal control the same frozen starting fields for the
            // next frame. Runtime state stays untouched on both networks.
            frozen_fields.restore(&mut normal);
        }

        assert_eq!(normal_rng.next_u64(), frozen_rng.next_u64());
        assert_eq!(FrozenStateBits::capture(&frozen), frozen_fields);
    }

    #[test]
    fn frozen_step_rejection_is_atomic_and_does_not_consume_rng() {
        let mut network = frozen_test_network();
        let before = capture_engine(&network);
        let mut rng = StdRng::seed_from_u64(7);
        let mut fresh = StdRng::seed_from_u64(7);

        assert_eq!(
            network.step_frozen_with_rng(&[0.5], &high_reward_modulators(), &mut rng),
            Err(StepError::InputLenMismatch {
                expected: 3,
                got: 1,
            })
        );

        assert_engine_unchanged(&before, &network);
        assert_eq!(rng.next_u64(), fresh.next_u64());
    }

    // --- Checkpoint channel-vector shape validation (#143 / LIM-1363) ------
    //
    // A malformed self-describing checkpoint can carry `predictive_state` or
    // `input_spike_times` whose length disagrees with `num_channels`. The step
    // indexes both by channel, so a short vector used to panic and a long one
    // used to silently drop trailing entries — after `global_step` had already
    // advanced. These tests prove the shape is rejected atomically, before any
    // mutation or RNG draw, in every step entry point.

    /// Round-trip a network through serde, letting `edit` mutate the JSON object
    /// first. Deserialization itself must still succeed: the malformed shape is
    /// caught at step time, not at decode, so the state can be inspected.
    fn restored_with_json_edit(
        network: &SpikingNetwork,
        edit: impl FnOnce(&mut serde_json::Map<String, serde_json::Value>),
    ) -> SpikingNetwork {
        let mut state = serde_json::to_value(network).expect("network serializes");
        edit(state.as_object_mut().expect("network is a JSON object"));
        serde_json::from_value(state).expect("malformed-shape checkpoint still deserializes")
    }

    /// Overwrite a `[f32]` JSON array field with `len` zeros.
    fn set_f32_array_len(
        object: &mut serde_json::Map<String, serde_json::Value>,
        key: &str,
        len: usize,
    ) {
        object.insert(
            key.to_owned(),
            serde_json::Value::Array(vec![serde_json::json!(0.0_f32); len]),
        );
    }

    /// Overwrite an `[i64]` JSON array field with `len` `-1` sentinels.
    fn set_i64_array_len(
        object: &mut serde_json::Map<String, serde_json::Value>,
        key: &str,
        len: usize,
    ) {
        object.insert(
            key.to_owned(),
            serde_json::Value::Array(vec![serde_json::json!(-1_i64); len]),
        );
    }

    /// A JSON-object edit that corrupts a checkpoint's channel-vector shape.
    type ShapeEdit = Box<dyn Fn(&mut serde_json::Map<String, serde_json::Value>)>;

    /// A named malformed-shape case: a label, the edit that produces it, and the
    /// `StepError` the step must return.
    type ShapeMismatchCase = (&'static str, ShapeEdit, StepError);

    /// Every malformed channel-vector shape a checkpoint can carry, paired with
    /// the error each must produce. `num_channels` stays at 4 (matched by the
    /// 4-wide stimulus below) except the last case, which changes the count
    /// itself so the untouched channel vectors are the ones that mismatch.
    fn shape_mismatch_cases() -> Vec<ShapeMismatchCase> {
        let mismatch = |field, expected, got| StepError::CheckpointShapeMismatch {
            field,
            expected,
            got,
        };
        let f32_len = |key: &'static str, len: usize| -> ShapeEdit {
            Box::new(move |o| set_f32_array_len(o, key, len))
        };
        let i64_len = |key: &'static str, len: usize| -> ShapeEdit {
            Box::new(move |o| set_i64_array_len(o, key, len))
        };
        use ChannelVector::{InputSpikeTimes, PredictiveState};
        vec![
            (
                "predictive_state short",
                f32_len("predictive_state", 3),
                mismatch(PredictiveState, 4, 3),
            ),
            (
                "predictive_state long",
                f32_len("predictive_state", 5),
                mismatch(PredictiveState, 4, 5),
            ),
            (
                "input_spike_times short",
                i64_len("input_spike_times", 3),
                mismatch(InputSpikeTimes, 4, 3),
            ),
            (
                "input_spike_times long",
                i64_len("input_spike_times", 5),
                mismatch(InputSpikeTimes, 4, 5),
            ),
            (
                // Change only the declared channel count. Both stored vectors
                // stay length 4, so `predictive_state` is the first to mismatch
                // the new count of 6 and is reported first.
                "num_channels raised",
                Box::new(|o| {
                    o.insert("num_channels".to_owned(), serde_json::json!(6_usize));
                }),
                mismatch(PredictiveState, 6, 4),
            ),
        ]
    }

    /// Drive a malformed network once and assert the rejection is a no-op on
    /// every serialized field and consumes nothing from the caller's stream.
    /// A stimulus of `1.0` (well above the `0.01` Bernoulli floor) would draw
    /// from the RNG on any channel that survived the preflight, so an untouched
    /// stream proves the draw never happened.
    fn assert_shape_rejection_atomic(
        make: impl Fn() -> SpikingNetwork,
        expected: StepError,
        frozen: bool,
    ) {
        // `num_channels` may have been edited, so size the (valid-length)
        // stimulus to whatever the restored network now declares.
        let mut network = make();
        let stimuli = vec![1.0_f32; network.num_channels];
        let modulators = NeuroModulators {
            dopamine: 0.4,
            ..Default::default()
        };
        let before = capture_network(&network);
        let mut rng = StdRng::seed_from_u64(0x5EED_1363);
        let mut fresh = StdRng::seed_from_u64(0x5EED_1363);

        let result = if frozen {
            network.step_frozen_with_rng(&stimuli, &modulators, &mut rng)
        } else {
            network.step_with_rng(&stimuli, &modulators, &mut rng)
        };

        assert_eq!(result, Err(expected), "frozen={frozen}");
        assert_network_unchanged(&network, &before);
        assert_eq!(
            rng.next_u64(),
            fresh.next_u64(),
            "a rejected step must not draw from the caller stream (frozen={frozen})"
        );
    }

    #[test]
    fn checkpoint_shape_mismatch_rejected_atomically_normal_and_frozen() {
        for (label, edit, expected) in shape_mismatch_cases() {
            let base = SpikingNetwork::with_dimensions(4, 1, 4);
            // A fresh malformed network per path so the frozen run cannot see a
            // mutation the normal run might have left behind.
            let make = || restored_with_json_edit(&base, &edit);
            for frozen in [false, true] {
                assert_shape_rejection_atomic(make, expected, frozen);
            }
            // Touch `label` so a future reviewer sees which case failed in the
            // panic message rather than a bare index.
            let _ = label;
        }
    }

    #[test]
    fn checkpoint_shape_mismatch_still_deserializes_for_inspection() {
        // Decode must succeed; only `step` rejects. This mirrors the
        // exhausted-counter contract for the shape defect.
        let base = SpikingNetwork::with_dimensions(4, 1, 4);
        for (_label, edit, _expected) in shape_mismatch_cases() {
            let restored = restored_with_json_edit(&base, |o| edit(o));
            // The malformed vector is readable — the network was loaded, not
            // rejected on the way in.
            assert!(
                restored.predictive_state.len() != restored.num_channels
                    || restored.input_spike_times.len() != restored.num_channels,
                "fixture must actually be malformed"
            );
        }
    }

    #[test]
    fn checkpoint_shape_predictive_state_checked_before_input_spike_times() {
        // Both vectors malformed at once: `predictive_state` is scanned first,
        // so it is the reported field.
        let base = SpikingNetwork::with_dimensions(4, 1, 4);
        let mut restored = restored_with_json_edit(&base, |o| {
            set_f32_array_len(o, "predictive_state", 2);
            set_i64_array_len(o, "input_spike_times", 7);
        });

        let err = restored
            .step(&[1.0; 4], &NeuroModulators::default())
            .expect_err("both vectors malformed");
        assert_eq!(
            err,
            StepError::CheckpointShapeMismatch {
                field: ChannelVector::PredictiveState,
                expected: 4,
                got: 2,
            }
        );
    }

    #[test]
    fn checkpoint_shape_stimulus_length_mismatch_takes_precedence() {
        // A wrong-length stimulus is a caller error and is reported before the
        // stored shape is even consulted.
        let base = SpikingNetwork::with_dimensions(4, 1, 4);
        let mut network =
            restored_with_json_edit(&base, |o| set_f32_array_len(o, "predictive_state", 3));
        let before = capture_network(&network);

        let err = network
            .step(&[1.0; 2], &NeuroModulators::default())
            .expect_err("stimulus length mismatch");
        assert_eq!(
            err,
            StepError::InputLenMismatch {
                expected: 4,
                got: 2,
            }
        );
        assert_network_unchanged(&network, &before);
    }

    #[test]
    fn checkpoint_shape_non_finite_input_takes_precedence() {
        let base = SpikingNetwork::with_dimensions(4, 1, 4);

        // Non-finite stimulus beats the shape check.
        let mut on_stimulus =
            restored_with_json_edit(&base, |o| set_f32_array_len(o, "predictive_state", 3));
        let before = capture_network(&on_stimulus);
        let mut stimuli = [1.0_f32; 4];
        stimuli[2] = f32::INFINITY;
        assert_eq!(
            on_stimulus.step(&stimuli, &NeuroModulators::default()),
            Err(StepError::NonFiniteStimulus {
                index: 2,
                class: NonFiniteClass::PosInfinity,
            })
        );
        assert_network_unchanged(&on_stimulus, &before);

        // Non-finite modulator beats the shape check too.
        let mut on_modulator =
            restored_with_json_edit(&base, |o| set_i64_array_len(o, "input_spike_times", 5));
        let before = capture_network(&on_modulator);
        let bad_mods = NeuroModulators {
            serotonin: f32::NAN,
            ..Default::default()
        };
        assert_eq!(
            on_modulator.step(&[1.0; 4], &bad_mods),
            Err(StepError::NonFiniteModulator {
                field: ModulatorField::Serotonin,
                class: NonFiniteClass::Nan,
            })
        );
        assert_network_unchanged(&on_modulator, &before);
    }

    #[test]
    fn checkpoint_shape_check_precedes_counter_check() {
        // The shape preflight precedes predictive-value and counter checks, so a
        // checkpoint that is both malformed *and* has an exhausted or negative
        // counter reports the shape mismatch first. Either way the malformed
        // state is untouched and no RNG is drawn.
        let base = SpikingNetwork::with_dimensions(4, 1, 4);
        for bad in [i64::MAX, -1_i64] {
            let mut network = restored_with_json_edit(&base, |o| {
                set_f32_array_len(o, "predictive_state", 3);
                o.insert("global_step".to_owned(), serde_json::json!(bad));
            });
            let before = capture_network(&network);
            let mut rng = StdRng::seed_from_u64(0x5EED_1363);
            let mut fresh = StdRng::seed_from_u64(0x5EED_1363);

            let err = network
                .step_with_rng(&[1.0; 4], &NeuroModulators::default(), &mut rng)
                .expect_err("malformed shape with a spent counter");
            assert_eq!(
                err,
                StepError::CheckpointShapeMismatch {
                    field: ChannelVector::PredictiveState,
                    expected: 4,
                    got: 3,
                },
                "shape check runs before the counter check (global_step={bad})"
            );
            assert_network_unchanged(&network, &before);
            assert_eq!(rng.next_u64(), fresh.next_u64());
        }
    }

    #[test]
    fn checkpoint_shape_valid_shape_still_reports_spent_counter() {
        // A well-shaped checkpoint whose counter is exhausted or negative still
        // reports `StepCounterExhausted` — the shape check passes and the
        // counter check that follows it fires. This guards that adding the
        // shape preflight did not swallow the counter contract.
        let base = SpikingNetwork::with_dimensions(4, 1, 4);
        for bad in [i64::MAX, -1_i64] {
            let mut network = restored_with_json_edit(&base, |o| {
                o.insert("global_step".to_owned(), serde_json::json!(bad));
            });
            let before = capture_network(&network);
            let mut rng = StdRng::seed_from_u64(0x5EED_1363);
            let mut fresh = StdRng::seed_from_u64(0x5EED_1363);

            let err = network
                .step_with_rng(&[1.0; 4], &NeuroModulators::default(), &mut rng)
                .expect_err("exhausted or negative counter");
            assert_eq!(err, StepError::StepCounterExhausted { global_step: bad });
            assert_network_unchanged(&network, &before);
            assert_eq!(rng.next_u64(), fresh.next_u64());
        }
    }

    #[test]
    fn checkpoint_shape_valid_restore_then_step_succeeds() {
        // A well-formed current-network round-trip must still step cleanly,
        // proving the preflight does not reject legitimate checkpoints.
        let base = SpikingNetwork::with_dimensions(4, 1, 4);
        let mut restored: SpikingNetwork =
            serde_json::from_value(serde_json::to_value(&base).expect("serializes"))
                .expect("round-trip");
        let mut rng = StdRng::seed_from_u64(0x5EED_1363);

        let spikes = restored
            .step_with_rng(&[1.0; 4], &NeuroModulators::default(), &mut rng)
            .expect("valid restored network must step");
        assert!(spikes.iter().all(|&i| i < 4));
        assert_eq!(restored.global_step, 1);
    }
    #[test]
    fn checkpoint_predictive_json_overflow_issue_177() {
        let network = SpikingNetwork::with_dimensions(1, 0, 1);
        let json = serde_json::to_string(&network)
            .unwrap()
            .replace("\"predictive_state\":[0.0]", "\"predictive_state\":[1e39]");
        let mut restored: SpikingNetwork = serde_json::from_str(&json).unwrap();
        assert!(restored.predictive_state[0].is_infinite());
        let mods = NeuroModulators {
            dopamine: 0.0,
            ..Default::default()
        };
        assert!(restored.step(&[0.0], &mods).is_err());
        assert!(restored.neurons[0].membrane_potential.is_finite());
    }

    #[derive(Clone, Copy, Debug)]
    enum PredictiveStepPath {
        Normal,
        Frozen,
        Seeded,
        FrozenSeeded,
    }

    const PREDICTIVE_STEP_PATHS: [PredictiveStepPath; 4] = [
        PredictiveStepPath::Normal,
        PredictiveStepPath::Frozen,
        PredictiveStepPath::Seeded,
        PredictiveStepPath::FrozenSeeded,
    ];

    impl PredictiveStepPath {
        fn step(
            self,
            network: &mut SpikingNetwork,
            (stimuli, mods): (&[f32], &NeuroModulators),
            rng: &mut StdRng,
        ) -> Result<Vec<usize>, StepError> {
            match self {
                Self::Normal => network.step(stimuli, mods),
                Self::Frozen => network.step_frozen(stimuli, mods),
                Self::Seeded => network.step_with_rng(stimuli, mods, rng),
                Self::FrozenSeeded => network.step_frozen_with_rng(stimuli, mods, rng),
            }
        }
    }

    fn assert_predictive_rejection(
        path: PredictiveStepPath,
        network: &mut SpikingNetwork,
        inputs: (&[f32], &NeuroModulators),
        expected: StepError,
    ) {
        let before = capture_network(network);
        // JSON maps every non-finite float to null; supplement it with raw bits
        // so changing infinity to NaN or canonicalizing a NaN cannot hide.
        let bits = RuntimeStateBits::capture(network);
        let mut rng = StdRng::seed_from_u64(177);
        let mut twin = StdRng::seed_from_u64(177);
        assert_eq!(
            path.step(network, inputs, &mut rng),
            Err(expected),
            "{path:?}"
        );
        assert_network_unchanged(network, &before);
        assert_eq!(RuntimeStateBits::capture(network), bits, "{path:?}");
        if matches!(
            path,
            PredictiveStepPath::Seeded | PredictiveStepPath::FrozenSeeded
        ) {
            assert_eq!(rng.next_u64(), twin.next_u64(), "{path:?}");
        }
    }

    fn assert_predictive_public_value(
        path: PredictiveStepPath,
        restored: bool,
        value: f32,
        class: NonFiniteClass,
    ) {
        let mut network = SpikingNetwork::with_dimensions(4, 1, 4);
        if restored {
            network = restored_with_json_edit(&network, |_| {});
        }
        network.predictive_state[2] = value;
        network.predictive_state[3] = f32::INFINITY;
        assert_predictive_rejection(
            path,
            &mut network,
            (&[1.0; 4], &NeuroModulators::default()),
            StepError::NonFinitePredictiveState { index: 2, class },
        );
        network.predictive_state.fill(0.0);
        let mut rng = StdRng::seed_from_u64(177);
        path.step(
            &mut network,
            (&[1.0; 4], &NeuroModulators::default()),
            &mut rng,
        )
        .expect("repair permits retry");
        assert_eq!(network.global_step, 1);
        assert!(network.predictive_state.iter().all(|v| v.is_finite()));
        assert!(
            network
                .neurons
                .iter()
                .all(|n| n.membrane_potential.is_finite())
        );
        assert!(
            network
                .iz_neurons
                .iter()
                .all(|n| n.v.is_finite() && n.u.is_finite())
        );
    }

    #[test]
    fn checkpoint_predictive_public_values_atomic_all_paths_and_retry() {
        for path in PREDICTIVE_STEP_PATHS {
            for restored in [false, true] {
                for (value, class) in NON_FINITE_CASES
                    .into_iter()
                    .chain([(f32::from_bits(0x7fc0_0177), NonFiniteClass::Nan)])
                {
                    assert_predictive_public_value(path, restored, value, class);
                }
            }
        }
    }

    #[test]
    fn checkpoint_predictive_json_overflow_atomic_all_paths() {
        for path in PREDICTIVE_STEP_PATHS {
            for (number, class) in [
                (1e39_f64, NonFiniteClass::PosInfinity),
                (-1e39_f64, NonFiniteClass::NegInfinity),
            ] {
                let base = SpikingNetwork::with_dimensions(4, 1, 4);
                let mut json = serde_json::to_value(&base).unwrap();
                json["predictive_state"][2] = serde_json::json!(number);
                // Exercise the JSON text consumer boundary, not an f32 fixture
                // that would serialize infinity as null before decoding.
                let mut network: SpikingNetwork =
                    serde_json::from_str(&serde_json::to_string(&json).unwrap()).unwrap();
                assert_eq!(
                    NonFiniteClass::classify(network.predictive_state[2]),
                    Some(class)
                );
                assert_predictive_rejection(
                    path,
                    &mut network,
                    (&[1.0; 4], &NeuroModulators::default()),
                    StepError::NonFinitePredictiveState { index: 2, class },
                );
            }
        }
    }

    fn predictive_precedence_case(
        case: usize,
        network: &mut SpikingNetwork,
        stimuli: &mut Vec<f32>,
        mods: &mut NeuroModulators,
    ) -> StepError {
        match case {
            0 => {
                stimuli.pop();
                StepError::InputLenMismatch {
                    expected: 4,
                    got: 3,
                }
            }
            1 => {
                stimuli[1] = f32::INFINITY;
                StepError::NonFiniteStimulus {
                    index: 1,
                    class: NonFiniteClass::PosInfinity,
                }
            }
            2 => {
                mods.serotonin = f32::NEG_INFINITY;
                StepError::NonFiniteModulator {
                    field: ModulatorField::Serotonin,
                    class: NonFiniteClass::NegInfinity,
                }
            }
            _ => stored_predictive_precedence_case(case, network),
        }
    }

    fn stored_predictive_precedence_case(case: usize, network: &mut SpikingNetwork) -> StepError {
        match case {
            3 | 4 => {
                let field = if case == 3 {
                    network.predictive_state.pop();
                    ChannelVector::PredictiveState
                } else {
                    network.input_spike_times.pop();
                    ChannelVector::InputSpikeTimes
                };
                StepError::CheckpointShapeMismatch {
                    field,
                    expected: 4,
                    got: 3,
                }
            }
            _ => {
                network.global_step = if case == 5 { -1 } else { i64::MAX };
                StepError::NonFinitePredictiveState {
                    index: 2,
                    class: NonFiniteClass::Nan,
                }
            }
        }
    }

    #[test]
    fn checkpoint_predictive_error_precedence_all_paths() {
        for path in PREDICTIVE_STEP_PATHS {
            for case in 0..7 {
                let mut network = SpikingNetwork::with_dimensions(4, 1, 4);
                network.predictive_state[2] = f32::NAN;
                let mut stimuli = vec![1.0; 4];
                let mut mods = NeuroModulators::default();
                let expected =
                    predictive_precedence_case(case, &mut network, &mut stimuli, &mut mods);
                assert_predictive_rejection(path, &mut network, (&stimuli, &mods), expected);
            }
        }
    }

    #[test]
    fn checkpoint_predictive_finite_extremes_and_empty_are_accepted() {
        for path in PREDICTIVE_STEP_PATHS {
            for values in [vec![], vec![0.0, -0.0, f32::MAX, f32::MIN]] {
                let mut network = SpikingNetwork::with_dimensions(0, 0, values.len());
                let stimuli = vec![0.0; values.len()];
                network.predictive_state = values;
                let mut rng = StdRng::seed_from_u64(177);
                path.step(
                    &mut network,
                    (&stimuli, &NeuroModulators::default()),
                    &mut rng,
                )
                .unwrap();
                assert_eq!(network.global_step, 1);
                assert!(network.predictive_state.iter().all(|v| v.is_finite()));
            }
        }
    }

    #[test]
    fn checkpoint_predictive_valid_continuation_preserves_weight_width_tolerance() {
        for path in [PredictiveStepPath::Seeded, PredictiveStepPath::FrozenSeeded] {
            for width in [2, 6] {
                let mut uninterrupted = SpikingNetwork::with_dimensions(4, 1, 4);
                for neuron in &mut uninterrupted.neurons {
                    neuron.weights.resize(width, 0.1);
                }
                let mods = NeuroModulators::default();
                let mut rng = StdRng::seed_from_u64(177);
                let mut checkpoint_run = restored_with_json_edit(&uninterrupted, |_| {});
                let mut restored_rng = StdRng::seed_from_u64(177);
                for _ in 0..5 {
                    path.step(&mut checkpoint_run, (&[0.5; 4], &mods), &mut restored_rng)
                        .unwrap();
                    path.step(&mut uninterrupted, (&[0.5; 4], &mods), &mut rng)
                        .unwrap();
                }
                let mut restored: SpikingNetwork =
                    serde_json::from_str(&serde_json::to_string(&checkpoint_run).unwrap()).unwrap();
                for _ in 0..7 {
                    assert_eq!(
                        path.step(&mut restored, (&[0.5; 4], &mods), &mut restored_rng)
                            .unwrap(),
                        path.step(&mut uninterrupted, (&[0.5; 4], &mods), &mut rng)
                            .unwrap(),
                    );
                    assert_eq!(capture_network(&restored), capture_network(&uninterrupted));
                    assert_eq!(
                        RuntimeStateBits::capture(&restored),
                        RuntimeStateBits::capture(&uninterrupted)
                    );
                }
                assert_eq!(rng.next_u64(), restored_rng.next_u64());
                assert_eq!(restored.global_step, 12);
            }
        }
    }

    #[test]
    fn checkpoint_predictive_error_display_identifies_field_index_and_class() {
        for (_, class) in NON_FINITE_CASES {
            let message = StepError::NonFinitePredictiveState { index: 2, class }.to_string();
            assert!(message.contains("predictive_state[2]"));
            assert!(message.contains(&class.to_string()));
        }
    }
}
