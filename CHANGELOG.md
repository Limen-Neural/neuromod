# Changelog

<!-- markdownlint-configure-file { "MD024": { "siblings_only": true } } -->

All notable changes to this project are documented in this file.

## [Unreleased]

### Added

- **Explicit opt-out from per-step LIF weight renormalization, default unchanged**
  ([#193](https://github.com/Limen-Neural/neuromod/issues/193),
  [LIM-1507](https://linear.app/rpd-34/issue/LIM-1507/perfengine-decide-whether-renormalize-lif-weights-should-run-on);
  decision record in
  [ADR 003](https://github.com/Limen-Neural/neuromod/blob/main/docs/adr/003-renormalization-opt-out.md)).
  `RmStdpConfig` gains `renormalize_weights: bool`, default `true`; the default path is
  bit-identical (the pass still runs on every Normal step, dopamine-silent ones included,
  because `LifNeuron::weights` is public and checkpoints deserialize straight into it, so
  the engine cannot know weights changed without scanning them). With the flag `false`,
  `step` never rescales LIF weights — rewarded or unrewarded — so caller-chosen weight
  magnitudes survive: a diagonal weight (one neuron listening to one channel) no longer has
  to equal the L1 budget. R-STDP weight updates are still individually clamped to `w_min` /
  `w_max` inside `apply_stdp`. The pass is exposed as the public `SpikingNetwork::renormalize_weights()`
  for on-demand policing after a hand edit or a checkpoint load — one linear pass over
  the stored LIF weights (`O(num_lif × num_channels)` on a standard-shaped network)
  instead of one per step. Self-describing checkpoints written before the field existed
  deserialize with `true` and keep renormalizing; positional binary formats
  (`bincode`, `postcard`) written before it fail to decode at the new trailing field
  (end-of-input for a bare network; an enclosing positional wrapper with data after the
  network can instead decode silently shifted) and must be re-encoded.
  Exhaustive `RmStdpConfig`
  struct literals need `renormalize_weights: ...` or `..Default::default()`, so this
  ships as the 0.8.0 minor bump, not a 0.7.x patch. A `preserve`
  Criterion variant joins `engine_step/unrewarded` / `rewarded`; the pass costs roughly 2 µs
  of a ~41 µs unrewarded 64×64 step (~5%, measured, see `benches/README.md`). New tests lock
  the opt-out (weights survive unrewarded *and* rewarded steps un-rescaled), the on-demand
  call (budget + clamp restored, zero weights stay zero, blank neurons stay blank), and the
  old-checkpoint default.

- **Per-neuron opt-out from the per-step LIF retune, default unchanged**
  ([#207](https://github.com/Limen-Neural/neuromod/issues/207),
  [LIM-1568](https://linear.app/rpd-34/issue/LIM-1568)).
  `LifNeuron` gains `pinned: bool`, default `false`. Every normal engine step (`step`,
  `step_with_rng`) still assigns an unpinned neuron's `decay_rate` from acetylcholine and
  soft-updates then clamps its `threshold` to `[0.05, 0.50]` — even with dopamine at 0, so
  the constructor threshold `0.02` reads as `0.05` after the first normal step.
  `step_frozen` and `step_frozen_with_rng` apply the retune only for that step and restore
  both values before returning. A pinned neuron is skipped by the retune, so caller-set heterogeneous leak and
  thresholds (including values outside the clamp range) survive every step. The flag pins
  `decay_rate` and `threshold` together; there is no per-value pin. Integration, firing,
  inhibition, and R-STDP run unchanged, but they now see the caller's values, so a pinned
  neuron's firing and spike timing (and the R-STDP updates driven by them) can differ from
  an unpinned one.
  The `decay_rate` and `threshold` rustdoc now states when the engine overwrites them.
  Self-describing checkpoints written before the field existed deserialize as `false` and
  keep retuning; positional binary formats (`bincode`, `postcard`) must be re-encoded.
  Exhaustive `LifNeuron` struct literals need `pinned: ...` or `..LifNeuron::new()`, so
  this rides the same 0.8.0 minor bump. New tests lock the pinned path under non-default
  modulators (50 steps, bit-exact), the unchanged unpinned path (including the
  dopamine-silent clamp), the frozen-step path, and the old-checkpoint default.

- **Optional LIF refractory period**
  ([#204](https://github.com/Limen-Neural/neuromod/issues/204)). After a spike,
  `LifNeuron::refractory_steps` controls how many normal steps ignore drive
  and hold the membrane at zero. The default zero preserves firing behavior,
  and old self-describing checkpoints default both new fields to zero.
  Frozen calls preserve the countdown; `reset` clears it without changing the
  configured period. Exhaustive `LifNeuron` literals need both fields or
  `..LifNeuron::new()`. Re-encode older positional binary checkpoints
  (bincode/postcard). These changes ship in the 0.8.0 minor release.

- **Opt-in signed channel stimulus for the LIF bank**
  ([#205](https://github.com/Limen-Neural/neuromod/issues/205)).
  `StimulusMode::Signed` uses negative values for inhibitory LIF drive,
  with a zero membrane floor. Predictive error and input-spike encoding
  still use magnitude. Default magnitude-only dynamics and input
  validation are unchanged. Old self-describing checkpoints default to
  magnitude mode. Exhaustive `SpikingNetwork` literals need `stimulus_mode`
  or `..SpikingNetwork::default()`. Re-encode older positional binary
  checkpoints, as described in the README migration notes.

- **Configurable lateral inhibition in the LIF bank**
  ([#206](https://github.com/Limen-Neural/neuromod/issues/206)).
  Set `SpikingNetwork::inhibition_strength` to zero to bypass
  inhibition or to a positive finite amount to subtract once from each
  non-firing neuron's membrane on any LIF spike. Both new networks and old
  self-describing checkpoints default to the previous `0.05`. Checkpoint
  writes and stepping use `0.05` for negative or non-finite strengths;
  explicit zero remains off. Exhaustive
  `SpikingNetwork` literals need the new field or `..SpikingNetwork::default()`;
  re-encode older positional binary checkpoints (bincode/postcard).

## [0.7.0] - 2026-09-27

### Added

- **Provenance-pinned cross-repository Corinth parity fixtures for `SparseGifHiddenLayer`**
  ([#144](https://github.com/Limen-Neural/neuromod/issues/144),
  [LIM-1364](https://linear.app/rpd-34/issue/LIM-1364/testgif-preserve-provenance-pinned-corinth-parity-fixtures-in-the)).
  Bit-parity vectors captured from `rmems/corinth-canal` (`src/funnel.rs`,
  `SparseGifHiddenLayer`) at the pinned source commit
  `8e54e234ac005dd84e4ad2bedbf9f5bceb082355` are committed under
  `tests/reference/corinth_gif_parity.json`, with attribution and the regeneration recipe in
  `tests/reference/corinth_gif_parity.NOTICE.md`. A new offline test
  (`src/gif_layer/layer_corinth_parity_tests.rs`) replays them with zero tolerance on spike IDs
  and final membrane/adaptation f32 bits, reconstructing Corinth's explicit fan-in via
  `SparseGifHiddenLayer::from_topology` under matched topology and dense 0/1 frame conversion. The
  test has no runtime or network dependency on Corinth, and the standalone fixture generator under
  `tests/reference/corinth_gif/` is excluded from the crate's build, test, and package graph. This
  documents the port's parity guarantee (issue #101) without changing public API or GIF arithmetic.

### Changed

- **Sparse GIF live numeric validation** (#176 / LIM-1470): `GifLayerError`
  gains `NonFiniteParam`, `NonFiniteWeight`, `NonFiniteInput`, and
  `NumericOverflow`; exhaustive matches need new arms in the 0.7.0
  migration. Constructors reject non-finite parameters/explicit weights.
  Live stepping checks mutable parameters, weights, all stimuli, and candidate
  transitions before any state or output-buffer mutation. Finite arithmetic
  overflow is an error. Allocation-free stepping uses a validate/recompute
  pair of passes with unchanged ordinary arithmetic order and checkpoint format.
  Batch `run` retains successfully completed frames before an error.

- **`StepError` gains `NonFinitePredictiveState { index, class }`** (#177).
  Exhaustive matches need a new arm or wildcard in the 0.7.0 migration. All
  four engine step entry points reject NaN/infinite stored
  predictive values before mutation or encoding RNG consumption, including
  public-field edits and JSON f32 overflow. Checkpoint format, decode for
  inspection, weight-width tolerance, and existing trace repair are unchanged.
  Other stored neuron floats are not comprehensively validated. Preflight adds
  one allocation-free linear scan over predictive values.

- **`StepError` gained `CheckpointShapeMismatch`** and the crate re-exports the new
  `ChannelVector` field-identity enum. `StepError` is **not** `#[non_exhaustive]`, so this is a
  breaking change for exhaustive `match`es that name every variant: add a
  `StepError::CheckpointShapeMismatch { field, expected, got }` arm (or a `_` wildcard). Matches
  using a wildcard, and normal well-shaped checkpoints, are unaffected (#143).

### Fixed

- **`SpikingNetwork::step` validates stored per-channel vector shapes before mutation**
  (`src/engine.rs`, [#143](https://github.com/Limen-Neural/neuromod/issues/143),
  [LIM-1363](https://linear.app/rpd-34/issue/LIM-1363/fixserde-validate-spikingnetwork-checkpoint-dimensions-before-stepping)).
  The step preflight validated the caller's `stimuli.len()` against `num_channels` but not the
  deserialized `predictive_state` and `input_spike_times` lengths. A malformed self-describing
  checkpoint (or a hand-edited public field) could carry either vector at the wrong length; the
  runtime incremented `global_step` and then indexed them by channel in
  `update_predictive_errors` / `encode_input_spikes`, so a short vector panicked *after* partial
  mutation and a long one silently dropped trailing entries. `step` now checks both vector
  lengths (predictive state first, then input spike times) after the stimulus and modulator
  checks and immediately before the counter check, returning
  `StepError::CheckpointShapeMismatch` before any mutation or RNG draw. Both short and long
  vectors are rejected without repair; the malformed checkpoint still **deserializes** so it can
  be inspected, matching the exhausted/negative-counter contract. All step entry points (`step`,
  `step_frozen`, `step_with_rng`, `step_frozen_with_rng`) share this path. The check is limited
  to the two network per-channel vectors and deliberately does not police neuron `weights` /
  `eligibility` width, whose runtime access (`integrate_lif_bank`, `apply_stdp`) is already
  bounded and tolerant by design. Debug + release regression coverage proves malformed shapes
  cannot panic after partial mutation and consume no RNG draws.

### Removed

- Production container packaging and its Docker Hub/GHCR publishing workflow. `neuromod`
  remains distributed as a Rust library through crates.io; the optional VS Code dev container
  is retained for local development.

## [0.6.0] - 2026-09-17

### Added

- **Caller-injected RNG on live stochastic paths** ([LIM-1221](https://linear.app/rpd-34/issue/LIM-1221/featrng-inject-caller-rng-into-stochastic-neuromod-dynamics)).
  `SpikingNetwork::step_with_rng` and `PoissonEncoder::encode_with_rng` take
  `&mut impl rand::Rng` so one caller stream can drive a multi-step run without
  reseeding inside the loop. `step` and `encode` keep using the thread-local
  generator and remain source-compatible. `Rng`, `SeedableRng`, and `StdRng` are
  re-exported so downstream crates do not need a matching direct `rand`
  dependency to copy the seeded example. The generator is not stored on the
  network and is not part of a serde checkpoint. Inventory of stochastic vs
  deterministic public paths: [docs/rng.md](https://github.com/Limen-Neural/neuromod/blob/main/docs/rng.md).
- **crates.io standalone demo** (`examples/crates-io-standalone`, #82). A detached
  Cargo package that depends on published `neuromod = "0.5"` only — no git path,
  no sibling Limen crates — so an outsider can onboard without the monorepo
  graph. Linked from the README; CI on Linux asserts the resolved `neuromod`
  source is the crates.io registry and `cargo run`s the binary.
- **`SparseGifHiddenLayer` — sparse GIF hidden layer** (`src/gif_layer.rs`, #101). An upstream
  port of the reusable GIF layer from the author's `rmems/corinth-canal` repository
  (`src/funnel.rs`), promoted here so the canonical dynamics live in the dynamics crate. It is a
  standalone layer abstraction, not an engine bank:
  - Structure-of-arrays state — `membrane` / `adaptation` / `last_spike_time` are parallel `Vec`s
    indexed by neuron, never a `Vec<GifNeuron>`.
  - Layer-owned CSR fan-in topology (`offsets`, `sources`, `weights`), generated deterministically
    from a seeded SplitMix64 stream with a per-neuron sub-stream. Sub-streams (rather than one
    shared stream) mean a neuron's fan-in does not shift when the layer grows. An internal
    SplitMix64 is used instead of a `rand` generator so topology stays reproducible across `rand`
    releases and platforms — no new dependency was added.
  - Batched `run()` over spike trains, generic over `AsRef<[f32]>` so `&[Vec<f32>]` and `&[&[f32]]`
    both work, plus single-step `step` / allocation-free `step_into`. Execution is a sequential
    fold with no threading and no order-varying reduction, so identical input yields bit-identical
    output.
  - `SparseGifLayerConfig`, `SpikeRaster`, and `GifLayerError` round out the surface;
    `from_topology` accepts an explicit caller-supplied topology, and the layer derives
    `Serialize`/`Deserialize` for checkpointing.
  - The layer takes **no** `NeuroModulators`. A GIF hidden layer is a pure integrate-and-fire
    structure with no reward signal or dopamine gate, and wiring one in would perturb the numerics
    a port is meant to preserve. `weights_mut()` and `params_mut()` are the hooks for external
    modulation or plasticity.
  - Regression fixtures are **internal goldens** produced by this implementation (topology,
    weights, spike raster, and final SoA state all pinned), plus edge cases: zero fan-in, zero
    input, fully dense fan-in, single neuron, zero-neuron layer, and empty spike train. They are
    not independent cross-repository vectors; committed parity fixtures remain a follow-up in the
    existing v0.7 issue #144.
  - Out of scope and deliberately not ported: `SignedSplitBankBridge`, telemetry-funnel
    orchestration, checkpoint parsing, and encoding schemas — all downstream concerns.
- `GifParams` — the shared GIF parameter block and dynamics (`integrate`, `check_for_spike`,
  `effective_threshold`), with the default constants exposed as `GIF_LEAK`, `GIF_DRIVE_SCALE`,
  `GIF_BASE_THRESHOLD`, and friends. `GifNeuron` now delegates to it via new `GifNeuron::from_params`
  / `GifNeuron::params`, so the single-neuron and structure-of-arrays paths execute the same
  arithmetic in the same order. A test pins them together bitwise. No behavior change to `GifNeuron`;
  its fields and methods are unchanged.
- `examples/sparse_gif_layer.rs` — runnable demo of the layer's topology, batched run, and
  reproducibility.
- **HH voltage conventions** — `VoltageConvention::{RelativeToRest, Absolute}` and the public
  `HodgkinHuxleyNeuron::voltage_convention` field make the coordinates of membrane and reversal
  voltages explicit. Constructors retain their existing numeric presets; temperature changes Q10
  kinetics only. JSON now emits the snake-case convention field. Missing-field legacy JSON is
  inferred only for exactly `(115, -12, 10.6)` or `(50, -77, -54.387)` reversal tuples; custom
  legacy data must add the field, and null or malformed explicit values are rejected.

- **R-STDP is wired into the engine.** `LifNeuron` gains `eligibility: Vec<EligibilityTrace>`
  (one trace per input channel, indexed like `weights`) and `SpikingNetwork` gains
  `stdp_config: RmStdpConfig`. `SpikingNetwork::apply_stdp` now decays and accumulates those
  traces on every step and converts them into weight changes under the dopamine gate, so
  reward arriving *after* a coincidence still pays for it (#72, #73).
- `SpikingNetwork::set_rm_stdp_config` — replace the R-STDP hyperparameters and re-`tau`
  existing traces in one call.
- `EligibilityTrace::new` / `kernel` / `accumulate` / `reset`, plus `Default` impls for
  `EligibilityTrace` and `RmStdpConfig`, and the `RM_STDP_TAU_ELIGIBILITY` /
  `RM_STDP_REWARD_LR` constants behind those defaults.
- `RmStdpConfig::weight_bounds` — ordered, non-negative `(min, max)` accessor that falls back
  to `RM_STDP_W_MIN` / `RM_STDP_W_MAX` when the public bound fields are left reversed or
  non-finite (either would panic `f32::clamp` inside `step`), or when `w_min` is negative.
  Because of that fallback a negative bound never reaches `clamp`; the rest of this entry
  describes what the guard prevents, not live behavior. This crate does not support inhibitory
  weights: an honored negative floor would let a rewarded depression flip a synapse's sign, and
  the L1 renormalization pass would then skip that neuron for as long as its weights summed
  non-positive. A wholly negative range such as `(-2.0, -1.0)` would make that permanent —
  every update clamps back inside it, so the total could never climb — while a range merely
  straddling zero would stall normalization until later potentiation restored a positive
  total.
- `RmStdpConfig::effective_reward_lr` — same guard for a non-finite `reward_lr`. A `NaN`
  rate would poison a weight on the first rewarded step and never clear, because the L1
  renormalization pass skips any neuron whose total is not `> 1e-6` and `NaN > 1e-6` is
  false. Finite negative rates still pass through.
- `EligibilityTrace::kernel` returns `0.0` for a non-finite `delta_t` — no usable timing means
  no credit. The engine cannot produce one (it subtracts two `i64` step counters), but `kernel`
  and `accumulate` are public: `NaN` took the depression branch (`NaN >= 0.0` is false) and
  poisoned whichever trace it landed in.
- `apply_stdp` clears a non-finite `EligibilityTrace::value` instead of paying it out.
  `value` is public and deserializable, so a `NaN` can arrive without passing through
  `accumulate`; converting it produced a `NaN` weight (`f32::clamp` preserves `NaN`) and the
  L1 pass then skipped that neuron permanently. Clearing lets the synapse learn again.
- `RmStdpConfig::effective_tau_eligibility` — same guard for `tau_eligibility`, and
  `EligibilityTrace::decay` now falls back the same way. `decay` multiplies by
  `exp(-1/tau)`, so a `NaN` tau used to propagate `NaN` into every banked trace on the next
  step (which is what left `apply_stdp` with non-finite values to clear), `+∞` disabled decay
  entirely, `0.0` erased every trace at once, and a negative tau grew them without bound. All
  four now degrade to `RM_STDP_TAU_ELIGIBILITY`; a tiny *positive* tau is still honored, since
  "no memory" is a legitimate setting.
- Tests proving the reward-gated path: traces accumulate with dopamine off while weights
  hold, dopamine converts the banked trace (and more dopamine buys more learning),
  post-before-pre depresses and clamps at `w_min`, one spike pair is counted once, and a
  pre-0.6 checkpoint without the new fields still deserializes and steps (#74).
- Benchmarks for trace accumulation, the trace → weight conversion, and rewarded vs
  unrewarded engine steps (`benches/stdp_bench.rs`), listed in `benches/README.md`. The
  engine-step benches warm the network to steady state first: `apply_stdp` skips the decay
  `exp` while a trace is still exactly zero, so timing from a blank network would measure that
  transient instead of the per-step cost of a running one. The conversion bench is batched
  rather than carrying its weight across iterations, which would pin it at `w_max` within a
  couple of hundred samples and time a saturated synapse.
- [ADR 002](https://github.com/Limen-Neural/neuromod/blob/main/docs/adr/002-wire-eligibility-traces.md) recording the wire-vs-demote decision.

- **Signal unit conventions** — [docs/signal-units.md](https://github.com/Limen-Neural/neuromod/blob/main/docs/signal-units.md) documents the contract: `NeuroModulators` levels are dimensionless `0.0..=1.0`, `from_signals` input channels carry no unit, and each `SignalProfile` field is expressed in the same unit as the channel it scales. Includes the exact mapping formulas and the caveats the range guarantee actually has: `add_*` / `boost_*` clamp only the upper bound (a negative amount goes below `0.0`), `NaN` signals propagate through `f32::clamp` into every level except `norepinephrine` (which never propagates `NaN` but resolves to the surviving stress term rather than always `0.0`), a `NaN` profile field behaves four different ways depending on where it is used, and serotonin's deviation from `stability_target` is measured in raw throughput units rather than scale-normalized. Behavior unchanged throughout; documented, not fixed (#75).
- Unit tests covering `from_signals` output clamping, near-zero-divisor safety, `NaN` propagation, `add_*` lower-bound behavior, thermal-threshold onset/saturation, the legacy profile's disjoint dopamine/serotonin bands, and legacy-literal equivalence.

### Deprecated

- **`SignalProfile::hardware_calibrated()`** — deprecated since **0.6.0** (`#[deprecated]`; still compiles and returns the same values). Deployment calibration describes a device, not neuron dynamics, so it belongs to the consuming crate per the boundary matrix. Migrate by copying the legacy literal documented on the method and in [docs/signal-units.md](https://github.com/Limen-Neural/neuromod/blob/main/docs/signal-units.md); a unit test asserts the literal stays equal to the constructor. No rename, no removal, and no behavior change in this release (#75).

### Removed

- **Qodana** — dropped `.github/workflows/qodana_code_quality.yml` and `qodana.yaml` after the Qodana Cloud membership expired. README CI bullet and `REVIEW.md` local scan instructions removed with it.

### Changed

- **`StepError` gained `StepCounterExhausted`, `NonFiniteStimulus`, and
  `NonFiniteModulator`.** Exhaustive matches that only named
  `InputLenMismatch` need new arms. `StepError` now also implements `Display`
  and `std::error::Error`. Normal non-exhausted checkpoints are unchanged.
- **Rustdoc for `SignalProfile` / `NeuroModulators::from_signals`** — per-field units, channel-to-modulator table, mapping formulas, and runnable examples for both the neutral and physical-unit profiles; `modulators` module docs gained a unit-conventions section. README, `CLAUDE.md`, and the boundary matrix point at the new units page (#75).

- **Breaking:** weight updates flow through a decaying eligibility trace
  instead of being recomputed from raw spike times each step, so same-input runs will not
  reproduce pre-0.6 weight trajectories. `apply_stdp` no longer early-returns when dopamine
  is ~0 — only the trace → weight conversion is gated. Weight bounds now come from
  `stdp_config` rather than the `RM_STDP_W_MIN` / `RM_STDP_W_MAX` constants directly, in both
  `apply_stdp` and the L1 renormalization pass (the constants remain public and are the
  defaults) (#72, #73).
- **Breaking (source):** `LifNeuron` and `SpikingNetwork` have public fields
  and are not `#[non_exhaustive]`, so the new `eligibility` / `stdp_config` fields break
  downstream struct literals that spell out every field. Fill the remainder from
  `..LifNeuron::new()` / `..Default::default()`, or build through the constructors. Serialized
  state written by 0.5.x stays *deserializable* in self-describing formats (JSON, YAML,
  TOML, RON, map-encoded MessagePack) via `#[serde(default)]`; positional binary formats such as
  `bincode` / `postcard` cannot use those defaults and will not load pre-0.6 bytes. The
  serialized shape does change — checkpoints written by 0.6 carry `eligibility` and
  `stdp_config`, so they will not load into 0.5.x. See the README migration notes (#72, #73).
- Weight bounds now take documented precedence over the engine's L1 weight budget: `step`
  scales toward the budget and then clamps, so a narrowed `w_min` / `w_max` leaves the sum
  off budget. The defaults cannot bind, so the budget still holds exactly under them. The
  renormalization pass leaves a synapse at exactly zero alone, so a positive `w_min` cannot
  conjure a connection on an unrewarded step; learning raises a synapse to the floor in the
  reward-gated `apply_stdp` instead, and only through potentiation. Both paths that touch a
  weight now agree that exactly zero means unconnected and that the bounds never move a weight
  on their own. Writing unconditionally let them do so twice over on a zero-weight synapse:
  `reward_lr = 0.0` disables conversion, yet a `dw` of zero still clamped up to a positive
  `w_min`; and a depressing update (`dw < 0`) clamped up to `w_min` as well, connecting a
  synapse by weakening it. Either way the L1 pass then scaled the fabricated weight toward the
  budget. The floor still binds wherever an update actually applies.
- `apply_stdp` decays eligibility traces past the last input channel as well. A caller can
  give a neuron more weights than the network has channels; those synapses have no input that
  could ever spike, and the per-channel loop stopped before reaching them, so a planted or
  deserialized trace stayed frozen there across every step.
- `examples/rstdp_demo.rs` prints real trace and weight numbers read back from the network
  instead of narrating hardcoded claims about learning. Its `RmStdpConfig` scenario runs the
  reconfigured network and an otherwise identical default-config twin through the same
  rewarded steps, so the slower payout and the longer-held trace are measured rather than
  asserted.
- Docs no longer carry the "eligibility traces are not wired" caveat: crate root, `engine`,
  `lif`, and `rm_stdp` rustdoc, `README.md`, `CLAUDE.md`, and the `REVIEW.md` regression
  guards describe (and guard) the wired path.
- **Docker:** CI pushes example runtime images to Docker Hub and **GHCR** (`ghcr.io/limen-neural/neuromod` with SHA, version, and `latest` tags) so the image appears under GitHub org packages; README documents pull URLs.
- **Docker verify:** PR job asserts example binaries exist in the runtime image; publish job requires full `X.Y.Z` crate version for tags.
- README crates.io / docs.rs badges stay version-agnostic (latest); install pin documents **0.6.0**.
- **Breaking (source and serialization):** exhaustive `HodgkinHuxleyNeuron` struct literals must
  specify `voltage_convention` or use a constructor. Positional checkpoints need migration or
  re-encoding. Setting the field alone never transforms `v` or reversal potentials; callers who
  change coordinates must transform all four values together.

### Fixed

- **`SpikingNetwork::step` rejects non-finite stimuli and modulators before mutation**
  (`src/engine.rs`, LIM-1226). The previous entry guard checked only `stimuli.len()`,
  then incremented `global_step`, stored the modulator snapshot, and ran
  `abs().clamp(...)` on each channel. Rust's `f32::clamp` does not sanitize `NaN`,
  so a non-finite sample could poison predictive state, membranes, thresholds, and
  later STDP. Preflight is now a linear, allocation-free scan of the whole stimulus
  slice plus the four modulator fields, and any `Err` is returned before the first
  mutation or RNG draw. Finite signed values, including `0.0` / `-0.0` and
  `f32::MAX` / `f32::MIN`, still take the existing clamp/range path.
- **`SpikingNetwork::step` no longer panics or wraps at `i64::MAX`.** A restored or
  caller-written checkpoint whose `global_step` is already `i64::MAX` now returns
  `StepError::StepCounterExhausted` before any mutation or random-number generator
  draw (LIM-1227). Debug and release share this checked behavior. Engine-stamped spike
  times are `1..=i64::MAX` or the `-1` no-spike sentinel; wrapping `global_step` to
  `i64::MIN` is refused, and a negative counter is refused on `step` so incrementing it
  cannot stamp that sentinel. Δt is computed in `i128` so the last legal tick cannot
  overflow independently. Exhausted or negative checkpoints still deserialize so they
  can be inspected; call `reset()` to start a new epoch. The engine does not renumber
  a live network.
- **`GifNeuron::threshold` now affects firing** (#119, LIM-1168). The field was documented as the
  runtime-mutable neuromodulation knob but `check_for_spike` read `base_threshold` instead, so
  callers who tuned `threshold` saw no change. `GifNeuron::params` now snapshots the live
  `threshold` into `GifParams::base_threshold`, matching `LifNeuron` (`threshold` is live;
  `base_threshold` is the restore point). Defaults still seed both from the same value, so
  `SparseGifHiddenLayer` bit-parity is unchanged unless a caller writes to `threshold`.
- **Izhikevich integration** now performs each documented 0.5-ms Euler voltage increment before updating recovery, restoring the intended numerical trajectory and `step_with_time` spike schedule (#146).
- **FitzHugh–Nagumo and Hodgkin–Huxley durations** now integrate every finite positive duration with bounded substeps, including a final remainder. Zero, negative, and non-finite durations return `false` without mutating state; a spike crossing in any substep is retained (#147).
- **FitzHugh–Nagumo reset** now performs a bounded search for an approximate zero-input
  intersection of the original nullclines, `v - v^3 / 3 - w = 0` and `v + a - b * w = 0`, and
  accepts only a rounded `f32` state that passes residual checks in both implemented arithmetic
  and the original equations. `b = 0` remains directly supported. Finite coefficients do not
  guarantee that this bounded search finds a representable, validated pair: failure leaves both
  state fields as `NaN`, without proving that no pair exists. `epsilon` is deliberately outside
  the unscaled equilibrium checks. A different selected root can change reset values and later
  trajectories; selection is not guaranteed unique, a selected root is not necessarily stable,
  and this does not guarantee RK4 stability for arbitrary parameters, inputs, or timesteps
  (#151, LIM-1356).
- **`FitzHughNagumoNeuron::is_excitable` now requires strict local linear stability** at its
  selected finite zero-input root (LIM-1357). It evaluates the Jacobian in `f64` and returns
  `true` only when finite `trace < 0` and `determinant > 0`. Saddles, neutral boundaries,
  non-finite roots or Jacobian coefficients, and other non-strict cases return `false`; that
  result does not establish global oscillation or nonlinear instability. The public signature,
  serialization, parameters, and root-selection behavior are unchanged, but a selected saddle
  or zero-determinant boundary now classifies correctly as `false`.
- **Hodgkin–Huxley spike detection** now reports only strict upward crossings at the
  above-rest action-potential threshold: relative `65 mV` or absolute `0 mV`, according to
  `VoltageConvention`. First squid action potentials are now reported; near-rest oscillations
  are not. The detector correction leaves integration dynamics unchanged (#153).
- **`SpikingNetwork::reset`** now starts a clean episode for both LIF and Izhikevich banks: it clears dynamic state and spike history while preserving configured parameters and learned LIF weights (#150).
- **`HebbianIzhikevichNetwork::update_weights`** now leaves a weight unchanged until both endpoints have genuine nonnegative spike timestamps. The public `apply_classical_stdp` timing kernel is unchanged (#149).

## [0.5.2] - 2026-08-12

Docs, CI, and packaging hygiene for the v0.5.2 milestone. Publish with `cargo publish` after this tag lands.

### Removed

- Optional `sentry` Cargo feature, `examples/sentry.rs`, `tests/sentry_integration.rs`, and `.github/workflows/sentry-release.yml`. Observability belongs in application binaries (depend on `sentry` there); the library no longer pulls or demos Sentry (#88, #78).

### Changed

- Stop tracking `.cubic/wiki` in git; ignore `.cubic/` and exclude it from the crates.io package so regenerated cubic wiki is not a documentation source of truth (#90).
- **Rustdoc textbook spine:** crate-root syllabus, module docs for `engine` / `lif` / `izhikevich` / `modulators`, and expanded `SpikingNetwork::step` contract (pipeline order, STDP honesty, doctest) (#89).
- **MSRV policy:** README Requirements + crate docs state Rust **1.97.1**; CI verifies `Cargo.toml` / `rust-toolchain.toml` / workflow pin stay identical (#79).
- **CI OS matrix:** GitHub Actions core CI runs build/clippy/tests on Linux, macOS, and Windows (`ubuntu-latest`, `macos-latest`, `windows-latest`); README Requirements and CI section document the three-platform matrix and the `paths-filter` gate for nextest/cargo-hack (#94, #95).
- Domain-agnostic docs check builds with `cargo doc --all-features --no-deps` before the forbidden-term scan.
- **Codecov:** official badge markdown with graph token; CI uploads via `CODECOV_TOKEN` (tokenless returns HTTP 400 for this org); upload steps use `fail_ci_if_error: false` so coverage remains non-blocking; coverage workflow declares `permissions: contents: read`.

## [0.5.1] - 2026-08-08

### Changed

- **Docs / packaging honesty:** honest crates.io `description` (no unsubstantiated “high-performance”); README badges and dual-license presentation; crate and README docs state that `SpikingNetwork` wires **LIF + Izhikevich** only, with other models available as standalone types (#66, #67, #69, #70).
- `src/hodgkin_huxley.rs`: stripped verbose AI-generated commentary and consolidated repeated RK4/gating calculations.
- `src/lif.rs`: shortened Poisson-spike generation comment.
- `tests/sentry_integration.rs`: trimmed redundant feature-gate prose.

### Fixed

- Fixed `HodgkinHuxleyNeuron::derivatives` to shift the membrane potential back to the HH relative convention before evaluating α/β gating rates for cortical (mammalian) parameterizations, matching the shift already used by `steady_state_gating_mammalian` and `reset`.

## [0.5.0] - 2026-07-30

Published to [crates.io](https://crates.io/crates/neuromod/0.5.0).

### Added

- **Generic neuromodulator API** — `NeuroModulators` now exposes `dopamine`, `serotonin`, `acetylcholine`, and `norepinephrine`
- **`SignalProfile`** — configurable mapping from external signals to modulator levels (neutral defaults; optional `hardware_calibrated()` for legacy callers)
- **`GenericReward` trait** and **`Observation`** — domain-agnostic reward shaping interface for downstream crates
- **`UnitReward`** — simple mean-signal reward implementation for tests and demos
- **`apply_neuromodulation`** — standalone function to apply modulator effects to weight and threshold slices
- **GitHub Actions CI** — `fmt`, `clippy`, `build`, and `test` on push/PR to `main`
- Documentation for org modularization program:
  - `docs/org-modularization.md` (standards, workstream index for #35–#43, git/build/beads rules, audit commands)
  - `docs/adr/001-traits-in-neuromod.md` (records decision to host shared traits in neuromod)
  - `docs/neuromod-boundary-matrix.md` (runtime/deployment boundary matrix per LIM-9 / #11 / #25)
- `CLAUDE.md` architecture/commands reference for AI coding agents.
- Unit tests for `EligibilityTrace::decay` (`src/rm_stdp.rs`) and `LifNeuron`/`PoissonEncoder` (`src/lif.rs`), previously untested.
- `REVIEW.md` regression guard against the Criterion benchmark harness reverting to `harness = true`.

### Fixed

- **Benchmarks:** all four `[[bench]]` targets (`neuron_bench`, `stdp_bench`, `memory_bench`, `modulation_bench`) had `harness = true` in `Cargo.toml`, which left Cargo's default libtest harness attached instead of Criterion's runner — `cargo bench` silently reported `running 0 tests` instead of executing any benchmark. Fixed to `harness = false`.
- Removed first-person development-log commentary from `src/rm_stdp.rs` doc comments that leaked into `cargo doc`/docs.rs output.
- **Sentry example:** dropped the info-level `capture_message` probe (issue noise) and set `environment` from `SENTRY_ENVIRONMENT` (default `development`); non_exhaustive `ClientOptions` builder update for sentry 0.49.
- **PoissonEncoder:** full-intensity (probability 1.0) and zero-intensity paths no longer depend on floating-point RNG bounds (avoids flaky all-ones encoding).
- **`.gitignore`:** restructured AI-tool ignores so selected `.kilo` / `.mimocode` / `.devin` paths can be force-committed.

### Changed

- **License:** switched from GPL-3.0 to dual MIT/Apache-2.0 for maximum adoption and ecosystem health.
- README now links the new Architecture & Boundaries docs.
- Added `homepage` and `documentation` fields to `Cargo.toml` for crates.io/docs.rs metadata.
- Explicit `[profile.bench]` inherits `release` so Criterion runs with the same LTO/codegen settings.
- Dropped unused direct `serde_json` dependency (serialization uses `serde` derives only).
- **Breaking:** removed `cortisol`, `tempo`, and `aux_dopamine` fields from `NeuroModulators`
- **Breaking:** `from_signals` now requires a `&SignalProfile` as its first argument
- **Breaking:** `add_stress` renamed to `add_norepinephrine`; `is_stressed` renamed to `is_aroused`
- Replaced `"spikenaut"` crates.io keyword with `"neuromodulation"`
- Documentation and crate-level docs are now domain-agnostic

### Removed

- Domain-specific mining/HFT metadata from changelog and public documentation
- Eagle-Lander provenance from crate docs

## [0.4.0] - 2026-05-01

### Changed

- Topology-neutral network initialization with dynamic sizing via `SpikingNetwork::with_dimensions`
- Strict input validation via `StepError::InputLenMismatch`

## [0.3.0] - 2026-04-01

### Added

- Extended neuron model library (Lapicque, GIF, Hodgkin-Huxley, FitzHugh-Nagumo)
- Classical Hebbian STDP utilities

## [0.1.0] - 2026-02-01

### Added

- Initial release: LIF/Izhikevich network, reward-modulated STDP, neuromodulator system
